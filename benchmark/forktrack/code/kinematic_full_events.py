"""Raw observations for the isolated full-capture kinematic experiment.

No queue, startup counter, target, actor transform, or simulation step is written
here. The runtime adapter owns the explicit root-control writes.
"""
import json
import math
import numbers
import traceback
from pathlib import Path
from ag_readback import describe, decode_walk, decode_action, decode_path_points
from observer_counts import CounterObserver

WORLD = TIMELINE = STREAM = None
SEQUENCE = 0
COUNTERS = None


def _vector(value, size, label):
    raw = [value[i] for i in range(size)]
    if any(isinstance(v, bool) or not isinstance(v, numbers.Real) for v in raw):
        raise ValueError('invalid numeric ' + label)
    result = [float(v) for v in raw]
    if not all(math.isfinite(v) for v in result):
        raise ValueError('nonfinite ' + label)
    if size == 4 and abs(math.sqrt(sum(v*v for v in result))-1) > 1e-3:
        raise ValueError('nonunit ' + label)
    return result


def configure(path, world, timeline, expected_actor_paths):
    global WORLD, TIMELINE, STREAM, COUNTERS
    if STREAM is not None:
        raise RuntimeError('kinematic observation stream already configured')
    WORLD, TIMELINE = world, timeline
    STREAM = Path(path).open('x', buffering=1)
    COUNTERS = CounterObserver(expected_actor_paths)
    # An observer only: no step/update or native command invocation here.
    world.add_physics_callback('benchmark_kinematic_publish_counts', physics_callback)


def emit(kind, **data):
    global SEQUENCE
    if STREAM is None:
        raise RuntimeError('kinematic observation stream unavailable')
    payload = dict(data)
    SEQUENCE += 1
    payload.update(kind=kind, event_sequence=SEQUENCE,
                   world_time=float(WORLD.current_time),
                   timeline_seconds=float(TIMELINE.get_current_time()))
    STREAM.write(json.dumps(payload, allow_nan=False) + '\n')
    return SEQUENCE


def physics_callback(delta_time):
    COUNTERS.physics_callback(delta_time)
    emit('physics_callback_observer', callback_delta=float(delta_time))


def counts_getter():
    if COUNTERS is None:
        raise RuntimeError('actual callback counter observer unavailable')
    return COUNTERS.counts_getter()


def snapshot(behavior):
    from omni.anim.people.scripts.utils import Utils
    b = behavior
    character, nav, command = (getattr(b, name, None) for name in
                                ('character', 'navigation_manager', 'current_command'))
    result = dict(skel_path=str(b.prim_path), character_name=getattr(b, 'character_name', None),
        native_initialized=character is not None,
        command=command.get_command_name() if command is not None else None,
        command_parameters=list(getattr(command, 'command', [])),
        goto_index=getattr(command, 'goto_index', None),
        startup_frame_counter=getattr(command, '_startup_frame_counter', None),
        startup_delay_frames=getattr(command, '_startup_delay_frames', None),
        desired_walk_speed=getattr(command, 'desired_walk_speed', None),
        actual_walk_speed=getattr(command, 'actual_walk_speed', None))
    if character is not None:
        p, q = Utils.get_character_transform(character)
        result.update(ag_position=_vector(p, 3, 'actual AG position'),
                      ag_quaternion_xyzw=_vector(q, 4, 'actual AG quaternion'), ag_readbacks={})
        for field, name, decoder in [('Walk', 'ag_walk', decode_walk),
                                     ('Action', 'ag_action', decode_action),
                                     ('PathPoints', 'ag_path_points', decode_path_points)]:
            raw = character.get_variable(field)
            result['ag_readbacks'][field] = describe(raw)
            value, mode = decoder(raw)
            result[name] = value
            result['ag_readbacks'][field]['normalization'] = mode
        result['ag_readback_status'] = 'decoded'
    if nav is not None:
        points, goal = nav.get_path_points(), nav.get_path_target_pos()
        result.update(native_path_points=[_vector(p, 3, 'native path xyz') for p in points]
                          if points is not None else None,
                      active_goal=_vector(goal, 3, 'native active goal') if goal is not None else None,
                      dynamic_avoidance_enabled=getattr(nav, 'dynamic_avoidance_enabled', None))
        if result['dynamic_avoidance_enabled'] is not False:
            raise RuntimeError('actual native human dynamic avoidance is not explicitly false')
    guard, planner = getattr(b, '_native_path_guard', None), getattr(b, '_explicit_human_planner', None)
    result.update(path_guard=guard.diagnostic() if guard is not None else None,
                  explicit_human_planner=planner.diagnostic() if planner is not None else None)
    if result['path_guard'] and result['path_guard'].get('failures', 0) > 0:
        raise RuntimeError('sticky native path guard failure')
    return result


def native_callback(behavior, current_time, delta_time, phase, error=None):
    try:
        COUNTERS.native_callback(str(behavior.prim_path), delta_time, phase)
        emit('native_callback', phase=phase, callback_time=float(current_time),
             callback_delta=float(delta_time), error=error, state=snapshot(behavior))
    except Exception as failure:
        emit('native_observation_failure', phase=phase, skel_path=str(behavior.prim_path),
             error=repr(failure), traceback=traceback.format_exc())
        raise


def command_event(behavior, command, phase, status=None):
    emit('command_event', phase=phase, status=status, skel_path=str(behavior.prim_path),
         command=command.get_command_name(), parameters=list(command.command),
         goto_index=getattr(command, 'goto_index', None), state=snapshot(behavior))


def verify_frozen_roots(root_runtime, label):
    """Only read actual roots around a frozen sensor pass; never evaluate/write."""
    from runtime_adapter import _pose_error, POSE_EPSILON
    now = float(root_runtime.world.current_time)
    record = dict(label=label, status='failed', error=None, actors={},
                  annotation_frozen=root_runtime.settings.get('/sage_benchmark/annotation_frozen'))
    try:
        if record['annotation_frozen'] is not True:
            raise RuntimeError('sensor root verification requires annotation frozen True')
        if set(root_runtime.behaviors) != set(root_runtime.actors):
            raise RuntimeError('sensor root verification lacks expected actors')
        for path, actor in root_runtime.actors.items():
            if now != actor['time']:
                raise RuntimeError('sensor World time differs from canonical actor time')
            core = actor['core']
            position = core.position_world
            native_yaw = core.world_heading_rad + math.pi/2
            quaternion = [0., 0., math.sin(native_yaw/2), math.cos(native_yaw/2)]
            behavior = root_runtime.behaviors[path]
            ag = root_runtime.pose_io.read_ag(behavior)
            usd = root_runtime.pose_io.read_usd(behavior, root_runtime.timeline)
            ag_error = _pose_error(ag['position_world'], ag['quaternion_xyzw'], position, quaternion)
            usd_error = _pose_error(usd['position_world'], usd['quaternion_xyzw'], position, quaternion)
            record['actors'][path] = dict(canonical_pose=dict(position_world=position,
                quaternion_xyzw=quaternion), canonical_world_time=actor['time'],
                initial_property_pose=actor['last_computed_time'] is None,
                ag_actual=ag, usd_actual=usd, ag_error=ag_error, usd_error=usd_error)
            if any(error['position_m'] > POSE_EPSILON or error['rotation_rad'] > POSE_EPSILON
                   for error in (ag_error, usd_error)):
                raise RuntimeError('frozen sensor pass root differs from canonical AG/USD pose')
            # Keep the actual initial bone arrays around each of the first four
            # frozen render passes. Older logs began bone sampling at +25 ms.
            # This is diagnostic only: a missing readback neither fabricates a
            # pose nor changes the existing root-verification outcome.
            if label in {'capture:%d:%s' % (i, side)
                         for i in range(4) for side in ('before', 'after')}:
                try:
                    bone_state = root_runtime.pose_io.read_evaluation_state(behavior)
                    record['actors'][path]['initial_joint_pose_diagnostic'] = dict(
                        status='actual_native_readback', state=bone_state,
                        pose_applied=False, usd_joint_order_validated=False)
                except Exception as error:
                    record['actors'][path]['initial_joint_pose_diagnostic'] = dict(
                        status='readback_unavailable', error=repr(error),
                        pose_applied=False, diagnostic_failure_not_root_gate=True)
            if label in ('capture:0:after','capture:40:after','capture:80:after'):
                field='initial_joint_order_diagnostic' if label=='capture:0:after' else 'animated_joint_order_diagnostic'
                try:
                    bone=record['actors'][path].get('initial_joint_pose_diagnostic',{})
                    state=(bone['state'] if bone.get('status')=='actual_native_readback'
                           else root_runtime.pose_io.read_evaluation_state(behavior))
                    from joint_order_diagnostic import read as read_joint_order
                    diagnostic=read_joint_order(behavior,root_runtime.pose_io,root_runtime.timeline,state)
                    diagnostic.update(capture_label=label,world_time=now,
                        timeline_seconds=float(root_runtime.timeline.get_current_time()),
                        native_local_joint_pose=state)
                    record['actors'][path][field]=diagnostic
                except Exception as error:
                    record['actors'][path][field]=dict(
                        status='joint_order_diagnostic_unavailable',error=repr(error),
                        pose_applied=False,diagnostic_failure_not_root_gate=True)
        record['status'] = 'actual_frozen_roots_verified'
    except Exception as error:
        record['error'] = repr(error)
        emit('frozen_capture_root_verification', **record)
        raise
    record['event_sequence'] = emit('frozen_capture_root_verification', **record)
    return record


def close():
    global STREAM
    if STREAM is not None:
        STREAM.flush()
        STREAM.close()
        STREAM = None
