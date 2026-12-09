"""Independent bounded visual-policy loop; imports upstream scene helpers only."""
import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path
import select
import subprocess
import sys
import traceback
import faulthandler
import time
import control_phase_journal as phase_journal
from evt_action_bridge import discrete_substep_velocity, validate_evt_response
from core import (TARGET_ONLY_COLLISION_POLICY, distance_collision_roles, observation,
                  rollout_termination, scene_split, summarize, task_instruction, validate_action, validate_episode)

p = argparse.ArgumentParser()
p.add_argument('--episode', required=True)
p.add_argument('--scene-id',help='Explicit physical scene for an isolated derived source')
p.add_argument('--dataset-split',choices=['train','validation','test'])
p.add_argument('--zero-carrier-numeric-projection',action='store_true',help='Experimental no-op carrier projection numerical stability profile')
p.add_argument('--disable-tonemap-dither',action='store_true',help='Explicit native renderer dither diagnostic, no pixel postprocessing')
p.add_argument('--private-root-only-after-initial',action='store_true',help='Diagnostic private future root acquisition without redundant frozen renders after initial camera capture')
p.add_argument('--private-render-snapshot',action='store_true',help='Render-only initial RGB/third snapshot; never a complete episode or future')
p.add_argument('--private-human-rehearsal', action='store_true',help='Unscored future acquisition only; never an evaluated robot episode')
p.add_argument('--task', required=True, choices=['stt', 'dt', 'at'])
p.add_argument('--output', required=True)
p.add_argument('--steps', type=int, default=30)
p.add_argument('--adaptive-inspection-camera', action='store_true', help='Private observer camera avoids scene occlusion; never a policy sensor')
p.add_argument('--oracle-follower', action='store_true', help='Privileged original FLUX follower, never an RGB policy score')
p.add_argument('--fixed-evaluation-horizon',action='store_true',help='User-approved300-action evaluation budget; target route may continue beyond the window')
p.add_argument('--max-evaluation-horizon',action='store_true',help='User-approved maximum300 actions, ending on native target completion')
p.add_argument('--until-target-done', action='store_true', help='Record complete original target command queue; steps is a safety limit')
p.add_argument('--flux', default='/workspace/FLUX')
p.add_argument('--bounded-reference-control',action='store_true',help='Private bounded reference follower, explicitly distinct from exact reference replay; physical limits unchanged')
p.add_argument('--reference-trajectory', help='Private full-future reference audit only; exposes actual robot state to this internal controller')
p.add_argument('--walk-retime-method',choices=['native-unmodified','fractional-key-compression','integer-frame-resampling','clip-rate-metadata'],default='fractional-key-compression')
p.add_argument('--online-stt-oracle',action='store_true')
p.add_argument('--policy', nargs=argparse.REMAINDER, help='JSON-lines policy command; defaults to zero baseline')
p.add_argument('--probe-occlusion', action='store_true', help='Add synthetic blocker for annotation QA only')
p.add_argument('--static-triangle-colliders',action='store_true',help='Use original static triangles for PhysX shape cooking; never disables CollisionAPI or changes mesh geometry')
p.add_argument('--inspection-views', action='store_true', help='Private synchronized depth and third-person inspection views')
p.add_argument('--time-profile', choices=['sage-original', 'evt-review-20hz'], default='sage-original')
p.add_argument('--candidate-profile', choices=['cooperative','record_only'], help='User-requested dataset revision candidate; never overwrites the source')
p.add_argument('--navigation-recovery',action='store_true',help='Refresh a stuck native GoTo path to its unchanged goal; never teleport')
p.add_argument('--oracle-retreat-fix',action='store_true',help='Preserve original oracle retreat direction after its ORCA adjustment')
p.add_argument('--oracle-visual-guard',action='store_true',help='Require usable fresh RGB target observations for visible navigation; optional memory recovery remains labelled lost')
p.add_argument('--oracle-occlusion-aware',action='store_true',help='Private visible-target oracle ranks local motion by the main camera line of sight')
p.add_argument('--oracle-viewpoint',action='store_true',help='Experimental visibility-first viewpoint routes; default off')
p.add_argument('--oracle-memory-recovery',action='store_true',help='Experimental bounded recovery along a frozen last-visible route; default off, hidden-target queries forbidden')
p.add_argument('--human-avoidance',action='store_true',help='Human-only predictive native navigation; never avoid the robot')
p.add_argument('--human-inspection-camera',action='store_true',help='Private third-person group framing for human interaction inspection')
p.add_argument('--fixed-inspection-camera', type=float, nargs=7, metavar=('EX','EY','EZ','LX','LY','LZ','HFOV'),
               help='Private fixed world eye/look/HFOV; no observer movement or turning')
p.add_argument('--robot-oblique-inspection-camera',type=float,nargs=3,metavar=('BACK','SIDE','UP'),help='Private rear-upper camera with constant robot-local pose, follows robot yaw')
p.add_argument('--consistent-evt-navmesh-projection',action='store_true',help='Experimental explicit guard-matched native movement projection; original occupancy and strict guard retained')
p.add_argument('--human-static-path-guard', action='store_true', help='Validate native avoidance connections from actual pedestrian position')
p.add_argument('--human-nav-radius', type=float, default=.5, help='Explicit native human planning radius; private generation configuration')
p.add_argument('--human-arrival-distance', type=float, help='Candidate-only final GoTo arrival distance; actual completion positions must be reviewed')
p.add_argument('--human-goal-repairs', help='Reviewed source-bound small goal corrections from a saved NavMesh diagnostic')
p.add_argument('--authored-human-spawn', action='store_true', help='Honor source pedestrian yaw through native initial asset creation')
p.add_argument('--experimental-kinematic-human-root', action='store_true',
               help='New experimental canonical root controller; replaces native animation root motion')
p.add_argument('--walk-time-multiplier',type=float,default=1.,help='Retime native walking clips only; realized speed must be measured')
p.add_argument('--character-speed-fraction', type=float, default=.7, help='People animation speed setting, NOT metres/second')
p.add_argument('--evt-camera-compatibility', action='store_true', help='Render 384 square RGB with 90 degree FOV')
p.add_argument('--evt-action-compatibility', action='store_true', help='Experimental normalized EVT actions, integration_dt=0.025 per 20Hz observation; not full observation compatibility')
a = p.parse_args()
if a.online_stt_oracle and (a.task!='stt' or not a.evt_action_compatibility or a.reference_trajectory or a.private_human_rehearsal or not a.consistent_evt_navmesh_projection):p.error('Online oracle requires single-target actual EVT loop, floor projection, no future/reference')
if a.bounded_reference_control and not (a.reference_trajectory and a.evt_action_compatibility):p.error('Bounded reference controller requires an explicit reference and EVT action contract')
if a.private_root_only_after_initial and (not a.private_human_rehearsal or a.private_render_snapshot):p.error('Root-only diagnostic requires private full future acquisition, never an evaluated rollout or snapshot')
if a.private_render_snapshot and not a.private_human_rehearsal:p.error('Render snapshot requires private acquisition branch')
if a.evt_action_compatibility and (a.oracle_follower or a.time_profile != 'evt-review-20hz'):
    p.error('EVT action candidate requires 20Hz policy execution, no original oracle')
if a.oracle_visual_guard and not a.inspection_views:
    p.error('--oracle-visual-guard requires --inspection-views for geometry-aware visibility')
if a.oracle_visual_guard and not a.oracle_follower:
    p.error('--oracle-visual-guard requires --oracle-follower')
if a.oracle_occlusion_aware and not a.oracle_visual_guard:
    p.error('--oracle-occlusion-aware requires --oracle-visual-guard')
if a.oracle_viewpoint and not a.oracle_occlusion_aware:
    p.error('--oracle-viewpoint requires --oracle-occlusion-aware')
if a.oracle_memory_recovery and not a.oracle_occlusion_aware:
    p.error('--oracle-memory-recovery requires --oracle-occlusion-aware')
if a.fixed_inspection_camera and not (a.inspection_views and a.adaptive_inspection_camera and a.human_inspection_camera):
    p.error('--fixed-inspection-camera requires the human inspection view setup')
if not math.isfinite(a.human_nav_radius) or not .25<=a.human_nav_radius<=.5:
    p.error('Human planning radius must be 0.25..0.5 metres')
if a.human_goal_repairs and not (a.human_static_path_guard and a.candidate_profile):
    p.error('Human goal corrections require the guarded derived episode setup')
if a.authored_human_spawn and not a.candidate_profile:
    p.error('Authored pedestrian creation requires the isolated derived episode setup')
if a.experimental_kinematic_human_root and (a.candidate_profile!='record_only'
        or not a.authored_human_spawn or not a.human_static_path_guard
        or a.human_nav_radius!=.25 or a.human_arrival_distance!=.05 or a.human_avoidance
        or a.navigation_recovery):
    p.error('Experimental root mode requires the original guarded record-only configuration: .25m human/.05m arrival, no new avoidance')
if a.human_arrival_distance is not None and (not a.candidate_profile or not a.human_static_path_guard
        or not math.isfinite(a.human_arrival_distance) or not .025<=a.human_arrival_distance<=.5):
    p.error('Human arrival distance requires the guarded derived setup and 0.025..0.5 metres')
RUN_STARTED = time.perf_counter()
CAPTURE_COUNT = 0
CAPTURE_SECONDS = 0.
faulthandler.enable()
if a.max_evaluation_horizon:
    if a.fixed_evaluation_horizon or a.steps!=300:p.error('Max evaluation requires300 action cap and excludes fixed horizon')
    a.until_target_done=True
if a.fixed_evaluation_horizon and (a.until_target_done or a.steps!=300):p.error('Fixed evaluation requires300 actions and no until-target-done flag')
if not 1 <= a.steps <= (4800 if a.until_target_done else 300):
    p.error('Action limit exceeded (full episode safety cap 4800, smoke cap 300)')
if not math.isfinite(a.character_speed_fraction) or not .05 <= a.character_speed_fraction <= 5:
    p.error('Character animation speed fraction must be .05..5')
if not math.isfinite(a.walk_time_multiplier) or not 1<=a.walk_time_multiplier<=8:
    p.error('Walking clip retime multiplier must be 1..8')
source = Path(a.episode)
ep, target = validate_episode(json.loads(source.read_text()), a.task)
revision=None
if a.candidate_profile:
    from dataset_revision import revise_episode
    ep,revision=revise_episode(ep,hashlib.sha256(source.read_bytes()).hexdigest(),a.candidate_profile)
if a.human_goal_repairs:
    from human_goal_repair import repair_human_goals
    specification=json.loads(Path(a.human_goal_repairs).read_text())
    if specification['human_agent_radius_m']!=a.human_nav_radius:
        raise ValueError('Goal correction and runtime human radius differ')
    ep,goal_edits=repair_human_goals(ep,hashlib.sha256(source.read_bytes()).hexdigest(),specification)
    revision['static_navigation_goal_repairs']=goal_edits
    revision['effective_episode_sha256']=hashlib.sha256(json.dumps(ep,sort_keys=True,separators=(',',':')).encode()).hexdigest()
instruction = task_instruction(ep, target, a.task)
out = Path(a.output)
out.mkdir(parents=True, exist_ok=False)
(out/'public').mkdir()
(out/'private').mkdir()
phase_journal.initialize(out/'private'/'control_phases.jsonl',owner_reference=out.parent)
if revision:
    (out/'private'/'effective_episode.json').write_text(json.dumps(ep,indent=2))
    (out/'private'/'dataset_revision.json').write_text(json.dumps(revision,indent=2))
if a.authored_human_spawn:
    (out/'private'/'source_episode.json').write_bytes(source.read_bytes())
scene = a.scene_id or source.parent.name
if a.scene_id:
    import re
    if not re.fullmatch(r'\d{4}_\d+',scene):raise ValueError('Invalid explicit scene identity')
sys.argv = [sys.argv[0], '--episode_dir', str(source.parent), '--headless',
            '--cache_dir', str(out/'navcache'), '--robot_type', 'go2',
            '--camera_type', 'realsense_d435i', '--character_speed', str(a.character_speed_fraction),
            '--character_speed_choices', str(a.character_speed_fraction)]
if a.time_profile == 'evt-review-20hz':
    # The pinned engine advances each app update by rendering_dt (2*physics_dt),
    # twice per action. Assert the observed 50ms clock; never trust this formula alone.
    sys.argv += ['--physics_dt', str(1/80), '--decimation', '2']
sys.path[:0] = [a.flux, a.flux + '/sage_utils']
import tracking_episode_collection_camera_only as adapter
c = adapter.collector
import numpy as np
from PIL import Image
from geometry_visibility import (VISIBILITY_ANNOTATION, copied_segmentation, write_visibility_evidence)
import omni.replicator.core as rep
random.seed(ep.get('seed', 0))
np.random.seed(ep.get('seed', 0))
original_add_robot = c.add_robot_and_articulation
adapter.configure_camera_only_mode()
zero_carrier_control=None
if a.zero_carrier_numeric_projection:
    from zero_carrier_projection import install_zero_carrier_projection
    zero_carrier_control=install_zero_carrier_projection(c)
if a.inspection_views:
    c.add_robot_and_articulation = original_add_robot
    c.ARGS.hide_robot_body = False
policy = None
online_oracle = None
root_runtime = None
NAVMESH_DIAGNOSTIC = None


def navmesh_diagnostic_clock():
    actual_world=globals().get('world')
    actual_timeline=c.omni.timeline.get_timeline_interface()
    return dict(world_time=None if actual_world is None else float(actual_world.current_time),
        timeline_seconds=float(actual_timeline.get_current_time()),
        timeline_playing=actual_timeline.is_playing())


def navmesh_diagnostic_actors():
    from navmesh_identity_diagnostic import error_record
    result={}
    for name,path in globals().get('paths',{}).items():
        try:result[name]=list(map(float,c.get_character_pose(path)[0]))
        except Exception as error:result[name]=dict(error=error_record(error))
    return result


def navmesh_diagnostic_load_state():
    from navmesh_identity_diagnostic import read_optional
    context=c.omni.usd.get_context()
    return {name:read_optional(context,name) for name in (
        'is_stage_loading','get_stage_loading_status','get_stage_state','get_stage_url')}


def observe_navmesh_identity(label,actor_positions=None):
    if NAVMESH_DIAGNOSTIC is not None:
        # No result is consumed by the original motion/path guards.
        NAVMESH_DIAGNOSTIC.sample(label,actor_positions)
kinematic_events = None
CAPTURE_ROOT_BINDINGS = {}
offline_clock_configuration = initialization_configuration = startup_readiness = None
exit_code = 0
ANNOTATING = False


def capture_mask(cam, paths):
    # Read the live annotator; paused Camera.current_frame can be stale.
    # Every returned array and the labels are detached before another render.
    return copied_segmentation(cam._custom_annotators['instance_id_segmentation'].get_data(), paths)


def annotation_pass_state(capture_index, labels, scene_visibility):
    camera_prim=stage.GetPrimAtPath(cam.prim_path)
    camera_tf=c.UsdGeom.Xformable(camera_prim).ComputeLocalToWorldTransform(c.Usd.TimeCode.Default())
    camera=c.UsdGeom.Camera(camera_prim)
    return dict(capture_index=capture_index,world_time=float(world.current_time),
        timeline_time=float(timeline.get_current_time()),camera_prim=str(cam.prim_path),
        camera_world_matrix=[[float(camera_tf[i][j]) for j in range(4)] for i in range(4)],
        camera_intrinsics=dict(focal_length=float(camera.GetFocalLengthAttr().Get()),
            horizontal_aperture=float(camera.GetHorizontalApertureAttr().Get()),
            vertical_aperture=float(camera.GetVerticalApertureAttr().Get()),
            clipping_range=list(map(float,camera.GetClippingRangeAttr().Get())),
            resolution=[int(c.CAM_W),int(c.CAM_H)]),
        instance_labels=labels,scene_collision_visibility=str(scene_visibility))


def save_failed_oracle_control(error, failed_decision=None):
    """Retain diagnostics even when a native callback swallowed the first error."""
    runtime=getattr(c,'_benchmark_oracle_runtime',None)
    saved_frames_path=out/'private'/'frames.json'
    saved_count=None
    saved_read_error=None
    try:
        if saved_frames_path.exists():
            saved_count=len(json.loads(saved_frames_path.read_text()))
    except Exception as read_error:
        saved_read_error=repr(read_error)
    record=dict(version=1,error=repr(error),step=globals().get('step'),
        in_memory_observation_count=len(globals().get('rows',[])),
        saved_observation_count=saved_count,saved_frames_read_error=saved_read_error,
        diagnostic_scope='last_available_runtime_values_may_precede_raised_error',
        route=getattr(runtime,'_benchmark_route_diagnostic',None),
        occlusion=getattr(runtime,'_benchmark_occlusion_diagnostic',None),
        runtime_visual_decision=getattr(runtime,'_benchmark_visual_decision',None),
        last_parsed_visual_decision=failed_decision if failed_decision is not None else globals().get('decision'))
    try:
        serialized=json.dumps(record,indent=2,allow_nan=False)
    except (TypeError,ValueError) as serialization_error:
        # Failure evidence must not replace the original exception. Preserve any
        # unexpected diagnostic object in a clearly marked non-replayable form.
        record=dict(version=1,error=repr(error),step=globals().get('step'),
            saved_observation_count=saved_count,serialization_error=repr(serialization_error),
            diagnostic_repr=repr(record),structured_diagnostics=False)
        serialized=json.dumps(record,indent=2,allow_nan=False)
    (out/'private'/'failed_oracle_control.json').write_text(serialized)


def frozen_capture():
    # A normal app render does not necessarily execute the annotation graph while
    # paused. Explicit SDG capture with delta=0 refreshes RGB and instance IDs.
    global CAPTURE_COUNT, CAPTURE_SECONDS
    phase_journal.emit('capture_begin')
    capture_started = time.perf_counter()
    capture_index = CAPTURE_COUNT
    if capture_index<4:observe_navmesh_identity(f'first_observation_capture:{capture_index}:before')
    settings = c.carb.settings.get_settings()
    if root_runtime is not None:
        root_before = kinematic_events.verify_frozen_roots(root_runtime, f'capture:{capture_index}:before')
    old = settings.get('/app/player/playSimulations')
    settings.set('/app/player/playSimulations', False)
    try:
        phase_journal.emit('capture_render_begin')
        import faulthandler
        with (out/'private'/'capture_stall_stacks.log').open('a') as capture_stack:
            faulthandler.dump_traceback_later(180,repeat=False,file=capture_stack)
            try:
                rep.orchestrator.step(delta_time=0.0, rt_subframes=1 if a.inspection_views else 3, pause_timeline=False)
            finally:
                faulthandler.cancel_dump_traceback_later()
        phase_journal.emit('capture_render_end')
        if root_runtime is not None:
            root_after = kinematic_events.verify_frozen_roots(root_runtime, f'capture:{capture_index}:after')
            CAPTURE_ROOT_BINDINGS[capture_index] = dict(capture_index=capture_index,
                world_time=float(world.current_time),before_event_sequence=root_before['event_sequence'],
                after_event_sequence=root_after['event_sequence'])
    finally:
        settings.set('/app/player/playSimulations', old)
        if capture_index<4:observe_navmesh_identity(f'first_observation_capture:{capture_index}:after')
        CAPTURE_COUNT += 1
        CAPTURE_SECONDS += time.perf_counter()-capture_started
    phase_journal.emit('capture_end')


def validate_active_render_clock(record):
    values=[record[key] for key in ('previous','now','previous_timeline','kit_timeline','expected_rendering_dt')]
    if any(isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) for value in values):
        raise RuntimeError('Active World/timeline clock readback is unknown')
    expected=record['expected_rendering_dt']
    if (expected<=0 or abs(record['now']-record['previous']-expected)>1e-6
            or abs(record['kit_timeline']-record['previous_timeline']-expected)>1e-6):
        raise RuntimeError('Active World and timeline must both advance by the retained rendering dt')


def clear_carrier_velocity():
    # Match the ordinary kinematic mover; do not swallow an API failure.
    robot.set_linear_velocity(np.zeros(3, dtype=np.float32))
    robot.set_angular_velocity(np.zeros(3, dtype=np.float32))
    robot.set_joint_velocities(np.zeros(int(robot.num_dof), dtype=np.float32))


def carrier_state():
    position, quaternion = robot.get_world_pose()
    w, x, y, z = map(float, np.asarray(quaternion).reshape(4))
    tilt = math.acos(max(-1., min(1., 1.-2.*(x*x+y*y))))
    linear = np.asarray(robot.get_linear_velocity()).reshape(3)
    angular = np.asarray(robot.get_angular_velocity()).reshape(3)
    tf = c.UsdGeom.Xformable(stage.GetPrimAtPath(c._ROBOT_ARTICULATION_PATH)).ComputeLocalToWorldTransform(c.Usd.TimeCode.Default())
    up = tf.TransformDir(c.Gf.Vec3d(0,0,1)); usd_tilt = math.acos(max(-1., min(1., float(up[2])/float(up.GetLength()))))
    camera_tf = c.UsdGeom.Xformable(stage.GetPrimAtPath(cam.prim_path)).ComputeLocalToWorldTransform(c.Usd.TimeCode.Default())
    camera_up = camera_tf.TransformDir(c.Gf.Vec3d(0,1,0))
    state = dict(position=np.asarray(position).tolist(), quaternion_wxyz=[w,x,y,z], tilt_rad=tilt,
        usd_tilt_rad=usd_tilt, linear_velocity=linear.tolist(), angular_velocity=angular.tolist(),
        camera_up_z=float(camera_up[2])/float(camera_up.GetLength()))
    if max(tilt,usd_tilt)>.01 or np.linalg.norm(linear)>1e-5 or np.linalg.norm(angular)>1e-5:
        raise RuntimeError('Carrier tilt or residual velocity: '+json.dumps(state))
    return state


try:
    c.patch_character_behavior_commands_done()
    asset_episode_root = '/workspace/SAGE-3D_Official/SAGE-3D_data/v3_tracking_episodes' if a.scene_id else str(source.parent.parent)
    usda, _ = c.resolve_scene_paths(c.ARGS.usda_root, None, asset_episode_root, scene)
    if not c.open_stage(usda):
        raise RuntimeError('Stage failed')
    c._add_static_colliders()
    if a.static_triangle_colliders:
        from static_triangle_colliders import configure
        triangle_config=configure(c.omni.usd.get_context().get_stage())
        (out/'private/static_collision_representation.json').write_text(json.dumps(triangle_config,indent=2))
        print('STATIC_TRIANGLE_COLLIDERS '+str(triangle_config['mesh_count']),flush=True)
    if a.experimental_kinematic_human_root:
        from navmesh_identity_diagnostic import NavMeshIdentityDiagnostic
        NAVMESH_DIAGNOSTIC=NavMeshIdentityDiagnostic(out/'private'/'navmesh_identity.jsonl',
            None,None,c.carb.settings.get_settings(),lambda p:c.carb.Float3(*map(float,p)),
            navmesh_diagnostic_clock,navmesh_diagnostic_actors,navmesh_diagnostic_load_state)
        observe_navmesh_identity('before_bake')
    import isolated_navmesh_regression
    isolated_navmesh_regression.install(c,out)
    ok, nav = c.bake_navmesh(app=c.simulation_app,
        navvols_usda=c.cache_paths(usda, c.ARGS.cache_dir), force_rebake=True,
        collision_root=c.ARGS.collision_root, volume_padding=c.ARGS.volume_padding,
        fallback_size=c.ARGS.fallback_size, warmup_frames=c.ARGS.warmup_frames,
        semantic_map_json=None)
    if not ok or nav.get_navmesh() is None:
        raise RuntimeError('NavMesh failed')
    nm = nav.get_navmesh()
    isolated_navmesh_regression.verify(nm,out)
    evt_motion_geometry = None
    if a.evt_action_compatibility:
        from oracle_navmesh_geometry import StrictOracleNavmeshGeometry
        evt_motion_geometry=StrictOracleNavmeshGeometry(nm,lambda point:c.carb.Float3(*map(float,point)),agent_radius=.2,max_navmesh_snap=.25,endpoint_snap_m=.05)
        if a.consistent_evt_navmesh_projection:
            from ground_plane_navmesh_geometry import GroundPlaneNavmeshGeometry
            floor_z=float(ep['robot']['start_pos'][2])
            evt_motion_geometry=GroundPlaneNavmeshGeometry(nm,lambda point:c.carb.Float3(*map(float,point)),agent_radius=.2,max_navmesh_snap=.25,endpoint_snap_m=.05,ground_z=floor_z)
    if NAVMESH_DIAGNOSTIC is not None:
        NAVMESH_DIAGNOSTIC.cached_mesh=nm
        NAVMESH_DIAGNOSTIC.nav=nav
        observe_navmesh_identity('after_bake')
    c.hide_navmesh_volumes()
    if a.experimental_kinematic_human_root:
        timeline=c.omni.timeline.get_timeline_interface()
        settings=c.carb.settings.get_settings()
        from offline_clock import queue_offline_clock,queue_pre_warmup_pacing,finalize_offline_clock
        offline_clock_configuration=queue_offline_clock(timeline,settings,out/'private'/'offline_clock_configuration.json')
    world = c.World(physics_dt=c.ARGS.physics_dt,
                    rendering_dt=c.ARGS.physics_dt*c.ARGS.decimation)
    world.initialize_physics()
    start = ep['robot']['start_pos']
    print('ROBOT_INITIALIZATION_BEGIN',flush=True)
    faulthandler.dump_traceback_later(180,repeat=True)
    try:
        robot = c.add_robot_and_articulation(world, initial_position=start)
    finally:
        faulthandler.cancel_dump_traceback_later()
    print('ROBOT_INITIALIZATION_END',flush=True)
    if a.oracle_follower or a.evt_action_compatibility:
        # This is a visual kinematic carrier, not a locomotion/contact test.
        # NavMesh remains the oracle's motion constraint; avoid physical contact
        # impulses fighting the explicit carrier pose and its rendered links.
        from pxr import UsdPhysics
        robot_root = c.omni.usd.get_context().get_stage().GetPrimAtPath(c.ROBOT_PRIM_PATH)
        # Collision meshes are inside instanceable USD references. Make only
        # this run's robot instances editable; leave the source USD untouched.
        expanded = []
        while True:
            instances = [prim for prim in c.Usd.PrimRange(robot_root) if prim.IsInstance()]
            if not instances:
                break
            for prim in instances:
                expanded.append(str(prim.GetPath()))
                prim.SetInstanceable(False)
        print('CARRIER_EXPANDED_INSTANCES '+json.dumps(expanded),flush=True)
        disabled = []
        for prim in c.Usd.PrimRange(c.omni.usd.get_context().get_stage().GetPrimAtPath(c.ROBOT_PRIM_PATH)):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
                disabled.append(str(prim.GetPath()))
        if not disabled:
            raise RuntimeError('No robot colliders found for kinematic carrier')
        print('CARRIER_CONTACT_DISABLED '+json.dumps(disabled),flush=True)
    world.reset()
    if a.inspection_views:
        c._build_rest_joint_positions(robot)
    c._ROBOT_GROUND_Z = start[2]
    c._ROBOT_BASE_Z = start[2]+c.ARGS.robot_z_height
    c._KIN_POS[:] = [start[0], start[1], c._ROBOT_BASE_Z]
    c._KIN_YAW = ep['robot']['start_orientation']
    from initialization_projection_v1 import initialize_zero_pose
    initialization_record=initialize_zero_pose(c,robot,nm,evt_motion_geometry,a.consistent_evt_navmesh_projection,ep['robot']['start_pos'][:2],'initial')
    with (out/'private/initialization_projection.jsonl').open('a') as log:log.write(json.dumps(initialization_record,allow_nan=False)+'\n')
    if a.evt_camera_compatibility:
        from evt_camera_alignment import configure as configure_evt_camera
        configure_evt_camera(c)
    cam = c.spawn_policy_camera()
    if a.evt_camera_compatibility:
        # Set actual render intrinsics, not a crop/resize of the old camera.
        camera_geom=c.UsdGeom.Camera(c.omni.usd.get_context().get_stage().GetPrimAtPath(cam.prim_path))
        focal=float(camera_geom.GetFocalLengthAttr().Get())
        camera_geom.GetHorizontalApertureAttr().Set(2*focal)
        camera_geom.GetVerticalApertureAttr().Set(2*focal)
    from evt_camera_alignment import apply_and_verify
    camera_alignment=apply_and_verify(c,cam,robot,out)
    c._benchmark_policy_camera_prim_path = cam.prim_path
    cam.add_instance_id_segmentation_to_frame()
    settings = c.carb.settings.get_settings()
    render_dither_control=None
    if a.disable_tonemap_dither:
        from render_determinism import disable_tonemap_dither
        render_dither_control=disable_tonemap_dither(settings)
    settings.set('/sage_benchmark/navigation_recovery',bool(a.navigation_recovery))
    settings.set('/sage_benchmark/oracle_retreat_fix',bool(a.oracle_retreat_fix))
    settings.set('/sage_benchmark/oracle_visual_guard',bool(a.oracle_visual_guard))
    settings.set('/sage_benchmark/oracle_occlusion_aware',bool(a.oracle_occlusion_aware))
    settings.set('/sage_benchmark/oracle_viewpoint',bool(a.oracle_viewpoint))
    settings.set('/sage_benchmark/oracle_memory_recovery',bool(a.oracle_memory_recovery))
    settings.set('/sage_benchmark/native_nav_plan_guard',bool(a.human_static_path_guard))
    settings.set('/sage_benchmark/human_nav_radius',a.human_nav_radius)
    if a.experimental_kinematic_human_root:
        from omni.anim.people.settings import PeopleSettings
        if settings.get('/sage_benchmark/navigation_recovery') is not False:
            raise RuntimeError('Experimental immutable native curve mode requires navigation recovery False')
        settings.set(PeopleSettings.DYNAMIC_AVOIDANCE_ENABLED,False)
        if settings.get(PeopleSettings.DYNAMIC_AVOIDANCE_ENABLED) is not False:
            raise RuntimeError('Experimental root mode requires actual native dynamic avoidance false')
    human_arrival_policy=None
    if a.human_arrival_distance is not None:
        from omni.anim.people.settings import PeopleSettings
        arrival_key=PeopleSettings.CHARACTER_FINAL_TARGET_DISTANCE
        before_arrival=settings.get(arrival_key)
        settings.set(arrival_key,float(a.human_arrival_distance))
        actual_arrival=settings.get(arrival_key)
        if (isinstance(actual_arrival,bool) or not isinstance(actual_arrival,(int,float))
                or not math.isfinite(actual_arrival) or abs(actual_arrival-a.human_arrival_distance)>1e-8):
            raise RuntimeError('Human GoTo arrival setting did not match the requested value')
        human_arrival_policy=dict(scope='candidate_people_navigation_only',setting_key=arrival_key,
            original_readback=before_arrival,requested_distance_m=a.human_arrival_distance,
            actual_distance_m=actual_arrival,authored_goal_coordinates_changed=False,
            actual_final_positions_verified=False)
    if a.human_static_path_guard:
        from omni.anim.people.scripts.commands.goto import GoTo
        def replan_precomputed_goto(command):
            command._sage_precomputed_path_replanned = True
            command.navigation_manager.generate_goto_path(command.command[1:])
        GoTo._setup_with_precomputed_path = replan_precomputed_goto
    settings.set('/sage_benchmark/rgb_hfov_degrees',90. if a.evt_camera_compatibility else math.degrees(2*math.atan(1.88/(2*1.4))))
    settings.set('/sage_benchmark/human_avoidance',bool(a.human_avoidance))
    settings.set('/exts/people_sim/character_barrier_open', False)
    profiles = c.ClothingProfiles(c.ARGS.profiles_json)
    c._CLOTHING_PROFILES = profiles
    # The upstream loader lists S3 folders and assumes its order equals profiles.
    # Use the explicitly named profile USDs, in profile order, instead.
    pool = [profiles.usd_path_of(asset) for asset in profiles.asset_order]
    for name, entry in ep.get('appearance', {}).get('by_character', {}).items():
        index = profiles.index_of(entry.get('asset'))
        if index is None or not 0 <= index < len(pool) or not pool[index] or not Path(pool[index]).is_file():
            raise ValueError('Unresolved appearance asset for '+name+': '+str(entry.get('asset')))
    from isaacsim.replicator.agent.core.settings import AssetPaths
    character_root = Path(pool[0]).parent.parent
    biped = character_root/'Biped_Setup.usd'
    if not biped.is_file():
        raise ValueError('Missing matching local biped animation asset '+str(biped))
    original_biped=biped
    retiming=None
    if a.walk_time_multiplier!=1.:
        if a.walk_retime_method=='integer-frame-resampling':
            from retime_walk_integer import create_integer_retimed_biped
            biped,retiming=create_integer_retimed_biped(original_biped,out,a.walk_time_multiplier)
        elif a.walk_retime_method=='clip-rate-metadata':
            from retime_walk_rate import create_clip_rate_retimed_biped
            biped,retiming=create_clip_rate_retimed_biped(original_biped,out,a.walk_time_multiplier)
        else:
            from retime_walk import create_retimed_biped
            biped,retiming=create_retimed_biped(original_biped,out,a.walk_time_multiplier)
    if a.candidate_profile:
        settings.set('/sage_benchmark/annotation_frozen',True)
        import omni.anim.people.scripts.character_behavior as original_people_behavior
        native_update=original_people_behavior.CharacterBehavior.on_update
        def freeze_warmup(self,current_time,delta_time):
            if settings.get('/sage_benchmark/annotation_frozen'):
                return
            return native_update(self,current_time,delta_time)
        original_people_behavior.CharacterBehavior.on_update=freeze_warmup
    settings.set(AssetPaths.USE_ISAAC_SIM_ASSET_ROOT_SETTING, False)
    settings.set(AssetPaths.DEFAULT_BIPED_ASSET_PATH, str(biped))
    settings.set(AssetPaths.DEFAULT_CHARACTER_PATH, str(character_root))
    if a.human_avoidance:
        from omni.anim.people.settings import PeopleSettings
        settings.set(PeopleSettings.DYNAMIC_AVOIDANCE_ENABLED,True)
    print('BENCHMARK_BIPED '+str(AssetPaths.default_biped_asset_path()), flush=True)
    authored_spawn = None
    if a.authored_human_spawn:
        from authored_spawn import AuthoredSpawnAdapter
        native_character_util = getattr(c.spawn_character, '__globals__', {}).get('CharacterUtil')
        if native_character_util is None:
            raise RuntimeError('Native character creation owner is unavailable')
        authored_spawn = AuthoredSpawnAdapter(ep, c.spawn_character, native_character_util,
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            source_heading_convention='world_forward_xy')
        original_spawn_character = c.spawn_character
        try:
            c.spawn_character = authored_spawn
            paths = c.spawn_characters_from_episode(ep, pool, profiles)
        finally:
            c.spawn_character = original_spawn_character
        authored_spawn.assert_complete()
    else:
        paths = c.spawn_characters_from_episode(ep, pool, profiles)
    c.recolor_episode_characters(ep, paths)
    if os.environ.get("TRACKWAM_ACTOR_BINDING_PROOF") == "1":
        from actor_binding_proof import capture as capture_actor_binding
        capture_actor_binding(ep, paths, c.omni.usd.get_context().get_stage(),
                              c._find_skelroot, out/"private/actor_binding_proof.json")
    stage = c.omni.usd.get_context().get_stage()
    observed_human_motion = None
    if a.human_static_path_guard:
        from observed_human_motion import ObservedHumanMotionGuard
        observed_human_motion = ObservedHumanMotionGuard(nm,
            point_factory=lambda point: c.carb.Float3(*map(float,point)),
            expected_actor_names=sorted(paths),agent_radius_m=a.human_nav_radius)
    inspection_cam = None
    if a.adaptive_inspection_camera:
        if a.human_inspection_camera:
            if a.robot_oblique_inspection_camera:
                from human_inspection_camera import RobotObliqueInspectionCamera
                observer_controller=RobotObliqueInspectionCamera(a.robot_oblique_inspection_camera)
            elif a.fixed_inspection_camera:
                from human_inspection_camera import FixedHumanInspectionCamera
                observer_controller=FixedHumanInspectionCamera(a.fixed_inspection_camera[:3], a.fixed_inspection_camera[3:6], hfov_degrees=a.fixed_inspection_camera[6])
            else:
                from human_inspection_camera import HumanInspectionCamera
                observer_controller=HumanInspectionCamera()
        else:
            from inspection_camera import InspectionCamera
            observer_controller=InspectionCamera()
        from omni.physx import get_physx_scene_query_interface
        scene_query=get_physx_scene_query_interface()
        def observer_blocked(eye, point):
            delta=np.asarray(point)-eye
            distance=float(np.linalg.norm(delta))
            if distance <= .04:
                return False
            direction=delta/distance
            hit=scene_query.raycast_closest(c.carb.Float3(*map(float,eye)),c.carb.Float3(*map(float,direction)),distance-.04)
            return bool(hit.get('hit'))
    if a.inspection_views:
        inspection_cam = c.IsaacCamera(prim_path='/World/BenchmarkInspectionCamera', resolution=(640,480))
        inspection_cam.initialize()
        inspection_cam.set_focal_length(1.4)
        inspection_cam.set_horizontal_aperture(2.4)
        if a.fixed_inspection_camera:
            inspection_cam.set_horizontal_aperture(2*1.4*math.tan(math.radians(a.fixed_inspection_camera[6]/2)))
        inspection_cam.set_clipping_range(.01,100.)
        inspection_xform = c.UsdGeom.Xformable(stage.GetPrimAtPath(inspection_cam.prim_path))
        inspection_xform.ClearXformOpOrder()
        inspection_op = inspection_xform.AddTransformOp()
    settings.set('/sage_benchmark/target_name',target)
    settings.set('/sage_benchmark/npc_clearance_m',.9)
    character_skel_paths={name:str(c._find_skelroot(stage.GetPrimAtPath(path)).GetPath()) for name,path in paths.items()}
    settings.set('/sage_benchmark/human_skel_paths',list(character_skel_paths.values()))
    expected_oracle_npc_paths=sorted(path for name,path in character_skel_paths.items() if name!=target)
    settings.set('/sage_benchmark/oracle_expected_npc_skel_paths',expected_oracle_npc_paths)
    for path in paths.values():
        skel = c._find_skelroot(stage.GetPrimAtPath(path))
        if skel is None:
            raise RuntimeError('Missing character skeleton '+path)
        if not skel.HasAttribute('omni:scripting:scripts'):
            c.omni.kit.commands.execute('ApplyScriptingAPICommand', paths=[skel.GetPath()])
        script='cooperative_character_behavior.py' if a.candidate_profile=='cooperative' else 'character_behavior.py'
        if a.experimental_kinematic_human_root:
            script='kinematic_character_behavior.py'
        skel.GetAttribute('omni:scripting:scripts').Set([str(Path(__file__).with_name(script))])
    if a.candidate_profile:
        settings.set('/sage_benchmark/annotation_frozen',True)
    if a.experimental_kinematic_human_root:
        from initialization_configuration import queue_initialization_configuration,finalize_initialization_configuration
        from startup_clock import FrozenStartupClockProbe,validate_startup_clock
        maximum_control_seconds=a.steps*c.ARGS.physics_dt*c.ARGS.decimation**2
        rendering_dt=c.ARGS.physics_dt*c.ARGS.decimation
        initialization_configuration=queue_initialization_configuration(timeline,settings,
            out/'private'/'initialization_configuration.json',max_seconds=maximum_control_seconds,
            warmup_updates=30,rendering_dt=rendering_dt)
        offline_clock_configuration=queue_pre_warmup_pacing(offline_clock_configuration,timeline,settings,
            out/'private'/'offline_clock_configuration.json',rendering_dt)
        timeline.set_auto_update(True)
        if not timeline.is_playing():
            timeline.play()
        startup_probe=FrozenStartupClockProbe(world,timeline,settings)
        world.add_physics_callback('full_kinematic_frozen_startup_probe',startup_probe.on_physics)
        try:
            for _ in range(30):
                startup_probe.update_once(c.simulation_app.update)
        finally:
            startup_clock=startup_probe.diagnostic()
            (out/'private'/'startup_clock.json').write_text(json.dumps(startup_clock,indent=2,allow_nan=False))
            world.remove_physics_callback('full_kinematic_frozen_startup_probe')
        offline_clock_configuration=finalize_offline_clock(offline_clock_configuration,timeline,settings,
            out/'private'/'offline_clock_configuration.json')
        initialization_configuration=finalize_initialization_configuration(initialization_configuration,timeline,settings,
            out/'private'/'initialization_configuration.json')
        startup_readiness=validate_startup_clock(startup_clock,c.ARGS.physics_dt,rendering_dt)
        (out/'private'/'startup_clock_readiness.json').write_text(json.dumps(startup_readiness,indent=2,allow_nan=False))
    else:
        c.update_sim(30)
    c.wait_for_visual_background(cam, c.ARGS.render_warmup_frames)
    timeline = c.omni.timeline.get_timeline_interface()
    stage = c.omni.usd.get_context().get_stage()
    if a.probe_occlusion:
        pos, _ = c.get_robot_pose(robot)
        target_pos, _ = c.get_character_pose(paths[target])
        midpoint = (pos+target_pos)/2
        midpoint[2] = .85
        cube = c.UsdGeom.Cube.Define(stage, '/World/BenchmarkQA_Occluder')
        cube.GetSizeAttr().Set(.45)
        cube.AddTranslateOp().Set(c.Gf.Vec3d(*map(float, midpoint)))
    oracle = None
    if a.oracle_follower:
        pos, yaw = c.get_robot_pose(robot)
        if a.candidate_profile:
            original_follower_path=c.ARGS.datagen_follower_script
            try:
                c.ARGS.datagen_follower_script=str(Path(__file__).with_name('follower_behavior.py'))
                oracle=c.setup_datagen_follower_oracle(pos,yaw,paths[target])
            finally:
                c.ARGS.datagen_follower_script=original_follower_path
        else:
            oracle = c.setup_datagen_follower_oracle(pos, yaw, paths[target])
            oracle.GetAttribute('omni:scripting:scripts').Set([str(Path(__file__).with_name('follower_behavior.py'))])
        c.simulation_app.update()
    # Read-only source is separate from benchmark evidence. Policy receives RGB paths
    # and target reference crop only. This is an API isolation contract, not an OS jail.
    policy_command = a.policy or [sys.executable, str(Path(__file__).with_name('zero_policy.py'))]
    if not a.online_stt_oracle:
        policy = subprocess.Popen(policy_command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,cwd=out/'public')
    else:
        if set(paths)!={target}:raise RuntimeError('Online STT requires exactly one target human')
        from omni.physx import get_physx_scene_query_interface
        from online_stt_oracle120 import OnlineSTTOracle
        live_query=get_physx_scene_query_interface()
        from live_static_raycast_v1 import static_blocked as sdk_static_blocked
        raycast_stats=dict(adapter='physx107_3_object_hit_fail_closed_v1',queries=0,hits=0,static_hits=0,errors=0)
        def static_blocked(eye,point):
            return sdk_static_blocked(live_query,c.carb.Float3,eye,point,raycast_stats)
        def native_route(start,end):
            result=nm.query_shortest_path(c.carb.Float3(*map(float,start)),c.carb.Float3(*map(float,end)),agent_radius=.2,agent_height=.5)
            return None if result is None else [[float(point[i]) for i in range(3)] for point in result.get_points()]
        online_oracle=OnlineSTTOracle(evt_motion_geometry,native_route,static_blocked)
    from oracle_visual_gate import VISUAL_ORACLE_CONTROL
    from oracle_route_follow import ROUTE_FOLLOW_CONTROL
    from oracle_visible_detour import VISIBLE_DETOUR_CONTROL
    from oracle_route_progress import ROUTE_PROGRESS_CONTROL
    from oracle_viewpoint import CONFIG as VIEWPOINT_CONTROL
    from oracle_memory_recovery import MEMORY_CONTROL
    from oracle_occlusion import OracleOcclusionSelector
    occlusion_config=OracleOcclusionSelector().configuration() if a.oracle_occlusion_aware else None
    if occlusion_config is not None:
        occlusion_config['stationary_hold_expected_npc_paths']=expected_oracle_npc_paths
    manifest = dict(camera_alignment=camera_alignment,static_collision_representation=triangle_config if a.static_triangle_colliders else None,evt_action_compatibility=bool(a.evt_action_compatibility), evt_camera_compatibility=bool(a.evt_camera_compatibility), evt_navigation_constraint=evt_motion_geometry.configuration() if evt_motion_geometry is not None else None, policy_semantics='normalized_evt_base_velocity' if a.evt_action_compatibility else 'legacy_body_velocity', oracle_retreat_fix=a.oracle_retreat_fix,oracle_visual_guard=a.oracle_visual_guard,
                    authored_human_spawn=authored_spawn.diagnostic() if authored_spawn else None,
                    authored_human_spawn_heading_convention='world_forward_xy' if authored_spawn else None,
                    human_static_path_guard=bool(a.human_static_path_guard),
                    observed_human_motion=observed_human_motion.configuration() if observed_human_motion else None,
                    oracle_occlusion_aware=bool(a.oracle_occlusion_aware),
                    oracle_occlusion_control=occlusion_config,
                    oracle_viewpoint_control=VIEWPOINT_CONTROL if a.oracle_viewpoint else None,
                    oracle_route_control=ROUTE_FOLLOW_CONTROL if a.oracle_occlusion_aware else None,
                    oracle_visible_detour_control=VISIBLE_DETOUR_CONTROL if a.oracle_occlusion_aware else None,
                    oracle_route_progress_control=ROUTE_PROGRESS_CONTROL if a.oracle_occlusion_aware else None,
                    oracle_memory_control=dict(MEMORY_CONTROL,enabled=True) if a.oracle_memory_recovery else None,
                    visibility_annotation=VISIBILITY_ANNOTATION if a.inspection_views else dict(selected_source='normal_3DGS_pass_instance_ids',proxy_geometry=False,rgb_exact_pixel_ground_truth=False,scope='no_static_geometry_visibility_available'),
                    human_nav_radius_m=a.human_nav_radius if a.human_static_path_guard else None,
                    human_arrival_policy=human_arrival_policy,
                    pedestrian_path_generation='live_native_navmesh_to_authored_goto_goal' if a.human_static_path_guard else 'original_precomputed_routes',
                    oracle_visual_control=VISUAL_ORACLE_CONTROL if a.oracle_visual_guard else None,
                    observer_framing_scope='robot_and_target' if a.oracle_visual_guard and a.human_inspection_camera else 'all_humans_and_robot',
                    observer_travel_geometry_check=bool(a.oracle_visual_guard and a.human_inspection_camera and not a.fixed_inspection_camera),
                    robot_oblique_inspection_camera=dict(offset_initial_robot_frame=a.robot_oblique_inspection_camera,orientation='robot_yaw_bound',translation='robot_follow',occlusion_repositioning=False) if a.robot_oblique_inspection_camera else None,
                    fixed_inspection_camera=dict(eye_world=a.fixed_inspection_camera[:3],look_world=a.fixed_inspection_camera[3:6],hfov_degrees=a.fixed_inspection_camera[6],scope='private_visual_review_only') if a.fixed_inspection_camera else None,
                    following_visual_requirement='evt_normalized_target_mask_area' if (a.oracle_visual_guard or a.evt_action_compatibility) else 'any_visible_target_pixel',
                    following_area_fraction_range=[3000/(384*384),.3] if (a.oracle_visual_guard or a.evt_action_compatibility) else None,
                    navigation_recovery=a.navigation_recovery,dataset_revision=revision,walk_retiming=retiming,source_initialization_frozen=bool(a.candidate_profile),scene=scene, split=a.dataset_split or scene_split(scene), original_hash_split=scene_split(scene), task=a.task,
                    human_avoidance=a.human_avoidance,human_avoidance_scope='visible_humans_only_priority_target' if a.human_avoidance else None,
                    human_inspection_camera=a.human_inspection_camera,
                    robot_collision_failure_policy=TARGET_ONLY_COLLISION_POLICY,collision_threshold_m=.5,
                    collision_terminal_policy=dict(version=1,distance_dimensions='XY',threshold_m=.5,
                        comparison='strict_less_than',detection='first_saved_observation',
                        terminal_priority='collision_before_target_done_before_action_limit',
                        actor_scope='target_only_non_target_record_only',no_action_after_trigger=True),
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    target=target, character_paths=paths,character_skel_paths=character_skel_paths,
                    biped_asset_path=str(biped),original_biped_asset_path=str(original_biped),
                    appearance_asset_paths={n: profiles.usd_path_of(v['asset'])
                        for n,v in ep.get('appearance',{}).get('by_character',{}).items()},
                    synthetic_occlusion_probe=a.probe_occlusion,
                    inspection_views=a.inspection_views,
                    time_profile=a.time_profile, requested_observation_hz=20 if a.time_profile=='evt-review-20hz' else 15,
                    character_speed_fraction=a.character_speed_fraction,
                    third_person_camera='robot_bound_rear_upper_fixed_local_pose' if a.robot_oblique_inspection_camera else 'fixed_world_scene_query' if a.fixed_inspection_camera else 'continuous_group_scene_query' if a.human_inspection_camera and a.adaptive_inspection_camera else 'adaptive_scene_query' if a.adaptive_inspection_camera else 'fixed_chase',
                    evt_consistent_projection=dict(enabled=a.consistent_evt_navmesh_projection,agent_radius_m=.2,endpoint_snap_m=.05,ground_z=float(ep['robot']['start_pos'][2]),original_occupancy_filter_retained=True),
                    third_person_robot='go2_articulation_kinematic_standing' if a.inspection_views else None,
                    depth_source='RTX_dynamic_meshes_and_visible_static_collision_geometry_pass' if a.inspection_views else None,
                    carrier_stability_audit=(a.oracle_follower or a.evt_action_compatibility), robot_physical_collision=False if (a.oracle_follower or a.evt_action_compatibility) else None,
                    controller="online_gt_native_navmesh_stt_v4" if a.online_stt_oracle else ("full_future_bounded_reference_follower_v2_endpoint_hold" if a.bounded_reference_control else "full_future_reference_replay") if a.reference_trajectory else ("flux_privileged_oracle" if a.oracle_follower else "rgb_policy"),
                    online_privileged_oracle='online_gt_native_navmesh_stt_v4' if a.online_stt_oracle else None,
                    private_reference_trajectory=a.reference_trajectory,
                    oracle_source_script=c.ARGS.datagen_follower_script if a.oracle_follower else None,
                    oracle_update_clock='explicit_physics_substeps' if a.oracle_visual_guard else 'original_behavior_callbacks',
                    rgb_width=int(c.CAM_W),rgb_height=int(c.CAM_H),
                    rgb_hfov_degrees=90. if a.evt_camera_compatibility else math.degrees(2*math.atan(1.88/(2*1.4))),
                    inspection_rgb_width=640,inspection_rgb_height=480,
                    camera_continuity=dict(translation='exact_robot_translation',rotation='exact_robot_yaw',occlusion_repositioning=False) if a.robot_oblique_inspection_camera else dict(max_position_speed_mps=0.,max_orientation_speed_deg_s=0.) if a.fixed_inspection_camera else dict(max_position_speed_mps=2.,max_orientation_speed_deg_s=35.) if a.human_inspection_camera and a.adaptive_inspection_camera else None,
                    evaluation_horizon=dict(protocol='max_300_actions_or_target_done_v2',max_actions=300,stop_on_target_done=True,native_route_completion_required=False) if a.max_evaluation_horizon else dict(protocol='fixed_300_actions_v1',max_actions=300,native_route_completion_required=False) if a.fixed_evaluation_horizon else None,
                    until_target_done=a.until_target_done, safety_max_actions=a.steps,
                    policy=policy_command, physics_dt=c.ARGS.physics_dt,
                    decimation=c.ARGS.decimation, contact='unsupported_camera_carrier')
    (out/'private'/'manifest.json').write_text(json.dumps(manifest, indent=2))
    rows = []
    performance_rows = []
    reference = None
    if a.oracle_visual_guard:
        # Scripts attached to an already playing timeline are lazy. Initialize
        # them while pedestrian/control motion stays frozen, before RGB time 0.
        for _ in range(20):
            if getattr(c,'_benchmark_oracle_runtime',None):
                break
            c.simulation_app.update()
        if not getattr(c,'_benchmark_oracle_runtime',None):
            raise RuntimeError('Explicit oracle control instance is unavailable')
        c._benchmark_oracle_runtime.on_play()
        c._benchmark_oracle_runtime._benchmark_physics_time=world.current_time
    if a.experimental_kinematic_human_root:
        # Read only after the unchanged background/oracle initialization. No
        # extra app step, commit, timeline reset, or second range setter.
        from offline_clock import readback as read_offline_clock
        from initialization_configuration import range_readback
        pre_motion_clock=dict(offline=read_offline_clock(timeline,settings),
            timeline_range=range_readback(timeline),world_time=float(world.current_time),
            expected_rendering_dt=rendering_dt,maximum_control_seconds=maximum_control_seconds)
        (out/'private'/'pre_motion_clock_configuration.json').write_text(json.dumps(pre_motion_clock,indent=2,allow_nan=False))
        clock_values=pre_motion_clock['offline']['values']
        range_values=pre_motion_clock['timeline_range']['values']
        if (pre_motion_clock['offline']['errors'] or pre_motion_clock['timeline_range']['errors']
                or clock_values['fixed_time_stepping'] is not True or clock_values['play_every_frame'] is not True
                or abs(clock_values['target_framerate']-1./rendering_dt)>1e-6
                or range_values['end_seconds']+1e-6<range_values['current_seconds']+maximum_control_seconds):
            raise RuntimeError('Final pre-motion public clock/range no longer covers the retained full window')
        manifest.update(offline_clock_configuration=offline_clock_configuration,
            initialization_configuration=initialization_configuration,startup_clock_readiness=startup_readiness,
            pre_motion_clock_configuration=pre_motion_clock,
            active_world_and_timeline_dt_required=rendering_dt,
            clock_helper_source_identity={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ['offline_clock.py','initialization_configuration.py','startup_clock.py']})
        (out/'private'/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    if authored_spawn is not None:
        import omni.anim.graph.core as ag
        from omni.anim.people.scripts.utils import Utils
        initial_characters = {}
        creation_evidence = authored_spawn.diagnostic()
        for name,path in paths.items():
            skel = c._find_skelroot(stage.GetPrimAtPath(path))
            character = ag.get_character(str(skel.GetPath()))
            if character is None:
                raise RuntimeError('Initial authored character is unavailable: '+name)
            position,quaternion = Utils.get_character_transform(character)
            actual_quaternion = [float(quaternion[i]) for i in range(4)]
            norm = math.sqrt(sum(value*value for value in actual_quaternion))
            if not math.isfinite(norm) or abs(norm-1.)>1e-3:
                raise RuntimeError('Invalid actual initial authored quaternion: '+name)
            x,y,z,w = [value/norm for value in actual_quaternion]
            actual_native_yaw = math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            actual_body_forward = [2*(z*w-x*y),2*(x*x+z*z)-1.,-2*(y*z+x*w)]
            body_yaw = math.atan2(actual_body_forward[1],actual_body_forward[0])
            source_yaw = creation_evidence['characters'][name]['source_yaw_rad']
            initial_characters[name] = dict(status='recorded',
                ag_position_world=[float(position[i]) for i in range(3)],
                ag_quaternion_xyzw=actual_quaternion,
                source_heading_convention='world_forward_xy',
                expected_native_z_yaw_rad=source_yaw+math.pi/2,
                actual_native_z_yaw_rad=actual_native_yaw,
                ag_body_forward_world=actual_body_forward,
                body_forward_world_yaw_rad=body_yaw,
                body_forward_yaw_error_rad=abs(math.atan2(math.sin(body_yaw-source_yaw),math.cos(body_yaw-source_yaw))),
                yaw_error_basis='ag_native_z_vs_source_world_heading_plus_pi_over_2')
        manifest['authored_human_spawn_pre_motion'] = dict(
            source_heading_convention='world_forward_xy',
            phase='before_first_physics_control',
            annotation_frozen=settings.get('/sage_benchmark/annotation_frozen'),
            character_barrier_open=settings.get('/exts/people_sim/character_barrier_open'),
            world_time=float(world.current_time),characters=initial_characters)
        (out/'private'/'manifest.json').write_text(json.dumps(manifest,indent=2))
        from tracking_review_audit import audit_authored_human_spawn
        audit_authored_human_spawn([],manifest)
    observe_navmesh_identity('pre_motion')
    if a.experimental_kinematic_human_root:
        # Configure only after the original source-bound preMotion audit passed.
        import kinematic_full_events as kinematic_events
        import runtime_adapter as root_control
        from oracle_navmesh_geometry import StrictOracleNavmeshGeometry
        kinematic_events.configure(out/'private'/'kinematic_root_events.jsonl',world,timeline,
            sorted(character_skel_paths.values()))
        initial={name:dict(skel_path=character_skel_paths[name],
                    ag_position=record['ag_position_world'],
                    ag_quaternion_xyzw=record['ag_quaternion_xyzw'])
                 for name,record in initial_characters.items()}
        root_geometry=StrictOracleNavmeshGeometry(nm,
            lambda point:c.carb.Float3(*map(float,point)),
            agent_radius=.25,max_navmesh_snap=.25,endpoint_snap_m=.05)
        root_runtime=root_control.configure(world,timeline,settings,initial,root_geometry,
            kinematic_events.snapshot,kinematic_events.emit,counts_getter=kinematic_events.counts_getter)
        root_configuration=root_runtime.configuration()
        manifest['diagnostic_scope']=dict(kind='complete_target_positive_graph_capture',
            intended_complete_episode=True,safety_actions=a.steps,
            expected_safety_sim_seconds=a.steps*c.ARGS.physics_dt*c.ARGS.decimation**2,
            animation_evaluation_policy_changed=True,formal_media_allowed=False)
        root_configuration['boundary']=('Raw native before/after observations retained; physics callbacks retain '
            'count/delta only, not intermediate physics root poses. Controlled AG/USD and frozen sensor '
            'root endpoints are verified; no every-physics-step body safety or rendered-pixel certificate.')
        manifest.update(experimental_human_root_mode=True,
            navmesh_identity_diagnostic=dict(path='private/navmesh_identity.jsonl',
                source_sha256=hashlib.sha256(Path(__file__).with_name('navmesh_identity_diagnostic.py').read_bytes()).hexdigest(),
                read_only=True,query_repeats=3,probe_results_used_by_controller=False,
                unsupported_reads='record_error_without_new_guard',
                frozen_capture_boundaries='first_observation_four_capture_calls_before_and_after'),
            human_root_mode=root_control.MODE,
            native_human_root_motion_discarded=True,new_observed_history=True,
            raw_physics_root_poses_recorded=False,raw_physics_callback_counts_recorded=True,
            kinematic_root_control=root_configuration,
            kinematic_root_events='private/kinematic_root_events.jsonl',
            kinematic_root_source_identity={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ['kinematic_root_core.py','runtime_adapter.py','kinematic_full_events.py',
                             'kinematic_character_behavior.py','ag_readback.py','observer_counts.py',
                             'usd_root_publication.py']})
        (out/'private'/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    # One global render edit: the protruding front-head part stays hidden in
    # ego RGB, depth, private snapshots and third person. Body/legs stay visible.
    from go2_head_render import hide_go2_head
    head_render_exclusion=hide_go2_head(stage,c.ROBOT_PRIM_PATH)
    manifest['zero_carrier_numeric_projection']=zero_carrier_control
    manifest['renderer_tonemap_dither_control']=render_dither_control
    manifest['robot_head_render_exclusion']=head_render_exclusion
    manifest['ego_self_render_exclusion']=dict(
        mesh_paths=[head_render_exclusion['mesh_path']],
        scope='front-head visual faces only, persistently hidden in every view',
        camera_pose_unchanged=True,scene_and_people_unchanged=True)
    (out/'private'/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    origin = world.current_time
    if root_runtime is not None:
        manifest['kinematic_root_origin_world_time']=float(origin)
        (out/'private'/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    if a.inspection_views:
        initialization_record=initialize_zero_pose(c,robot,nm,evt_motion_geometry,a.consistent_evt_navmesh_projection,ep['robot']['start_pos'][:2],'after_human_warmup')
        with (out/'private/initialization_projection.jsonl').open('a') as log:log.write(json.dumps(initialization_record,allow_nan=False)+'\n')
    if a.private_human_rehearsal:
        assert root_runtime is not None and not a.reference_trajectory and not a.human_avoidance
        from private_human_rehearsal import acquire
        acquire(globals())
        raise SystemExit(0)
    from evt_stt_metrics_v2 import observation as stt_observation, score_termination
    from evt_far_rule import update_far_count
    far_count = 0
    for step in range(a.steps+1):
        step_started = time.perf_counter()
        carrier_before = carrier_state() if (a.oracle_follower or a.evt_action_compatibility) else None
        capture_start_count, capture_start_seconds = CAPTURE_COUNT, CAPTURE_SECONDS
        ANNOTATING = True
        settings.set('/sage_benchmark/annotation_frozen', True)
        before = world.current_time
        phase_journal.context(observation_frame=step, world_time=float(before))
        kit_before = timeline.get_current_time()
        oracle_before = c.read_datagen_oracle(oracle)[:2] if oracle is not None else None
        observer_diagnostics=None
        if a.inspection_views:
            robot_pos, yaw = c.get_robot_pose(robot)
            center = np.asarray(robot_pos).copy()
            center[2] = start[2]+.35
            forward = np.array([math.cos(yaw),math.sin(yaw),0.])
            eye = center-forward*1.3+np.array([0,0,1.6])
            look = center+forward*.8
            if a.adaptive_inspection_camera:
                if a.human_inspection_camera:
                    human_positions={name:c.get_character_pose(path)[0] for name,path in paths.items()}
                    camera_dt=(before-origin)-(rows[-1]['timestamp'] if rows else before-origin)
                    eye,look,observer_diagnostics=observer_controller.choose(center,yaw,observer_blocked,human_positions,dt=camera_dt if rows else .05,primary_human_name=target if a.oracle_visual_guard else None)
                else:
                    eye,look,observer_diagnostics=observer_controller.choose(center,yaw,observer_blocked)
            inspection_op.Set(c.Gf.Matrix4d().SetLookAt(c.Gf.Vec3d(*map(float,eye)),c.Gf.Vec3d(*map(float,look)),c.Gf.Vec3d(0,0,1)).GetInverse())
        normal_capture_index=CAPTURE_COUNT
        frozen_capture()
        rgb = np.asarray(cam.get_rgb()).copy()
        normal_masks, normal_labels, normal_ids = capture_mask(cam, paths)
        masks,labels=normal_masks,normal_labels
        mask_passes={}
        if a.inspection_views:
            scene_geometry = c.UsdGeom.Imageable(stage.GetPrimAtPath('/World/scene_collision'))
            mask_passes['normal']=annotation_pass_state(normal_capture_index,normal_labels,scene_geometry.ComputeVisibility())
            # 3DGS has no standard RTX depth. Render its actual collision geometry
            # only in a separate frozen sensor pass, using the very same camera.
            scene_geometry = c.UsdGeom.Imageable(stage.GetPrimAtPath('/World/scene_collision'))
            visibility = scene_geometry.GetVisibilityAttr()
            old_visibility, authored = visibility.Get(), visibility.HasAuthoredValueOpinion()
            visibility.Set('inherited')
            try:
                geometry_capture_index=CAPTURE_COUNT
                frozen_capture()
                # Static furniture is absent from normal 3DGS instance IDs.
                # Select visibility here, from the same frozen camera pass as
                # metric depth, before restoring the 3DGS scene or amodal render.
                depth = np.asarray(cam._custom_annotators['distance_to_image_plane'].get_data()).squeeze().copy()
                masks,labels,geometry_ids=capture_mask(cam,paths)
                mask_passes['geometry']=annotation_pass_state(geometry_capture_index,labels,scene_geometry.ComputeVisibility())
                if mask_passes['geometry']['scene_collision_visibility']!='inherited':
                    raise RuntimeError('Geometry visibility pass has hidden collision mesh')
            finally:
                visibility.Set(old_visibility) if authored else visibility.Clear()
            if depth.shape != rgb.shape[:2] or not np.any(np.isfinite(depth) & (depth > 0)):
                raise RuntimeError('Invalid synchronized depth')
        # Target-only render: freeze simulation and hide all other root branches.
        # Retain target ancestors and camera ancestors; restore exact visibility.
        hidden = []
        keep = [paths[target], cam.prim_path]
        def hide_branches(prim):
            path = str(prim.GetPath())
            if any(k == path or path.startswith(k+'/') for k in keep):
                return
            if any(k.startswith(path+'/') for k in keep):
                for child in prim.GetChildren():
                    hide_branches(child)
            elif prim.IsA(c.UsdGeom.Imageable):
                attr = c.UsdGeom.Imageable(prim).GetVisibilityAttr()
                hidden.append((attr, attr.Get(), attr.HasAuthoredValueOpinion()))
                attr.Set('invisible')
            else:
                for child in prim.GetChildren():
                    hide_branches(child)
        for root in stage.GetPseudoRoot().GetChildren():
            hide_branches(root)
        try:
            amodal_capture_index=CAPTURE_COUNT
            frozen_capture()
            amodal,amodal_labels,amodal_ids=capture_mask(cam, {target: paths[target]})
            if a.inspection_views:
                mask_passes['target_only']=annotation_pass_state(amodal_capture_index,amodal_labels,scene_geometry.ComputeVisibility())
        finally:
            for attr, old, authored in hidden:
                attr.Set(old) if authored else attr.Clear()
            frozen_capture()
            if a.inspection_views:
                third = np.asarray(inspection_cam.get_rgb()).copy()
        if abs(timeline.get_current_time()-kit_before) > 1e-7:
            raise RuntimeError('Annotation render advanced simulation clock')
        if abs(world.current_time-before) > 1e-7:
            raise RuntimeError('Annotation render advanced physics clock')
        if oracle is not None:
            oracle_after = c.read_datagen_oracle(oracle)[:2]
            if not np.allclose(oracle_before[0],oracle_after[0],atol=1e-7) or abs(oracle_before[1]-oracle_after[1])>1e-7:
                raise RuntimeError('Annotation advanced privileged oracle pose')
        mask = masks[target]
        visible = int(mask.sum())
        total = int(amodal[target].sum())
        if a.inspection_views and (step==0 or (total==0 and (step%20==0 or not rows or rows[-1]['amodal_pixels']>0))):
            from render_character_diagnostic import record as record_character_render_bounds
            record_character_render_bounds(stage,paths[target],step,timeline.get_current_time(),out/'private/character_render_bounds.jsonl')
        if visible > total:
            raise RuntimeError('Visible silhouette exceeds target-only silhouette')
        yy, xx = np.where(mask)
        bbox = None if not visible else [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)]
        if step == 0:
            def blank_gray_fraction(frame):
                arr=np.asarray(frame[:,:,:3],dtype=np.int16)
                gray=(arr.max(axis=2)-arr.min(axis=2)<5)&(arr.mean(axis=2)>=190)&(arr.mean(axis=2)<=230)
                return float(gray.mean())
            visual_quality=dict(first_person_blank_gray_fraction=blank_gray_fraction(rgb),
                                third_person_blank_gray_fraction=blank_gray_fraction(third),
                                rule='both_views_gray_190_to_230_fraction_greater_than_0p80')
            (out/'private'/'visual_scene_quality.json').write_text(json.dumps(visual_quality,indent=2))
            if visual_quality['first_person_blank_gray_fraction']>.80 and visual_quality['third_person_blank_gray_fraction']>.80:
                raise RuntimeError('Blank-gray scene background on both cameras; exclude this episode as infrastructure failure')
        if step == 0:
            if bbox is None:
                raise RuntimeError('Initial target reference unavailable; retain failure')
            if a.task != 'at':
                reference = str(out/'public'/'reference.png')
                Image.fromarray(rgb[bbox[1]:bbox[3], bbox[0]:bbox[2], :3]).save(reference)
        rgb_path = out/'public'/f'{step:05d}.png'
        Image.fromarray(rgb[:,:,:3]).save(rgb_path)
        np.savez_compressed(out/'private'/f'{step:05d}_masks.npz',
                            **masks, target_amodal=amodal[target])
        timestamp = before-origin
        if rows and a.time_profile == 'evt-review-20hz' and abs(timestamp-rows[-1]['timestamp']-.05)>1e-6:
            raise RuntimeError('EVT review timing profile did not produce 50ms observation spacing')
        target_done = bool(c._read_commands_done(paths[target], step))
        robot_pos, yaw = c.get_robot_pose(robot)
        positions = {n: c.get_character_pose(path)[0] for n, path in paths.items()}
        collision_roles=distance_collision_roles(positions,robot_pos,target,.5)
        terminal_record = rollout_termination(step,timestamp,target_done,a.until_target_done,a.steps,collision_roles)
        stt_metrics = stt_observation(visible, int(rgb.shape[1]), int(rgb.shape[0]), robot_pos, positions[target])
        far_failed = False
        if step > 0:
            far_count, far_failed = update_far_count(far_count, stt_metrics['following'], stt_metrics['distance_3d_m'])
        if far_failed and (terminal_record is None or terminal_record['reason'] != 'human_robot_collision'):
            terminal_record = dict(schema_version=3, reason='target_too_far', complete=target_done, target_complete=target_done, timestamp=timestamp, actions=step, first_collision_event=None)
        if terminal_record is not None:
            terminal_record.update(task_success=score_termination(terminal_record['reason'],step,stt_metrics['following'],stt_metrics['following_success_window'],terminal_record['reason']=='human_robot_collision'),task_evaluation_status=('dt_evt_v2' if a.task=='dt' else 'stt_v2'),valid_task_outcome=True,far_count=far_count)
        terminal = terminal_record is not None
        obs = observation(str(rgb_path), timestamp, a.task, instruction, reference)
        if a.reference_trajectory:
            obs['private_reference_state'] = dict(position=robot_pos.tolist(),yaw=float(yaw))
        predicted = None
        action = [0., 0., 0.]
        online_decision=None
        if not terminal and a.online_stt_oracle:
            camera_tf=c.UsdGeom.Xformable(stage.GetPrimAtPath(cam.prim_path)).ComputeLocalToWorldTransform(c.Usd.TimeCode.Default())
            eye=np.array(camera_tf.ExtractTranslation(),dtype=float)
            action,online_decision=online_oracle.choose(robot_pos,yaw,positions[target],timestamp,eye)
            online_decision['raycast_adapter']=dict(raycast_stats)
            with (out/'private/online_oracle_actions.jsonl').open('a') as log:log.write(json.dumps(online_decision,allow_nan=False)+'\n')
        elif not terminal and not a.oracle_follower:
            policy.stdin.write(json.dumps(obs)+'\n'); policy.stdin.flush()
            if not select.select([policy.stdout], [], [], 240 if a.evt_action_compatibility else 10)[0]:
                raise RuntimeError('Policy timeout')
            response = json.loads(policy.stdout.readline())
            action, predicted = (validate_evt_response(response) if a.evt_action_compatibility else validate_action(response))
        if a.inspection_views:
            Image.fromarray(third[:,:,:3]).save(out/'private'/f'{step:05d}_third.png')
            np.save(out/'private'/f'{step:05d}_depth.npy',depth)
            mask_evidence=write_visibility_evidence(out,step,target,paths,mask_passes,normal_masks,masks,
                normal_ids,geometry_ids,amodal_ids)
            if abs(world.current_time-before)>1e-7 or abs(timeline.get_current_time()-kit_before)>1e-7:
                raise RuntimeError('Inspection capture advanced clock')
        delta = positions[target][:2]-robot_pos[:2]
        distance = float(np.linalg.norm(delta))
        bearing = abs(math.atan2(math.sin(math.atan2(delta[1],delta[0])-yaw),
                                 math.cos(math.atan2(delta[1],delta[0])-yaw)))
        identity = None
        predicted_character = None
        if predicted is not None:
            x, y = map(lambda v: int(round(v)), predicted)
            identity = bool(0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y,x])
            if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]:
                predicted_character = next((n for n, m in masks.items() if m[y,x]), None)
        character_states={}
        for name,path in paths.items():
            skel=c._find_skelroot(stage.GetPrimAtPath(path))
            def read_private_attr(key):
                attr=skel.GetAttribute(key)
                return attr.Get() if attr and attr.IsValid() else None
            human_state=read_private_attr('sage:human_avoidance:diagnostic')
            character_states[name]=dict(command=read_private_attr('sage:command:name'),human_avoidance=json.loads(human_state) if human_state else None,navigation={k:read_private_attr('sage:navigation:'+k) for k in ('state','reason','attempts','successes','failures','last_attempt_reason','stationary_callback_seconds','active_callback_elapsed')},avoidance={k:read_private_attr('sage:avoidance:'+k) for k in ('state','detours','pauses','pauseSeconds','minDistance','lastReason','callbackTime','callbackDelta','elapsed','navSnapStatus','navSnapError','navSnapXY','navSnapZDelta')})
            if a.human_static_path_guard:
                native_state = read_private_attr('sage:native_navigation:diagnostic')
                character_states[name]['native_navigation'] = json.loads(native_state) if native_state else None
                native_diagnostic = character_states[name]['native_navigation']
                guard_diagnostic = (native_diagnostic or {}).get('path_guard') or {}
                navigation_failure = None
                if step>0 and (not native_diagnostic or native_diagnostic.get('status')!='recorded' or not guard_diagnostic):
                    navigation_failure = 'Pedestrian native navigation diagnostic is missing or failed: '+name
                elif guard_diagnostic.get('state') == 'failed' or guard_diagnostic.get('failures',0)>0:
                    navigation_failure = 'Pedestrian native static path planning failed: '+name
                if navigation_failure:
                    # Keep the failing observation separate from valid rows;
                    # otherwise its actual planner endpoints disappear on exit.
                    (out/'private'/'failed_character_navigation.json').write_text(json.dumps(dict(
                        status='FAILED_OBSERVATION_NOT_APPENDED',step=step,timestamp=timestamp,
                        character=name,error=navigation_failure,
                        world_time=float(world.current_time),native_navigation=native_diagnostic,
                        character_states_collected=character_states,
                        character_positions={n:list(map(float,p)) for n,p in positions.items()},
                        robot_position=list(map(float,robot_pos))),allow_nan=False,indent=2))
                    raise RuntimeError(navigation_failure)
        actual_motion_geometry = None
        if observed_human_motion is not None:
            # Native plans can be valid while animation leaves their corridor.
            # Check measured observation endpoints and their XY chord without
            # moving the character or claiming continuous mesh/contact safety.
            if step==0:observe_navmesh_identity('step0_before_original_motion_observe',positions)
            actual_motion_geometry = observed_human_motion.observe(step,timestamp,positions)
            if actual_motion_geometry['status'] != 'passed':
                (out/'private'/'failed_character_motion.json').write_text(json.dumps(dict(
                    status='FAILED_OBSERVATION_NOT_APPENDED',step=step,timestamp=timestamp,
                    world_time=float(world.current_time),actual_motion_geometry=actual_motion_geometry,
                    character_states_collected=character_states),allow_nan=False,indent=2))
                raise RuntimeError('Observed pedestrian NavMesh segment failed; see failed_character_motion.json')
        retreat_diagnostics=None
        if oracle is not None:
            retreat_diagnostics={}
            for key in ('changes','state','reason','approachBefore','approachAfter'):
                attr=oracle.GetAttribute('sage:oracle_retreat:'+key)
                retreat_diagnostics[key]=attr.Get() if attr and attr.IsValid() else None
        visual_diagnostic=None
        following_facing=bool(visible)
        if a.oracle_visual_guard or a.evt_action_compatibility:
            from oracle_visual_gate import target_visibility
            visual_diagnostic=target_visibility(visible,mask.shape[1],mask.shape[0])
            following_facing=visual_diagnostic['following_facing']
        rows.append(dict(step=step, timestamp=timestamp, target_commands_done=target_done, visible_pixels=visible,
            task_terminal=terminal,terminal_reason=None if terminal_record is None else terminal_record['reason'],
            online_oracle_decision=online_decision,
            actual_motion_geometry=actual_motion_geometry,
            amodal_pixels=total, bbox_xyxy=bbox,
            visibility_annotation_evidence=mask_evidence if a.inspection_views else None,
            occlusion_ratio=None if total == 0 else max(0.,1-visible/total),
            distance_m=distance, bearing_rad=bearing, identity_correct=identity,
            predicted_character=predicted_character,
            following=stt_metrics["following"], stt_v2=stt_metrics, far_count=far_count,
            legacy_oracle_following=bool(following_facing and 1 <= distance <= 3 and bearing <= math.pi/6),
            target_visual_eligibility=visual_diagnostic,
            navmesh_blocked=False, pedestrian_proximity=any(
                np.linalg.norm(pos[:2]-robot_pos[:2]) < .5 for pos in positions.values()),
            oracle_retreat=retreat_diagnostics,**collision_roles,collision_threshold_m=.5,character_states=character_states,action=action, observer_camera=observer_diagnostics, pedestrian_positions={n:p.tolist() for n,p in positions.items()}, controller_diagnostics=c.read_datagen_oracle(oracle)[2] if oracle is not None else None, instance_labels=labels,
            target_position=positions[target].tolist(), robot_position=robot_pos.tolist()))
        if a.oracle_visual_guard:
            rows[-1]['oracle_position_before_action']=list(map(float,oracle_before[0]))
        if root_runtime is not None:
            rows[-1]['kinematic_root_substeps']=[]
            rows[-1]['kinematic_root_capture_bindings']=[CAPTURE_ROOT_BINDINGS[index]
                for index in range(capture_start_count,CAPTURE_COUNT)]
        (out/'private'/'frames.json').write_text(json.dumps(rows, separators=(',',':')))
        if a.inspection_views:
            joints = np.asarray(robot.get_joint_positions())
            rest_error = float(np.max(np.abs(joints-c._REST_JOINT_POSITIONS)))
            if rest_error > .05:
                raise RuntimeError('Go2 standing joint pose drifted')
        else:
            rest_error = None
        performance_rows.append(dict(step=step, capture_calls=CAPTURE_COUNT-capture_start_count,
            capture_wall_seconds=CAPTURE_SECONDS-capture_start_seconds,
            observation_wall_seconds=time.perf_counter()-step_started, standing_max_error_rad=rest_error,
            carrier_before=carrier_before, carrier_after=carrier_state() if (a.oracle_follower or a.evt_action_compatibility) else None))
        (out/'private'/'performance.json').write_text(json.dumps(dict(
            startup_to_first_observation_wall_seconds=step_started-RUN_STARTED if step==0 else startup_wall,
            frames=performance_rows),indent=2))
        if step==0:
            startup_wall=step_started-RUN_STARTED
        if not terminal:
            if oracle is not None:
                c.update_datagen_oracle_visual(oracle, bbox, step)
                if a.oracle_visual_guard:
                    center_x=None if bbox is None else .5*(bbox[0]+bbox[2])/mask.shape[1]
                    snapshot=dict(frame=step,world_time=before,visible_pixels=visible,width=mask.shape[1],height=mask.shape[0],center_x=center_x)
                    attr=oracle.GetAttribute('sage:oracle_visual:observation')
                    if not attr:
                        attr=oracle.CreateAttribute('sage:oracle_visual:observation',c.Sdf.ValueTypeNames.String,custom=True)
                    attr.Set(json.dumps(snapshot,allow_nan=False))
                    rows[-1]['oracle_visual_substeps']=[]
            blocked = c._KIN_BLOCKED_TOTAL
            ANNOTATING = False
            settings.set('/sage_benchmark/annotation_frozen', False)
            settings.set('/exts/people_sim/character_barrier_open', True)
            # Replicator manual capture disables automatic timeline updates.
            # Restore them for physics/animation ticks, without emitting Play.
            timeline.set_auto_update(True)
            evt_elapsed = 0.0
            evt_segment_blocked = False
            if a.evt_action_compatibility:
                rows[-1]['evt_action_contract'] = dict(normalized=action, scales=[15.,10.,6.28], integration_dt=.025, observation_dt=.05, substeps=[])
            for _ in range(c.ARGS.decimation):
                previous_time = world.current_time
                previous_timeline = timeline.get_current_time()
                phase_journal.context(observation_frame=step, world_time=float(previous_time))
                phase_journal.emit('app_update_begin')
                c.simulation_app.update()
                elapsed = world.current_time-previous_time
                phase_journal.context(observation_frame=step, world_time=float(world.current_time), dt=float(elapsed))
                phase_journal.emit('app_update_end')
                clock_record=dict(step=step,previous=previous_time,now=world.current_time,
                    previous_timeline=previous_timeline,kit_timeline=timeline.get_current_time(),
                    expected_rendering_dt=c.ARGS.physics_dt*c.ARGS.decimation,playing=timeline.is_playing())
                print('CLOCK '+json.dumps(clock_record),flush=True)
                if a.experimental_kinematic_human_root:
                    with (out/'private'/'active_clock.jsonl').open('a') as clock_stream:
                        clock_stream.write(json.dumps(clock_record,allow_nan=False)+'\n')
                    validate_active_render_clock(clock_record)
                if root_runtime is not None:
                    phase_journal.emit('root_post_app_begin')
                    root_runtime.observe_app_return(clock_record)
                    # Use the existing before-native cache at this exact time.
                    # Raw native displacement is retained in the event stream;
                    # no second integration or hidden update is permitted.
                    controlled=root_runtime.after_app_update()
                    phase_journal.emit('root_post_app_end')
                    rows[-1]['kinematic_root_substeps'].append(dict(
                        world_time=float(world.current_time),event_sequence=kinematic_events.SEQUENCE,
                        actors={path:dict(status=record['status'],
                            requested_pose=record['requested_pose'],ag_after=record['ag_after'],
                            usd_after=record['usd_after'],cache_only=record.get('cache_only'),
                            core_advanced=record.get('core_advanced'))
                            for path,record in controlled.items()}))
                if elapsed <= 0:
                    raise RuntimeError('Playing simulation did not advance')
                saved_dt = c.ARGS.physics_dt
                try:
                    c.ARGS.physics_dt = elapsed
                    if oracle is None:
                        applied_action = action
                        if a.evt_action_compatibility:
                            applied_action = discrete_substep_velocity(action, scales=[15.,10.,6.28], evt_integration_dt=.025, destination_dt=.05, elapsed_before=evt_elapsed, substep_dt=float(elapsed))
                            start_point=np.asarray(c._KIN_POS,dtype=float).copy()
                            next_yaw=float(c._KIN_YAW)+applied_action[2]*elapsed
                            desired_point=start_point.copy()
                            desired_point[:2]+=np.array([math.cos(next_yaw)*applied_action[0]-math.sin(next_yaw)*applied_action[1],math.sin(next_yaw)*applied_action[0]+math.cos(next_yaw)*applied_action[1]])*elapsed
                            segment_valid=evt_motion_geometry.path_is_valid(start_point,desired_point)
                            if not segment_valid:
                                applied_action=[0.,0.,applied_action[2]]
                                evt_segment_blocked=True
                        if a.consistent_evt_navmesh_projection:
                            if not a.evt_action_compatibility:
                                raise RuntimeError('Consistent projection requires the EVT action contract')
                            from consistent_evt_projection import move_with_consistent_projection
                            move_with_consistent_projection(c,robot,applied_action,nm,evt_motion_geometry)
                        else:
                            c.kinematic_move_datagen(robot, applied_action, nm)
                        if a.evt_action_compatibility:
                            actual_pos, actual_quat = robot.get_world_pose()
                            rows[-1]['evt_action_contract']['substeps'].append(dict(elapsed=float(elapsed), command=applied_action, segment_valid=segment_valid, native_segment_diagnostic=evt_motion_geometry.last_path_diagnostic, requested_position=desired_point.tolist(), actual_position=list(map(float,actual_pos)), actual_quaternion=list(map(float,actual_quat)), blocked_total=int(c._KIN_BLOCKED_TOTAL)))
                            evt_elapsed += float(elapsed)
                    else:
                        if a.oracle_visual_guard:
                            phase_journal.emit('oracle_control_begin')
                            c._benchmark_oracle_runtime.advance_from_benchmark(world.current_time)
                            phase_journal.emit('oracle_control_end')
                        oracle_pos, oracle_yaw, diag = c.read_datagen_oracle(oracle)
                        if step >= 10 and (diag['state']=='UNKNOWN' or not diag['navmesh_available']):
                            raise RuntimeError('Original FLUX oracle failed to initialize')
                        phase_journal.emit('robot_mirror_begin')
                        c.mirror_datagen_oracle_to_robot(robot, oracle_pos, oracle_yaw)
                        clear_carrier_velocity()
                        phase_journal.emit('robot_mirror_end')
                        rows[-1]['action'] = [diag['forward'],diag['lateral'],diag['yaw']]
                        if a.oracle_visual_guard:
                            attr=oracle.GetAttribute('sage:oracle_visual:last_decision')
                            if not attr or not attr.Get():
                                raise RuntimeError('Oracle visual gate did not publish its decision')
                            decision=json.loads(attr.Get())
                            decision['robot_position']=list(map(float,oracle_pos))
                            decision['command']=[diag['forward'],diag['lateral'],diag['yaw']]
                            route_plan=decision.get('route_follow')
                            if route_plan and route_plan.get('geometry_error'):
                                route_error=RuntimeError('Oracle route geometry is unavailable: '+repr(route_plan))
                                try:
                                    save_failed_oracle_control(route_error,decision)
                                except Exception as evidence_error:
                                    print('FAILED_ORACLE_CONTROL_EVIDENCE_ERROR '+repr(evidence_error),file=sys.stderr,flush=True)
                                raise route_error
                            if a.oracle_occlusion_aware and decision['allow_navigation']:
                                from oracle_visible_detour_audit import audit_visible_detour,is_route_hold
                                audit_visible_detour(decision,manifest)
                                visibility_plan=decision.get('occlusion_avoidance')
                                try:
                                    if is_route_hold(decision):
                                        pass  # Explicit stationary/readback contract audited immediately above.
                                    elif (visibility_plan and not visibility_plan.get('geometry_error')
                                            and visibility_plan.get('state')=='known_blocked_hold'):
                                        from oracle_blocked_hold import audit_blocked_hold
                                        audit_blocked_hold(decision,manifest)
                                    elif (not visibility_plan or visibility_plan.get('geometry_error')
                                            or visibility_plan.get('state') not in ('preferred_fully_clear','preferred_retained','visibility_velocity_selected','feasible_velocity_selected')):
                                        raise RuntimeError('Oracle occlusion geometry is unavailable: '+repr(visibility_plan))
                                except Exception as occlusion_error:
                                    try:
                                        save_failed_oracle_control(occlusion_error,decision)
                                    except Exception as evidence_error:
                                        print('FAILED_ORACLE_CONTROL_EVIDENCE_ERROR '+repr(evidence_error),file=sys.stderr,flush=True)
                                    raise
                            if a.oracle_memory_recovery and not decision['allow_navigation']:
                                memory_plan=decision.get('memory_recovery')
                                if (not isinstance(memory_plan,dict) or memory_plan.get('completed') is not True
                                        or memory_plan.get('publication_completed') is not True
                                        or memory_plan.get('geometry_or_interface_error')
                                        or memory_plan.get('state') not in ('memory_motion_applied','memory_stopped_search','search_only')):
                                    raise RuntimeError('Oracle memory execution is incomplete or invalid: '+repr(memory_plan))
                            rows[-1]['oracle_visual_substeps'].append(decision)
                finally:
                    c.ARGS.physics_dt = saved_dt
            walking_paths=paths
            if a.human_avoidance:
                walking_paths={}
                for name,path in paths.items():
                    attr=c._find_skelroot(stage.GetPrimAtPath(path)).GetAttribute('sage:human_avoidance:diagnostic')
                    diagnostic=json.loads(attr.Get()) if attr and attr.Get() else {}
                    if not diagnostic.get('wait'):
                        walking_paths[name]=path
            c._set_character_speeds(walking_paths, a.character_speed_fraction)
            rows[-1]['navmesh_blocked'] = c._KIN_BLOCKED_TOTAL > blocked or evt_segment_blocked
        if terminal:
            break
    termination = terminal_record
    (out/'private'/'termination.json').write_text(json.dumps(termination,indent=2))
    if a.until_target_done and not a.max_evaluation_horizon and termination['reason']=='action_limit':
        raise RuntimeError('Full episode safety limit reached before target command queue completed')
    result = summarize(rows)
    result.update(protocol=("dt_evt_v2" if a.task=="dt" else "stt_v2"),following_rate=sum(r["following"] for r in rows[1:])/max(1,len(rows)-1),initial_observation_excluded_from_rate=True,success=termination["task_success"])
    if a.probe_occlusion and not any(r['amodal_pixels'] > r['visible_pixels'] for r in rows):
        raise RuntimeError('Synthetic occluder did not reduce visible silhouette: annotation QA failed')
    (out/'summary.json').write_text(json.dumps(result, indent=2))
    print('BENCHMARK_COMPLETE '+json.dumps(result), flush=True)
except Exception as error:
    (out/'FAILED.json').write_text(json.dumps(dict(error=repr(error))))
    try:
        save_failed_oracle_control(error)
    except Exception as evidence_error:
        print('FAILED_ORACLE_CONTROL_EVIDENCE_ERROR '+repr(evidence_error),file=sys.stderr,flush=True)
    traceback.print_exc()
    exit_code = 1
finally:
    phase_journal.close()
    if kinematic_events is not None:
        kinematic_events.close()
    if policy is not None:
        policy.terminate()
        policy.wait(timeout=10)
    (out/'runner_status.json').write_text(json.dumps(dict(exit_code=exit_code)))
    if exit_code:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)
    c.simulation_app.close()
    # Kit shutdown can swallow pending exceptions and return 0; use our own status.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
