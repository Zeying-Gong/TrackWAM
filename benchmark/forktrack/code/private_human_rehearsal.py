"""Private future acquisition, not a robot evaluation or success score.

The stationary carrier does not affect these non-cooperative scripted humans.
Real benchmark replay retains the original all-person collision termination.
"""
import json
import hashlib
import time
import numpy as np


def acquire(g):
    c, world, timeline = g['c'], g['world'], g['timeline']
    out, paths, target = g['out'], g['paths'], g['target']
    settings, runtime, origin = g['settings'], g['root_runtime'], g['origin']
    journal = g['phase_journal']
    rows = []
    acquisition_started=time.perf_counter()
    root_only=bool(getattr(g['a'],'private_root_only_after_initial',False))
    max_horizon=bool(getattr(g['a'],'max_evaluation_horizon',False))
    start = list(map(float, c.get_robot_pose(g['robot'])[0]))
    state = dict(kind='PRIVATE_HUMAN_FUTURES_NOT_ROBOT_EVALUATION',
                 benchmark_accepted=False, robot_success=None,
                 source_episode_sha256=hashlib.sha256(g['source'].read_bytes()).hexdigest(),
                 target=target, robot_start=start, frames=rows,
                 capture_profile=dict(name='root_only_after_initial_diagnostic_v1' if root_only else 'legacy_four_frozen_captures_per_frame',
                     initial_frozen_captures=4,subsequent_frozen_captures=0 if root_only else 4,
                     actual_native_app_updates_preserved=True,per_frame_rgb_acquired=False),
                 limits=dict(forward_mps=7.5,lateral_mps=5.,yaw_radps=3.14),
                 boundary='Stationary carrier; no collision/success scoring. Full strict robot replay is mandatory.')
    if max_horizon:
        assert g['a'].steps==300 and not g['a'].fixed_evaluation_horizon
        state['evaluation_horizon']=dict(protocol='max_300_actions_or_target_done_v2',max_actions=300,stop_on_target_done=True)
    if g['a'].private_render_snapshot and g['a'].fixed_inspection_camera:
        values=g['a'].fixed_inspection_camera;eye,look=values[:3],values[3:6]
        g['inspection_op'].Set(c.Gf.Matrix4d().SetLookAt(
            c.Gf.Vec3d(*map(float,eye)),c.Gf.Vec3d(*map(float,look)),c.Gf.Vec3d(0,0,1)).GetInverse())
    for step in range(g['a'].steps+1):
        g['ANNOTATING'] = True
        settings.set('/sage_benchmark/annotation_frozen', True)
        before = float(world.current_time)
        journal.context(observation_frame=step,world_time=before)
        # Private planning data only needs actual root poses after the initial
        # camera image. Experimental profile preserves every native app update.
        # Evaluated RGB-D rollouts never enter this private acquisition routine.
        for _ in range(0 if root_only and step>0 else 4):
            g['frozen_capture']()
        assert abs(world.current_time-before)<1e-7
        if step == 0:
            evidence=g['annotation_pass_state'](0,{},'unmodified')
            state['initial_camera']=evidence['camera_world_matrix']
            state['camera_parameters']=evidence['camera_intrinsics']
            g['Image'].fromarray(np.asarray(g['cam'].get_rgb())[:,:,:3]).save(out/'private/initial_rgb.png')
        positions={name:list(map(float,c.get_character_pose(path)[0])) for name,path in paths.items()}
        done=bool(c._read_commands_done(paths[target],step))
        rows.append(dict(frame=step,time=before-origin,humans=positions,target_commands_done=done))
        state['capture_profile']['elapsed_acquisition_seconds']=time.perf_counter()-acquisition_started
        state['capture_profile']['saved_frames']=len(rows)
        (out/'private/future_input.json').write_text(json.dumps(state,indent=2))
        if g['a'].private_render_snapshot:
            assert step==0 and g['head_render_exclusion']['all_camera_views']
            g['Image'].fromarray(np.asarray(g['inspection_cam'].get_rgb())[:,:,:3]).save(out/'private/initial_third.png')
            (out/'private/PRIVATE_RENDER_SNAPSHOT_COMPLETE.json').write_text(json.dumps(dict(kind='RENDER_ONLY_NOT_EPISODE_SUCCESS',frames=1,robot_success=None,head_render_exclusion=g['head_render_exclusion'],camera_world_matrix=state['initial_camera'],camera_parameters=state['camera_parameters'])))
            print('PRIVATE_RENDER_SNAPSHOT_COMPLETE',flush=True)
            return
        if done and not g['a'].fixed_evaluation_horizon:
            if max_horizon:
                state['evaluation_horizon'].update(actions=step,reason='target_commands_done',native_route_complete=True)
                (out/'private/future_input.json').write_text(json.dumps(state,indent=2))
            (out/'private/HUMAN_FUTURE_COMPLETE.json').write_text(json.dumps(dict(frames=len(rows),duration=rows[-1]['time'],robot_success=None,benchmark_accepted=False)))
            print('HUMAN_FUTURE_COMPLETE',len(rows),flush=True)
            return
        if step == g['a'].steps:
            if (g['a'].fixed_evaluation_horizon or max_horizon) and step==300:
                state['evaluation_horizon']=dict(protocol='max_300_actions_or_target_done_v2' if max_horizon else 'fixed_300_actions_v1',max_actions=300,stop_on_target_done=max_horizon,actions=300,reason='action_limit',native_route_complete=bool(done))
                (out/'private/future_input.json').write_text(json.dumps(state,indent=2))
                (out/'private/HUMAN_FUTURE_WINDOW_COMPLETE.json').write_text(json.dumps(dict(frames=len(rows),actions=300,duration=rows[-1]['time'],native_route_complete=bool(done),robot_success=None,benchmark_accepted=False)))
                print('HUMAN_FUTURE_WINDOW_COMPLETE',len(rows),flush=True)
                return
            raise RuntimeError('Private rehearsal did not finish target queue')
        g['ANNOTATING']=False
        settings.set('/sage_benchmark/annotation_frozen',False)
        settings.set('/exts/people_sim/character_barrier_open',True)
        timeline.set_auto_update(True)
        for _ in range(c.ARGS.decimation):
            previous=float(world.current_time);previous_timeline=float(timeline.get_current_time())
            journal.context(observation_frame=step,world_time=previous)
            journal.emit('app_update_begin')
            c.simulation_app.update()
            elapsed=float(world.current_time)-previous
            journal.context(observation_frame=step,world_time=float(world.current_time),dt=elapsed)
            journal.emit('app_update_end')
            clock=dict(step=step,previous=previous,now=float(world.current_time),previous_timeline=previous_timeline,kit_timeline=float(timeline.get_current_time()),expected_rendering_dt=c.ARGS.physics_dt*c.ARGS.decimation,playing=timeline.is_playing())
            g['validate_active_render_clock'](clock)
            runtime.observe_app_return(clock)
            runtime.after_app_update()
            saved=c.ARGS.physics_dt
            try:
                c.ARGS.physics_dt=elapsed
                c.kinematic_move_datagen(g['robot'],[0.,0.,0.],g['nm'])
            finally:
                c.ARGS.physics_dt=saved
        c._set_character_speeds(paths,g['a'].character_speed_fraction)
