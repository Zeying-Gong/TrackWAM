"""Private recovery execution; simulator APIs are injected by the real wrapper.

There is no target prim/pose lookup. Native on_update and the native broad-except
motion applier are never called. Geometry errors propagate to rollout failure.
"""
import copy
import math
import numpy as np
from oracle_memory_recovery import MEMORY_CONTROL,point
from oracle_stationary_hold import stationary_hold_snapshot


def vector(value):
    value=np.asarray(value,dtype=float)
    if value.shape!=(2,) or not np.isfinite(value).all():raise ValueError('Invalid memory XY velocity')
    return value


def bounded_velocity(value,limit):
    value=vector(value);norm=float(np.linalg.norm(value))
    return value*(min(1.,float(limit)/norm) if norm>0 else 1.)


def endpoint_limited_velocity(native_velocity,proposal,current,dt):
    """Finish a short verified connector instead of carrying EMA past its end.

    This proposes an endpoint velocity only within the unchanged physical budget
    and native positive heading. The same NPC and final projection checks still
    decide whether it can execute; an unsafe endpoint request becomes a hold.
    """
    native_velocity=vector(native_velocity);current=point(current)
    endpoint=point(proposal['selected_waypoint_world'])
    delta=endpoint[:2]-current[:2];distance=float(np.linalg.norm(delta))
    if distance<=1e-8 or dt<=0:raise ValueError('Invalid endpoint arrival connector')
    limit=min(MEMORY_CONTROL['maximum_speed_mps'],proposal['step_budget_m']/dt)
    limited=bounded_velocity(native_velocity,limit)
    native_step=float(np.linalg.norm(native_velocity))*dt
    forward=float(np.dot(native_velocity,delta/distance))
    reachable=distance<=proposal['pre_waypoint_step_budget_m']
    reach_roundoff=MEMORY_CONTROL['endpoint_native_reach_float32_ulps']*abs(float(np.spacing(np.float32(max(distance,native_step)))))
    selected=bool(reachable and native_step+reach_roundoff>=distance and forward>0.)
    endpoint_velocity=delta/dt
    chosen=endpoint_velocity if selected else limited
    record=dict(norm_limited_velocity=limited.tolist(),endpoint_velocity=endpoint_velocity.tolist(),
        waypoint_distance_m=distance,native_unlimited_step_m=native_step,
        native_heading_toward_endpoint_mps=forward,native_reach_roundoff_m=reach_roundoff,endpoint_within_original_budget=reachable,
        endpoint_arrival_selected=selected,selected_velocity=chosen.tolist())
    return chosen,record


def recovery_yaw(decision,current,yaw,cache,turn_limit):
    observed_error=decision.get('image_yaw_error_rad')
    if observed_error is not None:
        error=float(observed_error);source='current_observed_fragment'
    else:
        delta=point(cache['last_visible_target_position_world'])[:2]-point(current)[:2]
        forward=np.array([math.sin(yaw),-math.cos(yaw)],np.float32)
        left=np.array([math.cos(yaw),math.sin(yaw)],np.float32)
        error=math.atan2(float(np.dot(delta,left)),float(np.dot(delta,forward)))
        source='frozen_last_visible_target'
    if not math.isfinite(error) or not math.isfinite(turn_limit) or turn_limit<=0:raise ValueError('Invalid recovery yaw')
    command=float(np.clip(MEMORY_CONTROL['image_yaw_gain']*error,-turn_limit,turn_limit))
    return command,dict(source=source,error_rad=error,raw_command_rps=command,turn_limit_rps=turn_limit)


def execute_memory_tick(owner,decision,*,now,dt,native,geometry,expected_npc_paths,project):
    current,rotation=owner._get_prim_pose(owner.follower_prim)
    current=point(current);rotation=point(rotation);yaw=float(rotation[2])
    if owner._benchmark_navigation_allowed or decision['allow_navigation']:
        raise RuntimeError('Memory execution requires a hidden-target visual gate')
    if owner.motion_type!='omnidirectional':raise RuntimeError('Memory supports only the reviewed omni oracle')
    memory=owner._benchmark_memory
    record=dict(state='preparing',completed=False,configuration=copy.deepcopy(MEMORY_CONTROL),
        current_position_world=current.tolist(),yaw_rad=yaw,control_world_time=float(now),control_dt=float(dt),
        strict_geometry_records=[],navmesh_geometry=geometry.configuration(),npc_predictions=[],progress_calls=[])
    # Keep partial evidence live even if a strict API throws before publication.
    decision['memory_recovery']=record
    def path(a,b):
        try:return geometry.path_is_valid(a,b)
        finally:record['strict_geometry_records'].append(geometry.last_path_diagnostic)
    try:
        proposal=memory.propose(now=now,dt=dt,current_position=current,loss_reason=decision['reason'],path_is_valid=path)
        record['proposal']=proposal
        if proposal['state']!='memory_candidate':
            record.update(state='search_only',completed=True,applied_position_world=current.tolist())
            return current,record
        target_path=str(getattr(owner,'target_skelroot_path','') or '')
        target_prim=getattr(owner,'target_prim',None)
        if (not target_path.startswith('/') or target_prim is None or not target_prim.IsValid()
                or str(target_prim.GetPath())!=target_path
                or native._should_consider_dynamic_obstacle(owner,target_path)
                or native._should_consider_dynamic_obstacle(owner,target_path+'/child')
                or native._should_consider_dynamic_obstacle(owner,target_path.rsplit('/',1)[0])):
            raise RuntimeError('Memory native target exclusion identity is invalid before NPC getters')
        if any(p==target_path or p.startswith(target_path+'/') or target_path.startswith(p+'/') for p in expected_npc_paths):
            raise RuntimeError('Expected NPC identities include the hidden target')
        record['target_exclusion_identity']=dict(target_skelroot_path=target_path,
            target_prim_path=str(target_prim.GetPath()),checked_before_native_obstacle_iteration=True,
            getter_boundary='native_manager_and_stage_filter_target_ancestors_and_descendants_before_pose_access')
        if ([float(owner.forward_velocity),float(owner.lateral_velocity),float(owner.turn_velocity)]!=MEMORY_CONTROL['native_body_limits']
                or [float(owner.max_linear_accel),float(owner.max_lateral_accel),float(owner.max_angular_accel)]!=MEMORY_CONTROL['native_acceleration_limits']):
            raise RuntimeError('Memory native motion limits differ from the pinned original controller')
        from oracle_occlusion import OracleOcclusionSelector
        npc_config=OracleOcclusionSelector().configuration()
        if (float(owner.orca_time_horizon)!=npc_config['stationary_hold_prediction_horizon_seconds']
                or float(owner.orca_clearance_margin)!=npc_config['stationary_hold_clearance_margin_m']):
            raise RuntimeError('Memory changed the native NPC prediction policy')
        raw_obstacles=[];obstacles=[]
        if not owner.dynamic_avoidance_enabled:raise RuntimeError('Memory requires the unchanged native NPC avoidance')
        # Calling the original iterator once preserves its target-exclusion rule.
        # Every subsequent native/final predicate consumes this same frozen list.
        for path_name,position,radius,velocity in native._iter_dynamic_obstacles(owner):
            position=np.asarray(vector(position),dtype=np.float32)
            velocity=np.asarray(vector(velocity),dtype=np.float32)
            if not math.isfinite(float(radius)) or radius<0:raise ValueError('Invalid native NPC radius')
            raw_obstacles.append((path_name,position.copy(),float(radius),velocity.copy()))
            obstacles.append(dict(path=path_name,pos=position,vel=velocity,
                                  radius=owner._orca_combined_radius(radius)))
        snapshot=stationary_hold_snapshot(expected_npc_paths,obstacles,current[:2],world_time=now,
            horizon=float(owner.orca_time_horizon),clearance_margin=float(owner.orca_clearance_margin))
        record['npc_snapshot']=snapshot
        record['native_robot_radii']=dict(my_radius_m=float(owner.my_radius),dynamic_avoidance_radius_m=float(owner.dynamic_avoidance_radius))
        record['native_obstacles']=[dict(path=p,position_xy=xy.tolist(),raw_radius_m=r,
            estimated_velocity_xy_mps=v.tolist()) for p,xy,r,v in raw_obstacles]
        def safe(velocity,stage='final_projection'):
            velocity=vector(velocity)
            margin,_,closing=native._orca_velocity_margin(owner,current[:2],velocity,obstacles)
            if not math.isfinite(float(margin)) or not isinstance(closing,(bool,np.bool_)):
                raise ValueError('Memory NPC prediction is unknown')
            allowed=bool(margin>=0. and not closing)
            record['npc_predictions'].append(dict(stage=stage,velocity_world_mps=velocity.tolist(),
                minimum_predicted_margin_m=float(margin),closing=bool(closing),safe=allowed))
            return allowed
        old={key:getattr(owner,key,None) for key in ('_current_nav_waypoint','cached_path','cached_waypoint_idx','_last_state')}
        selected=np.asarray(proposal['selected_waypoint_world'],dtype=np.float32)
        frozen=[np.asarray(current,dtype=np.float32),selected.copy()]
        # Projection and its progress preference see only this verified prefix.
        owner._current_nav_waypoint=selected.copy();owner.cached_path=frozen;owner.cached_waypoint_idx=1
        owner._last_state='NAV_OMNI'  # Preserve the original native A-B-A rejection condition.
        owner._benchmark_memory_native_context=dict(obstacles=raw_obstacles,record=record,
            selected_waypoint_world=selected.tolist(),source_generation=proposal['cache']['generation'])
        record['native_bound_path_world']=[p.tolist() for p in frozen]
        record['native_bound_waypoint_world']=selected.tolist()
        record['native_projection_state']='NAV_OMNI'
        record['native_bound_waypoint_index']=1
        try:
            requested=vector(proposal['requested_velocity_world_mps'])
            raw_body=owner._world_to_body_velocity(requested,yaw)
            previous=np.asarray(owner.prev_body_action,dtype=np.float32).copy()
            angular,yaw_record=recovery_yaw(decision,current,yaw,proposal['cache'],float(owner.turn_velocity))
            record['yaw_control']=yaw_record
            smooth=native._smooth_body_action(owner,[*raw_body,angular],dt)
            smoothed=owner._body_to_world_velocity(smooth[:2],yaw)
            speed_limit=min(MEMORY_CONTROL['maximum_speed_mps'],proposal['step_budget_m']/dt)
            preferred=bounded_velocity(smoothed,speed_limit)
            adjusted=vector(native._orca_adjust_world_velocity(owner,current,preferred,yaw,allow_lateral=True))
            capped,arrival=endpoint_limited_velocity(adjusted,proposal,current,dt)
            record['endpoint_arrival']=arrival
            cap_safe=safe(capped,'post_orca_cap')
            # Unsafe post-cap velocity is never applied. The stationary prediction
            # may itself be unsafe; this exits motion without adding a terminal.
            issued=capped if cap_safe else np.zeros(2)
            record['velocity_pipeline']=dict(previous_body_action=previous.tolist(),raw_body_velocity=raw_body.tolist(),
                smoothed_body_action=np.asarray(smooth,dtype=float).tolist(),smoothed_world_velocity=np.asarray(smoothed,dtype=float).tolist(),
                preferred_world_velocity=preferred.tolist(),native_orca_velocity=adjusted.tolist(),
                capped_velocity=capped.tolist(),capped_predicted_safe=cap_safe,issued_velocity=issued.tolist(),
                speed_limit_mps=speed_limit,native_acceleration_limits=[float(owner.max_linear_accel),
                    float(owner.max_lateral_accel),float(owner.max_angular_accel)],
                native_body_limits=[float(owner.forward_velocity),float(owner.lateral_velocity),float(owner.turn_velocity)])
            desired=current.copy();desired[:2]+=issued*dt
            projected,rejected,projection_record=project(native._project_motion_to_navmesh,owner,current,desired,issued,'omni')
            projected=point(projected);projected[2]=current[2]
            if not cap_safe and np.linalg.norm(projected[:2]-current[:2])>MEMORY_CONTROL['numerical_position_epsilon_m']:
                raise RuntimeError('Native projection moved despite an intentional NPC-unsafe hold')
            invalidated=not owner.cached_path or owner._current_nav_waypoint is None
            record['native_route_invalidated']=invalidated
            if invalidated:
                memory.stop('native_projection_invalidated_frozen_connector')
                if not rejected:raise RuntimeError('Native invalidated path without rejecting motion')
            if not isinstance(rejected,(bool,np.bool_)):raise ValueError('Unknown native projection result')
            record['native_projection']=dict(requested_position_world=desired.tolist(),native_position_world=projected.tolist(),
                rejected=bool(rejected),small_step_policy=projection_record)
            applied,final=memory.finalize(proposal,native_position=projected,native_rejected=rejected,
                npc_safe=safe,path_is_valid=path,endpoint_requested=bool(arrival['endpoint_arrival_selected'] and cap_safe))
            record.update(final=final,applied_position_world=applied.tolist(),
                state='memory_motion_applied' if not final['rejected_reasons'] else 'memory_stopped_search',completed=True,
                applied_yaw_rps=float(smooth[2]) if not final['rejected_reasons'] else float(decision['search_yaw_rps']))
            return applied,record
        finally:
            owner._benchmark_memory_native_context=None
            for key,value in old.items():setattr(owner,key,value)
    except Exception as error:
        record.update(state='runtime_memory_error',geometry_or_interface_error=type(error).__name__+': '+str(error))
        raise
