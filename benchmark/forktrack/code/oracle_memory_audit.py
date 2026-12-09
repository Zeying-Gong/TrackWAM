"""Replay bounded recovery using retained geometry, one NPC snapshot and history."""
import math
import numpy as np
from oracle_memory_recovery import FrozenRouteRecovery,MEMORY_CONTROL
from oracle_memory_runtime import bounded_velocity,recovery_yaw,endpoint_limited_velocity


def same(actual,expected,label,tolerance=2e-8):
    if isinstance(expected,dict):
        if not isinstance(actual,dict) or set(actual)!=set(expected):raise ValueError(label+' fields differ')
        for key in expected:same(actual[key],expected[key],label+'.'+key,tolerance)
    elif isinstance(expected,(list,tuple)):
        if not isinstance(actual,(list,tuple)) or len(actual)!=len(expected):raise ValueError(label+' length differs')
        for index,(a,e) in enumerate(zip(actual,expected)):same(a,e,label+'.'+str(index),tolerance)
    elif isinstance(expected,(float,int)) and not isinstance(expected,bool):
        if isinstance(actual,bool) or not isinstance(actual,(float,int)) or not math.isfinite(actual) or abs(actual-expected)>tolerance:
            raise ValueError(label+' value differs')
    elif actual!=expected:raise ValueError(label+' differs')


def audit_oracle_memory(rows,manifest):
    config=manifest.get('oracle_memory_control')
    if config is None:
        if any(d.get('memory_recovery') is not None or d.get('memory_capture') is not None
               for r in rows for d in r.get('oracle_visual_substeps',[])):
            raise ValueError('Disabled recovery produced memory control evidence')
        return None
    if config!=dict(MEMORY_CONTROL,enabled=True) or not manifest.get('oracle_occlusion_aware'):
        raise ValueError('Memory configuration differs from reviewed optional policy')
    from tracking_review_audit import _audit_strict_path_record,_npc_snapshot_predictor,_audit_native_small_step
    memory=FrozenRouteRecovery();last_geometry=None;previous_command=None;states={};captures=queries=0;max_travel=0.
    for row in rows[:-1]:
        previous_position=row['oracle_position_before_action']
        for decision in row['oracle_visual_substeps']:
            now=decision['applied_world_time'];dt=decision['applied_dt'];actual=decision['robot_position']
            if decision['allow_navigation']:
                if decision.get('memory_recovery') is not None:raise ValueError('Visible control also ran memory')
                route=decision['route_follow'];occlusion=decision['occlusion_avoidance']
                from oracle_visible_detour_audit import is_route_hold,audit_visible_detour
                route_hold=is_route_hold(decision)
                if route_hold:audit_visible_detour(decision,manifest)
                if not route_hold and (occlusion.get('geometry_error') or not occlusion.get('motion_projection',{}).get('applied_after_native_motion_projection')):
                    raise ValueError('Failed visible action seeded memory')
                expected=memory.capture(route,frame=decision['observation_frame'],
                    observation_time=decision['observation_world_time'],now=now,applied_position=actual)
                same(decision.get('memory_capture'),expected,'visible memory capture')
                captures+=int(expected['cache'] is not None)
                last_geometry=route['navmesh_geometry']
            else:
                if decision.get('memory_capture') is not None or decision.get('target_pose_queries')!=0:
                    raise ValueError('Hidden control renewed cache or queried target')
                record=decision.get('memory_recovery')
                if (not isinstance(record,dict) or record.get('configuration')!=MEMORY_CONTROL
                        or record.get('completed') is not True or record.get('publication_completed') is not True
                        or record.get('geometry_or_interface_error')):raise ValueError('Incomplete memory execution')
                same(record['control_world_time'],now,'memory time');same(record['control_dt'],dt,'memory dt')
                same(record['current_position_world'],previous_position,'memory current pose',2e-6)
                if last_geometry is not None and record['navmesh_geometry']!=last_geometry:
                    raise ValueError('Recovery changed visible NavMesh thresholds')
                raw=record['strict_geometry_records'];cursor=0
                def path(a,b):
                    nonlocal cursor,queries
                    if cursor>=len(raw):raise ValueError('Missing memory strict geometry record')
                    valid,count=_audit_strict_path_record(raw[cursor],a,b,record['navmesh_geometry'],'memory')
                    cursor+=1;queries+=count;return valid
                proposal=memory.propose(now=now,dt=dt,current_position=record['current_position_world'],
                    loss_reason=decision['reason'],path_is_valid=path)
                same(record['proposal'],proposal,'memory proposal')
                current=np.asarray(record['current_position_world'],dtype=float)
                if proposal['state']=='memory_candidate':
                    if row['following'] is not False:raise ValueError('Memory counted as valid following')
                    target_identity=manifest['character_skel_paths'][manifest['target']]
                    same(record['target_exclusion_identity'],dict(target_skelroot_path=target_identity,
                        target_prim_path=target_identity,checked_before_native_obstacle_iteration=True,
                        getter_boundary='native_manager_and_stage_filter_target_ancestors_and_descendants_before_pose_access'),
                        'hidden target exclusion')
                    snapshot=record['npc_snapshot'];oc=manifest['oracle_occlusion_control']
                    npc=dict(obstacle_count=len(snapshot['obstacles']))
                    predict=_npc_snapshot_predictor(snapshot,npc,oc,manifest,current,decision,snapshot['horizon_seconds'])
                    raw_npc=record['native_obstacles'];retained=snapshot['obstacles'];radii=record['native_robot_radii']
                    if radii['my_radius_m']!=record['navmesh_geometry']['agent_radius_m'] or len(raw_npc)!=len(retained):
                        raise ValueError('Memory native NPC geometry differs')
                    for native,obstacle in zip(raw_npc,retained):
                        same(native['path'],obstacle['path'],'NPC native identity')
                        same(native['position_xy'],obstacle['position_xy'],'NPC native position')
                        same(native['estimated_velocity_xy_mps'],obstacle['estimated_velocity_xy_mps'],'NPC native velocity')
                        combined=max(radii['my_radius_m'],radii['dynamic_avoidance_radius_m'])+max(native['raw_radius_m'],0)+snapshot['clearance_margin_setting_m']
                        same(combined,obstacle['combined_radius_m'],'NPC unchanged combined radius')
                    prediction_cursor=0
                    def safe(velocity,stage='final_projection'):
                        nonlocal prediction_cursor
                        if prediction_cursor>=len(record['npc_predictions']):raise ValueError('Missing memory NPC predicate')
                        raw_prediction=record['npc_predictions'][prediction_cursor];prediction_cursor+=1
                        margin,closing=predict(velocity);allowed=bool(margin>=0 and not closing)
                        expected=dict(stage=stage,velocity_world_mps=list(map(float,velocity)),
                            minimum_predicted_margin_m=margin,closing=closing,safe=allowed)
                        same(raw_prediction,expected,'same snapshot NPC predicate',1e-6)
                        return allowed
                    pipeline=record['velocity_pipeline'];yaw=record['yaw_rad']
                    if (pipeline['native_body_limits']!=MEMORY_CONTROL['native_body_limits']
                            or pipeline['native_acceleration_limits']!=MEMORY_CONTROL['native_acceleration_limits']):
                        raise ValueError('Memory native motion limits changed')
                    forward=np.array([math.sin(yaw),-math.cos(yaw)],np.float32)
                    left=np.array([math.cos(yaw),math.sin(yaw)],np.float32)
                    requested=np.asarray(proposal['requested_velocity_world_mps'],float)
                    body=np.array([np.dot(requested,forward),np.dot(requested,left)],np.float32)
                    same(pipeline['raw_body_velocity'],body.tolist(),'memory raw body')
                    prev=np.asarray(pipeline['previous_body_action'],np.float32)
                    if previous_command is not None:same(prev.tolist(),previous_command,'memory smoothing previous command',2e-6)
                    alpha=np.array([.45,.35,.5],np.float32)
                    angular,yaw_control=recovery_yaw(decision,current,yaw,proposal['cache'],pipeline['native_body_limits'][2])
                    same(record['yaw_control'],yaw_control,'memory observed yaw')
                    raw_action=np.array([*body,angular],np.float32)
                    smoothed=alpha*raw_action+(1-alpha)*prev
                    maximum_delta=np.array(pipeline['native_acceleration_limits'],np.float32)*dt
                    smoothed=prev+np.clip(smoothed-prev,-maximum_delta,maximum_delta)
                    limits=np.array(pipeline['native_body_limits'],np.float32)
                    smoothed=np.clip(smoothed,-limits,limits)
                    same(pipeline['smoothed_body_action'],smoothed.tolist(),'native memory smoothing',2e-6)
                    world=forward*smoothed[0]+left*smoothed[1]
                    same(pipeline['smoothed_world_velocity'],world.tolist(),'smoothed memory world',2e-6)
                    speed_limit=min(MEMORY_CONTROL['maximum_speed_mps'],proposal['step_budget_m']/dt)
                    same(pipeline['speed_limit_mps'],speed_limit,'memory speed limit')
                    preferred=bounded_velocity(world,speed_limit)
                    same(pipeline['preferred_world_velocity'],preferred.tolist(),'memory pre ORCA cap',2e-6)
                    capped,arrival=endpoint_limited_velocity(pipeline['native_orca_velocity'],proposal,current,dt)
                    same(record['endpoint_arrival'],arrival,'verified endpoint arrival')
                    same(pipeline['capped_velocity'],capped.tolist(),'memory post ORCA endpoint limit')
                    allowed=safe(capped,'post_orca_cap')
                    if pipeline['capped_predicted_safe'] is not allowed:raise ValueError('Memory cap bypassed NPC safety')
                    issued=capped if allowed else np.zeros(2)
                    same(pipeline['issued_velocity'],issued.tolist(),'safe issued velocity')
                    wanted=np.asarray(proposal['selected_waypoint_world'],np.float32)
                    connector=[np.asarray(current,np.float32).tolist(),wanted.tolist()]
                    same(record['native_bound_path_world'],connector,'native frozen connector')
                    same(record['native_bound_waypoint_world'],wanted.tolist(),'native frozen waypoint')
                    if record['native_bound_waypoint_index']!=1 or record['native_projection_state']!='NAV_OMNI':
                        raise ValueError('Native projection progress/cycle guard semantics changed')
                    for call in record['progress_calls']:
                        same(call['current_position_xy'],np.asarray(current[:2],np.float32).tolist(),'native memory progress origin')
                        same(call['preferred_velocity'],np.asarray(preferred,np.float32).tolist(),'native memory progress input',2e-6)
                        same(call['bound_waypoint_world'],wanted.tolist(),'native memory progress waypoint')
                        if call['source_generation']!=proposal['cache']['generation']:raise ValueError('Stale memory progress binding')
                        from oracle_route_progress import native_direction_from_snapshot
                        direction=native_direction_from_snapshot(dict(current_xy=call['current_position_xy'],
                            native_current_waypoint_world=wanted.tolist(),native_cached_path_world=connector,
                            native_cached_waypoint_index=1,preferred_world_velocity_mps=call['preferred_velocity']))
                        same(call['selected_direction'],None if direction is None else direction.tolist(),'native memory direction',2e-6)
                    projection=record['native_projection'];desired=current.copy();desired[:2]+=issued*dt
                    same(projection['requested_position_world'],desired.tolist(),'native requested memory pose')
                    _audit_native_small_step(projection['small_step_policy'],oc,current,desired)
                    if not allowed and np.linalg.norm(np.asarray(projection['native_position_world'],float)[:2]-current[:2])>MEMORY_CONTROL['numerical_position_epsilon_m']:
                        raise ValueError('Native projection moved despite an intentional NPC-unsafe hold')
                    if record['native_route_invalidated']:
                        if not projection['rejected']:raise ValueError('Invalidated native memory route accepted motion')
                        memory.stop('native_projection_invalidated_frozen_connector')
                    applied,final=memory.finalize(proposal,native_position=projection['native_position_world'],
                        native_rejected=projection['rejected'],npc_safe=safe,path_is_valid=path,
                        endpoint_requested=bool(arrival['endpoint_arrival_selected'] and allowed))
                    same(record['final'],final,'memory actual projection guard')
                    if prediction_cursor!=len(record['npc_predictions']):raise ValueError('Unused memory NPC predictions')
                    state='memory_motion_applied' if not final['rejected_reasons'] else 'memory_stopped_search'
                    max_travel=max(max_travel,memory.travel)
                    applied_yaw=float(smoothed[2]) if not final['rejected_reasons'] else decision['search_yaw_rps']
                    same(record['applied_yaw_rps'],applied_yaw,'memory applied yaw')
                else:
                    applied=current;state='search_only';applied_yaw=decision['search_yaw_rps']
                    if record.get('npc_snapshot') is not None or record.get('native_projection') is not None or record.get('progress_calls')!=[]:
                        raise ValueError('Search-only tick invoked motion helpers')
                if cursor!=len(raw):raise ValueError('Unused memory geometry records')
                if record['state']!=state:raise ValueError('Memory action state differs from replay')
                same(record['applied_position_world'],applied.tolist(),'applied memory pose')
                same(record['published_position_world'],applied.tolist(),'published memory pose',2e-6)
                same(actual,applied.tolist(),'retained actual memory pose',2e-6)
                yaw=record['yaw_rad'];forward=np.array([math.sin(yaw),-math.cos(yaw)],np.float32)
                left=np.array([math.cos(yaw),math.sin(yaw)],np.float32)
                velocity=(applied[:2]-current[:2])/dt
                body=np.array([np.dot(velocity,forward),np.dot(velocity,left)],np.float32)
                same(decision['command'],[*body.tolist(),applied_yaw],'memory actual command',2e-6)
                states[state]=states.get(state,0)+1
            previous_position=actual
            # Native SEARCH clears EMA in all axes before publishing search yaw.
            previous_command=([0.,0.,0.] if (not decision['allow_navigation']
                and decision['memory_recovery']['state']!='memory_motion_applied') or
                (decision.get('visible_detour') or {}).get('mode') in ('known_unavailable_hold','verified_route_standoff_hold') else decision['command'])
    return dict(passed=True,states=states,visible_captures=captures,strict_native_queries=queries,
                maximum_recovery_actual_travel_m=max_travel,hidden_target_queries=0,
                boundary='History-only target recovery, privileged existing NPC snapshots; no valid-following credit during memory')
