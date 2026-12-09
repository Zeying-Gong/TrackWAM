"""Explicit known-infeasible motion contract; no new success or terminal rule.

The runner and retained-evidence audit both require complete candidate history,
strict stationary geometry, the same NPC snapshot and actual zero-XY readback.
Unknown queries and incomplete publication remain technical failures.
"""
import copy
import math
import numpy as np

POLICY='all_candidates_unscored_after_explicit_preferred_path_false_strict_stationary_no_new_terminal'


def audit_blocked_hold(decision,manifest):
    from tracking_review_audit import (_number,_vector,_count,_audit_strict_path_record,
        _audit_native_small_step,audit_post_projection_navmesh,
        _npc_snapshot_predictor,_audit_candidate_npc_constraints)
    d=decision.get('occlusion_avoidance');config=manifest.get('oracle_occlusion_control',{})
    if (decision.get('allow_navigation') is not True or not isinstance(d,dict)
            or d.get('state')!='known_blocked_hold' or d.get('geometry_error') is not None
            or config.get('known_blocked_hold_policy')!=POLICY
            or d.get('selected_id')!='blocked_hold'
            or d.get('private_oracle_only') is not True
            or d.get('applied_before_native_motion_projection') is not True
            or d.get('target_pose_source')!='fresh_observation_gated_privileged_pose_history'):
        raise ValueError('Blocked hold lacks the explicit visible-control contract')
    horizons=config['horizons_seconds'];offsets=config['body_ray_offsets_m']
    if (d.get('horizons_seconds')!=horizons or d.get('requested_horizons_seconds')!=horizons
            or d.get('control_step_horizon_seconds')!=horizons[0]
            or d.get('forecast_source')!='observed_past_constant_velocity'
            or d.get('max_target_speed_mps')!=config['max_target_speed_mps']
            or d.get('evaluated_horizons_seconds')!=[] or d.get('candidates_evaluated')!=0
            or d.get('baseline_los') is not None or d.get('selected_los') is not None
            or d.get('adaptive_horizon') is not False
            or d.get('adaptive_horizon_reason') is not None or d.get('adaptive_horizon_trigger') is not None
            or d.get('side_hysteresis_applied') is not False):
        raise ValueError('Blocked hold invented evaluated LOS or changed candidate configuration')
    current=_vector(d.get('current_position_world'),3,'blocked current position')
    target=_vector(d.get('observed_target_position_world'),3,'blocked observed target')
    eye=_vector(d.get('camera_eye_world'),3,'blocked current camera')
    offset=_vector(d.get('camera_offset_world'),3,'blocked camera offset')
    if math.dist(offset,[a-b for a,b in zip(eye,current)])>1e-6:
        raise ValueError('Blocked hold camera offset changed')
    history=d.get('history',{})
    velocity=_vector(d.get('target_velocity_used_mps'),3,'blocked observed target velocity')
    if (history.get('forecast_source')!='observed_past_constant_velocity'
            or not 1<=_count(history.get('observed_samples_used'),'blocked observed history')<=5
            or history.get('max_speed_mps')!=config['max_target_speed_mps']
            or math.hypot(*velocity[:2])>config['max_target_speed_mps']+1e-6 or abs(velocity[2])>1e-8):
        raise ValueError('Blocked hold lost observed-history provenance')
    for name in ('forward_world','left_world'):
        if abs(math.hypot(*_vector(d.get(name),2,name))-1)>1e-5:raise ValueError('Blocked body axis is not unit')
    if (abs(sum(a*b for a,b in zip(d['forward_world'],d['left_world'])))>1e-5
            or any(_number(d.get(k),'blocked body limit')<=0 for k in ('forward_limit_mps','lateral_limit_mps'))
            or type(d.get('too_close')) is not bool or type(d.get('allow_lateral')) is not bool):
        raise ValueError('Blocked hold body/retreat state differs')
    geometry=d.get('navmesh_geometry',{});radius=_number(geometry.get('agent_radius_m'),'blocked robot radius')
    snap=_number(geometry.get('max_navmesh_snap_m'),'blocked maximum snap')
    if (radius<=0 or snap<0 or geometry.get('query_mode')!='strict_direct_query_closest_point'
            or geometry.get('interior_sample_dtype')!='float32' or geometry.get('endpoint_snap_m')!=.05
            or geometry.get('sample_spacing_m')!=max(.08,min(.25,radius*.5))
            or geometry.get('interior_snap_limit_m')!=max(.04,min(snap*.35,radius*.5))):
        raise ValueError('Blocked hold changed strict geometry thresholds')
    records=d.get('candidate_geometry');by_id={}
    if not isinstance(records,list) or not records:raise ValueError('Blocked hold omitted ordinary candidate geometry')
    for record in records:
        if (record.get('id') in by_id or record.get('evaluated') is not False
                or record.get('used_horizons_seconds')!=[] or record.get('los') is not None
                or record.get('horizons')!=[dict(horizon_seconds=horizons[0],path_valid=False,body_ray_count=0,clear_body_rays=0)]):
            raise ValueError('Blocked hold needs explicit first-step infeasibility for each checked direction')
        by_id[record['id']]=record
    if records[0]['id']!='preferred':raise ValueError('Blocked hold did not first reject the native preferred path')
    hold=d.get('blocked_hold')
    if (not isinstance(hold,dict) or hold.get('reason')!='complete_candidate_set_has_no_feasible_motion'
            or hold.get('stationary_path_valid') is not True
            or type(hold.get('stationary_predicted_safe')) is not bool
            or hold.get('prediction_is_not_termination') is not True):
        raise ValueError('Blocked hold omitted its stationary contract')
    valid,stationary_queries=_audit_strict_path_record(hold.get('strict_stationary_path'),current,current,geometry,'blocked stationary')
    if not valid:raise ValueError('Blocked hold is outside strict NavMesh')
    npc=d.get('npc_constraint');predictions=npc.get('candidate_predictions') if isinstance(npc,dict) else None
    calls=d.get('calls')
    if (not isinstance(predictions,list) or not predictions or calls!=dict(path=len(records)+1,ray=0,admissible=len(predictions))):
        raise ValueError('Blocked hold callback evidence is incomplete')
    predict=_npc_snapshot_predictor(npc['snapshot'],npc,config,manifest,current,decision,config['stationary_hold_prediction_horizon_seconds'])
    before,bc=predict(d['preferred_velocity_world_mps']);after,closing=predict([0.,0.])
    predicted_safe=bool(after>=0. and not closing);last=predictions[-1]
    if (last.get('mode')!='blocked_stationary_diagnostic' or last.get('velocity_world_mps')!=[0.,0.]
            or abs(_number(last.get('minimum_predicted_margin_m'),'blocked stationary margin')-after)>1e-6
            or last.get('closing') is not closing or last.get('eligible') is not predicted_safe
            or hold['stationary_predicted_safe'] is not predicted_safe
            or abs(_number(npc.get('selected_margin_m'),'blocked selected margin')-after)>1e-6
            or npc.get('selected_closing') is not closing):
        raise ValueError('Blocked stationary prediction differs from the existing same-tick NPC snapshot')
    # Independently reconstruct all original candidates and their predicate
    # ordering. Its preferred output was known infeasible, before this hold.
    original=copy.deepcopy(d);original['selected_id']='preferred'
    original['selected_velocity_world_mps']=d['preferred_velocity_world_mps']
    original['calls']['admissible']-=1;original['calls']['path']-=1
    prior_npc=copy.deepcopy(npc);prior_npc['candidate_predictions']=predictions[:-1]
    prior_npc['selected_margin_m']=before;prior_npc['selected_closing']=bc
    _audit_candidate_npc_constraints(original,prior_npc,config,manifest,decision,by_id)
    expected_geometry=[check['id'] for check in d['candidate_admissibility']
        if check['status']=='checked' and check['eligible'] is True]
    if [record['id'] for record in records]!=expected_geometry:
        raise ValueError('Blocked hold has extra, omitted or reordered candidate geometry')
    if d.get('selected_velocity_world_mps')!=[0.,0.]:raise ValueError('Blocked hold selected motion')
    projection=d.get('motion_projection')
    if (not isinstance(projection,dict) or projection.get('applied_after_native_motion_projection') is not True
            or projection.get('mode') not in ('omni','diff') or projection.get('intentional_hold') is not True
            or any(type(projection.get(k)) is not bool for k in ('native_rejected','retreat_rejected','final_rejected'))):
        raise ValueError('Blocked hold lacks actual native projection proof')
    requested=_vector(projection.get('requested_position_world'),3,'blocked request')
    native=_vector(projection.get('native_position_world'),3,'blocked native result')
    applied=_vector(projection.get('applied_position_world'),3,'blocked applied result')
    actual=_vector(decision.get('robot_position'),3,'blocked actual publication')
    command=_vector(decision.get('command'),3,'blocked actual command')
    if (requested!=current or applied!=current or actual!=current or command[:2]!=[0.,0.]
            or abs(_number(decision.get('applied_dt'),'blocked control dt')-horizons[0])>1e-6):
        raise ValueError('Blocked hold actual publication is not stationary at this tick')
    _audit_native_small_step(projection.get('native_small_step_policy'),config,current,requested)
    geometric_rejection=audit_post_projection_navmesh(projection,current,native,applied,geometry)
    hold_rejected=native!=current
    if (projection.get('intentional_hold_rejected_native_motion') is not hold_rejected
            or projection['final_rejected'] is not bool(projection['native_rejected'] or projection['retreat_rejected'] or geometric_rejection or hold_rejected)):
        raise ValueError('Blocked hold bypassed actual native motion rejection')
    if d['too_close']:
        delta=np.asarray(target[:2])-current[:2];distance=float(np.linalg.norm(delta))
        native_delta=np.asarray(native[:2])-current[:2]
        approach=float(np.dot(native_delta,delta/distance)) if distance>1e-8 else 0.
        rejected=approach>1e-6 if distance>1e-8 else float(np.linalg.norm(native_delta))>1e-8
        if (projection['retreat_rejected'] is not rejected
                or abs(_number(projection.get('native_target_approach_m'),'blocked native approach')-approach)>2e-6
                or projection.get('applied_target_approach_m')!=0.):raise ValueError('Blocked hold changed actual retreat guard')
    elif (projection['retreat_rejected'] or projection.get('native_target_approach_m') is not None
            or projection.get('applied_target_approach_m') is not None):raise ValueError('Blocked hold invented retreat evidence')
    modified=math.hypot(*_vector(d.get('preferred_velocity_world_mps'),2,'blocked native preferred'))>1e-8
    if d.get('modified') is not modified:raise ValueError('Blocked modification count does not match zero-XY command')
    return dict(passed=True,modified=modified,stationary_predicted_safe=predicted_safe,
        stationary_native_queries=stationary_queries,geometry_rejected=geometric_rejection,
        projection_paths=projection['post_projection_navmesh']['calls']['path'],
        projection_queries=projection['post_projection_navmesh']['calls']['query'],
        projection_reused=projection['post_projection_navmesh']['applied_reused_native'])
