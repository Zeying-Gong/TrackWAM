"""Shared runtime and retained-evidence contract for visible detour mode."""
import copy
import math
import numpy as np
from oracle_visible_detour import VISIBLE_DETOUR_CONTROL,classify_probe


def is_route_hold(decision):
    return (decision.get('visible_detour') or {}).get('mode') in ('known_unavailable_hold','verified_route_standoff_hold')


def audit_visible_detour(decision,manifest,previous_position=None):
    from tracking_review_audit import audit_oracle_route,_audit_strict_path_record,_npc_snapshot_predictor
    from oracle_memory_audit import same
    config=manifest.get('oracle_visible_detour_control');record=decision.get('visible_detour')
    if config is None:
        if record is not None:raise ValueError('Unconfigured visible detour evidence')
        return None
    if config!=VISIBLE_DETOUR_CONTROL:raise ValueError('Visible detour configuration differs')
    if not decision['allow_navigation']:
        if record is not None:raise ValueError('Hidden target entered visible detour')
        return None
    if (not isinstance(record,dict) or record.get('configuration')!=config
            or record.get('completed') is not True or record.get('geometry_error') is not None):
        raise ValueError('Incomplete visible detour precheck/control')
    same(record['native_identity'],dict(configuration=config,ast_changes=dict(precheck=1,
        original_state_block_preserved=1,verified_detour_state_branch=1),original_method_unchanged=True),'native visible identity')
    same(record['control_world_time'],decision['applied_world_time'],'visible mode time')
    same(record['control_dt'],decision['applied_dt'],'visible mode dt')
    same(record['observation_frame'],decision['observation_frame'],'visible mode frame')
    probe=record['probe'];inputs=probe['inputs'];mode=classify_probe(probe)
    if mode!=record['mode']:raise ValueError('Visible mode differs from actual geometry')
    if probe['original_body_command']!=[0.,0.,0.]:raise ValueError('Precheck consumed a prior motion command')
    token=probe.get('route_token')
    if (not isinstance(token,dict) or token.get('control_world_time')!=decision['applied_world_time']
            or token.get('observation_frame')!=decision['observation_frame']):
        raise ValueError('Precheck route is not from this visible tick')
    current=record['current_position_world'];target=record['observed_target_position_world']
    same(inputs['current_position_world'],current,'precheck current')
    same(inputs['observed_target_position_world'],target,'precheck target')
    if previous_position is not None:same(current,np.asarray(previous_position,dtype=float).tolist(),'precheck previous publication',2e-6)
    same(record['euclidean_distance_m'],math.dist(current[:2],target[:2]),'Euclidean diagnostic')
    retreat=record['native_euclidean_retreat'];distance=record['euclidean_distance_m']
    from oracle_visual_gate import VISUAL_ORACLE_CONTROL
    same(retreat['too_close_distance_m'],VISUAL_ORACLE_CONTROL['too_close_distance_m'],'original too close threshold',1e-6)
    same(retreat['safe_min_m'],VISUAL_ORACLE_CONTROL['safe_distance_min_m'],'original safe min',1e-6)
    expected_hysteresis=retreat['too_close_distance_m']+max(.04,probe['navmesh_geometry']['agent_radius_m']*.15)
    same(retreat['hysteresis_exit_m'],expected_hysteresis,'original hysteresis')
    if type(retreat['target_closing']) is not bool:raise ValueError('Missing native closing predicate')
    closing_inputs=record['native_closing_inputs'];history=closing_inputs['target_history_world']
    if not 1<=len(history)<=2:raise ValueError('Missing native closing pose history')
    same(history[-1],target,'current visible closing observation')
    expected_closing=False
    if len(history)==2:
        previous=np.asarray(history[-2][:2],dtype=np.float32);latest=np.asarray(history[-1][:2],dtype=np.float32)
        toward=np.asarray(current[:2],dtype=np.float32)-latest;distance32=float(np.linalg.norm(toward))
        expected_closing=True if distance32<1e-6 else bool(float(np.dot(latest-previous,toward/distance32))>max(.005,float(closing_inputs['stuck_move_epsilon_m'])*.25))
    if retreat['target_closing'] is not expected_closing:raise ValueError('Native closing differs from visible history')
    expected_predicate=bool(distance<retreat['too_close_distance_m'] or retreat['target_closing'] and distance<retreat['safe_min_m'])
    expected_hysteresis=bool(record['prior_native_state']=='TOO_CLOSE' and distance<retreat['hysteresis_exit_m'])
    if retreat['predicate']!=expected_predicate or retreat['hysteresis']!=expected_hysteresis or retreat['would_retreat']!=bool(expected_predicate or expected_hysteresis):
        raise ValueError('Native Euclidean retreat decision differs')
    # Reuse the existing native endpoint/path evidence audit, with a synthetic
    # zero-command observation bound to this very same retained probe.
    occlusion=dict(too_close=False,navmesh_geometry=probe['navmesh_geometry'],
        current_position_world=current,observed_target_position_world=target,
        forward_world=inputs['forward_world'],left_world=inputs['left_world'],
        forward_limit_mps=inputs['forward_limit_mps'],lateral_limit_mps=inputs['lateral_limit_mps'])
    virtual=dict(allow_navigation=True,route_follow=probe,occlusion_avoidance=occlusion,applied_dt=decision['applied_dt'])
    audit_oracle_route([dict(oracle_visual_substeps=[virtual]),{}],dict(manifest,oracle_visible_detour_control=None))
    route=decision['route_follow']
    if mode=='verified_detour':
        if record['body_geometry_reused'] is not True or route.get('geometry_reused_from_visible_precheck') is not True:
            raise ValueError('Detour motion did not reuse its precheck')
        for key in ('inputs','queries','native_path_points_world','route_points_world','path_length_m',
            'remaining_after_stop_m','selected_waypoint_world','strict_geometry_records','native_route_queries','route_token'):
            same(route[key],probe[key],'reused detour '+key)
        expected_state='AT_GOAL' if probe['state']=='route_standoff_reached_stopped' else 'NAV_OMNI'
        waypoint=probe['selected_waypoint_world']
        same(record['native_state_selection'],dict(state=expected_state,tracking_distance_m=probe['path_length_m'],
            too_close_active=False,force_nav_for_detour=True,selected_waypoint_world=None if waypoint is None else np.asarray(waypoint,dtype=np.float32).astype(float).tolist()),'detour state')
        if decision['occlusion_avoidance']['too_close'] is not False:raise ValueError('Detour later reverted to Euclidean retreat')
    elif mode=='direct_original':
        if record['body_geometry_reused'] or record['native_state_selection'] is not None:raise ValueError('Direct native state was overridden')
    else:
        if (record['body_geometry_reused'] or record['native_state_selection'] is not None
                or decision.get('occlusion_avoidance') is not None or decision.get('route_progress_calls')!=[]
                or route!=probe or record.get('publication_completed') is not True):
            raise ValueError('Known unavailable hold invoked an unverified motion path')
        valid,_=_audit_strict_path_record(record['strict_stationary_path'],current,current,probe['navmesh_geometry'],'visible route hold')
        if not valid:raise ValueError('Visible route hold has no strict stationary point')
        npc=record['stationary_npc'];snapshot=npc['snapshot'];oc=manifest['oracle_occlusion_control']
        predict=_npc_snapshot_predictor(snapshot,npc,oc,manifest,current,decision,snapshot['horizon_seconds'])
        radii=record['native_robot_radii'];raw=record['native_obstacles']
        same(radii['my_radius_m'],probe['navmesh_geometry']['agent_radius_m'],'visible hold radius')
        if len(raw)!=len(snapshot['obstacles']):raise ValueError('Visible hold dropped native NPC data')
        for native,obstacle in zip(raw,snapshot['obstacles']):
            for key in ('path','position_xy','estimated_velocity_xy_mps'):same(native[key],obstacle[key],'visible hold NPC '+key)
            combined=max(radii['my_radius_m'],radii['dynamic_avoidance_radius_m'])+max(native['raw_radius_m'],0)+snapshot['clearance_margin_setting_m']
            same(combined,obstacle['combined_radius_m'],'visible hold combined radius')
        margin,closing=predict([0.,0.])
        same(npc['minimum_predicted_margin_m'],margin,'visible hold margin',1e-6)
        if npc['closing']!=closing or npc['predicted_safe']!=bool(margin>=0. and not closing) or npc.get('prediction_is_not_termination') is not True:
            raise ValueError('Visible hold safety diagnosis changed')
        same(record['published_position_world'],current,'visible hold published position',2e-6)
        same(decision['robot_position'],current,'visible hold actual position',2e-6)
        yaw=record['visible_yaw'];error=decision.get('image_yaw_error_rad')
        if error is None or not math.isfinite(float(error)):raise ValueError('Visible hold has no pixel yaw')
        same(yaw,dict(source='current_visible_mask_center',image_yaw_error_rad=float(error),
            gain=VISUAL_ORACLE_CONTROL['image_yaw_gain'],turn_limit_rps=2.,
            command_rps=float(np.clip(VISUAL_ORACLE_CONTROL['image_yaw_gain']*error,-2.,2.))),'visible hold yaw')
        expected=[0.,0.,yaw['command_rps']]
        same(record['published_command'],expected,'visible hold published command')
        # Native _publish_diagnostics declares these USD attributes as Float.
        # Check its exact binary32 round-trip separately from the double command;
        # do not broaden motion tolerances to accommodate storage precision.
        stored_expected=np.asarray(expected,dtype=np.float32).astype(float).tolist()
        same(decision['command'],stored_expected,'visible hold actual command',0.)
    return dict(passed=True,mode=mode,euclidean_retreat_bypassed=bool(mode=='verified_detour' and retreat['would_retreat']))


def audit_visible_detour_rows(rows,manifest):
    states={};bypassed=0
    for row in rows[:-1]:
        previous=row['oracle_position_before_action']
        for decision in row['oracle_visual_substeps']:
            result=audit_visible_detour(decision,manifest,previous)
            if result is not None:
                states[result['mode']]=states.get(result['mode'],0)+1;bypassed+=int(result['euclidean_retreat_bypassed'])
            previous=decision['robot_position']
    return dict(passed=True,states=states,verified_euclidean_retreat_bypasses=bypassed) if manifest.get('oracle_visible_detour_control') is not None else None
