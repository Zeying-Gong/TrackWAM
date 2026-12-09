"""Optional bounded motion along a frozen, previously visible route.

No simulator imports, target handle, target lookup or future trajectory inputs.
The default remains disabled; these diagnostic parameters require review.
"""
import copy
import hashlib
import json
import math
import numpy as np

MEMORY_CONTROL=dict(version=2,enabled_by_default=False,parameters_review_status='pending',
    policy='bounded_frozen_visible_route_prefix_recovery',ttl_seconds=1.5,
    maximum_actual_travel_m=1.2,maximum_speed_mps=.8,lookahead_m=.4,
    local_step_budget='time_travel_standoff_and_distance_to_selected_waypoint',
    endpoint_arrival_policy='verified_endpoint_request_when_native_step_can_reach_then_same_npc_and_projection_guards',
    endpoint_native_reach_float32_ulps=4,yaw_policy='current_visible_fragment_else_frozen_last_visible_target',image_yaw_gain=4.,
    preserved_standoff_m=1.5,native_body_limits=[2.5,1.5,2.],native_acceleration_limits=[3.,3.,4.],numerical_position_epsilon_m=2e-6,
    eligible_loss_reasons=['no_pixels','insufficient_area'],
    target_pose_queries_during_loss=0,following_during_loss=False,
    npc_inputs='existing_privileged_npc_snapshot_target_excluded',
    visible_los='unchanged',hidden_los='not_relabelled_visible_no_fresh_target_los_queries',
    known_block='static_block_ends_memory_dynamic_block_searches_and_retries_within_original_ttl',
    geometry_error='raise_and_preserve_failure')


def point(value):
    result=np.asarray(value,dtype=float)
    if result.shape!=(3,) or not np.isfinite(result).all():raise ValueError('Invalid memory xyz')
    return result


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def lengths(points):
    return [float(np.linalg.norm(b[:2]-a[:2])) for a,b in zip(points,points[1:])]


def along(points,s):
    walked=0.
    for index,(a,b,length) in enumerate(zip(points,points[1:],lengths(points))):
        if s<=walked+length+1e-12:
            return a+(b-a)*max(0.,min(1.,(s-walked)/length)),index
        walked+=length
    return points[-1].copy(),len(points)-2


def prefix(points,budget):
    result=[points[0].copy()];walked=0.
    for a,b,length in zip(points,points[1:],lengths(points)):
        if walked+length>=budget:
            result.append(a+(b-a)*(max(0.,budget-walked)/length));break
        result.append(b.copy());walked+=length
    return result


class FrozenRouteRecovery:
    def __init__(self):
        self.cache=None;self.progress=0.;self.travel=0.;self.blocked=None;self.generation=0

    def capture(self,route,*,frame,observation_time,now,applied_position):
        # A visible frame replaces history even if its current route is unusable.
        self.cache=None;self.progress=0.;self.travel=0.;self.blocked=None
        result=dict(state='visible_no_recovery_cache',cache=None)
        if not isinstance(route,dict) or route.get('state') not in (
                'blocked_ground_route_selected','direct_ground_segment_retained'):
            return result
        inputs=route['inputs']
        if inputs.get('too_close') or inputs.get('allow_navigation') is not True:
            return result
        now=float(now);observation_time=float(observation_time)
        if not math.isfinite(now) or not math.isfinite(observation_time) or not 0<=now-observation_time<=.15+1e-6:
            raise ValueError('Memory source is not a fresh visible observation')
        actual=point(applied_position);target=point(inputs['observed_target_position_world'])
        source=([inputs['current_position_world'],inputs['observed_target_position_world']]
                if route['state']=='direct_ground_segment_retained' else route['route_points_world'])
        # Trim only the locally reachable prefix consumed by the visible action.
        # Global nearest-point matching could jump across a cabinet or loop.
        original=[point(inputs['current_position_world'])]
        for value in source[1:]:
            p=point(value)
            if float(np.linalg.norm(p[:2]-original[-1][:2]))>1e-9:original.append(p)
        local_limit=float(np.linalg.norm(actual[:2]-original[0][:2]))
        nearest=(float(np.linalg.norm(actual[:2]-original[0][:2])),0.)
        walked=0.
        for a,b,length in zip(original,original[1:],lengths(original)):
            high=min(length,local_limit-walked)
            if high<0:break
            direction=(b[:2]-a[:2])/length
            offset=float(np.clip(np.dot(actual[:2]-a[:2],direction),0.,high))
            candidate=(float(np.linalg.norm(actual[:2]-a[:2]-direction*offset)),walked+offset)
            if candidate<nearest:nearest=candidate
            walked+=length
        trim=nearest[1];values=[actual];walked=0.
        for p,length in zip(original[1:],lengths(original)):
            walked+=length
            if walked>trim+1e-9 and float(np.linalg.norm(p[:2]-values[-1][:2]))>1e-9:values.append(p)
        if len(values)<2:return result
        total=float(sum(lengths(values)));budget=total-MEMORY_CONTROL['preserved_standoff_m']
        if budget<=1e-8 or float(np.linalg.norm(actual[:2]-target[:2]))<MEMORY_CONTROL['preserved_standoff_m']:
            result['state']='visible_standoff_leaves_no_recovery_prefix';return result
        limited=prefix(values,budget)
        self.generation+=1
        self.cache=dict(generation=self.generation,source_frame=frame,source_observation_time=observation_time,
            source_control_time=now,source_route_token=copy.deepcopy(route.get('route_token')),
            source_route_sha256=digest(route),last_visible_target_position_world=target.tolist(),
            actual_origin_world=actual.tolist(),local_trim_m=trim,local_trim_limit_m=local_limit,
            source_control_position_world=original[0].tolist(),
            prefix_points_world=[p.tolist() for p in limited],
            prefix_length_m=budget,source_route_length_from_actual_pose_m=total)
        result.update(state='visible_frozen_prefix_captured',cache=copy.deepcopy(self.cache))
        return result

    def stop(self,reason):
        self.blocked=reason

    def propose(self,*,now,dt,current_position,loss_reason,path_is_valid):
        current=point(current_position);now=float(now);dt=float(dt)
        if not math.isfinite(now) or not math.isfinite(dt) or dt<=0:raise ValueError('Invalid memory clock')
        record=dict(state='search_only',cache=copy.deepcopy(self.cache),now=now,dt=dt,
            current_position_world=current.tolist(),loss_reason=loss_reason,
            progress_before_m=self.progress,travel_before_m=self.travel,blocked_before=self.blocked,
            age_seconds=None,step_budget_m=0.,pre_waypoint_step_budget_m=0.,waypoint_distance_m=None,
            selected_waypoint_world=None,selected_progress_m=None,
            requested_velocity_world_mps=[0.,0.],path_queries=[],reason=None)
        def done(reason):
            record['reason']=reason;return record
        if self.cache is None:return done('no_visible_route_history')
        if self.blocked is not None:return done('memory_already_blocked')
        if loss_reason not in MEMORY_CONTROL['eligible_loss_reasons']:
            self.stop('ineligible_observation_loss');return done(self.blocked)
        age=now-self.cache['source_observation_time'];record['age_seconds']=age
        if age<0:raise ValueError('Memory clock moved before source observation')
        remaining_time=MEMORY_CONTROL['ttl_seconds']-age
        remaining_travel=MEMORY_CONTROL['maximum_actual_travel_m']-self.travel
        remaining_route=self.cache['prefix_length_m']-self.progress
        budget=min(MEMORY_CONTROL['maximum_speed_mps']*dt,
                   MEMORY_CONTROL['maximum_speed_mps']*max(0.,remaining_time),remaining_travel,remaining_route)
        record['pre_waypoint_step_budget_m']=record['step_budget_m']=max(0.,budget)
        if budget<=1e-8:
            self.stop('time_travel_or_frozen_standoff_exhausted');return done(self.blocked)
        points=[point(p) for p in self.cache['prefix_points_world']]
        desired_s=min(self.cache['prefix_length_m'],self.progress+MEMORY_CONTROL['lookahead_m'])
        # Follow one frozen segment at a time. A shortcut across even a clear
        # corner needs a different cursor proof and is deliberately not used.
        walked=0.
        for length in lengths(points):
            walked+=length
            if walked>self.progress+1e-9:
                desired_s=min(desired_s,walked);break
        wanted,_=along(points,desired_s);candidates=[(desired_s,wanted)]
        candidates.sort(key=lambda item:item[0],reverse=True)
        for distance,waypoint in candidates:
            waypoint=waypoint.copy();waypoint[2]=current[2]
            delta=waypoint[:2]-current[:2];norm=float(np.linalg.norm(delta))
            if norm<=1e-8:continue
            valid=path_is_valid(current.copy(),waypoint.copy())
            if not isinstance(valid,(bool,np.bool_)):raise ValueError('Unknown memory path geometry')
            record['path_queries'].append(dict(start=current.tolist(),end=waypoint.tolist(),valid=bool(valid)))
            if not valid:continue
            # Native EMA/ORCA may retain more speed than the raw request.
            # Bind their final cap and actual-motion guard to this same endpoint.
            local_budget=min(budget,norm)
            record.update(state='memory_candidate',reason='verified_frozen_prefix',
                step_budget_m=local_budget,waypoint_distance_m=norm,
                selected_waypoint_world=waypoint.tolist(),selected_progress_m=distance,
                requested_velocity_world_mps=(delta/norm*local_budget/dt).tolist())
            return record
        self.stop('frozen_prefix_connection_blocked');return done(self.blocked)

    def finalize(self,proposal,*,native_position,native_rejected,npc_safe,path_is_valid,endpoint_requested=False):
        """Check final projected displacement; update distance only if applied."""
        current=point(proposal['current_position_world']);native=point(native_position)
        dt=proposal['dt'];eps=MEMORY_CONTROL['numerical_position_epsilon_m']
        record=dict(native_position_world=native.tolist(),native_rejected=bool(native_rejected),
            proposed_actual_step_m=float(np.linalg.norm(native[:2]-current[:2])),
            path_queries=[],npc_checks=[],rejected_reasons=[],applied_position_world=None,
            progress_after_m=self.progress,travel_after_m=self.travel,stationary_predicted_safe=None)
        def path(a,b):
            valid=path_is_valid(a.copy(),b.copy())
            if not isinstance(valid,(bool,np.bool_)):raise ValueError('Unknown final memory geometry')
            record['path_queries'].append(dict(start=a.tolist(),end=b.tolist(),valid=bool(valid)));return bool(valid)
        def npc(velocity):
            valid=npc_safe(np.asarray(velocity,dtype=float))
            if not isinstance(valid,(bool,np.bool_)):raise ValueError('Unknown memory NPC prediction')
            record['npc_checks'].append(dict(velocity_world_mps=list(map(float,velocity)),safe=bool(valid)));return bool(valid)
        if proposal['state']!='memory_candidate':raise ValueError('Projection without a memory candidate')
        native_valid=path(current,native)
        step=record['proposed_actual_step_m']
        velocity=(native[:2]-current[:2])/dt
        actual_npc_safe=npc(velocity)
        if native_rejected:record['rejected_reasons'].append('native_projection_rejected')
        if not native_valid:record['rejected_reasons'].append('actual_segment_invalid')
        if step>proposal['step_budget_m']+eps:record['rejected_reasons'].append('actual_step_exceeds_budget')
        if not actual_npc_safe:record['rejected_reasons'].append('actual_velocity_npc_unsafe')
        waypoint=point(proposal['selected_waypoint_world'])
        waypoint_delta=waypoint[:2]-current[:2]
        waypoint_norm=float(np.linalg.norm(waypoint_delta))
        if waypoint_norm<=1e-8:raise ValueError('Memory waypoint has no heading')
        if float(np.dot(native[:2]-current[:2],waypoint_delta/waypoint_norm)) < -eps:
            record['rejected_reasons'].append('actual_motion_away_from_prefix')
        target=point(self.cache['last_visible_target_position_world'])
        if float(np.linalg.norm(native[:2]-target[:2]))<MEMORY_CONTROL['preserved_standoff_m']-eps:
            record['rejected_reasons'].append('frozen_target_standoff_violated')
        points=[point(p) for p in self.cache['prefix_points_world']];nearest=None;walked=0.
        for a,b,length in zip(points,points[1:],lengths(points)):
            low=max(0.,self.progress-walked);high=min(length,proposal['selected_progress_m']-walked)
            if low<=high:
                direction=(b[:2]-a[:2])/length
                offset=float(np.clip(np.dot(native[:2]-a[:2],direction),low,high))
                location=a[:2]+direction*offset
                candidate=(float(np.linalg.norm(native[:2]-location)),walked+offset)
                if nearest is None or candidate<nearest:nearest=candidate
            walked+=length
        progress=self.progress if nearest is None else nearest[1]
        # A native float32 projection can land an existing numerical epsilon
        # before the verified endpoint. Credit only this local endpoint, still
        # subject to the unchanged actual-step progress bound below.
        endpoint_error=float(np.linalg.norm(native[:2]-waypoint[:2]))
        endpoint_reached=endpoint_error<=eps
        if endpoint_reached:progress=proposal['selected_progress_m']
        record.update(selected_endpoint_error_m=endpoint_error,
                      selected_endpoint_reached=endpoint_reached,endpoint_requested=bool(endpoint_requested))
        if endpoint_requested and not endpoint_reached:
            record['rejected_reasons'].append('projected_endpoint_not_reached')
        if not endpoint_requested and not endpoint_reached and progress>=proposal['selected_progress_m']:
            record['rejected_reasons'].append('actual_motion_passes_unreached_endpoint')
        if progress-self.progress>step+eps:record['rejected_reasons'].append('nonlocal_prefix_progress')
        if step<=1e-8:record['rejected_reasons'].append('no_projected_progress')
        if record['rejected_reasons']:
            if not path(current,current):raise ValueError('Memory stop is outside strict NavMesh')
            record['stationary_predicted_safe']=npc([0.,0.])
            retry=all(reason in ('actual_velocity_npc_unsafe','no_projected_progress','actual_motion_away_from_prefix',
                                'projected_endpoint_not_reached','actual_motion_passes_unreached_endpoint')
                      for reason in record['rejected_reasons'])
            record['retry_within_original_budget']=retry
            if not retry:self.stop('memory_motion_blocked')
            applied=current
        else:
            applied=native;self.progress=progress;self.travel+=step
        record.update(applied_position_world=applied.tolist(),progress_after_m=self.progress,
                      travel_after_m=self.travel,blocked_after=self.blocked)
        return applied,record
