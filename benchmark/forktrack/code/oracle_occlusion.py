"""Short-horizon static visibility preference for the private GT oracle.

This module has no simulator/prim access. The caller supplies already observed
target data, the actual RGB camera eye and genuine geometry callbacks. It does
not change policy sensors, labels, collision roles, or native motion projection.
"""
import math

import numpy as np


ORACLE_OCCLUSION_CONTROL = dict(
    horizons_seconds=(.025,.2,.5),lateral_delta_mps=.35,
    minimum_visibility_gain=.15,side_hold_seconds=.6,max_target_speed_mps=3.,
    body_ray_offsets_m=((-.15,0.,1.1),(.15,0.,1.1),(0.,-.15,1.1),(0.,.15,1.1),(0.,0.,1.65)),
    forecast_source='observed_past_constant_velocity',
    adaptive_horizon_policy='preferred_later_path_failure_uses_all_verified_prefix_horizons',
    feasible_fallback_policy='preferred_first_path_false_then_first_feasible_alternative_locks_verified_window',
    candidate_direction_policy='native_body_sides_plus_target_tangents_with_interval_body_caps',
    wide_tangent_delta_mps=1.0,
    wide_feasible_fallback_policy='preferred_first_path_false_and_no_regular_candidate_scored',
    npc_admissibility_policy='preferred_first_path_false_then_absolute_clearance_for_existing_alternatives',
    stationary_hold_policy='nonretreat_preferred_first_path_false_no_scored_candidate_clear_stationary_npc_margin',
    stationary_hold_prediction_horizon_seconds=2.0,stationary_hold_clearance_margin_m=.1,
    known_blocked_hold_policy='all_candidates_unscored_after_explicit_preferred_path_false_strict_stationary_no_new_terminal',
    post_projection_geometry_policy='strict_actual_native_and_applied_segments',
    native_projection_small_step_policy='private_oracle_native_projection_zero_float32_xy_step_only',
    native_projection_source_sha256='9aef78248b5643ad8856a2489630b478fd2d08930ee751cbbe3e1e997cd3aab8',
    native_projection_method_sha256='da7add468fc1438a69fdcf51916fa52075ccdb03b206c4ca9da0b4a0af6bcffe',
    control_step_horizon_seconds=.025,
    scope='private_oracle_only',geometry_error_behavior='retain_native_preferred_and_record_error',
    retreat_rule='preserve_native_away_component')


def _vector(value, dimensions, label):
    result = np.asarray(value,dtype=float)
    if result.shape != (dimensions,) or not np.isfinite(result).all():
        raise ValueError(label+' must contain finite coordinates')
    return result.copy()


def _clamp_target_velocity(value, maximum):
    value = np.asarray(value,dtype=float)
    if value.shape == (2,):
        value = np.r_[value,0.]
    value = _vector(value,3,'observed target velocity')
    value[2] = 0.
    speed = float(np.linalg.norm(value[:2]))
    if speed>maximum:
        value *= maximum/speed
    return value,speed>maximum


def estimate_observed_target_velocity(position_history, sample_dt,
                                      max_speed_mps=ORACLE_OCCLUSION_CONTROL['max_target_speed_mps']):
    """Use up to five passed observed positions; never query unseen targets."""
    if not math.isfinite(sample_dt) or sample_dt<=0 or not math.isfinite(max_speed_mps) or max_speed_mps<=0:
        raise ValueError('Positive finite history dt and maximum speed required')
    values = [_vector(point,3,'observed history position') for point in position_history[-5:]]
    velocity = np.zeros(3) if len(values)<2 else (values[-1]-values[0])/((len(values)-1)*sample_dt)
    result,clamped = _clamp_target_velocity(velocity,max_speed_mps)
    return result,dict(observed_samples_used=len(values),max_speed_mps=max_speed_mps,
                       velocity_clamped=clamped,forecast_source='observed_past_constant_velocity')


class OracleOcclusionSelector:
    BODY_RAY_OFFSETS = np.array(ORACLE_OCCLUSION_CONTROL['body_ray_offsets_m'])
    BODY_RAY_OFFSETS.setflags(write=False)

    def __init__(self,horizons=ORACLE_OCCLUSION_CONTROL['horizons_seconds'],
                 lateral_delta_mps=ORACLE_OCCLUSION_CONTROL['lateral_delta_mps'],
                 minimum_visibility_gain=ORACLE_OCCLUSION_CONTROL['minimum_visibility_gain'],
                 side_hold_seconds=ORACLE_OCCLUSION_CONTROL['side_hold_seconds'],
                 wide_tangent_delta_mps=ORACLE_OCCLUSION_CONTROL['wide_tangent_delta_mps'],
                 max_target_speed_mps=ORACLE_OCCLUSION_CONTROL['max_target_speed_mps']):
        values = (*horizons,lateral_delta_mps,minimum_visibility_gain,side_hold_seconds,max_target_speed_mps,wide_tangent_delta_mps)
        if (not horizons or not all(math.isfinite(float(v)) for v in values)
                or any(v<=0 for v in horizons) or lateral_delta_mps<=0
                or wide_tangent_delta_mps<=lateral_delta_mps or any(b<=a for a,b in zip(horizons,horizons[1:]))
                or not 0<=minimum_visibility_gain<=1 or side_hold_seconds<0 or max_target_speed_mps<=0):
            raise ValueError('Invalid private oracle visibility selector settings')
        self.horizons = tuple(float(v) for v in horizons)
        self.lateral_delta_mps = float(lateral_delta_mps)
        self.minimum_visibility_gain = float(minimum_visibility_gain)
        self.side_hold_seconds = float(side_hold_seconds)
        self.max_target_speed_mps = float(max_target_speed_mps)
        self.wide_tangent_delta_mps = float(wide_tangent_delta_mps)
        self._side = None
        self._side_since = 0.
        self._modified_decisions = 0

    def configuration(self):
        """A serializable copy of actual instance settings, including overrides."""
        return dict(ORACLE_OCCLUSION_CONTROL,horizons_seconds=list(self.horizons),
            control_step_horizon_seconds=self.horizons[0],
            lateral_delta_mps=self.lateral_delta_mps,minimum_visibility_gain=self.minimum_visibility_gain,
            side_hold_seconds=self.side_hold_seconds,max_target_speed_mps=self.max_target_speed_mps,
            wide_tangent_delta_mps=self.wide_tangent_delta_mps,
            body_ray_offsets_m=self.BODY_RAY_OFFSETS.tolist())

    @staticmethod
    def _boolean(callback, arguments, kind, calls):
        calls[kind] += 1
        value = callback(*arguments)
        if not isinstance(value,(bool,np.bool_)):
            raise ValueError(kind+' callback must return Boolean, not an unknown geometry result')
        return bool(value)

    def select(self, preferred_velocity, *, current_position, camera_eye_world,
               target_position, target_velocity, forward, left,
               forward_limit, lateral_limit, now, allow_navigation,
               too_close=False, allow_lateral=True, path_is_valid=None,
               ray_blocked=None, admissible_velocity=None,
               stationary_hold_admissible=None, absolute_velocity_admissible=None,
               blocked_hold_admissible=None):
        """Select after native ORCA/retreat correction, before native projection.

        `path_is_valid(start,end)` checks the entire segment and small snap.
        `ray_blocked(eye,point)` checks static scene blockers, excluding robot
        and target self geometry. `admissible_velocity(v)` retains native NPC
        margin constraints. None/error is unknown, and preserves preferred.
        The visual-loss early return touches no target data or callbacks.
        """
        calls = dict(path=0,ray=0,admissible=0)
        diagnostic = dict(private_oracle_only=True,forecast_source='observed_past_constant_velocity',
            horizons_seconds=list(self.horizons),max_target_speed_mps=self.max_target_speed_mps,
            requested_horizons_seconds=list(self.horizons),evaluated_horizons_seconds=[],
            control_step_horizon_seconds=self.horizons[0],
            adaptive_horizon=False,adaptive_horizon_reason=None,adaptive_horizon_trigger=None,
            candidate_geometry=[],candidate_admissibility=[],
            calls=calls,selected_id='preferred',baseline_los=None,selected_los=None,
            candidate_count=0,candidates_evaluated=0,modified=False,
            modified_decision_count=self._modified_decisions,geometry_error=None,
            side_hysteresis_applied=False,stationary_hold_attempted=False)
        if not allow_navigation:
            diagnostic.update(state='visual_loss_no_queries',selected_id='stop')
            return np.zeros(2),diagnostic
        preferred = _vector(preferred_velocity,2,'post-native preferred velocity')
        position = _vector(current_position,3,'robot position')
        eye = _vector(camera_eye_world,3,'actual RGB camera eye')
        target = _vector(target_position,3,'observed target position')
        target_vel,clamped = _clamp_target_velocity(target_velocity,self.max_target_speed_mps)
        forward = _vector(forward,2,'forward axis'); left = _vector(left,2,'left axis')
        if (abs(np.linalg.norm(forward)-1)>1e-5 or abs(np.linalg.norm(left)-1)>1e-5
                or abs(float(np.dot(forward,left)))>1e-5
                or not all(math.isfinite(v) and v>0 for v in (forward_limit,lateral_limit))
                or not math.isfinite(now)):
            raise ValueError('Orthonormal body axes, positive limits and finite world time required')
        target_delta = target[:2]-position[:2]
        norm = float(np.linalg.norm(target_delta))
        direction = target_delta/norm if norm>1e-8 else np.zeros(2)
        native_approach = float(np.dot(preferred,direction))
        diagnostic.update(target_velocity_clamped=clamped,target_velocity_used_mps=target_vel.tolist(),
                          camera_offset_world=(eye-position).tolist())
        if too_close and (norm<=1e-8 or float(np.dot(preferred,direction))>1e-6):
            diagnostic.update(state='invalid_retreat_preferred_stopped',selected_id='stop')
            return np.zeros(2),diagnostic
        if not all(callable(fn) for fn in (path_is_valid,ray_blocked,admissible_velocity)):
            diagnostic.update(state='geometry_unavailable_preferred',geometry_error='Required geometry/admissibility callback unavailable')
            return preferred,diagnostic

        def cap(value):
            value = np.asarray(value,dtype=float)
            scale = min(1.,forward_limit/max(abs(float(np.dot(value,forward))),1e-12),
                        lateral_limit/max(abs(float(np.dot(value,left))),1e-12))
            return value*scale

        options = [('preferred',preferred.copy()),('slower',cap(.5*preferred)),('stop',np.zeros(2))]
        if allow_lateral:
            options.extend([('left',cap(preferred+self.lateral_delta_mps*left)),
                            ('right',cap(preferred-self.lateral_delta_mps*left))])
            if norm>1e-8:
                # A body-side adjustment can reduce the requested separation
                # from the target and is then ineligible during retreat. Add
                # true target-tangent adjustments with zero approach component.
                # Clip only the tangent coefficient: scaling the whole vector
                # would also scale the native away component.
                tangent=np.array([-direction[1],direction[0]])
                for prefix,maximum in (('tangent',self.lateral_delta_mps),('tangent_wide',self.wide_tangent_delta_mps)):
                    low,high=-maximum,maximum
                    for axis,limit in ((forward,forward_limit),(left,lateral_limit)):
                        base=float(np.dot(preferred,axis));slope=float(np.dot(tangent,axis))
                        if abs(slope)<1e-12:
                            if abs(base)>limit+1e-9:low,high=1.,0.;break
                        else:
                            bounds=sorted(((-limit-base)/slope,(limit-base)/slope))
                            low,high=max(low,bounds[0]),min(high,bounds[1])
                    if low<=0.<=high:
                        for name,coefficient in ((prefix+'_left',high),(prefix+'_right',low)):
                            velocity=preferred+coefficient*tangent
                            if (abs(coefficient)>1e-8 and
                                    all(np.linalg.norm(velocity-existing)>1e-8 for _,existing in options)):
                                options.append((name,velocity))
        # A stationary robot can have a smaller positive predicted clearance
        # than the moving native command without predicting a collision. Only
        # consider that separate fallback after every ordinary direction has
        # failed, and never replace an active retreat with a stationary robot.
        if callable(stationary_hold_admissible) and not too_close:
            options.append(('safe_hold',np.zeros(2)))
        diagnostic['candidate_count'] = len(options)
        diagnostic['candidate_admissibility']=[dict(id=name,velocity_world_mps=velocity.tolist(),
            status='not_reached',mode=None,eligible=None,callback_index=None)
            for name,velocity in options]
        evaluated = []
        common_horizons = self.horizons
        preferred_first_path_blocked = False
        wide_fallback_enabled = None
        try:
            for (name,velocity),check in zip(options,diagnostic['candidate_admissibility']):
                if name=='safe_hold':
                    if not preferred_first_path_blocked or evaluated:
                        check['status']='skipped_hold_trigger'
                        continue
                    diagnostic['stationary_hold_attempted']=True
                    check.update(status='checked',mode='stationary_absolute',callback_index=calls['admissible'])
                    eligible=self._boolean(stationary_hold_admissible,
                        (velocity.copy(),),'admissible',calls)
                    check['eligible']=eligible
                    if not eligible:
                        continue
                if name.startswith('tangent_wide_'):
                    if wide_fallback_enabled is None:
                        wide_fallback_enabled=preferred_first_path_blocked and not evaluated
                    if not wide_fallback_enabled:
                        check['status']='skipped_wide_trigger'
                        continue
                if too_close and float(np.dot(velocity,direction))>min(0.,native_approach)+1e-6:
                    check['status']='skipped_retreat'
                    continue
                if name!='safe_hold':
                    absolute=preferred_first_path_blocked and callable(absolute_velocity_admissible)
                    callback=absolute_velocity_admissible if absolute else admissible_velocity
                    check.update(status='checked',mode=('preferred_blocked_absolute' if absolute else 'native_relative'),
                        callback_index=calls['admissible'])
                    check['eligible']=self._boolean(callback,(velocity.copy(),),'admissible',calls)
                    if not check['eligible']:
                        continue
                geometry = dict(id=name,horizons=[],used_horizons_seconds=[],evaluated=False,los=None)
                diagnostic['candidate_geometry'].append(geometry)
                for index,horizon in enumerate(common_horizons):
                    future_position = position+np.r_[velocity*horizon,0.]
                    path_valid = self._boolean(path_is_valid,(position.copy(),future_position),'path',calls)
                    sample = dict(horizon_seconds=horizon,path_valid=path_valid,
                                  body_ray_count=0,clear_body_rays=0)
                    geometry['horizons'].append(sample)
                    if not path_valid:
                        # A straight constant-velocity forecast can leave the
                        # mesh at a bend even though the native next step and
                        # shorter forecasts are valid. Reuse every completed
                        # prefix window and compare candidates on that same set.
                        if name=='preferred' and index==0:
                            preferred_first_path_blocked = True
                        if index>0 and (name=='preferred' or
                                (preferred_first_path_blocked and not evaluated)):
                            common_horizons = self.horizons[:index]
                            diagnostic.update(adaptive_horizon=True,
                                adaptive_horizon_reason=('preferred_later_path_unreachable_after_verified_prefix'
                                    if name=='preferred' else 'first_feasible_alternative_later_path_unreachable_after_verified_prefix'),
                                adaptive_horizon_trigger=dict(candidate_id=name,
                                    failed_horizon_seconds=horizon,
                                    verified_horizons_seconds=list(common_horizons)))
                        break
                    # The future eye is only a translation of the actual sensor
                    # offset. No future target pose or changing camera height.
                    future_eye = eye+np.r_[velocity*horizon,0.]
                    forecast_target = target+target_vel*horizon
                    for offset in self.BODY_RAY_OFFSETS:
                        blocked = self._boolean(ray_blocked,(future_eye.copy(),forecast_target+offset),'ray',calls)
                        sample['body_ray_count'] += 1
                        sample['clear_body_rays'] += not blocked
                by_horizon = {sample['horizon_seconds']:sample for sample in geometry['horizons']}
                used = [by_horizon.get(horizon) for horizon in common_horizons]
                if any(sample is None or not sample['path_valid']
                       or sample['body_ray_count']!=len(self.BODY_RAY_OFFSETS) for sample in used):
                    continue
                los = sum(sample['clear_body_rays'] for sample in used)/(len(common_horizons)*len(self.BODY_RAY_OFFSETS))
                geometry.update(evaluated=True,used_horizons_seconds=list(common_horizons),los=los)
                diagnostic['evaluated_horizons_seconds'] = list(common_horizons)
                evaluated.append(dict(id=name,velocity=velocity,los=los,
                                      deviation=float(np.linalg.norm(velocity-preferred))))
                if name=='preferred':
                    diagnostic['baseline_los'] = los
                    if los>=1.-1e-12:
                        diagnostic.update(state='preferred_fully_clear',selected_los=los,candidates_evaluated=1)
                        return preferred,diagnostic
            diagnostic['candidates_evaluated'] = len(evaluated)
        except Exception as error:
            diagnostic.update(state='geometry_error_preferred',geometry_error=type(error).__name__+': '+str(error),
                              candidates_evaluated=len(evaluated))
            return preferred,diagnostic
        if not evaluated:
            if preferred_first_path_blocked and callable(blocked_hold_admissible):
                # No viable motion exists under the unchanged retreat/NPC
                # candidate rules. A known blocked action is not an API error.
                # Stopping does not claim predicted safety or invent a terminal.
                try:
                    stationary_valid=self._boolean(path_is_valid,(position.copy(),position.copy()),'path',calls)
                    if not stationary_valid:raise ValueError('Blocked hold current position is outside strict NavMesh')
                    predicted_safe=self._boolean(blocked_hold_admissible,(np.zeros(2),),'admissible',calls)
                except Exception as error:
                    diagnostic.update(state='geometry_error_preferred',geometry_error=type(error).__name__+': '+str(error))
                    return preferred,diagnostic
                modified=float(np.linalg.norm(preferred))>1e-8
                self._modified_decisions+=int(modified)
                diagnostic.update(state='known_blocked_hold',selected_id='blocked_hold',
                    selected_velocity_world_mps=[0.,0.],modified=modified,
                    modified_decision_count=self._modified_decisions,
                    blocked_hold=dict(reason='complete_candidate_set_has_no_feasible_motion',
                        stationary_path_valid=True,stationary_predicted_safe=predicted_safe,
                        prediction_is_not_termination=True))
                return np.zeros(2),diagnostic
            diagnostic.update(state='no_admissible_candidate_preferred')
            return preferred,diagnostic
        baseline = next((item for item in evaluated if item['id']=='preferred'),None)
        if baseline is None and not preferred_first_path_blocked:
            diagnostic.update(state='no_admissible_candidate_preferred')
            return preferred,diagnostic
        best = max(evaluated,key=lambda item:(item['los'],-item['deviation']))
        gain = None if baseline is None else best['los']-baseline['los']
        if baseline is not None and (best['id']=='preferred' or gain+1e-12<self.minimum_visibility_gain):
            best = baseline
        held = next((item for item in evaluated if item['id']==self._side),None)
        side_ids=('left','right','tangent_left','tangent_right','tangent_wide_left','tangent_wide_right')
        if (best['id'] in side_ids and self._side in side_ids
                and best['id']!=self._side and held is not None
                and (baseline is None or held['los']>=baseline['los']+self.minimum_visibility_gain-1e-12)
                and (now-self._side_since<self.side_hold_seconds
                     or best['los']-held['los']<self.minimum_visibility_gain-1e-12)):
            best = held
            diagnostic['side_hysteresis_applied'] = True
        if best['id'] in side_ids and best['id']!=self._side:
            self._side,self._side_since = best['id'],now
        modified = float(np.linalg.norm(best['velocity']-preferred))>1e-8
        if modified:
            self._modified_decisions += 1
        diagnostic.update(state=('feasible_velocity_selected' if baseline is None else
                                'visibility_velocity_selected' if modified else 'preferred_retained'),
                          selected_id=best['id'],selected_los=best['los'],modified=modified,
                          modified_decision_count=self._modified_decisions,
                          selected_velocity_world_mps=best['velocity'].tolist())
        return best['velocity'].copy(),diagnostic
