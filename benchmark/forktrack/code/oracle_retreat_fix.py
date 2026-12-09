"""Optional correction to FLUX oracle retreat semantics.

The original TOO_CLOSE branch requests retreat, but its later ORCA adjustment
can return a velocity toward the target. This mixin keeps that adjustment and
removes the approaching component while TOO_CLOSE is active. When the original
preferred velocity requested retreat, its away component is also restored.
This does not guarantee separation from an incoming person or change the
robot's behaviour outside TOO_CLOSE.
"""
import math
import numpy as np


def prevent_target_approach(world_velocity, target_delta, forward, left,
                            forward_limit, lateral_limit, allow_lateral=True,
                            preferred_world_velocity=None):
    """Return a feasible world velocity with dot(v, target_delta) <= 0.

    A nonpositive *body-forward* velocity is insufficient: the target can be on
    either side or behind the robot. This condition removes robot-induced
    approach in world XY. It cannot cancel the pedestrian's own approach.
    """
    velocity = np.asarray(world_velocity, dtype=np.float64).copy()
    delta = np.asarray(target_delta, dtype=np.float64)
    forward = np.asarray(forward, dtype=np.float64)
    left = np.asarray(left, dtype=np.float64)
    preferred = (None if preferred_world_velocity is None
                 else np.asarray(preferred_world_velocity, dtype=np.float64))
    if any(q.shape != (2,) or not np.all(np.isfinite(q))
           for q in [velocity, delta, forward, left]):
        raise ValueError('World vectors must be finite two-dimensional values')
    if preferred is not None and (preferred.shape != (2,)
                                  or not np.all(np.isfinite(preferred))):
        raise ValueError('Preferred velocity must be a finite XY vector')
    if (not math.isfinite(forward_limit) or forward_limit <= 0
            or not math.isfinite(lateral_limit) or lateral_limit <= 0):
        raise ValueError('Positive finite speed limits are required')
    length = float(np.linalg.norm(delta))
    if length <= 1e-8:
        return np.zeros(2), dict(changed=bool(np.linalg.norm(velocity) > 1e-8),
                                reason='coincident_target', approach_before_mps=None,
                                approach_preferred_mps=None,
                                approach_after_mps=None, limit_scale=0.)
    direction = delta / length
    approach = float(np.dot(velocity, direction))
    preferred_approach = (None if preferred is None
                          else float(np.dot(preferred, direction)))
    if approach <= 0:
        return velocity, dict(changed=False, reason='already_not_approaching',
                              approach_before_mps=approach,
                              approach_preferred_mps=preferred_approach,
                              approach_after_mps=approach, limit_scale=1.)
    retreat_requested = preferred_approach is not None and preferred_approach < 0
    if not allow_lateral:
        # A differential robot cannot execute the lateral component of an
        # orthogonal projection. Preserve its original feasible retreat when
        # available, otherwise stopping preserves that motion space.
        result = (forward * float(np.dot(preferred, forward))
                  if retreat_requested else np.zeros(2))
        scale = min(1., forward_limit/max(float(np.linalg.norm(result)), 1e-12))
        result *= scale
    else:
        result = velocity - approach * direction
        if retreat_requested:
            # Keep ORCA's sideways escape, but do not replace requested retreat
            # with a stationary robot in the path of an incoming target.
            result += preferred_approach * direction
        # Uniform scaling preserves the non-approach constraint. Independently
        # clipping forward/lateral components could reintroduce approach.
        components = [abs(float(np.dot(result, axis))) for axis in [forward, left]]
        scale = min(1., forward_limit/max(components[0], 1e-12),
                    lateral_limit/max(components[1], 1e-12))
        result *= scale
        # Leave a tiny away component against float32 round-off at application.
        result -= direction * 1e-6
        components = [abs(float(np.dot(result, axis))) for axis in [forward, left]]
        result *= min(1., forward_limit/max(components[0], 1e-12),
                      lateral_limit/max(components[1], 1e-12))
    return result, dict(changed=True,
                        reason=('restored_requested_retreat' if retreat_requested
                                else 'removed_target_approach'),
                        approach_before_mps=approach,
                        approach_preferred_mps=preferred_approach,
                        approach_after_mps=float(np.dot(result, direction)),
                        limit_scale=scale)


class OracleRetreatGuardMixin:
    """Opt-in wrapper; put before original FollowerBehavior in the MRO.

    Importing this file does not enable the correction. Existing callers keep
    the original oracle until they explicitly compose this mixin into it.
    """
    def _orca_adjust_world_velocity(self, current_pos, preferred_world_vel, yaw,
                                    allow_lateral=True):
        adjusted = super()._orca_adjust_world_velocity(
            current_pos, preferred_world_vel, yaw, allow_lateral=allow_lateral)
        if getattr(self, '_last_state', None) != 'TOO_CLOSE':
            return adjusted
        target_pos, _ = self._get_prim_pose(self.target_prim)
        if target_pos is None:
            # Original on_update already checks poses; preserve behaviour if a
            # target is removed between that check and this optional hook.
            return adjusted
        forward, left = self._forward_left_vectors(yaw)
        result, diagnostics = prevent_target_approach(
            adjusted, np.asarray(target_pos[:2])-np.asarray(current_pos[:2]),
            forward, left, float(self.forward_velocity),
            float(self.lateral_velocity), allow_lateral=allow_lateral,
            preferred_world_velocity=preferred_world_vel)
        self._benchmark_retreat_guard_diagnostics = diagnostics
        if diagnostics['changed']:
            self._benchmark_retreat_guard_count = (
                getattr(self, '_benchmark_retreat_guard_count', 0) + 1)
        return np.asarray(result, dtype=np.float32)
