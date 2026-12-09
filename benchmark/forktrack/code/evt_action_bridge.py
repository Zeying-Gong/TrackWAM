"""Isolated action-semantic prototype, not wired to the benchmark runner.

Habitat local (forward +X, lateral -Z, yaw +Y) maps to the destination
forward/left/yaw convention. Caller must supply measured execution clocks.
No current benchmark limits are silently applied or altered here.
"""
import math

def validate_evt_response(response):
    if not isinstance(response, dict) or set(response) != {'velocity', 'target_pixel'}:
        raise ValueError('Expected normalized velocity and target_pixel only')
    action = response['velocity']
    # Validate and clip using the original EVT action contract, without the
    # unrelated legacy Sage m/s limits. Field meaning is explicit in CLI mode.
    checked = equivalent_body_velocity(action, scales=[15.,10.,6.28],
        evt_integration_dt=.025, destination_dt=.05)
    pixel = response['target_pixel']
    if pixel is not None and (not isinstance(pixel, (list, tuple)) or len(pixel)!=2 or
        any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in pixel)):
        raise ValueError('Invalid predicted target pixel')
    return checked['clipped_normalized_action'], pixel

def discrete_substep_velocity(action, *, scales, evt_integration_dt,
                              destination_dt, elapsed_before, substep_dt):
    """Preserve Habitat's one-step translation under Sage's yaw-first setter.

    Unconstrained motion only. The caller must stop/replan on a rejected
    navigation step, and must not apply an action for more than destination_dt.
    No teleport or navigation bypass is performed here.
    """
    base = equivalent_body_velocity(action, scales=scales,
        evt_integration_dt=evt_integration_dt, destination_dt=destination_dt)
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or
           not math.isfinite(x) for x in (elapsed_before, substep_dt)):
        raise ValueError('Finite substep times required')
    if elapsed_before < 0 or substep_dt <= 0 or elapsed_before + substep_dt > destination_dt + 1e-9:
        raise ValueError('Substep must lie within the single action interval')
    f, l, w = base['body_velocity']
    angle = w * (elapsed_before + substep_dt)
    # Native Sage rotates first. Undo that rotation for translation, so each
    # substep stays on Habitat's straight displacement from the initial yaw.
    return [math.cos(angle)*f + math.sin(angle)*l,
            -math.sin(angle)*f + math.cos(angle)*l, w]

def equivalent_body_velocity(action, *, scales, evt_integration_dt, destination_dt):
    if len(action)!=3 or len(scales)!=3:
        raise ValueError('Expected forward/lateral/yaw triplets')
    values=[*action,*scales,evt_integration_dt,destination_dt]
    if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in values):
        raise ValueError('Finite numeric values required')
    if min(*scales,evt_integration_dt,destination_dt)<=0:
        raise ValueError('Positive scales and integration intervals required')
    clipped=[min(1.,max(-1.,x)) for x in action]
    return dict(body_velocity=[u*s*evt_integration_dt/destination_dt for u,s in zip(clipped,scales)],
                clipped_normalized_action=clipped,
                boundary='Equivalent integrated body twist only; collisions, controller dynamics and actual pose must be verified in both simulators.')
