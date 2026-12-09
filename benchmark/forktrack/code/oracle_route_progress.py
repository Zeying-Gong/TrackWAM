"""Bind native ORCA's progress preference to this tick's verified detour.

Only the progress direction changes. NPC eligibility/margins, candidate scores,
LOS selection and actual motion projection remain their existing native stages.
"""
import copy
import math
import numpy as np


ROUTE_PROGRESS_CONTROL = dict(version=1,
    policy='current_visible_verified_detour_waypoint_for_native_orca_progress',
    scope='private_oracle_only',
    eligible_route_state='blocked_ground_route_selected',
    position_binding_tolerance_m=2e-6,
    direction_minimum_xy_m=1e-6,
    native_fallback='unchanged_native_progress_direction',
    lost_or_retreat='no_route_reuse',
    npc_safety_evaluation='unchanged',
    native_source_sha256='9aef78248b5643ad8856a2489630b478fd2d08930ee751cbbe3e1e997cd3aab8')


def _vector(value, size, label):
    result=np.asarray(value,dtype=float)
    if result.shape!=(size,) or not np.isfinite(result).all():
        raise ValueError('Invalid '+label)
    return result


def select_route_progress(native_direction, *, current_xy, preferred_world_velocity,
                          allow_navigation, too_close, motion_type,
                          route_diagnostic, control_world_time, observation_frame):
    """Use only a currently bound visible route; never query target geometry."""
    current=_vector(current_xy,2,'ORCA current XY')
    preferred=_vector(preferred_world_velocity,2,'ORCA preferred velocity')
    native=None if native_direction is None else np.asarray(native_direction).copy()
    if native is not None:
        _vector(native,2,'native progress direction')
    if native is not None and abs(float(np.linalg.norm(native))-1.)>1e-5:
        raise ValueError('Native progress direction is not unit length')
    if (type(allow_navigation) is not bool or type(too_close) is not bool
            or not math.isfinite(float(control_world_time))):
        raise ValueError('Invalid progress control state/time')
    record=dict(version=1,configuration=dict(ROUTE_PROGRESS_CONTROL),
        current_xy=current.tolist(),preferred_world_velocity_mps=preferred.tolist(),
        native_progress_direction=None if native is None else native.tolist(),
        chosen_progress_direction=None,allow_navigation=allow_navigation,too_close=too_close,
        motion_type=motion_type,control_world_time=float(control_world_time),
        observation_frame=observation_frame,route_state=None,route_token=None,
        selected_route_waypoint_world=None,route_current_position_world=None,
        state=None,modified=False)

    def finish(state,direction):
        selected=None if direction is None else np.asarray(direction).copy()
        record.update(state=state,chosen_progress_direction=None if selected is None else selected.tolist(),
            modified=(native is None)!=(selected is None) or (native is not None and selected is not None
                and float(np.linalg.norm(selected-native))>1e-7))
        return selected,record

    if not allow_navigation:
        return finish('visual_loss_native_no_route_read',native)
    if too_close:
        return finish('retreat_native_no_route_read',native)
    if motion_type!='omnidirectional':
        return finish('unsupported_motion_native_no_route_read',native)
    if route_diagnostic is None:
        return finish('missing_current_route_native',native)
    if not isinstance(route_diagnostic,dict):
        raise ValueError('Malformed current route diagnostic')
    record['route_state']=route_diagnostic.get('state')
    if record['route_state']!='blocked_ground_route_selected':
        return finish('not_selected_detour_native',native)
    token=route_diagnostic.get('route_token')
    record['route_token']=copy.deepcopy(token)
    if (not isinstance(token,dict) or token.get('control_world_time')!=control_world_time
            or token.get('observation_frame')!=observation_frame):
        return finish('stale_route_token_native',native)
    if type(token.get('generation')) is not int or token['generation']<1:
        raise ValueError('Invalid current route generation')
    route_current=_vector(route_diagnostic.get('inputs',{}).get('current_position_world'),3,'route current position')
    record['route_current_position_world']=route_current.tolist()
    if float(np.linalg.norm(route_current[:2]-current))>ROUTE_PROGRESS_CONTROL['position_binding_tolerance_m']:
        return finish('route_position_mismatch_native',native)
    waypoint=_vector(route_diagnostic.get('selected_waypoint_world'),3,'selected route waypoint')
    record['selected_route_waypoint_world']=waypoint.tolist()
    # Match native ORCA's actual float32 current/waypoint direction arithmetic.
    delta=np.asarray(waypoint[:2],dtype=np.float32)-np.asarray(current,dtype=np.float32)
    length=float(np.linalg.norm(delta))
    if length<=ROUTE_PROGRESS_CONTROL['direction_minimum_xy_m']:
        return finish('selected_waypoint_reached_native',native)
    return finish('current_verified_route_direction',delta/length)


def native_direction_from_snapshot(record):
    """Recompute the pinned native waypoint/cache/preferred priority."""
    current=np.asarray(record['current_xy'],dtype=np.float32)
    waypoint=record.get('native_current_waypoint_world')
    if waypoint is not None:
        # The pinned native method explicitly casts even a float64 waypoint to
        # float32 before applying its 1e-6 cutoff. Original dtype is diagnostic.
        delta=np.asarray(_vector(waypoint,3,'legacy native waypoint')[:2],dtype=np.float32)-current
        norm=float(np.linalg.norm(delta))
        if norm>1e-6:return delta/norm
    path=record.get('native_cached_path_world')
    if not isinstance(path,list):raise ValueError('Missing native cached path snapshot')
    points=[_vector(point,3,'native cached point') for point in path]
    index=record.get('native_cached_waypoint_index')
    if type(index) is not int:raise ValueError('Invalid native cached waypoint index')
    if len(points)>=2:
        selected=int(np.clip(index,0,len(points)-1))
        delta=np.asarray(points[selected][:2],dtype=np.float32)-current
        norm=float(np.linalg.norm(delta))
        if norm>1e-6:return delta/norm
    preferred=np.asarray(record['preferred_world_velocity_mps'],dtype=np.float32)
    norm=float(np.linalg.norm(preferred))
    return preferred/norm if norm>1e-6 else None


def audit_progress_record(record,route):
    if not isinstance(record,dict) or record.get('version')!=1:
        raise ValueError('Missing native ORCA progress record')
    native=native_direction_from_snapshot(record)
    recorded=record.get('native_progress_direction')
    if ((native is None)!=(recorded is None) or (native is not None
            and float(np.linalg.norm(native-_vector(recorded,2,'recorded native direction')))>2e-6)):
        raise ValueError('Native ORCA progress direction differs from retained legacy inputs')
    _,recomputed=select_route_progress(recorded,current_xy=record['current_xy'],
        preferred_world_velocity=record['preferred_world_velocity_mps'],
        allow_navigation=record['allow_navigation'],too_close=record['too_close'],
        motion_type=record['motion_type'],route_diagnostic=route,
        control_world_time=record['control_world_time'],observation_frame=record['observation_frame'])
    if any(record.get(key)!=value for key,value in recomputed.items()):
        raise ValueError('Native ORCA progress selection differs from same-tick route')
    return dict(passed=True,state=recomputed['state'],modified=recomputed['modified'])
