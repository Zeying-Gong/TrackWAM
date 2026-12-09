"""Route a visible target's blocked ground connection before native smoothing.

This pure private-oracle component has no simulator or target lookup. A visible
upper body is not evidence of a traversable straight ground segment. Native
ORCA, image yaw, acceleration limits and final strict projection remain later
stages. The caller supplies strict geometry and a robot-radius path planner.
"""
import copy
import math

import numpy as np


ROUTE_POLICY = 'visible_blocked_ground_segment_native_path_before_body_smoothing'
ROUTE_FOLLOW_CONTROL = dict(version=1, policy=ROUTE_POLICY, lookahead_m=.8, stop_distance_m=1.5,
                     endpoint_tolerance_m=.05, distance_gain_per_second=1.,
                     scope='private_oracle_only', unsupported_motion='retain_original',
                     visual_loss='zero_translation_no_geometry_or_target_access',
                     retreat='retain_original_no_route_queries',
                     unavailable_path='zero_translation_with_reason',
                     geometry_error='raise_with_record')
ROUTE_CONTROL = ROUTE_FOLLOW_CONTROL


class OracleRouteError(RuntimeError):
    def __init__(self, message, record):
        super().__init__(message)
        self.route_diagnostic = copy.deepcopy(record)


def _vector(value, size, label):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(label+' must be finite and have '+str(size)+' components')
    return result.copy()


def route_follow_command(body_cmd, *, current_position, target_position,
                         forward, left, forward_limit, lateral_limit,
                         allow_navigation, too_close, motion_type,
                         path_is_valid=None, plan_path=None,
                         lookahead_m=.8, stop_distance_m=1.5,
                         endpoint_tolerance_m=.05):
    """Return body command and reproducible routing evidence.

    ``path_is_valid(start,end)`` returns a strict Boolean for the complete
    segment. ``plan_path(start,end)`` returns native xyz points or None, using
    the actual robot radius; the caller retains native query evidence. API
    exceptions and malformed results raise with the partial route record.
    """
    record = dict(version=1, configuration=dict(ROUTE_CONTROL,
        lookahead_m=lookahead_m, stop_distance_m=stop_distance_m,
        endpoint_tolerance_m=endpoint_tolerance_m), inputs=None,
        original_body_command=None, output_body_command=None, state='initializing',
        queries=[], planner_called=False, native_path_points_world=None,
        route_points_world=None, path_length_m=None, remaining_after_stop_m=None,
        selected_waypoint_world=None, selected_lookahead_m=None,
        desired_world_velocity_mps=None, geometry_error=None)
    try:
        command = _vector(body_cmd, 3, 'body command')
        if type(allow_navigation) is not bool or type(too_close) is not bool:
            raise ValueError('Routing gates must be Boolean')
        record['original_body_command'] = command.tolist()
        record['inputs'] = dict(allow_navigation=allow_navigation, too_close=too_close,
                               motion_type=motion_type)

        def finish(state, translation=None):
            result = command.copy()
            if translation is not None:
                result[:2] = translation
            record.update(state=state, output_body_command=result.tolist())
            return result, record

        # Keep these branches before reading any current/target geometry.
        if not allow_navigation:
            return finish('visual_loss_no_queries', np.zeros(2))
        if too_close:
            return finish('retreat_retained_no_queries')
        if motion_type != 'omnidirectional':
            return finish('unsupported_motion_retained_no_queries')
        current = _vector(current_position, 3, 'current position')
        target = _vector(target_position, 3, 'observed target position')
        front = _vector(forward, 2, 'forward axis')
        side = _vector(left, 2, 'left axis')
        values = (forward_limit, lateral_limit, lookahead_m, stop_distance_m,
                  endpoint_tolerance_m)
        if (not all(math.isfinite(float(value)) and float(value)>0 for value in values)
                or abs(float(np.linalg.norm(front))-1.)>1e-5
                or abs(float(np.linalg.norm(side))-1.)>1e-5
                or abs(float(np.dot(front, side)))>1e-5):
            raise ValueError('Routing requires orthonormal axes and positive finite limits')
        if not callable(path_is_valid) or not callable(plan_path):
            raise ValueError('Routing geometry callbacks are unavailable')
        record['inputs'].update(current_position_world=current.tolist(),
            observed_target_position_world=target.tolist(), forward_world=front.tolist(),
            left_world=side.tolist(), forward_limit_mps=float(forward_limit),
            lateral_limit_mps=float(lateral_limit))

        def check(start, end, kind):
            query = dict(kind=kind, start_position_world=start.tolist(),
                         end_position_world=end.tolist(), valid=None)
            record['queries'].append(query)
            valid = path_is_valid(start.copy(), end.copy())
            if not isinstance(valid, (bool, np.bool_)):
                raise ValueError('Route segment returned unknown geometry')
            query['valid'] = bool(valid)
            return bool(valid)

        if check(current, target, 'direct_target'):
            return finish('direct_ground_segment_retained')
        record['planner_called'] = True
        returned = plan_path(current.copy(), target.copy())
        if returned is None:
            return finish('native_path_unavailable_stopped', np.zeros(2))
        points = [_vector(point, 3, 'native path point') for point in returned]
        record['native_path_points_world'] = [point.tolist() for point in points]
        if len(points)<2:
            return finish('native_path_empty_or_short_stopped', np.zeros(2))
        endpoint_errors = [float(np.linalg.norm(points[0][:2]-current[:2])),
                           float(np.linalg.norm(points[-1][:2]-target[:2]))]
        record['endpoint_xy_errors_m'] = endpoint_errors
        if any(error>endpoint_tolerance_m for error in endpoint_errors):
            return finish('native_path_endpoint_mismatch_stopped', np.zeros(2))

        # Include real-to-native endpoint connectors. Never treat a projection
        # close to the actor as proof that the connection is traversable.
        connected = [current, *points, target]
        for start, end in zip(connected, connected[1:]):
            if not check(start, end, 'route_segment'):
                return finish('native_path_segment_invalid_stopped', np.zeros(2))
        route = [current]
        for point in connected[1:]:
            if float(np.linalg.norm(point[:2]-route[-1][:2]))>1e-9:
                route.append(point)
        record['route_points_world'] = [point.tolist() for point in route]
        lengths = [float(np.linalg.norm(end[:2]-start[:2]))
                   for start, end in zip(route, route[1:])]
        total = float(sum(lengths))
        advance = max(0., total-stop_distance_m)
        record.update(path_length_m=total, remaining_after_stop_m=advance)
        if advance<=1e-9:
            return finish('route_standoff_reached_stopped', np.zeros(2))

        # Try the requested arc-length lookahead, then earlier corners. Every
        # shortcut is independently checked; never cut across a cabinet corner.
        desired_distance = min(float(lookahead_m), advance)
        candidates = []
        consumed = 0.
        for start, end, length in zip(route, route[1:], lengths):
            if consumed+length >= desired_distance:
                point = start+(end-start)*((desired_distance-consumed)/length)
                candidates.append((desired_distance, point))
                break
            consumed += length
            candidates.append((consumed, end))
        selected = None
        for along, point in reversed(candidates):
            point = point.copy()
            point[2] = current[2]
            if float(np.linalg.norm(point[:2]-current[:2]))<=1e-9:
                continue
            if check(current, point, 'lookahead_shortcut'):
                selected = (along, point)
                break
        if selected is None:
            return finish('no_verified_lookahead_stopped', np.zeros(2))
        along, point = selected
        direction = point[:2]-current[:2]
        direction /= float(np.linalg.norm(direction))
        speed = min(float(forward_limit), advance*ROUTE_CONTROL['distance_gain_per_second'])
        desired = direction*speed
        body = np.array([float(np.dot(desired, front)), float(np.dot(desired, side))])
        scale = min(1., float(forward_limit)/max(abs(body[0]), 1e-12),
                    float(lateral_limit)/max(abs(body[1]), 1e-12))
        body *= scale
        record.update(selected_waypoint_world=point.tolist(), selected_lookahead_m=along,
                      desired_world_velocity_mps=(desired*scale).tolist())
        return finish('blocked_ground_route_selected', body)
    except Exception as error:
        record.update(state='route_geometry_error', geometry_error=type(error).__name__+': '+str(error))
        raise OracleRouteError(record['geometry_error'], record) from error


def audit_route_record(record):
    """Replay all pure route choices; caller separately audits native geometry.

    This verifies recorded Boolean decisions, path endpoints, route length,
    shortcut queries and body command exactly. It cannot prove that a supplied
    geometry result was produced by the native simulator API.
    """
    if not isinstance(record, dict) or record.get('version')!=1:
        raise ValueError('Missing route record')
    inputs = record.get('inputs') or {}
    config = record.get('configuration') or {}
    queries = record.get('queries') or []
    index = 0
    plan_count = 0

    def path(start, end):
        nonlocal index
        if index>=len(queries):
            raise ValueError('Route replay requested unrecorded geometry')
        query = queries[index]
        index += 1
        if (not np.allclose(start, query['start_position_world'], rtol=0., atol=1e-10)
                or not np.allclose(end, query['end_position_world'], rtol=0., atol=1e-10)):
            raise ValueError('Route query coordinates differ')
        return query['valid']

    def plan(start, end):
        nonlocal plan_count
        plan_count += 1
        return record['native_path_points_world']

    result, recomputed = route_follow_command(record['original_body_command'],
        current_position=inputs.get('current_position_world'),
        target_position=inputs.get('observed_target_position_world'),
        forward=inputs.get('forward_world'), left=inputs.get('left_world'),
        forward_limit=inputs.get('forward_limit_mps'), lateral_limit=inputs.get('lateral_limit_mps'),
        allow_navigation=inputs['allow_navigation'], too_close=inputs['too_close'],
        motion_type=inputs['motion_type'], path_is_valid=path, plan_path=plan,
        lookahead_m=config.get('lookahead_m'), stop_distance_m=config.get('stop_distance_m'),
        endpoint_tolerance_m=config.get('endpoint_tolerance_m'))
    if (index!=len(queries) or plan_count!=int(bool(record.get('planner_called')))
            or any(record.get(key)!=value for key,value in recomputed.items())):
        raise ValueError('Route record differs from independent pure replay')
    return dict(passed=True, state=recomputed['state'], segment_queries=index,
                planner_calls=plan_count, output_body_command=result.tolist(),
                boundary='Pure decisions replayed; native geometry evidence requires separate audit')
