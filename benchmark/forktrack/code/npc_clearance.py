"""Geometry for NPC-only local detours; no simulator, sensor, or robot control.

NavMesh callbacks must return actual points and paths from the running scene.
The helper never invents a traversable segment, moves a prim, or edits a goal.
"""
from dataclasses import dataclass
from math import inf
import numpy as np


def _point(value):
    point = np.asarray(value, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError('Expected a finite XYZ point')
    return point


def snap_native_navmesh(navmesh, point, agent_radius=.5, diagnostics=None):
    """Query the pinned native API with explicit radius, retaining ground Z.

    Its second positional argument is an int32 area-indices array, not a search
    distance. Optional diagnostics distinguish an API error from no nav point.
    Horizontal snap bounds are enforced by the caller after this native query.
    """
    point = _point(point)
    radius = float(agent_radius)
    if not np.isfinite(radius) or radius < 0:
        raise ValueError('Invalid NavMesh agent radius')
    audit = dict(status='not_queried', query='query_closest_point',
                 argument='agent_radius keyword', agent_radius_m=radius,
                 requested_xyz=point.tolist(), error='', snapped_xyz=None,
                 horizontal_snap_m=None, ground_z_delta_m=None)
    result = None
    try:
        import carb
        if navmesh is None:
            audit['status'] = 'navmesh_unavailable'
        else:
            returned = navmesh.query_closest_point(
                carb.Float3(*map(float, point)), agent_radius=radius)
            if returned is None or returned[0] is None:
                audit['status'] = 'no_navmesh_point'
            else:
                result = _point(returned[0])
                audit.update(status='ok', snapped_xyz=result.tolist(),
                             horizontal_snap_m=float(np.linalg.norm(result[:2]-point[:2])),
                             ground_z_delta_m=float(result[2]-point[2]))
    except Exception as error:
        audit.update(status='api_error', error=type(error).__name__+': '+str(error))
        # Do not silently treat a binding error as a geometrically blocked path.
        if diagnostics is None:
            print('NAVMESH_SNAP_API_ERROR '+audit['error'], flush=True)
    snap_native_navmesh.last_diagnostics = audit
    if diagnostics is not None:
        diagnostics.update(audit)
    return result


def segment_distance_xy(point, start, end):
    """Ground-plane distance to a closed segment, including zero-length ones."""
    point, start, end = map(_point, (point, start, end))
    vector = end[:2] - start[:2]
    squared = float(vector @ vector)
    fraction = 0.0 if squared == 0 else np.clip((point[:2]-start[:2]) @ vector / squared, 0, 1)
    return float(np.linalg.norm(point[:2] - (start[:2] + fraction*vector)))


def path_clearance_xy(points, center):
    points = [_point(point) for point in points]
    if not points:
        return inf
    if len(points) == 1:
        return float(np.linalg.norm(points[0][:2] - _point(center)[:2]))
    return min(segment_distance_xy(center, a, b) for a, b in zip(points, points[1:]))


def closest_approach_xy(person, person_velocity, robot, robot_velocity, horizon):
    """Minimum constant-velocity center distance over a finite future window."""
    if horizon < 0:
        raise ValueError('Negative horizon')
    relative = _point(person)[:2] - _point(robot)[:2]
    velocity = _point(person_velocity)[:2] - _point(robot_velocity)[:2]
    squared = float(velocity @ velocity)
    time = 0.0 if squared == 0 else float(np.clip(-(relative @ velocity)/squared, 0, horizon))
    return float(np.linalg.norm(relative+velocity*time)), time


def remaining_path(current, points):
    """Trim the already passed prefix using its closest segment projection."""
    current = _point(current)
    points = [_point(point) for point in points]
    if not points:
        return [current]
    if len(points) == 1:
        return [current, points[0]]
    candidates = []
    for index, (start, end) in enumerate(zip(points, points[1:])):
        vector = end[:2]-start[:2]
        squared = float(vector @ vector)
        fraction = 0.0 if squared == 0 else float(np.clip((current[:2]-start[:2]) @ vector/squared, 0, 1))
        projection = start+(end-start)*fraction
        candidates.append((float(np.linalg.norm(current[:2]-projection[:2])), index, projection))
    _, index, projection = min(candidates, key=lambda candidate: candidate[0])
    return [current, projection, *points[index+1:]]


def prefix_path(points, length):
    """Clip a polyline to a local travel distance, preserving its corners."""
    if length < 0:
        raise ValueError('Negative prefix length')
    points = [_point(point) for point in points]
    if not points:
        return []
    result = [points[0]]
    remaining = float(length)
    for start, end in zip(points, points[1:]):
        distance = float(np.linalg.norm(end[:2]-start[:2]))
        if distance > remaining:
            if distance > 0:
                result.append(start+(end-start)*remaining/distance)
            break
        result.append(end)
        remaining -= distance
    return result


@dataclass
class Detour:
    points: list
    side: int
    minimum_clearance_m: float
    length_m: float


def propose_detour(current, original_path, robot, clearance, snap, plan,
                   max_snap_m=.20):
    """Try both sides of a robot disk using only callback-validated NavMesh paths.

    ``snap(point)`` returns an XYZ point or None; ``plan(start, end)`` returns
    the running scene's NavMesh polyline or None. The original XY goal is kept;
    returned navigation points retain the NavMesh's actual ground height.
    None means no checked detour, never permission to cross.
    A moving robot can invalidate this instantaneous plan; recheck each tick.
    """
    if clearance <= 0 or max_snap_m < 0:
        raise ValueError('Invalid detour margin')
    current, robot = map(_point, (current, robot))
    original = remaining_path(current, original_path)
    if len(original) < 2 or np.linalg.norm(current[:2]-robot[:2]) <= clearance:
        return None
    hazardous = [index for index, (start, end) in enumerate(zip(original, original[1:]))
                 if segment_distance_xy(robot, start, end) < clearance]
    if not hazardous:
        return None
    rejoin_index = hazardous[-1]+1
    while rejoin_index < len(original) and np.linalg.norm(original[rejoin_index][:2]-robot[:2]) < clearance*1.15:
        rejoin_index += 1
    if rejoin_index >= len(original):
        return None
    rejoin = original[rejoin_index]
    axis = rejoin[:2]-current[:2]
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        return None
    axis /= norm
    perpendicular = np.array([-axis[1], axis[0]])
    candidates = []
    for side in (-1, 1):
        for side_scale in (1.3, 1.7, 2.2):
            waypoints = []
            for along in (-1.3, 1.3):
                candidate = robot.copy()
                candidate[:2] += clearance*(along*axis+side*side_scale*perpendicular)
                candidate[2] = current[2]
                snapped = snap(candidate)
                if snapped is None:
                    break
                snapped = _point(snapped)
                if np.linalg.norm(snapped[:2]-candidate[:2]) > max_snap_m:
                    break
                waypoints.append(snapped)
            if len(waypoints) != 2:
                continue
            route = [current]
            valid = True
            for endpoint in (*waypoints, rejoin):
                part = plan(route[-1], endpoint)
                if part is None or len(part) == 0:
                    valid = False
                    break
                part = [_point(point) for point in part]
                if np.linalg.norm(part[0][:2]-route[-1][:2]) > max_snap_m or np.linalg.norm(part[-1][:2]-endpoint[:2]) > max_snap_m:
                    valid = False
                    break
                route.extend(part)
            if not valid:
                continue
            route.extend(original[rejoin_index+1:])
            minimum = path_clearance_xy(route, robot)
            if minimum < clearance-1e-6:
                continue
            length = sum(float(np.linalg.norm(end[:2]-start[:2])) for start, end in zip(route, route[1:]))
            candidates.append(Detour([point.tolist() for point in route], side, minimum, length))
    return min(candidates, key=lambda candidate: candidate.length_m) if candidates else None
