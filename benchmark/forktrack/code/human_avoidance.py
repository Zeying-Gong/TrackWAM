"""Enable continuous local avoidance between visible humans only.

People caches the global avoidance setting in each behavior/navigation instance.
Changing that setting around update_path does not enable existing instances.
The oracle shares the global position manager, so each human gets a filtered
view while the original manager and oracle's view remain intact.
"""
import math
import json
import hashlib
import dis
import numpy as np
from npc_clearance import closest_approach_xy, remaining_path, prefix_path

HORIZON_S = 2.
HUMAN_GAP_M = 1.2
MINIMUM_SIDE_M = .8
NAVIGATION_RADIUS_M = .25
COMMIT_LIMIT_S = 2.


class HumanOnlyPositionManager:
    """Delegate position data; restrict obstacle enumeration to episode humans."""

    def __init__(self, manager, allowed_skel_paths):
        self.manager = manager
        self.allowed_skel_paths = frozenset(map(str, allowed_skel_paths))

    def get_all_managed_characters(self):
        return [path for path in self.manager.get_all_managed_characters()
                if str(path) in self.allowed_skel_paths]

    def __getattr__(self, name):
        return getattr(self.manager, name)


def _path_signature(points):
    if points is None:
        return None
    return tuple(tuple(float(point[index]) for index in range(3))
                 for point in points)


def _xyz(point):
    value = np.asarray([float(point[i]) for i in range(3)], dtype=float)
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite human navigation point')
    return value


def _native_point(point):
    import carb
    return carb.Float3(*map(float, point))


def path_tangent_xy(remaining, fallback, lookahead=.5):
    """Stable forward direction after the closest projection, not its return link."""
    forward = prefix_path(remaining[1:], lookahead)
    vector = forward[-1][:2]-forward[0][:2] if len(forward) > 1 else np.zeros(2)
    if np.linalg.norm(vector) < .01:
        vector = np.asarray(fallback, dtype=float)
    return vector


def remove_consecutive_duplicates(points):
    """Remove zero-length neighbors only; keep every nonzero bend/segment."""
    result = []
    for point in points:
        point = _xyz(point)
        if not result or np.linalg.norm(point-result[-1]) > 1e-6:
            result.append(point)
    return result


def _project_on_island(navmesh, point, agent_radius=.5, island_id=-1):
    """Pinned API: tuple(point, found_island); radius is body size, not search."""
    returned = navmesh.query_closest_point(_native_point(point),
        agent_radius=float(agent_radius), search_island_id=int(island_id))
    if returned is None or returned[0] is None:
        return None, -1
    return _xyz(returned[0]), int(returned[1])


def _native_plan(navmesh, start, goal, agent_radius=.5, diagnostics=None, island_id=-1):
    """Validate native paths against native endpoint projections, not raw roots."""
    audit = dict(status='not_queried', reason='', start_projection_xy_m=-1.,
                 goal_projection_xy_m=-1., agent_radius_m=float(agent_radius),
                 start_island_id=-1, goal_island_id=-1, query_island_id=int(island_id))

    def finish(reason, points=None):
        audit.update(status='ok' if points is not None else 'rejected', reason=reason)
        if diagnostics is not None:
            diagnostics.update(audit)
        return points

    if navmesh is None:
        return finish('plan_navmesh_unavailable')
    projected = []
    for role, point in (('start', start), ('goal', goal)):
        snapped, found_island = _project_on_island(navmesh, point, agent_radius,
            island_id if not projected else audit['start_island_id'])
        if snapped is None:
            return finish('plan_'+role+'_projection_unavailable')
        audit[role+'_island_id'] = found_island
        if island_id >= 0 and found_island != island_id:
            return finish('plan_projection_outside_requested_island')
        if projected and found_island != audit['start_island_id']:
            return finish('plan_projection_island_mismatch')
        audit[role+'_projection_xy_m'] = float(np.linalg.norm(snapped[:2]-point[:2]))
        projected.append(snapped)
    planned = navmesh.query_shortest_path(_native_point(projected[0]), _native_point(projected[1]),
                                        agent_radius=agent_radius)
    if planned is None:
        return finish('plan_no_shortest_path')
    points = [_xyz(point) for point in planned.get_points()]
    if not points:
        return finish('plan_empty_shortest_path')
    if (np.linalg.norm(points[0][:2]-projected[0][:2]) > .05
            or np.linalg.norm(points[-1][:2]-projected[1][:2]) > .05):
        return finish('plan_endpoint_differs_from_native_projection')
    return finish('native_projected_endpoints', points)


def route_predicted_clearance(points, speed, obstacles, horizon=HORIZON_S):
    """Continuous minimum separation over each polyline segment's travel time."""
    if speed <= 0 or horizon < 0:
        raise ValueError('Invalid prediction speed/window')
    points = [_xyz(point) for point in points]
    if not points:
        return math.inf
    elapsed, minimum = 0., math.inf
    for start, end in zip(points, points[1:]):
        length = float(np.linalg.norm(end[:2]-start[:2]))
        if length < 1e-8:
            continue
        duration = min(length/speed, horizon-elapsed)
        if duration <= 0:
            break
        velocity = np.zeros(3)
        velocity[:2] = (end[:2]-start[:2])*speed/length
        for _name, position, other_velocity in obstacles:
            distance, _ = closest_approach_xy(start, velocity,
                position+other_velocity*elapsed, other_velocity, duration)
            minimum = min(minimum, distance)
        elapsed += duration
        if elapsed >= horizon-1e-8:
            break
    if elapsed < horizon:
        final = points[-1]
        for _name, position, velocity in obstacles:
            distance, _ = closest_approach_xy(final, np.zeros(3),
                position+velocity*elapsed, velocity, horizon-elapsed)
            minimum = min(minimum, distance)
    return minimum


class ContinuousHumanNavigation:
    """Replace only instance update_path; keep native commands and NavMesh paths."""

    def __init__(self, behavior, navigation_manager):
        self.behavior, self.nav = behavior, navigation_manager
        self.delta_time = 0.
        self.elapsed, self.last_attempt = 0., -math.inf
        self.motion_clock = 0.
        self.preferred_side, self.owned_waypoint = -1, None
        self.histories = {}
        self.accepted_at, self.accepted_origin, self.accepted_axis = -math.inf, None, None
        self.accepted_waypoint = None
        self.accepted_points, self.accepted_command = None, None
        self.accepted_goal_signature = None
        self.owner_rebind_count, self.graph_sync_count = 0, 0
        self.rejection_counts = {}
        self.diagnostic = dict(native_replans=0, last_update_replanned=False,
            predicted_gap_m=-1., closest_time_s=-1., collider='',
            wait=False, no_valid_routes=0, side=-1,
            candidate_attempts=0, candidate_rejections=0,
            rejection_counts_json='{}', last_rejection='',
            start_projection_max_xy_m=0., goal_projection_max_xy_m=0.,
            waypoint_projection_max_xy_m=0., last_projection_xy_m=-1.,
            origin_island_id=-1, last_plan_start_island_id=-1,
            last_plan_goal_island_id=-1, local_rejoin_candidates=0,
            rejoin_distance_m=-1., nav_agent_radius_m=NAVIGATION_RADIUS_M,
            nav_baked_min_radius_m=-1., nav_baked_max_radius_m=-1.,
            source_suffix_preserved=True,
            raw_candidate_xyz_json='[]', accepted_waypoint_xyz_json='[]',
            accepted_route_xyz_json='[]', obstacle_velocity_json='{}',
            root_velocity_xyz_json='[]', observed_short_velocity_json='{}',
            actual_lateral_offset_m=0., realized_lateral_offset_m=0.,
            route_hold_seconds=0., prediction_horizon_s=HORIZON_S,
            path_heading_xy_json='[]', configured_native_radius=.5,
            effective_navigation_radius=NAVIGATION_RADIUS_M,
            commit_active=False, commit_state='inactive', commit_elapsed_s=0.,
            waypoint_distance_m=-1., side_shift_completed=False,
            state='continuous_configured', reason='not_updated')

    def _radius(self):
        # The benchmark's simple .5m collision distance is the sum of two .25m
        # disks. This local wall-planning radius does not alter the registry's
        # original .5 radius or the interpersonal planning buffer.
        return NAVIGATION_RADIUS_M

    def _configured_radius(self):
        try:
            radius = float(self.nav.character_manager.get_character_radius(self.nav.character_name))
        except (KeyError, AttributeError, TypeError):
            radius = .5
        return radius if math.isfinite(radius) and radius > 0. else .5

    def _reject(self, reason):
        self.rejection_counts[reason] = self.rejection_counts.get(reason, 0)+1
        self.diagnostic['candidate_rejections'] += 1
        self.diagnostic['last_rejection'] = reason
        self.diagnostic['rejection_counts_json'] = json.dumps(self.rejection_counts, sort_keys=True)

    def _projection_audit(self, audit):
        for role in ('start', 'goal'):
            value = audit.get(role+'_projection_xy_m', -1.)
            if value >= 0:
                key = role+'_projection_max_xy_m'
                self.diagnostic[key] = max(self.diagnostic[key], value)
                self.diagnostic['last_projection_xy_m'] = value
        self.diagnostic['last_plan_start_island_id'] = audit.get('start_island_id', -1)
        self.diagnostic['last_plan_goal_island_id'] = audit.get('goal_island_id', -1)

    def _short_velocities(self):
        """Recent root displacements over actual physics time, without clip factors."""
        try:
            from isaacsim.core.api import World
            clock = float(World.instance().current_time)
        except (ImportError, AttributeError):
            clock = self.elapsed
        self.motion_clock = clock
        manager, result = self.nav.character_manager, {}
        for path in manager.get_all_managed_characters():
            raw = manager.get_character_current_pos(path)
            if raw is None:
                continue
            position = _xyz(raw)
            history = self.histories.setdefault(str(path), [])
            if history and clock <= history[-1][0]+1e-9:
                continue
            if history and clock-history[-1][0] > .15:
                history.clear()
            history.append((clock, position))
            del history[:-3]
            if len(history) >= 2:
                span = history[-1][0]-history[-2][0]
                velocity = (history[-1][1]-history[-2][1])/span
                if np.linalg.norm(velocity[:2]) <= 6.:
                    result[str(path)] = velocity
        self.diagnostic['observed_short_velocity_json'] = json.dumps(
            {path:velocity.tolist() for path,velocity in result.items()}, sort_keys=True)
        return result

    def _obstacles(self, short_velocities=None):
        manager = self.nav.character_manager
        result = []
        for path in manager.get_all_managed_characters():
            if str(path) == str(self.nav.character_name):
                continue
            try:
                raw_position = manager.get_character_current_pos(path)
            except KeyError:
                continue
            if raw_position is None:
                continue
            position = _xyz(raw_position)
            try:
                raw_future = manager.get_character_future_pos(path)
            except KeyError:
                raw_future = None
            velocity = np.zeros(3) if raw_future is None else _xyz(raw_future)-position
            observed = (short_velocities or {}).get(str(path))
            if observed is not None and np.linalg.norm(observed[:2]) > np.linalg.norm(velocity[:2]):
                velocity = observed
            result.append((str(path), position, velocity))
        self.diagnostic['obstacle_velocity_json'] = json.dumps(
            {name:velocity.tolist() for name,_position,velocity in result}, sort_keys=True)
        return result

    def _route(self, current, waypoint, rejoin, island_id):
        route = [current]
        for endpoint in (waypoint, rejoin):
            audit = {}
            part = _native_plan(self.nav.navmesh, route[-1], endpoint,
                agent_radius=self._radius(), diagnostics=audit, island_id=island_id)
            self._projection_audit(audit)
            if part is None:
                self._reject(audit['reason'])
                return None
            # Include the actual root and its native projected start, without
            # moving the actor. The rest is the native mesh polyline.
            route.extend(part)
        return route

    def _rejoins(self, remaining, island_id):
        """Sample local points on the existing route, keeping its far suffix."""
        candidates = []
        for distance in (2., 1.5, 1., .6):
            travelled = 0.
            for index, (start, end) in enumerate(zip(remaining, remaining[1:])):
                length = float(np.linalg.norm(end[:2]-start[:2]))
                if length < 1e-8:
                    continue
                if travelled+length >= distance:
                    fraction = (distance-travelled)/length
                    authored_point = start+(end-start)*fraction
                    projected, found_island = _project_on_island(
                        self.nav.navmesh, authored_point, self._radius(), island_id)
                    if projected is not None and found_island == island_id:
                        snap = float(np.linalg.norm(projected[:2]-authored_point[:2]))
                        self.diagnostic['last_projection_xy_m'] = snap
                        if snap <= .6:
                            candidates.append((projected, remaining[index+1:], distance))
                        else:
                            self._reject('rejoin_projection_too_far')
                    else:
                        self._reject('rejoin_projection_unavailable_or_wrong_island')
                    break
                travelled += length
        return candidates

    def _wait(self, reason):
        self.diagnostic.update(wait=True, state='short_wait', reason=reason)
        command = getattr(self.behavior, 'current_command', None)
        if command is not None:
            command.actual_walk_speed = command.desired_walk_speed = 0.
        character = getattr(self.behavior, 'character', None)
        if character is not None:
            character.set_variable('Walk', 0.)
            character.set_variable('Action', 'None')
        # Native Command.walk blends after update_path returns. The caller must
        # reapply this requested zero Walk after its super().on_update completes.

    def update_path(self):
        diag, nav = self.diagnostic, self.nav
        diag['last_update_replanned'] = False
        if self.delta_time <= 0:
            return
        self.elapsed += self.delta_time
        nav.update_target_path_progress()
        if nav.destination_reached() or not nav.dynamic_avoidance_enabled:
            diag.update(wait=False, state='priority_or_destination', reason='native_progress_only')
            return
        raw_position = self.behavior.get_current_position()
        if raw_position is None:
            diag.update(wait=False, state='waiting_for_position', reason='native_position_not_ready')
            return
        position = _xyz(raw_position)
        manager = nav.character_manager
        try:
            raw_future = manager.get_character_future_pos(nav.character_name)
            velocity = np.zeros(3) if raw_future is None else _xyz(raw_future)-position
        except KeyError:
            velocity = np.zeros(3)
        short_velocities = self._short_velocities()
        observed = short_velocities.get(str(nav.character_name))
        if observed is not None and np.linalg.norm(observed[:2]) > np.linalg.norm(velocity[:2]):
            velocity = observed
        diag['root_velocity_xyz_json'] = json.dumps(velocity.tolist())
        obstacles = self._obstacles(short_velocities)
        if self.accepted_origin is not None:
            displacement = position[:2]-self.accepted_origin[:2]
            diag['realized_lateral_offset_m'] = float(self.preferred_side*(displacement @ self.accepted_axis))
            diag['side_shift_completed'] = diag['realized_lateral_offset_m'] >= MINIMUM_SIDE_M
        if self.accepted_waypoint is not None:
            duration = max(0., self.motion_clock-self.accepted_at)
            waypoint_distance = float(np.linalg.norm(position[:2]-self.accepted_waypoint[:2]))
            diag.update(commit_elapsed_s=duration, waypoint_distance_m=waypoint_distance)
            if waypoint_distance > .2 and duration < COMMIT_LIMIT_S:
                # Execute this validated route through the actual animation's
                # turn/translation response. Constant-velocity CPA is not used
                # to stop the person midway inside the oncoming target lane.
                diag.update(wait=False, commit_active=True, commit_state='executing',
                            state='committed_detour', reason='waypoint_execution_commit')
                return
            diag.update(commit_active=False,
                commit_state='waypoint_reached' if waypoint_distance <= .2 else 'timed_out')
            self.accepted_waypoint = None
        hazards = []
        for name, other_pos, other_vel in obstacles:
            distance, when = closest_approach_xy(position, velocity, other_pos, other_vel, HORIZON_S)
            if distance < HUMAN_GAP_M:
                hazards.append((when, distance, name))
        if not hazards:
            diag.update(wait=False, state='clear', reason='continuous_gap_clear',
                        collider='', predicted_gap_m=-1., closest_time_s=-1.)
            return
        when, distance, name = min(hazards)
        diag.update(predicted_gap_m=float(distance), closest_time_s=float(when), collider=name)
        diag['route_hold_seconds'] = 0.
        if self.motion_clock-self.last_attempt < .2:
            if diag['wait']:
                self._wait('retry_cooldown')
            return
        self.last_attempt = self.motion_clock
        if nav.navmesh is None or not nav.navmesh_enabled:
            diag['no_valid_routes'] += 1
            self._wait('navmesh_unavailable')
            return
        radius = self._radius()
        diag['nav_agent_radius_m'] = radius
        diag['configured_native_radius'] = self._configured_radius()
        diag['effective_navigation_radius'] = radius
        for key, method in (('nav_baked_min_radius_m', 'get_agent_min_radius'),
                            ('nav_baked_max_radius_m', 'get_agent_max_radius')):
            getter = getattr(nav.navmesh, method, None)
            if callable(getter):
                diag[key] = float(getter())
        projected_current, island_id = _project_on_island(nav.navmesh, position, radius)
        diag['origin_island_id'] = island_id
        if projected_current is None:
            self._reject('origin_projection_unavailable')
            self._wait('origin_projection_unavailable')
            return
        goals = [_xyz(point) for point in nav.path_targets]
        if not goals:
            self._wait('no_original_goal')
            return
        remaining = remaining_path(position, nav.get_path_points() or goals)
        rejoins = self._rejoins(remaining, island_id)
        diag['local_rejoin_candidates'] = len(rejoins)
        if not rejoins:
            diag['no_valid_routes'] += 1
            self._wait('no_local_same_island_rejoin')
            return
        # The current->closest-projection link can point sideways. Use the
        # actual path tangent after that projection to define lateral movement.
        direction = path_tangent_xy(remaining, goals[0][:2]-position[:2])
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            self._wait('zero_route_direction')
            return
        direction /= norm
        diag['path_heading_xy_json'] = json.dumps(direction.tolist())
        lateral = np.array([-direction[1], direction[0]])
        # Check expected walking speed and the observed slower speed: turning
        # transitions cannot silently turn a safe fast plan into a slow collision.
        speeds = (max(float(np.linalg.norm(velocity[:2])), .5), 2.5)
        for side in (self.preferred_side, -self.preferred_side):
            for offset in (.9, 1.2, 1.5, 1.8):
                for along in (1.2, .9, .6, .3, 0., -.3):
                    diag['candidate_attempts'] += 1
                    candidate = position.copy()
                    candidate[:2] += side*offset*lateral+along*direction
                    diag['raw_candidate_xyz_json'] = json.dumps(candidate.tolist())
                    snapped, found_island = _project_on_island(nav.navmesh, candidate, radius, island_id)
                    if snapped is None or found_island != island_id:
                        self._reject('waypoint_projection_unavailable_or_wrong_island')
                        continue
                    waypoint = _xyz(snapped)
                    snap_distance = float(np.linalg.norm(waypoint[:2]-candidate[:2]))
                    diag['waypoint_projection_max_xy_m'] = max(diag['waypoint_projection_max_xy_m'], snap_distance)
                    diag['last_projection_xy_m'] = snap_distance
                    if snap_distance > .6:
                        self._reject('waypoint_projection_too_far')
                        continue
                    actual_lateral = float(side*((waypoint[:2]-position[:2]) @ lateral))
                    if actual_lateral < MINIMUM_SIDE_M:
                        self._reject('projected_waypoint_lateral_offset_too_small')
                        continue
                    for rejoin, suffix, rejoin_distance in rejoins:
                        route = self._route(position, waypoint, rejoin, island_id)
                        if route is None:
                            continue
                        combined = [*route, *suffix]
                        if any(route_predicted_clearance(combined, speed, obstacles) < HUMAN_GAP_M-1e-6 for speed in speeds):
                            self._reject('predicted_route_gap_below_clearance')
                            continue
                        # These points already came from radius-.25 native
                        # queries. Do not requery via generate_path, whose
                        # hard-coded .5 radius would invalidate this plan.
                        points = remove_consecutive_duplicates(combined)
                        native_points = [_native_point(point) for point in points]
                        nav.set_path_points(native_points)
                        self.accepted_points = native_points
                        self.accepted_command = getattr(self.behavior, 'current_command', None)
                        self.accepted_goal_signature = tuple(map(float, goals[-1]))
                        self.preferred_side = side
                        self.accepted_at = self.motion_clock
                        self.accepted_origin, self.accepted_axis = position.copy(), lateral.copy()
                        self.accepted_waypoint = waypoint.copy()
                        diag['native_replans'] += 1
                        diag.update(last_update_replanned=True, wait=False, side=side,
                            rejoin_distance_m=rejoin_distance,
                            accepted_waypoint_xyz_json=json.dumps(waypoint.tolist()),
                            accepted_route_xyz_json=json.dumps([_xyz(point).tolist() for point in points]),
                            actual_lateral_offset_m=actual_lateral,
                            realized_lateral_offset_m=0.,
                            commit_active=True, commit_state='executing', commit_elapsed_s=0.,
                            waypoint_distance_m=float(np.linalg.norm(position[:2]-waypoint[:2])),
                            side_shift_completed=False,
                            state='detour', reason='local_same_island_navmesh_route')
                        return
        diag['no_valid_routes'] += 1
        self._wait('no_valid_continuous_navmesh_route')


def configure_human_only_avoidance(behavior, allowed_skel_paths, target_name, delta_time=0.):
    """Call each tick; newly initialized/replaced navigation instances rebind.

    All visible humans publish positions, including the priority target. Only
    non-target humans run native dynamic avoidance. This does not add robot
    avoidance, mutate the shared registry, replace command goals, or skip Idle.
    """
    allowed = frozenset(map(str, allowed_skel_paths))
    behavior.avoidanceOn = True
    navigation_manager = getattr(behavior, 'navigation_manager', None)
    diagnostic = dict(enabled=False, publish=True, visible_humans=0,
                      allowed_humans=len(allowed), excluded_hidden=0,
                      native_replans=0, last_update_replanned=False,
                      state='waiting_for_navigation')
    if navigation_manager is None:
        behavior._sage_human_avoidance_wait = False
        return diagnostic

    position_manager = navigation_manager.character_manager
    if not isinstance(position_manager, HumanOnlyPositionManager):
        position_manager = HumanOnlyPositionManager(position_manager, allowed)
        navigation_manager.character_manager = position_manager
    else:
        position_manager.allowed_skel_paths = allowed

    is_target = str(getattr(behavior, 'character_name', '')) == str(target_name)
    navigation_manager.dynamic_avoidance_enabled = not is_target
    guard = getattr(navigation_manager, '_sage_continuous_human_navigation', None)
    if guard is None:
        guard = ContinuousHumanNavigation(behavior, navigation_manager)
        navigation_manager._sage_continuous_human_navigation = guard
        navigation_manager.update_path = guard.update_path
    elif guard.behavior is not behavior:
        guard.behavior = behavior
        guard.owner_rebind_count += 1
    delta_time = float(delta_time)
    if not math.isfinite(delta_time):
        raise ValueError('Nonfinite human navigation delta')
    guard.delta_time = max(0., delta_time)
    audit = guard.diagnostic
    command = getattr(behavior, 'current_command', None)
    get_command_name = getattr(command, 'get_command_name', None)
    if command is None or (callable(get_command_name) and get_command_name() != 'GoTo'):
        # Idle/destination transitions may not invoke navigation update_path.
        # Release a prior movement wait without touching the native command.
        audit['wait'] = False
        audit['commit_active'] = False
    registered = list(position_manager.manager.get_all_managed_characters())
    visible = sum(str(path) in allowed for path in registered)
    diagnostic.update(enabled=not is_target, visible_humans=visible,
                      excluded_hidden=len(registered)-visible,
                      native_replans=audit['native_replans'],
                      last_update_replanned=audit['last_update_replanned'],
                      state='priority_target' if is_target else audit['state'])
    diagnostic.update({key: audit[key] for key in ('predicted_gap_m', 'closest_time_s', 'collider',
                       'wait', 'no_valid_routes', 'side', 'reason',
                       'candidate_attempts', 'candidate_rejections', 'rejection_counts_json',
                       'last_rejection', 'start_projection_max_xy_m', 'goal_projection_max_xy_m',
                       'waypoint_projection_max_xy_m', 'last_projection_xy_m')})
    diagnostic.update({key: audit[key] for key in ('origin_island_id', 'last_plan_start_island_id',
        'last_plan_goal_island_id', 'local_rejoin_candidates', 'rejoin_distance_m',
        'nav_agent_radius_m', 'nav_baked_min_radius_m', 'nav_baked_max_radius_m',
        'source_suffix_preserved')})
    diagnostic.update({key: audit[key] for key in ('raw_candidate_xyz_json', 'accepted_waypoint_xyz_json',
        'accepted_route_xyz_json', 'obstacle_velocity_json', 'root_velocity_xyz_json',
        'observed_short_velocity_json', 'actual_lateral_offset_m', 'realized_lateral_offset_m',
        'route_hold_seconds', 'prediction_horizon_s', 'path_heading_xy_json',
        'configured_native_radius', 'effective_navigation_radius')})
    diagnostic.update({key: audit[key] for key in ('commit_active', 'commit_state', 'commit_elapsed_s',
        'waypoint_distance_m', 'side_shift_completed')})
    behavior._sage_human_avoidance_wait = bool(audit['wait'])
    behavior._sage_human_avoidance_commit_active = bool(audit['commit_active'])
    return diagnostic


def sync_human_avoidance_graph(behavior, diagnostic):
    """After native on_update, apply committed path to the actual graph variable.

    The pinned manager setter is a plain Python field assignment; it is not an
    AnimationGraph binding. Native Command.walk normally forwards that field.
    This explicit final sync also diagnoses a different command manager or a
    recovery/other script overwriting the accepted route before graph execution.
    """
    nav = getattr(behavior, 'navigation_manager', None)
    guard = getattr(nav, '_sage_continuous_human_navigation', None)
    command = getattr(behavior, 'current_command', None)
    command_nav = getattr(command, 'navigation_manager', None)
    diagnostic.update(command_navigation_same_instance=command_nav is nav,
        native_navigation_class=type(nav).__module__+'.'+type(nav).__name__ if nav else '',
        native_walk_filename='', native_walk_bytecode_sha256='', native_walk_calls_json='[]',
        graph_sync_state='inactive', ag_path_matches=False, ag_path_points=0,
        ag_path_readback_json='[]', ag_readback_error='', navigation_path_overwritten=False,
        nav_setter_filename='', nav_getter_filename='', ag_path_max_difference_m=-1.,
        graph_setter_called=False, graph_sync_count=0, graph_sync_skip_reason='',
        guard_delta_time=0. if guard is None else guard.delta_time,
        guard_accepted_points=0 if guard is None or guard.accepted_points is None else len(guard.accepted_points),
        guard_owner_same_instance=guard is not None and guard.behavior is behavior,
        guard_owner_rebind_count=0 if guard is None else guard.owner_rebind_count,
        accepted_command_same_object=guard is not None and command is guard.accepted_command,
        accepted_goal_xyz_json='[]', current_goal_xyz_json='[]', accepted_goal_matches=False)
    for key, method_name in (('nav_setter_filename', 'set_path_points'),
                             ('nav_getter_filename', 'get_path_points')):
        method = getattr(nav, method_name, None)
        body = getattr(getattr(method, '__func__', method), '__code__', None)
        if body is not None:
            diagnostic[key] = body.co_filename
    walk = getattr(command, 'walk', None)
    function = getattr(walk, '__func__', walk)
    code = getattr(function, '__code__', None)
    if code is not None:
        diagnostic['native_walk_filename'] = code.co_filename
        diagnostic['native_walk_bytecode_sha256'] = hashlib.sha256(code.co_code).hexdigest()
        diagnostic['native_walk_calls_json'] = json.dumps([
            str(instruction.argval) for instruction in dis.get_instructions(function)
            if instruction.opname in ('LOAD_METHOD', 'LOAD_ATTR', 'LOAD_GLOBAL')])
    def skip(reason):
        diagnostic['graph_sync_skip_reason'] = reason
        diagnostic['graph_sync_state'] = 'skip_'+reason
        return diagnostic

    if guard is None:
        return skip('no_navigation_guard')
    diagnostic['graph_sync_count'] = guard.graph_sync_count
    if not guard.accepted_points:
        return skip('no_accepted_path')
    if not diagnostic.get('commit_active'):
        return skip('no_active_commit')
    if command is None:
        return skip('no_active_command')
    name_getter = getattr(command, 'get_command_name', None)
    if not callable(name_getter) or name_getter() != 'GoTo':
        return skip('active_command_not_goto')
    active_navigation = command_nav if command_nav is not None else nav
    current_targets = getattr(active_navigation, 'path_targets', None)
    current_goal = None if not current_targets else tuple(map(float, _xyz(current_targets[-1])))
    accepted_goal = guard.accepted_goal_signature
    diagnostic['accepted_goal_xyz_json'] = json.dumps(accepted_goal)
    diagnostic['current_goal_xyz_json'] = json.dumps(current_goal)
    diagnostic['accepted_goal_matches'] = bool(accepted_goal is not None and current_goal is not None
        and np.linalg.norm(np.asarray(current_goal)-accepted_goal) <= 1e-6)
    if not diagnostic['accepted_goal_matches']:
        return skip('authored_goal_changed_or_missing')
    character = getattr(behavior, 'character', None)
    if character is None:
        diagnostic['graph_sync_state'] = 'waiting_for_graph_character'
        return diagnostic
    expected = _path_signature(guard.accepted_points)
    diagnostic['navigation_path_overwritten'] = _path_signature(nav.get_path_points()) != expected
    nav.set_path_points(guard.accepted_points)
    if command_nav is not None and command_nav is not nav:
        # This is the real manager referenced by the active native Command.
        # Keep its authored targets/rotation while updating only its path field.
        command_nav.set_path_points(guard.accepted_points)
    character.set_variable('PathPoints', guard.accepted_points)
    guard.graph_sync_count += 1
    diagnostic['graph_sync_count'] = guard.graph_sync_count
    diagnostic['graph_setter_called'] = True
    diagnostic['graph_sync_state'] = 'committed_path_applied_after_native_update'
    getter = getattr(character, 'get_variable', None)
    if not callable(getter):
        diagnostic['ag_readback_error'] = 'get_variable_unavailable'
        return diagnostic
    try:
        returned = getter('PathPoints')
        actual = _path_signature(returned)
        if actual is not None and len(actual) == len(expected):
            difference = float(np.max(np.abs(np.asarray(actual)-np.asarray(expected)))) if actual else 0.
            diagnostic['ag_path_max_difference_m'] = difference
            diagnostic['ag_path_matches'] = difference <= 1e-5
        diagnostic['ag_path_points'] = 0 if actual is None else len(actual)
        diagnostic['ag_path_readback_json'] = json.dumps(actual)
    except (TypeError, ValueError, IndexError) as error:
        diagnostic['ag_readback_error'] = type(error).__name__+': '+str(error)
    return diagnostic
