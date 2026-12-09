"""Ensure native path planning includes the actual character-to-route segment.

This instance wrapper leaves the upstream implementation and authored goals
unchanged. The caller supplies the running character's AG position getter; no
Isaac imports or actor transform writes belong in this helper.
"""
import json
import numpy as np


def _point(value, label):
    point = np.asarray(value, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError(label + ' must be a finite xyz point')
    return point


class NativeNavPlanGuard:
    def __init__(self, navigation_manager, current_position_getter,
                 endpoint_tolerance_m=.05, endpoint_projector=None,
                 max_ground_z_delta_m=.15):
        tolerance = float(endpoint_tolerance_m)
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError('Invalid native path endpoint tolerance')
        if not callable(current_position_getter):
            raise ValueError('Actual character position getter is required')
        if endpoint_projector is not None and not callable(endpoint_projector):
            raise ValueError('Endpoint projector must be callable')
        self.endpoint_projector = endpoint_projector
        self.max_ground_z_delta_m = float(max_ground_z_delta_m)
        if not np.isfinite(self.max_ground_z_delta_m) or self.max_ground_z_delta_m < 0:
            raise ValueError('Invalid ground height bound')
        self.navigation_manager = navigation_manager
        self.current_position_getter = current_position_getter
        self.endpoint_tolerance_m = tolerance
        self.original_generate_path = navigation_manager.generate_path
        self.calls = self.successes = self.failures = 0
        self._diagnostic = dict(version=1, state='installed', reason='not_called',
                                calls=0, successes=0, failures=0)

    def diagnostic(self):
        # Values are copied into JSON-compatible primitives during planning.
        return dict(self._diagnostic)

    def _fail(self, reason, cause=None):
        self.failures += 1
        self._diagnostic.update(state='failed', reason=reason,
                                failures=self.failures,
                                error_type=type(cause).__name__ if cause else None)
        # A planner may have assigned a snapped or partial route before this
        # independent endpoint check rejects it. Never leave that route live.
        try:
            self.navigation_manager.path_points = []
            self.navigation_manager.path_targets = []
            self.navigation_manager.path_final_target_rot = None
        except Exception as error:
            self._diagnostic['route_cleanup_error'] = type(error).__name__+': '+str(error)
        print('NATIVE_PATH_GUARD_FAILURE '+json.dumps(self._diagnostic), flush=True)
        error = RuntimeError('Native navigation planning guard failed: ' + reason)
        if cause is not None:
            raise error from cause
        raise error

    def generate_path(self, coords, path_target_rot=None):
        self.calls += 1
        diagnostic = dict(version=1, state='planning', reason='pending',
                          calls=self.calls, successes=self.successes,
                          failures=self.failures,
                          endpoint_tolerance_m=self.endpoint_tolerance_m,
                          source_first_point_world=None, actual_start_world=None,
                          requested_goal_world=None, original_coordinate_count=None,
                          planning_coordinate_count=None, modified=None,
                          after_path_point_count=None, after_path_target_count=None,
                          after_path_first_world=None, after_path_last_world=None,
                          after_target_goal_world=None, start_error_m=None,
                          goal_error_m=None, target_goal_error_m=None,
                          path_target_rot_supplied=path_target_rot is not None,
                          error_type=None)
        self._diagnostic = diagnostic
        try:
            # Keep the original point objects: native query_shortest_path accepts
            # carb.Float3, not an arbitrary NumPy replacement at this API edge.
            original = list(coords)
            if not original:
                raise ValueError('Empty native path coordinates')
            points = [_point(point, 'Route coordinate') for point in original]
            diagnostic.update(original_coordinate_count=len(original),
                              source_first_point_world=points[0].tolist(),
                              requested_goal_world=points[-1].tolist())
        except Exception as error:
            self._fail('invalid_route_coordinates', error)
        try:
            actual_start = self.current_position_getter()
            actual_xyz = _point(actual_start, 'Actual character position')
            diagnostic['actual_start_world'] = actual_xyz.tolist()
        except Exception as error:
            self._fail('current_position_unavailable', error)
        modified = not np.array_equal(points[0], actual_xyz)
        # Native generate_goto_path already supplies the actual start. Preserve
        # its values and number of points when that exact point is present.
        planning_coords = [actual_start, *original] if modified else original
        diagnostic.update(modified=modified,
                          planning_coordinate_count=len(planning_coords))
        if len(planning_coords) < 2:
            self._fail('no_destination')
        try:
            result = self.original_generate_path(planning_coords, path_target_rot)
        except Exception as error:
            self._fail('native_planner_raised', error)
        try:
            nav = self.navigation_manager
            path = list(nav.path_points) if nav.path_points is not None else []
            targets = list(nav.path_targets) if nav.path_targets is not None else []
            diagnostic.update(after_path_point_count=len(path),
                              after_path_target_count=len(targets))
            if not path or not targets:
                self._fail('native_path_or_targets_empty')
            first = _point(path[0], 'Native path start')
            last = _point(path[-1], 'Native path goal')
            final_target = _point(targets[-1], 'Native final target')
            expected_start, expected_goal = actual_xyz, points[-1]
            diagnostic.update(endpoint_frame='authored_world_xyz',
                              raw_start_error_m=float(np.linalg.norm(first-actual_xyz)),
                              raw_goal_error_m=float(np.linalg.norm(last-points[-1])))
            if self.endpoint_projector is not None:
                projected = []
                for kind, requested in [('start', actual_xyz), ('goal', points[-1])]:
                    hit = self.endpoint_projector(requested)
                    if hit is None:
                        self._fail('native_endpoint_projection_unavailable')
                    hit = _point(hit, 'Projected native endpoint')
                    xy_error = float(np.linalg.norm(hit[:2]-requested[:2]))
                    z_error = abs(float(hit[2]-requested[2]))
                    diagnostic[kind+'_projection'] = dict(requested_world=requested.tolist(),
                        native_surface_world=hit.tolist(), xy_error_m=xy_error,
                        z_error_m=z_error, max_ground_z_delta_m=self.max_ground_z_delta_m)
                    if xy_error > self.endpoint_tolerance_m or z_error > self.max_ground_z_delta_m:
                        self._fail('native_endpoint_projection_out_of_bounds')
                    projected.append(hit)
                expected_start, expected_goal = projected
                diagnostic['endpoint_frame'] = 'native_surface_xyz_with_bounded_authored_xy_and_ground_height'
            start_error = float(np.linalg.norm(first - expected_start))
            goal_error = float(np.linalg.norm(last - expected_goal))
            target_goal_error = float(np.linalg.norm(final_target - points[-1]))
            diagnostic.update(after_path_first_world=first.tolist(),
                              after_path_last_world=last.tolist(),
                              after_target_goal_world=final_target.tolist(),
                              start_error_m=start_error, goal_error_m=goal_error,
                              target_goal_error_m=target_goal_error)
            expected_targets = planning_coords[1:]
            targets_preserved = (len(targets) == len(expected_targets)
                                 and all(np.array_equal(_point(a, 'Native target'),
                                                        _point(b, 'Requested target'))
                                         for a, b in zip(targets, expected_targets)))
            if not targets_preserved:
                self._fail('native_targets_changed_or_partial')
            if max(start_error, goal_error, target_goal_error) > self.endpoint_tolerance_m:
                self._fail('native_path_endpoint_mismatch')
        except RuntimeError:
            # _fail already records its reason and failure exactly once.
            if diagnostic['state'] == 'failed':
                raise
            self._fail('native_path_state_unavailable')
        except Exception as error:
            self._fail('native_path_state_unavailable', error)
        self.successes += 1
        diagnostic.update(state='planned',
                          reason='actual_start_prepended' if modified else 'actual_start_already_present',
                          successes=self.successes)
        # Native generate_path normally returns None on success. Its state,
        # rather than return truthiness, determines the audit result.
        return result


def install_native_nav_plan_guard(navigation_manager, current_position_getter,
                                  endpoint_tolerance_m=.05, endpoint_projector=None,
                                  max_ground_z_delta_m=.15):
    """Install once on this navigation manager; return the diagnostic helper."""
    existing = getattr(navigation_manager, '_sage_native_nav_plan_guard', None)
    if existing is not None:
        if not isinstance(existing, NativeNavPlanGuard):
            raise RuntimeError('Unexpected existing native navigation guard')
        return existing
    guard = NativeNavPlanGuard(navigation_manager, current_position_getter,
                              endpoint_tolerance_m, endpoint_projector, max_ground_z_delta_m)
    navigation_manager.generate_path = guard.generate_path
    navigation_manager._sage_native_nav_plan_guard = guard
    return guard
