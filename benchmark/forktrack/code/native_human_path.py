"""Human-instance native planning with an explicit navigation disc radius.

Install this planner before NativeNavPlanGuard. All native segment queries
finish before publishing a route. It never changes the shared NavMesh, actor
poses, authored route coordinates, or another navigation instance.
"""
import copy
import hashlib
import math
import json
import os
from pathlib import Path


def _xyz(point):
    if len(point) != 3:
        raise ValueError('Expected an xyz point')
    values = [float(point[i]) for i in range(3)]
    if not all(math.isfinite(value) for value in values):
        raise ValueError('Point must be finite')
    return values


def _method_identity(method, nav):
    function = getattr(method, '__func__', method)
    code = getattr(function, '__code__', None)
    return dict(module=getattr(function, '__module__', None),
                qualname=getattr(function, '__qualname__', type(function).__name__),
                navigation_class=type(nav).__module__+'.'+type(nav).__qualname__,
                bound_to_this_instance=getattr(method, '__self__', None) is nav,
                code_file=code.co_filename if code else None,
                code_first_line=code.co_firstlineno if code else None,
                bytecode_sha256=hashlib.sha256(code.co_code).hexdigest() if code else None)


class _PlanFailure(Exception):
    def __init__(self, reason, cause=None):
        self.reason, self.cause = reason, cause
        super().__init__(reason)


class NativeHumanPlanner:
    def __init__(self, nav, agent_radius_m=.25, behavior=None):
        radius = float(agent_radius_m)
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError('Human navigation disc radius must be positive and finite')
        if not callable(getattr(nav, 'generate_path', None)):
            raise ValueError('Native navigation generate_path is required')
        self.navigation_manager = nav
        self.behavior = behavior
        from bft_shared_native_path import source_routes_from_environment
        self.shared_native_routes, self.shared_native_source = source_routes_from_environment()
        self.agent_radius_m = radius
        self.original_generate_path = nav.generate_path
        self.original_generate_path_identity = _method_identity(nav.generate_path, nav)
        self.calls = self.successes = self.failures = self.query_count_total = 0
        self._diagnostic = self._new_diagnostic('installed', 'not_called')

    def _new_diagnostic(self, state, reason):
        return dict(version=1, state=state, reason=reason,
                    agent_radius_m=self.agent_radius_m,
                    scope='human_navigation_instance_only',
                    upstream_pinned_generate_path_radius_m=.5,
                    original_generate_path_identity=self.original_generate_path_identity,
                    calls=self.calls, successes=self.successes, failures=self.failures,
                    query_count_total=self.query_count_total, queries=[],
                    route_committed=False)

    def diagnostic(self):
        return copy.deepcopy(self._diagnostic)

    def generate_path(self, coords, path_target_rot=None):
        self.calls += 1
        diagnostic = self._new_diagnostic('planning', 'pending')
        diagnostic['path_target_rot_supplied'] = path_target_rot is not None
        self._diagnostic = diagnostic
        nav = self.navigation_manager
        try:
            try:
                original_points = list(coords)
                positions = [_xyz(point) for point in original_points]
            except Exception as error:
                raise _PlanFailure('invalid_route_coordinates', error) from error
            if len(original_points) < 2:
                raise _PlanFailure('no_destination')
            if not getattr(nav, 'navmesh_enabled', False):
                raise _PlanFailure('native_navmesh_disabled')
            mesh = getattr(nav, 'navmesh', None)
            if mesh is None or not callable(getattr(mesh, 'query_shortest_path', None)):
                raise _PlanFailure('native_navmesh_unavailable')
            complete_path = []
            complete_targets = []
            for index, (start, goal) in enumerate(zip(original_points, original_points[1:])):
                query = dict(segment_index=index, agent_radius_m=self.agent_radius_m,
                             requested_start=positions[index], requested_goal=positions[index+1],
                             status='pending')
                diagnostic['queries'].append(query)
                self.query_count_total += 1
                diagnostic['query_count_total'] = self.query_count_total
                try:
                    # Preserve the caller's carb.Float3 objects at the native API
                    # edge. No straight-line fallback or snapped endpoint writes.
                    result = mesh.query_shortest_path(start, goal, agent_radius=self.agent_radius_m)
                except Exception as error:
                    query.update(status='api_error', error=type(error).__name__+': '+str(error))
                    raise _PlanFailure('native_query_raised', error) from error
                if result is None:
                    query['status'] = 'no_path'
                    raise _PlanFailure('native_query_no_path')
                try:
                    points = list(result.get_points())
                    returned_xyz = [_xyz(point) for point in points]
                except Exception as error:
                    query.update(status='invalid_points', error=type(error).__name__+': '+str(error))
                    raise _PlanFailure('native_path_points_invalid', error) from error
                if not points:
                    query['status'] = 'empty_path'
                    raise _PlanFailure('native_query_empty_path')
                # Validate the returned route before publishing it to animation.
                from oracle_navmesh_geometry import StrictOracleNavmeshGeometry
                from native_route_preflight import validate_native_route
                import carb
                geometry = StrictOracleNavmeshGeometry(mesh, lambda xyz: carb.Float3(*map(float,xyz)),
                    agent_radius=self.agent_radius_m,max_navmesh_snap=.25,endpoint_snap_m=.05)
                query['api_signature'] = getattr(mesh.query_shortest_path, '__doc__', None)
                query['primary_points'] = returned_xyz
                primary = validate_native_route(returned_xyz, geometry)
                query['primary_route_preflight'] = primary
                if not primary['passed']:
                    # Use only native A* output, never projection or straight-line replacement.
                    query['alternate_arguments'] = dict(agent_radius=self.agent_radius_m,straighten=False)
                    try:
                        alternate = mesh.query_shortest_path(start,goal,
                            agent_radius=self.agent_radius_m,straighten=False)
                        alternate_points = [] if alternate is None else list(alternate.get_points())
                        alternate_xyz = [_xyz(point) for point in alternate_points]
                        query['alternate_points'] = alternate_xyz
                        if len(alternate_xyz)<2:raise _PlanFailure('alternate_native_path_empty')
                        if (math.dist(alternate_xyz[0],positions[index])>.05 or
                                math.dist(alternate_xyz[-1],positions[index+1])>.05):
                            raise _PlanFailure('alternate_native_endpoint_error')
                        checked = validate_native_route(alternate_xyz,geometry)
                        query['alternate_route_preflight'] = checked
                        if not checked['passed']:
                            from native_route_detour import native_detour
                            detour,evidence=native_detour(mesh,lambda xyz:carb.Float3(*map(float,xyz)),
                                geometry,start,goal,checked,
                                sum(math.dist(a,b) for a,b in zip(returned_xyz,returned_xyz[1:])))
                            query['detour_search']=evidence
                            if detour is None:raise _PlanFailure('all_native_routes_geometry_invalid')
                            points=detour;returned_xyz=[_xyz(p) for p in points]
                            query['selected_route']=evidence.get('selected_route','native_bounded_waypoint_validated')
                        else:
                            points,returned_xyz=alternate_points,alternate_xyz
                            query['selected_route']='native_unstraightened_validated'
                    except Exception as error:
                        query['alternate_error']=type(error).__name__+': '+str(error)
                        raise _PlanFailure('native_route_repair_failed',error) from error
                else:
                    query['selected_route']='original_native_validated'
                query.update(status='path', point_count=len(points), first=returned_xyz[0],
                             last=returned_xyz[-1],
                             start_error_m=math.dist(returned_xyz[0], positions[index]),
                             goal_error_m=math.dist(returned_xyz[-1], positions[index+1]),
                             length_m=sum(math.dist(a, b) for a, b in zip(returned_xyz, returned_xyz[1:])))
                complete_path.extend(points)
                complete_targets.append(goal)
            # No native route state is assigned until every segment has returned
            # nonempty finite points. Retain the original returned point objects.
            nav.path_points = complete_path
            nav.path_targets = complete_targets
            # This is the actual NativeHumanPlanner path publication used by
            # ordinary GoTo, unlike the unused precomputed-path setup hook.
            if self.shared_native_source is not None and self.behavior is not None and not (Path(os.environ['TRACKWAM_EPISODE_ROOT'])/'rollout/private/bft_shared_prefix_complete').exists():
                command = getattr(self.behavior, 'current_command', None)
                if command is not None:
                    from bft_shared_native_path import bind_after_native_plan
                    import carb
                    binding = bind_after_native_plan(command, self.shared_native_routes,
                                                     carb, Path(os.environ['TRACKWAM_EPISODE_ROOT'])/'rollout')
                    if binding is not None:
                        complete_path = list(nav.get_path_points())
                        source_xyz = [_xyz(point) for point in complete_path]
                        source_check = validate_native_route(source_xyz, geometry)
                        if not source_check['passed']:
                            raise _PlanFailure('canonical_source_route_failed_live_navmesh_geometry')
                        diagnostic['bft_shared_native_route_binding'] = binding
                        diagnostic['bft_shared_source_route_preflight'] = source_check
            # Dynamic native replanning calls generate_path(..., None) to keep
            # the command's authored final orientation. Explicit rotations must
            # survive even when their Python truth value is false.
            if path_target_rot is not None:
                nav.path_final_target_rot = path_target_rot
            self.successes += 1
            diagnostic.update(state='planned', reason='all_native_segments_planned',
                              successes=self.successes, route_committed=True,
                              path_point_count=len(complete_path), target_count=len(complete_targets),
                              final_rotation_action='assigned_supplied' if path_target_rot is not None else 'preserved_existing')
        except Exception as error:
            # Old routes and any native caller's partially mutated targets must
            # not remain available after a failed plan. Main rejects this state.
            nav.path_points = []
            nav.path_targets = []
            nav.path_final_target_rot = None
            self.failures += 1
            reason = error.reason if isinstance(error, _PlanFailure) else 'route_state_assignment_failed'
            cause = error.cause if isinstance(error, _PlanFailure) else error
            diagnostic.update(state='failed', reason=reason, failures=self.failures,
                              route_committed=False, error_type=type(cause).__name__ if cause else None,
                              error=str(cause) if cause else None)
            with (Path(os.environ['TRACKWAM_EPISODE_ROOT'])/'rollout/private/native_planner_queries.jsonl').open('a') as f:f.write(json.dumps(diagnostic)+'\n')
            raise RuntimeError('Native human planner failed: '+reason) from error
        with (Path(os.environ['TRACKWAM_EPISODE_ROOT'])/'rollout/private/native_planner_queries.jsonl').open('a') as f:f.write(json.dumps(diagnostic)+'\n')
        return None


def install_native_human_planner(nav, agent_radius_m=.25, behavior=None):
    """Install once on this human instance, before its actual-start guard."""
    existing = getattr(nav, '_sage_native_human_planner', None)
    if existing is not None:
        if not isinstance(existing, NativeHumanPlanner):
            raise RuntimeError('Unexpected existing native human planner')
        if float(agent_radius_m) != existing.agent_radius_m:
            raise ValueError('Human planner radius differs from its installed radius')
        return existing
    if getattr(nav, '_sage_native_nav_plan_guard', None) is not None:
        raise RuntimeError('Install the human planner before the actual-start guard')
    planner = NativeHumanPlanner(nav, agent_radius_m, behavior=behavior)
    nav.generate_path = planner.generate_path
    nav._sage_native_human_planner = planner
    return planner
