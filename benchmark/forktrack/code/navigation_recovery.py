"""Optional native GoTo recovery; no teleport, command restart, or goal edits.

Disabled until a caller explicitly attaches this helper to a character script.
The caller supplies the running scene's snap/plan/Float3 conversion callbacks.
"""
import numpy as np


class NavigationRecovery:
    def __init__(self, snap, plan, point_factory, low_speed=.1,
                 stationary_seconds=.5, minimum_goal_distance=.75,
                 retry_seconds=.5, max_sample_gap=.1, max_snap_xy=.35):
        # snap(navmesh, xyz) -> xyz/None; plan(navmesh, start, end) -> points/None.
        self.snap, self.plan, self.point_factory = snap, plan, point_factory
        self.low_speed = low_speed
        self.stationary_limit = stationary_seconds
        self.goal_distance_limit = minimum_goal_distance
        self.retry_seconds = retry_seconds
        self.max_sample_gap = max_sample_gap
        self.max_snap_xy = max_snap_xy
        self.last_position = None
        self.last_time = None
        self.command = None
        self.elapsed = 0.
        self.stationary = 0.
        self.last_attempt = -float('inf')
        self.attempts = self.successes = self.failures = 0
        self.state = 'inactive'
        self.reason = 'not_enabled_by_caller'
        self.last_attempt_reason = ''

    def diagnostic(self):
        return dict(state=self.state, reason=self.reason, attempts=self.attempts,
                    successes=self.successes, failures=self.failures,
                    last_attempt_reason=self.last_attempt_reason,
                    stationary_callback_seconds=self.stationary,
                    active_callback_elapsed=self.elapsed)

    def _reset_observation(self, reason):
        self.last_position = self.last_time = None
        self.stationary = 0.
        self.state, self.reason = 'inactive', reason
        return self.diagnostic()

    def _fail(self, reason):
        self.failures += 1
        self.state, self.reason = 'failed', reason
        self.last_attempt_reason = reason
        return self.diagnostic()

    def update(self, behavior, current_time, delta_time):
        delta = float(delta_time)
        if not np.isfinite(delta):
            raise ValueError('Nonfinite navigation recovery callback delta')
        # Rendering/annotation may invoke native scripts with zero elapsed
        # simulation time. Preserve the last physical observation and low-speed
        # budget; sampling an identical timestamp would otherwise reset it.
        if delta <= 0.:
            return self.diagnostic()
        command = getattr(behavior, 'current_command', None)
        if (getattr(behavior, 'character', None) is None or command is None
                or command.get_command_name() != 'GoTo' or not command.is_setup):
            self.command = command
            return self._reset_observation('not_active_goto')
        if getattr(behavior, '_npc_last_state', None) == 'yielding':
            return self._reset_observation('cooperative_yield_not_stuck')
        if getattr(command, '_startup_frame_counter', 0) < getattr(command, '_startup_delay_frames', 0):
            return self._reset_observation('native_startup_barrier')
        nav = behavior.navigation_manager
        goal = nav.get_path_target_pos()
        if goal is None:
            return self._reset_observation('native_destination_reached')
        position = np.asarray(behavior.get_current_position(), dtype=float)
        goal = np.asarray(goal, dtype=float)
        timestamp = float(current_time)
        if not np.isfinite(position).all() or not np.isfinite(goal).all() or not np.isfinite(timestamp+delta):
            raise ValueError('Nonfinite navigation recovery state')
        self.elapsed += delta
        if command is not self.command:
            self.command = command
            self.last_position = self.last_time = None
            self.stationary = 0.
        gap = None if self.last_time is None else timestamp-self.last_time
        if gap is None or gap <= 0 or gap > self.max_sample_gap:
            self.stationary = 0.
            self.state, self.reason = 'observing', 'first_sample_or_callback_gap'
        else:
            speed = float(np.linalg.norm(position[:2]-self.last_position[:2]))/gap
            far_from_goal = float(np.linalg.norm(position[:2]-goal[:2])) > self.goal_distance_limit
            self.stationary = self.stationary+delta if speed <= self.low_speed and far_from_goal else 0.
            self.state, self.reason = 'observing', 'low_speed' if self.stationary else 'moving_or_near_goal'
        self.last_position, self.last_time = position.copy(), timestamp
        if self.stationary <= self.stationary_limit or self.elapsed-self.last_attempt < self.retry_seconds:
            return self.diagnostic()
        self.last_attempt = self.elapsed
        self.attempts += 1
        if nav.navmesh is None:
            return self._fail('navmesh_unavailable')
        guard = getattr(behavior, '_native_path_guard', None)
        if guard is not None:
            # A guarded runtime must not bypass its exact actual-start and
            # unchanged-goal checks through the legacy snap/prepend recovery.
            nav.generate_path([behavior.get_current_position(), nav.get_path_target_pos()])
            if guard.diagnostic().get('state') != 'planned':
                raise RuntimeError('Guarded native recovery did not produce a validated path')
            behavior.character.set_variable('PathPoints', nav.get_path_points())
            self.successes += 1
            self.stationary = 0.
            self.state, self.reason = 'refreshed', 'same_goal_guarded_native_path'
            self.last_attempt_reason = self.reason
            return self.diagnostic()
        start = self.snap(nav.navmesh, position)
        endpoint = self.snap(nav.navmesh, goal)
        if start is None or endpoint is None:
            return self._fail('navmesh_snap_unavailable')
        start, endpoint = map(lambda point:np.asarray(point,dtype=float),(start,endpoint))
        if max(np.linalg.norm(start[:2]-position[:2]),np.linalg.norm(endpoint[:2]-goal[:2])) > self.max_snap_xy:
            return self._fail('navmesh_snap_too_far_xy')
        planned = self.plan(nav.navmesh, start, endpoint)
        if planned is None or len(planned) == 0:
            return self._fail('native_path_unavailable')
        points = [np.asarray(point,dtype=float) for point in planned]
        if (any(point.shape != (3,) or not np.isfinite(point).all() for point in points)
                or np.linalg.norm(points[0][:2]-start[:2]) > .05
                or np.linalg.norm(points[-1][:2]-endpoint[:2]) > .05):
            return self._fail('native_path_invalid_endpoints')
        # Include the actual current root as an initial steering point without
        # moving the actor. Keep the authored destination exactly as the end.
        points = [position, *points, goal]
        native_points = [self.point_factory(point) for point in points]
        nav.set_path_points(native_points)
        behavior.character.set_variable('PathPoints', native_points)
        self.successes += 1
        self.stationary = 0.
        self.state, self.reason = 'refreshed', 'same_goal_native_path'
        self.last_attempt_reason = self.reason
        return self.diagnostic()
