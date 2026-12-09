"""Pure CPU, experimental kinematic root control on a bound native curve.

This deliberately replaces native animation root motion. It does not certify
NavMesh geometry, body separation, animation quality, or rendered motion. The
adapter owns those checks and retains the discarded raw AG observations.

Angles here are world-forward atan2(y, x), not native model Z angles. No AG
position is accepted after construction. All public operation errors are sticky.
"""
from bisect import bisect_right
import copy
import hashlib
import json
import math


MODE = "kinematic_native_curve_root_previous_walk_2p5_mps_startup_only_previous_graph_forward"
NUMERIC_EPSILON_M = 1e-9
START_TOLERANCE_M = .05
LOOKAHEAD_M = .25
MAX_YAW_RATE_RAD_S = math.pi


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(label + " must be a finite number, not bool")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(label + " must be finite")
    return result


def _point(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(label + " must contain exactly three numbers")
    return tuple(_number(v, label) for v in value)


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class CanonicalRoot:
    """One actor's canonical state, independent of subsequent raw AG drift.

    ``begin`` binds by object identity without moving the root or consuming time.
    A nonnumeric start gap needs the adapter's explicit, coordinate-bound bridge
    authorization; its complete distance is traversed, never snapped away.
    ``advance`` uses elapsed absolute World time after checking the supplied dt.
    ``hold`` makes a stationary cache even before any GoTo exists. ``cached_at``
    only reads an existing exact-time result, including its original metadata.
    """

    def __init__(self, position_world, world_heading_rad, world_time, *, speed_mps=2.5):
        self._position = _point(position_world, "initial canonical position")
        self._heading = _wrap(_number(world_heading_rad, "initial world heading"))
        self._time = _number(world_time, "initial World time")
        if self._time < 0:
            raise ValueError("initial World time must be nonnegative")
        self._speed = _number(speed_mps, "root speed")
        if self._speed != 2.5:
            raise ValueError("this experiment requires the explicit 2.5 m/s root speed")
        self._failure = None
        self._command = None
        self._points = None
        self._native_points = None
        self._cumulative = None
        self._length = 0.
        self._s = 0.
        self._binding_time = None
        self._binding = None
        self._cache = None

    @property
    def position_world(self):
        return list(self._position)

    @property
    def world_heading_rad(self):
        return self._heading

    @property
    def path_binding(self):
        return copy.deepcopy(self._binding)

    @property
    def failure(self):
        return self._failure

    def _ready(self):
        if self._failure is not None:
            raise RuntimeError("previous canonical root failure is sticky: " + self._failure)

    def _fail(self, error):
        if self._failure is None:
            self._failure = type(error).__name__ + ": " + str(error)

    def _clock(self, world_time, dt=None):
        now = _number(world_time, "absolute World time")
        if now < 0 or now < self._time:
            raise ValueError("absolute World time moved backwards or is negative")
        elapsed = now - self._time
        if dt is not None:
            supplied = _number(dt, "World dt")
            if supplied < 0:
                raise ValueError("World dt must be nonnegative")
            # Duplicate callbacks can supply zero or the first call's dt. Neither
            # changes the original result or integrates a second time.
            if elapsed == 0 and self._cache is not None:
                prior_dt = self._cache["provided_dt_seconds"]
                if not (supplied == 0 or math.isclose(supplied, prior_dt, rel_tol=1e-7, abs_tol=1e-9)):
                    raise ValueError("duplicate World time has inconsistent dt")
            elif not math.isclose(supplied, elapsed, rel_tol=1e-7, abs_tol=1e-9):
                raise ValueError("dt differs from elapsed absolute World time")
        return now, elapsed

    def begin(self, command, native_points, world_time, *, bridge_validated=False,
              bridge_start_world=None, bridge_end_world=None, native_surface_bridge=None):
        """Bind a fresh native path; bridge validation itself is external.

        A True bridge flag requires both exact canonical/native endpoint records.
        Native points and their normalized numeric SHA remain unmodified. Only
        the control polyline gains the explicit canonical-to-native prefix.
        """
        try:
            self._ready()
            now, _ = self._clock(world_time)
            if command is None:
                raise ValueError("GoTo command identity is required")
            if type(bridge_validated) is not bool:
                raise ValueError("bridge authorization must be a strict bool")
            if not isinstance(native_points, (list, tuple)) or len(native_points) < 2:
                raise ValueError("a real native curve with at least two points is required")
            native = tuple(_point(p, "native curve point") for p in native_points)
            if command is self._command:
                if native != self._native_points:
                    raise ValueError("native curve changed under the same GoTo identity")
                return copy.deepcopy(self._binding)
            gap = math.dist(self._position, native[0])
            if native_surface_bridge is not None:
                if bridge_validated is not True or not isinstance(native_surface_bridge, dict):
                    raise ValueError("native surface bridge needs geometry authorization")
                requested = _point(native_surface_bridge['requested_world'], 'native surface root')
                surface = _point(native_surface_bridge['native_surface_world'], 'native surface point')
                if (math.dist(requested, self._position) > 1e-6 or math.dist(surface, native[0]) > 1e-6
                        or math.dist(self._position[:2], native[0][:2]) > START_TOLERANCE_M
                        or abs(self._position[2]-native[0][2]) > .15
                        or native_surface_bridge['max_ground_z_delta_m'] != .15):
                    raise ValueError("native surface bridge outside bounded root/surface frame")
            elif gap > START_TOLERANCE_M:
                raise ValueError("canonical-to-native path start error exceeds .05 m")
            if bridge_validated:
                start = _point(bridge_start_world, "authorized bridge start")
                end = _point(bridge_end_world, "authorized bridge end")
                if (math.dist(start, self._position) > NUMERIC_EPSILON_M
                        or math.dist(end, native[0]) > NUMERIC_EPSILON_M):
                    raise ValueError("bridge authorization endpoints do not match the bound coordinates")
            elif bridge_start_world is not None or bridge_end_world is not None:
                raise ValueError("bridge coordinates without a True authorization are invalid")
            if gap > NUMERIC_EPSILON_M and bridge_validated is not True:
                raise ValueError("nonnumeric start gap requires explicit external bridge validation")
            # Even a numeric continuity seam consumes distance; never teleport.
            control = (self._position,) + native if gap > 0 else native
            cumulative = [0.]
            for a, b in zip(control, control[1:]):
                segment = math.dist(a, b)
                if not math.isfinite(segment):
                    raise ValueError("curve segment length is nonfinite")
                cumulative.append(math.fsum((cumulative[-1], segment)))
                if not math.isfinite(cumulative[-1]):
                    raise ValueError("curve length is nonfinite")
            native_sha = hashlib.sha256(json.dumps(native, separators=(",", ":"),
                                                     allow_nan=False).encode()).hexdigest()
            binding = dict(mode=MODE, experimental=True, command_object_id=id(command),
                bound_world_time=now, native_points_sha256=native_sha,
                native_point_count=len(native), control_point_count=len(control),
                native_path_length_m=math.fsum(math.dist(a, b) for a, b in zip(native, native[1:])),
                control_path_length_m=cumulative[-1], native_points_modified=False,
                bridge=dict(native_surface_projection=copy.deepcopy(native_surface_bridge),
                    start_world=list(self._position), end_world=list(native[0]),
                    length_m=gap, authorization_received=bridge_validated,
                    numeric_continuity_only=gap <= NUMERIC_EPSILON_M,
                    geometry_validation_owner="external adapter; core does not query geometry",
                    consumes_arclength_budget=gap > 0))
            self._command = command  # Strong reference: id reuse cannot rebind it.
            self._native_points = native
            self._points = control
            self._cumulative = tuple(cumulative)
            self._length = cumulative[-1]
            self._s = 0.
            self._binding_time = now
            self._binding = binding
            # Existing exact-time caches remain immutable. Binding alone cannot
            # move a pose that has already been computed at this World time.
            return copy.deepcopy(binding)
        except Exception as error:
            self._fail(error)
            raise

    def _point_at(self, distance):
        if distance >= self._length:
            return self._points[-1]
        index = min(bisect_right(self._cumulative, distance) - 1, len(self._points) - 2)
        while index < len(self._points) - 2 and self._cumulative[index + 1] <= distance:
            index += 1
        length = self._cumulative[index + 1] - self._cumulative[index]
        if length <= 0:
            return self._points[index + 1]
        ratio = (distance - self._cumulative[index]) / length
        return tuple(a + (b - a) * ratio for a, b in zip(self._points[index], self._points[index + 1]))

    def _target_heading(self, distance):
        if self._length == 0:
            return self._heading
        look = min(self._length, distance + LOOKAHEAD_M)
        if look >= self._length:
            index = len(self._points) - 2
            while index > 0 and self._cumulative[index + 1] == self._cumulative[index]:
                index -= 1
        else:
            index = min(bisect_right(self._cumulative, look) - 1, len(self._points) - 2)
        a, b = self._points[index], self._points[index + 1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        # A vertical segment has no world XY heading. Do not invent a direction.
        return self._heading if dx == 0 and dy == 0 else math.atan2(dy, dx)

    def _traversed(self, old_s, new_s):
        result = []
        if new_s <= old_s:
            return result
        for index in range(len(self._points) - 1):
            low = max(old_s, self._cumulative[index])
            high = min(new_s, self._cumulative[index + 1])
            if high > low:
                result.append(dict(control_segment_index=index, start_world=list(self._point_at(low)),
                    end_world=list(self._point_at(high)), start_arclength_m=low,
                    end_arclength_m=high, distance_m=high - low,
                    explicit_bridge=bool(self._binding["bridge"]["length_m"] > 0 and index == 0)))
        return result

    def _result(self, now, supplied_dt, elapsed, old_position, old_s, budget, walk, operation, traversed):
        chord = math.dist(old_position, self._position)
        if not math.isfinite(chord) or chord > budget + NUMERIC_EPSILON_M:
            raise ValueError("canonical displacement exceeds the actual speed-times-dt budget")
        return dict(mode=MODE, experimental=True, native_root_motion_discarded=True,
            geometry_verified_by_core=False, operation=operation, world_time=now,
            world_dt_seconds=elapsed, provided_dt_seconds=supplied_dt,
            position_world=list(self._position), world_heading_rad=self._heading,
            arclength_m=self._s, previous_arclength_m=old_s,
            path_length_m=self._length if self._points is not None else None,
            reached_end=self._points is not None and self._s >= self._length,
            previous_walk=walk, root_speed_mps=self._speed, distance_budget_m=budget,
            arclength_advanced_m=self._s - old_s, traversed_segments=traversed,
            applied_segment=dict(start_world=list(old_position), end_world=list(self._position), distance_m=chord),
            native_points_sha256=None if self._binding is None else self._binding["native_points_sha256"],
            command_object_id=None if self._command is None else id(self._command),
            lookahead_m=LOOKAHEAD_M, max_yaw_rate_rad_s=MAX_YAW_RATE_RAD_S,
            numerical_displacement_epsilon_m=NUMERIC_EPSILON_M)

    def advance(self, command, world_time, previous_walk, dt, *, graph_forward_budget_m, graph_cap_active):
        """Apply the previous graph cap only during the adapter's startup phase."""
        try:
            self._ready()
            if self._points is None or command is not self._command:
                raise ValueError("advance requires this exact initialized GoTo identity")
            walk = _number(previous_walk, "previous actual Walk")
            if not 0 <= walk <= 1:
                raise ValueError("previous actual Walk must be in [0, 1]")
            now, elapsed = self._clock(world_time, dt)
            if now < self._binding_time:
                raise ValueError("cannot advance a path before its binding World time")
            if elapsed == 0 and self._cache is not None:
                return copy.deepcopy(self._cache)
            supplied = _number(dt, "World dt")
            old_position, old_s = self._position, self._s
            graph_budget = _number(graph_forward_budget_m, "previous graph forward budget")
            if graph_budget < 0:
                raise ValueError("previous graph forward budget must be nonnegative")
            if type(graph_cap_active) is not bool:
                raise ValueError("startup graph cap authorization must be a strict bool")
            walk_budget = self._speed * walk * elapsed
            budget = min(walk_budget, graph_budget) if graph_cap_active else walk_budget
            if not math.isfinite(budget):
                raise ValueError("distance budget is nonfinite")
            new_s = min(self._length, math.fsum((old_s, budget)))
            position = self._point_at(new_s)
            target = self._target_heading(new_s)
            error = _wrap(target - self._heading)
            limit = MAX_YAW_RATE_RAD_S * elapsed
            heading = _wrap(self._heading + max(-limit, min(limit, error)))
            traversed = self._traversed(old_s, new_s)
            self._position, self._s, self._heading = position, new_s, heading
            result = self._result(now, supplied, elapsed, old_position, old_s, budget, walk, "advance", traversed)
            result.update(original_walk_distance_budget_m=walk_budget,
                          previous_graph_forward_budget_m=graph_budget,
                          graph_cap_active=graph_cap_active)
            self._time, self._cache = now, result
            return copy.deepcopy(result)
        except Exception as error:
            self._fail(error)
            raise

    def hold(self, world_time, dt):
        """Cache a stationary canonical pose; does not create or reset a path."""
        try:
            self._ready()
            now, elapsed = self._clock(world_time, dt)
            if elapsed == 0 and self._cache is not None:
                return copy.deepcopy(self._cache)
            result = self._result(now, _number(dt, "World dt"), elapsed, self._position,
                                  self._s, 0., None, "hold", [])
            self._time, self._cache = now, result
            return copy.deepcopy(result)
        except Exception as error:
            self._fail(error)
            raise

    def cached_at(self, world_time):
        """Require an existing exact-time computation; never create or advance."""
        try:
            self._ready()
            now = _number(world_time, "requested cached World time")
            if self._cache is None or now != self._time:
                raise ValueError("no canonical computation exists at this exact World time")
            return copy.deepcopy(self._cache)
        except Exception as error:
            self._fail(error)
            raise
