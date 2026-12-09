"""Bind sibling native GoTo routes to the source branch before fork."""
import hashlib
import json
import math
import os
from pathlib import Path


def _key(index, parameters):
    return int(index), tuple(str(x) for x in parameters)


def _sha(points):
    return hashlib.sha256(json.dumps(points, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def source_routes_from_environment():
    source = os.environ.get("TRACKWAM_BFT_CANONICAL_EPISODE")
    if not source:
        return {}, None
    count = int(os.environ["TRACKWAM_BFT_PREFIX_STEPS"])
    frames = json.loads((Path(source) / "rollout/private/frames.json").read_text())
    if len(frames) < count + 1:
        raise RuntimeError("Canonical prefix source frames incomplete")
    routes = {}
    for frame in frames[:count + 1]:
        for name, state in frame.get("character_states", {}).items():
            native = state.get("native_navigation") or {}
            if native.get("command") != "GoTo" or not native.get("path_points"):
                continue
            key = _key(native["goto_index"], native["command_parameters"])
            points = [[float(x) for x in p] for p in native["path_points"]]
            if len(points) < 2 or not all(len(p) == 3 and all(math.isfinite(x) for x in p) for p in points):
                raise RuntimeError("Invalid canonical native route")
            if key in routes:
                if routes[key]["sha256"] != _sha(points):
                    raise RuntimeError("Canonical native route changed inside shared prefix")
                if routes[key]["character"] != name:
                    raise RuntimeError("Ambiguous native route key across characters")
            else:
                routes[key] = dict(character=name, points=points, sha256=_sha(points),
                                   source=str(source), first_frame=frame["step"])
    return routes, source


def bind_after_native_plan(command, routes, carb, output):
    parameters = tuple(str(x) for x in command.command)
    index = getattr(command, "goto_index", None)
    key = _key(index, parameters) if isinstance(index, int) and not isinstance(index, bool) else None
    if key not in routes:
        candidates = [candidate for candidate in routes if candidate[1] == parameters]
        if len(candidates) == 1:
            key = candidates[0]
        elif len(candidates) > 1:
            raise RuntimeError("Ambiguous canonical GoTo route without exact native goto index")
        else:
            return None
    route = routes[key]
    nav = command.navigation_manager
    current = [[float(x) for x in p] for p in nav.get_path_points()]
    if len(current) < 2:
        raise RuntimeError("Native route missing before canonical binding")
    source = route["points"]
    if math.dist(current[0], source[0]) > 0.05 or math.dist(current[-1], source[-1]) > 0.05:
        raise RuntimeError("Canonical route endpoints differ from native endpoints by more than 0.05m")
    nav.path_points = [carb.Float3(*p) for p in source]
    readback = [[float(x) for x in p] for p in nav.get_path_points()]
    if len(readback) != len(source) or any(math.dist(a, b) > 1e-6 for a, b in zip(readback, source)):
        raise RuntimeError("Canonical route native assignment failed readback")
    record = dict(schema="BFT_SHARED_NATIVE_ROUTE_BINDING_V1", character=route["character"],
                  goto_index=key[0], command_parameters=list(key[1]),
                  source_episode=route["source"], source_first_frame=route["first_frame"],
                  source_sha256=route["sha256"], raw_branch_sha256=_sha(current),
                  native_readback_sha256=_sha(readback), source_points=len(source),
                  raw_branch_points=len(current), source_start_error_m=math.dist(current[0], source[0]),
                  source_goal_error_m=math.dist(current[-1], source[-1]))
    destination = Path(output) / "private/shared_native_route_bindings.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    return record
