#!/usr/bin/env python3
"""Verify exact shared-history prefix equivalence across diverging BFT branches."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_bft_shared_prefix(
    source: Path,
    branch: Path,
    count: int,
    state_path: Path,
    *,
    early_terminal: bool = False,
) -> dict:
    """Audit robot/target/pedestrian positions, actions, RGB hashes, and native GoTo bindings."""
    a = json.loads((source / "rollout/private/frames.json").read_text(encoding="utf-8"))
    b = json.loads((branch / "rollout/private/frames.json").read_text(encoding="utf-8"))
    at = [
        json.loads(x)
        for x in (source / "rollout/private/model_actions.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    bt = [
        json.loads(x)
        for x in (branch / "rollout/private/model_actions.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]

    result: dict = {
        "schema": "BFT_CANONICAL_PREFIX_REPLAY_AUDIT_V2",
        "source": str(source),
        "branch": str(branch),
        "prefix_steps": count,
        "source_result_sha256": None,
        "status": "FAILED",
    }
    errors = {"robot": 0.0, "target": 0.0, "pedestrian": 0.0, "action": 0.0, "time": 0.0}
    try:
        assert count >= 1 and len(a) > count and len(b) > count and len(at) >= count and len(bt) >= count
        for i in range(count):
            x, y = a[i], b[i]
            u, v = at[i], bt[i]
            assert x["step"] == y["step"] == u["frame"] == v["frame"] == i
            errors["robot"] = max(errors["robot"], math.dist(x["robot_position"], y["robot_position"]))
            errors["target"] = max(errors["target"], math.dist(x["target_position"], y["target_position"]))
            assert set(x["pedestrian_positions"]) == set(y["pedestrian_positions"])
            for name in x["pedestrian_positions"]:
                errors["pedestrian"] = max(
                    errors["pedestrian"],
                    math.dist(x["pedestrian_positions"][name], y["pedestrian_positions"][name]),
                )
            errors["action"] = max(errors["action"], math.dist(x["action"], y["action"]))
            errors["time"] = max(errors["time"], abs(float(x["timestamp"]) - float(y["timestamp"])))
            expected_rgb_sha = _sha256_file(source / "rollout/public" / f"{i:05d}.png")
            assert u["sensor_rgb_sha256"] == v["sensor_rgb_sha256"] == expected_rgb_sha
            assert v["prefix_replay"] is True

        assert errors["robot"] <= 0.001 and errors["target"] <= 0.001 and errors["pedestrian"] <= 0.001
        assert errors["action"] <= 1e-7 and errors["time"] <= 1e-6

        expected_routes: dict[tuple, str] = {}
        route_error = 0.0
        for i in range(count):
            for name, source_state in a[i]["character_states"].items():
                sn = source_state.get("native_navigation") or {}
                bn = b[i]["character_states"][name].get("native_navigation") or {}
                sp = sn.get("path_points") or []
                bp = bn.get("path_points") or []
                if not sp:
                    continue
                assert len(sp) == len(bp), (i, name, len(sp), len(bp))
                route_error = max(route_error, max(math.dist(px, py) for px, py in zip(sp, bp)))
                if sn.get("command") == "GoTo":
                    key = (name, sn["goto_index"], tuple(sn["command_parameters"]))
                    expected_routes.setdefault(
                        key,
                        hashlib.sha256(json.dumps(sp, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
                    )
        assert route_error <= 1e-5, route_error

        receipt = branch / "rollout/private/shared_native_route_bindings.jsonl"
        records = [json.loads(line) for line in receipt.read_text(encoding="utf-8").splitlines() if line.strip()] if receipt.is_file() else []
        for key, source_sha in expected_routes.items():
            assert any(
                r["character"] == key[0]
                and r["goto_index"] == key[1]
                and tuple(r["command_parameters"]) == key[2]
                and r["source_sha256"] == source_sha
                and r["source_episode"] == str(source)
                for r in records
            ), ("missing native planner binding", key)

        result.update(
            native_route_state_error_m=route_error,
            native_route_binding_count=len(records),
            native_route_binding_sha256=_sha256_file(receipt) if receipt.is_file() else None,
        )
        if early_terminal:
            source_term = json.loads((source / "rollout/private/termination.json").read_text(encoding="utf-8"))
            branch_term = json.loads((branch / "rollout/private/termination.json").read_text(encoding="utf-8"))
            assert len(at) == len(bt) == count and len(a) == len(b) == count + 1
            assert source_term["reason"] == branch_term["reason"] and source_term["actions"] == branch_term["actions"] == count
            assert json.loads(state_path.read_text(encoding="utf-8"))["status"] == "MODEL_FAILED"
            terminal_error = max(math.dist(a[count][k], b[count][k]) for k in ("robot_position", "target_position"))
            assert terminal_error <= 0.001, terminal_error
            errors["terminal_root"] = terminal_error

        result.update(
            status="PASS_EARLY_TERMINAL" if early_terminal else "PASS",
            max_differences=errors,
            sensor_sha_exact_frames=count,
            early_terminal=early_terminal,
        )
    except Exception as exc:
        result.update(error=str(exc), max_differences=errors)
        (branch / "prefix_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        raise

    (branch / "prefix_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    state_data = json.loads(state_path.read_text(encoding="utf-8"))
    state_data.update(
        prefix_audit_status=result["status"],
        prefix_replay_steps=count,
        prefix_audit_sha256=_sha256_file(branch / "prefix_audit.json"),
        prefix_early_terminal=early_terminal,
    )
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state_data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(state_path)
    print(f"PASS shared BFT prefix {branch.name} ({count} steps)", flush=True)
    return result


def main() -> None:
    source = Path(sys.argv[1])
    branch = Path(sys.argv[2])
    count = int(sys.argv[3])
    state_path = Path(sys.argv[4])
    early = "--early-terminal" in sys.argv[5:]
    verify_bft_shared_prefix(source, branch, count, state_path, early_terminal=early)


if __name__ == "__main__":
    main()
