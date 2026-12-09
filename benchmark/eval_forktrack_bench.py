#!/usr/bin/env python3
"""Closed-loop evaluation harness for ForkTrack-Bench (STT, DT, BFT) in NVIDIA Isaac Sim 4.5.

Supports two execution backends seamlessly:
  1. Docker-host mode (default on hosts without `/isaac-sim`): runs each episode inside an
     isolated disposable NVIDIA Isaac Sim 4.5 container (`--gpus '"device=<sim_gpu_id>"'`)
     talking over localhost HTTP to `serve_policy.py`.
  2. Native container mode (when `/isaac-sim/python.sh` exists in `/`): runs `run_isaac.py`
     directly inside the active container while isolating per-episode NavMesh & Kit caches.

Sharding distributes remainder episodes/groups evenly across shards by default (`sum == 300`,
zero dropped episodes) and keeps every BFT branching cohort (`group_id`: branch0 -> branch1 -> ...)
on the same shard so `verify_shared_prefix.py` audits exact shared-history equivalence.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
import uuid

REPO_ROOT = Path(__file__).resolve().parents[1]
FORKTRACK_PKG = Path(__file__).resolve().parent / "forktrack"
CODE_SRC = FORKTRACK_PKG / "code"
SAGE_UTILS_SRC = FORKTRACK_PKG / "sage_utils"
PATCH_SRC = SAGE_UTILS_SRC / "patched_base_command.py"
POLICY_CLIENT_SRC = FORKTRACK_PKG / "policy_client.py"

PATCH_SHA256 = "ee2eb4c5091b22736ca76c794839c2bba7b0b8467a512aa3456bd555e9ca181b"
CONTAINER_PATCH_TARGET = Path(
    "/isaac-sim/extscache/omni.anim.people-0.7.9+107.3.3/omni/anim/people/scripts/commands/base_command.py"
)
DEFAULT_ISAAC_DOCKER_IMAGE = os.environ.get("ISAAC_DOCKER_IMAGE", "nvcr.io/nvidia/isaac-sim:4.5.0")

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.forktrack.finish_episode import score_episode  # noqa: E402
from benchmark.forktrack.verify_shared_prefix import verify_bft_shared_prefix  # noqa: E402
from benchmark.load_forktrack import download_forktrack_bench  # noqa: E402

ISAAC_RUNTIME_FLAGS = [
    "--steps",
    "300",
    "--inspection-views",
    "--time-profile",
    "evt-review-20hz",
    "--evt-action-compatibility",
    "--evt-camera-compatibility",
    "--adaptive-inspection-camera",
    "--candidate-profile",
    "record_only",
    "--character-speed-fraction",
    "1.0",
    "--walk-time-multiplier",
    "1.0",
    "--walk-retime-method",
    "native-unmodified",
    "--human-inspection-camera",
    "--human-static-path-guard",
    "--robot-oblique-inspection-camera",
    "-2.0",
    "0.0",
    "1.8",
    "--human-nav-radius",
    "0.25",
    "--authored-human-spawn",
    "--human-arrival-distance",
    "0.05",
    "--experimental-kinematic-human-root",
    "--max-evaluation-horizon",
    "--until-target-done",
    "--consistent-evt-navmesh-projection",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def stop_process_group(proc: subprocess.Popen | None, *, container_name: str | None = None) -> None:
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
            except Exception:
                pass
    if container_name:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


def wait_episode_with_watchdog(
    proc: subprocess.Popen,
    log_path: Path,
    evidence_path: Path,
    *,
    container_name: str | None = None,
    hard_seconds: int = 3600,
    quiet_seconds: int = 900,
    active_quiet_seconds: int = 300,
    poll_seconds: float = 3.0,
) -> int:
    """Monitor episode subprocess and terminate cleanly if simulator output stalls."""
    start = time.monotonic()
    wall_start = time.time()
    action_path = log_path.parent / "rollout/private/model_actions.jsonl"
    while True:
        rc = proc.poll()
        if rc is not None:
            return rc
        elapsed = time.monotonic() - start
        log_mtime = log_path.stat().st_mtime if log_path.exists() else wall_start
        action_stat = action_path.stat() if action_path.exists() else None
        active = bool(action_stat and action_stat.st_size > 0)
        quiet = time.time() - max(wall_start, log_mtime)
        action_quiet = (time.time() - action_stat.st_mtime) if (active and action_stat is not None) else None

        reason = None
        if elapsed > hard_seconds:
            reason = "episode_wall_timeout"
        elif active and action_quiet is not None and action_quiet > active_quiet_seconds:
            reason = "active_episode_quiet_timeout"
        elif (not active) and quiet > quiet_seconds:
            reason = "runtime_log_silent_timeout"

        if reason is not None:
            save_json(
                evidence_path,
                {
                    "reason": reason,
                    "elapsed_seconds": elapsed,
                    "quiet_seconds": quiet,
                    "action_quiet_seconds": action_quiet,
                    "pid": proc.pid,
                    "container_name": container_name,
                    "actions_started": active,
                },
            )
            stop_process_group(proc, container_name=container_name)
            return 124
        time.sleep(poll_seconds)


def resolve_suite_dataset_dir(forktrack_dir: Path | None, suite: str) -> Path:
    """Resolve `benchmark/<suite>` directory (or direct suite folder containing `manifest.json`)."""
    if forktrack_dir is None:
        local_default = Path("data/ForkTrack-Bench")
        if (local_default / "benchmark" / suite / "manifest.json").is_file():
            return (local_default / "benchmark" / suite).resolve()
        root = download_forktrack_bench(suites=[suite])
        return root / "benchmark" / suite

    resolved = forktrack_dir.expanduser().resolve()
    if (resolved / "benchmark" / suite / "manifest.json").is_file():
        return resolved / "benchmark" / suite
    if (resolved / suite / "manifest.json").is_file():
        return resolved / suite
    if (resolved / "manifest.json").is_file():
        return resolved
    raise FileNotFoundError(
        f"Could not find ForkTrack-Bench {suite!r} manifest.json under {resolved}. "
        "Pass the ForkTrack-Bench repo root or omit --forktrack-dir to download from Hugging Face."
    )


def split_items_evenly(items: list, split_num: int, split_id: int, *, drop_remainder: bool = False) -> list:
    """Partition `items` into `split_num` contiguous shards; distributes remainder evenly by default."""
    if split_num < 1:
        raise ValueError(f"--split-num must be >= 1, got {split_num}")
    if not (0 <= split_id < split_num):
        raise ValueError(f"--split-id must be in [0, {split_num - 1}], got {split_id}")
    total = len(items)
    base = total // split_num
    rem = 0 if drop_remainder else (total % split_num)
    start = split_id * base + min(split_id, rem)
    end = start + base + (1 if split_id < rem else 0)
    return items[start:end]


def select_suite_entries(
    suite: str,
    suite_dir: Path,
    *,
    split_num: int,
    split_id: int,
    drop_remainder: bool = False,
    max_episodes: int = 0,
    episode_ids: list[str] | None = None,
) -> list[dict]:
    """Load, verify, and shard manifest entries while keeping BFT branching groups intact."""
    manifest = json.loads((suite_dir / "manifest.json").read_text(encoding="utf-8"))
    all_eps: list[dict] = manifest["episodes"] if isinstance(manifest, dict) else manifest

    if episode_ids:
        wanted = set(episode_ids)
        if suite == "bft":
            # Include complete BFT groups for any requested episode_id (or ensure branch0 precedes branch>0)
            wanted_groups = {e["group_id"] for e in all_eps if e["episode_id"] in wanted}
            filtered = [e for e in all_eps if e["group_id"] in wanted_groups]
        else:
            filtered = [e for e in all_eps if e["episode_id"] in wanted]
    else:
        filtered = list(all_eps)

    if suite == "bft":
        groups_order: list[str] = []
        by_group: dict[str, list[dict]] = {}
        for entry in filtered:
            gid = entry["group_id"]
            if gid not in by_group:
                groups_order.append(gid)
                by_group[gid] = []
            by_group[gid].append(entry)
        for gid in groups_order:
            by_group[gid].sort(key=lambda x: int(x["branch"]))
        shard_groups = split_items_evenly(groups_order, split_num, split_id, drop_remainder=drop_remainder)
        entries = [e for gid in shard_groups for e in by_group[gid]]
    else:
        entries = split_items_evenly(filtered, split_num, split_id, drop_remainder=drop_remainder)

    if max_episodes > 0:
        entries = entries[:max_episodes]

    for entry in entries:
        rel_path = entry.get("path") or entry.get("recipe")
        if not rel_path:
            raise KeyError(f"Episode entry {entry.get('episode_id')} missing 'path'/'recipe'")
        recipe_file = suite_dir / rel_path
        if not recipe_file.is_file():
            raise FileNotFoundError(f"Missing episode recipe file: {recipe_file}")
        actual_sha = sha256_file(recipe_file)
        if actual_sha != entry["recipe_sha256"]:
            raise RuntimeError(
                f"Recipe SHA256 mismatch for {entry['episode_id']}: {actual_sha} != {entry['recipe_sha256']}"
            )
    return entries


def detect_docker_image(requested: str) -> str:
    """Resolve the Isaac Sim 4.5 Docker image tag."""
    if requested and requested != "auto":
        return requested
    return DEFAULT_ISAAC_DOCKER_IMAGE


def default_gpu_from_env() -> str:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis and vis not in ("all", "void", "-1"):
        return vis.split(",")[0].strip()
    return "0"


def resolve_render_gpu_index(sim_gpu_id: str) -> str:
    """Map a GPU index or UUID to its host nvidia-smi integer index for native container Vulkan."""
    if sim_gpu_id.isdigit():
        return sim_gpu_id
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True,
    )
    for line in out.strip().splitlines():
        idx, uuid_str = [x.strip() for x in line.split(",", 1)]
        if sim_gpu_id in (idx, uuid_str):
            return idx
    raise RuntimeError(f"Could not resolve GPU {sim_gpu_id!r} via nvidia-smi")


def setup_native_container_links(work_dir: Path, sage3d_dir: Path, flux_dir: Path) -> None:
    """Configure `/workspace/SAGE-3D_Official`, `/workspace/FLUX`, and `omni.anim.people` patch inside a container."""
    if sha256_file(PATCH_SRC) != PATCH_SHA256:
        raise RuntimeError(f"Bundled patched_base_command.py SHA256 mismatch: {PATCH_SRC}")

    def _ensure_link(link_path: Path, target: Path, *, rotating: bool = False) -> None:
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.is_symlink():
            if link_path.resolve() == target.resolve():
                return
            if not rotating:
                raise RuntimeError(f"Unexpected existing symlink: {link_path} -> {link_path.resolve()}")
            link_path.unlink()
        elif link_path.exists():
            if link_path.is_dir() and not any(link_path.iterdir()):
                link_path.rmdir()
            else:
                backup = link_path.with_name(link_path.name + ".image-preserved")
                if not backup.exists():
                    link_path.rename(backup)
                else:
                    return
        link_path.symlink_to(target, target_is_directory=target.is_dir())

    if (sage3d_dir / "SAGE-3D_data").is_dir():
        _ensure_link(Path("/workspace/SAGE-3D_Official"), sage3d_dir)
    else:
        Path("/workspace/SAGE-3D_Official").mkdir(parents=True, exist_ok=True)
        _ensure_link(Path("/workspace/SAGE-3D_Official/SAGE-3D_data"), sage3d_dir)

    ws_flux = Path("/workspace/FLUX")
    if ws_flux.is_symlink():
        ws_flux.unlink()
    ws_flux.mkdir(parents=True, exist_ok=True)
    for child in flux_dir.iterdir():
        if child.name in ("logs_formal_v3", "sage_utils"):
            continue
        _ensure_link(ws_flux / child.name, child, rotating=True)
    _ensure_link(ws_flux / "sage_utils", SAGE_UTILS_SRC, rotating=True)
    (work_dir / "default_logs").mkdir(parents=True, exist_ok=True)
    _ensure_link(ws_flux / "logs_formal_v3", work_dir / "default_logs", rotating=True)

    if not CONTAINER_PATCH_TARGET.is_file():
        raise FileNotFoundError(f"Expected Isaac Sim 4.5 extension file missing: {CONTAINER_PATCH_TARGET}")
    if sha256_file(CONTAINER_PATCH_TARGET) != PATCH_SHA256:
        CONTAINER_PATCH_TARGET.write_bytes(PATCH_SRC.read_bytes())


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_policy_server(policy_url: str, *, server_proc: subprocess.Popen | None = None, timeout_s: float = 300.0) -> dict:
    deadline = time.monotonic() + timeout_s
    health_url = policy_url.rstrip("/") + "/health"
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if server_proc is not None and server_proc.poll() is not None:
            raise RuntimeError(f"serve_policy.py exited prematurely with code {server_proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=5.0) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
        time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting for policy server at {health_url} (last error: {last_err})")


def summarize_suite_results(suite: str, results_dir: Path) -> dict:
    """Aggregate SR, TR, CR, and BFT shared-prefix audit statistics across `results/*.json`."""
    files = sorted(results_dir.glob("*.json"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    valid = [r for r in records if r.get("status") in ("SUCCESS", "MODEL_FAILED")]
    running = [r for r in records if r.get("status") == "RUNNING"]
    infra = [r for r in records if r.get("status") not in ("SUCCESS", "MODEL_FAILED", "RUNNING")]

    n = len(valid)
    sr = 100.0 * sum(1 for r in valid if r["status"] == "SUCCESS") / max(1, n)
    tr = 100.0 * sum(float(r.get("following_rate", 0.0)) for r in valid) / max(1, n)
    cr = 100.0 * sum(1 for r in valid if bool(r.get("collision"))) / max(1, n)
    reasons = Counter((r.get("termination") or {}).get("reason", "unknown") for r in valid)

    summary: dict[str, object] = {
        "suite": suite,
        "valid_episodes": n,
        "total_result_files": len(files),
        "running_episodes": len(running),
        "infra_or_excluded_episodes": len(infra),
        "SR": round(sr, 2),
        "TR": round(tr, 2),
        "CR": round(cr, 2),
        "termination_reasons": dict(reasons),
    }

    if suite == "bft":
        branches = [r for r in valid if int(r.get("branch", 0)) > 0]
        prefix_ok = sum(1 for r in branches if str(r.get("prefix_audit_status", "")).startswith("PASS"))
        summary["bft_prefix_pass"] = f"{prefix_ok}/{len(branches)}"

        by_group: dict[str, list[dict]] = {}
        for r in records:
            gid = r.get("group_id")
            if gid:
                by_group.setdefault(gid, []).append(r)
        group_valid_eps: list[dict] = []
        valid_group_count = 0
        for gid, grp in by_group.items():
            all_terminal = all(x.get("status") in ("SUCCESS", "MODEL_FAILED") for x in grp)
            all_prefix = all(
                int(x.get("branch", 0)) == 0 or str(x.get("prefix_audit_status", "")).startswith("PASS") for x in grp
            )
            if all_terminal and all_prefix:
                valid_group_count += 1
                group_valid_eps.extend(grp)
        gn = len(group_valid_eps)
        summary["bft_valid_groups"] = f"{valid_group_count}/{len(by_group)}"
        summary["bft_group_valid_episodes"] = gn
        if gn > 0:
            summary["bft_group_SR"] = round(100.0 * sum(1 for r in group_valid_eps if r["status"] == "SUCCESS") / gn, 2)
            summary["bft_group_TR"] = round(
                100.0 * sum(float(r.get("following_rate", 0.0)) for r in group_valid_eps) / gn, 2
            )
            summary["bft_group_CR"] = round(
                100.0 * sum(1 for r in group_valid_eps if bool(r.get("collision"))) / gn, 2
            )
    return summary


def evaluate_suite(
    suite: str,
    args: argparse.Namespace,
    *,
    policy_url: str,
    backend: str,
    docker_image: str | None,
    sage3d_dir: Path,
    flux_dir: Path,
) -> dict:
    suite_out = (args.save_path / suite).resolve() if args.suite == "all" else args.save_path.resolve()
    results_dir = suite_out / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.summarize_only:
        summary = summarize_suite_results(suite, results_dir)
        save_json(suite_out / "summary.json", summary)
        return summary

    suite_dataset_dir = resolve_suite_dataset_dir(args.forktrack_dir, suite)
    entries = select_suite_entries(
        suite,
        suite_dataset_dir,
        split_num=args.split_num,
        split_id=args.split_id,
        drop_remainder=args.drop_remainder_splits,
        max_episodes=args.max_episodes,
        episode_ids=args.episode_ids,
    )

    shard_work = suite_out / f"shard_{args.split_id}"
    if shard_work.exists():
        shard_work = suite_out / f"shard_{args.split_id}_{int(time.time())}"
    shard_work.mkdir(parents=True, exist_ok=False)
    for sub in ("cache", "nv_cache", "default_logs"):
        (shard_work / sub).mkdir(parents=True, exist_ok=True)
    save_json(shard_work / "membership.json", entries)

    render_index = "0"
    native_base_env = os.environ.copy()
    if backend == "native":
        setup_native_container_links(shard_work, sage3d_dir, flux_dir)
        render_index = resolve_render_gpu_index(args.sim_gpu_id)
        kit_root = shard_work / "kit"
        omni_cfg = shard_work / "omni_config"
        omni_cfg.mkdir(exist_ok=True)
        (omni_cfg / "omniverse.toml").write_text(
            "[paths]\n"
            f"data_root = {json.dumps(str(shard_work / 'omni_data'))}\n"
            f"cache_root = {json.dumps(str(shard_work / 'omni_cache'))}\n"
            f"logs_root = {json.dumps(str(shard_work / 'omni_logs'))}\n",
            encoding="utf-8",
        )
        native_base_env.update(
            TRACKWAM_KIT_ROOT=str(kit_root),
            OMNI_CONFIG_PATH=str(omni_cfg),
            XDG_DATA_HOME=str(shard_work / "xdg_data"),
        )

    print(
        f"[ForkTrack-Bench] Suite={suite.upper()} | Shard={args.split_id}/{args.split_num} | "
        f"Episodes={len(entries)} | Backend={backend} | SimGPU={args.sim_gpu_id} | Policy={policy_url}",
        flush=True,
    )

    consecutive_startup_failures = 0
    for idx, entry in enumerate(entries):
        ep_id = entry["episode_id"]
        state_path = results_dir / f"{ep_id}.json"
        if state_path.is_file() and not args.overwrite:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
            if prev.get("status") in ("SUCCESS", "MODEL_FAILED"):
                print(f"[{suite.upper()} {idx + 1}/{len(entries)}] SKIP {ep_id} ({prev['status']})", flush=True)
                continue

        prefix_source: Path | None = None
        prefix_steps = 0
        prefix_early = False
        if suite == "bft" and int(entry["branch"]) > 0:
            canonical_id = ep_id.rsplit("branch", 1)[0] + "branch0"
            src_state = results_dir / f"{canonical_id}.json"
            src_info = json.loads(src_state.read_text(encoding="utf-8")) if src_state.is_file() else {}
            target_steps = int(round(float(entry["shared_history_seconds"]) * 20)) + 1
            src_actions = int(src_info.get("actions", 0))
            src_valid = src_info.get("status") in ("SUCCESS", "MODEL_FAILED")
            if not src_valid or src_actions < 1:
                save_json(
                    state_path,
                    {
                        **entry,
                        "status": "NOT_EVALUATED_SHARED_PREFIX_SOURCE",
                        "source_episode": canonical_id,
                        "source_status": src_info.get("status"),
                        "source_actions": src_info.get("actions"),
                        "required_prefix_steps": target_steps,
                    },
                )
                print(f"[{suite.upper()} {idx + 1}/{len(entries)}] {ep_id} -> NOT_EVALUATED_SHARED_PREFIX_SOURCE", flush=True)
                continue
            prefix_source = Path(src_info["output"]).resolve()
            prefix_early = src_actions < target_steps
            if prefix_early and src_info["status"] != "MODEL_FAILED":
                raise RuntimeError(f"Early-terminating BFT source {canonical_id} must have status MODEL_FAILED")
            prefix_steps = src_actions if prefix_early else target_steps

        ep_dir = shard_work / ep_id
        ep_dir.mkdir(parents=True, exist_ok=False)
        (ep_dir / "tmp").mkdir()
        info = {
            **entry,
            "shard": args.split_id,
            "num_shards": args.split_num,
            "output": str(ep_dir),
            "status": "RUNNING",
            "method": args.method_name,
            "suite": suite,
        }
        save_json(state_path, info)

        proc: subprocess.Popen | None = None
        container_name: str | None = None
        try:
            rel_recipe = entry.get("path") or entry["recipe"]
            shutil.copytree(CODE_SRC, ep_dir / "code")
            shutil.copyfile(POLICY_CLIENT_SRC, ep_dir / "code/forktrack_policy_client.py")
            shutil.copyfile(suite_dataset_dir / rel_recipe, ep_dir / "code/episode_override.json")

            if suite == "stt":
                task_mode = "stt"
            elif suite == "dt":
                task_mode = "dt"
            else:
                task_mode = entry.get("mode") or ("stt" if entry.get("kind") == "single" else "dt")

            trace_path = ep_dir / "rollout/private/model_actions.jsonl"
            session_id = f"ft_{suite}_{args.split_id}_{ep_id}"
            isaac_cmd = [
                "/isaac-sim/python.sh",
                str(ep_dir / "code/run_isaac.py"),
                "--episode",
                str(ep_dir / "code/episode_override.json"),
                "--scene-id",
                entry["scene"],
                "--task",
                task_mode,
                "--output",
                str(ep_dir / "rollout"),
                *ISAAC_RUNTIME_FLAGS,
                "--policy",
                "/isaac-sim/kit/python/bin/python3",
                "-u",
                str(ep_dir / "code/forktrack_policy_client.py"),
                "--policy-url",
                policy_url,
                "--trace",
                str(trace_path),
                "--session-id",
                session_id,
                "--noise-mode",
                "zero",
            ]
            save_json(ep_dir / "command.json", isaac_cmd)

            t_ep = time.time()
            if backend == "docker":
                assert docker_image is not None
                container_name = f"trackwam_ft_{suite}_s{args.split_id}_{uuid.uuid4().hex[:8]}"
                sage_mount = (
                    f"{sage3d_dir}:/workspace/SAGE-3D_Official:ro"
                    if (sage3d_dir / "SAGE-3D_data").is_dir()
                    else f"{sage3d_dir}:/workspace/SAGE-3D_Official/SAGE-3D_data:ro"
                )
                host_ug = f"{os.getuid()}:{os.getgid()}"
                container_script = (
                    f"trap 'chown -R {host_ug} {shlex.quote(str(ep_dir))} {shlex.quote(str(shard_work))} "
                    f"2>/dev/null || true' EXIT; {shlex.join(isaac_cmd)}"
                )
                docker_cmd = [
                    "docker",
                    "run",
                    "--rm",
                    "--name",
                    container_name,
                    "--network",
                    "host",
                    "--runtime=nvidia",
                    "--gpus",
                    f"device={args.sim_gpu_id}",
                    "-e",
                    "ACCEPT_EULA=Y",
                    "-e",
                    "PRIVACY_CONSENT=Y",
                    "-e",
                    "EXP_PATH=/isaac-sim/apps",
                    "-e",
                    "PYTHONNOUSERSITE=1",
                    "-e",
                    "PYTHONDONTWRITEBYTECODE=1",
                    "-e",
                    "PYTHONUNBUFFERED=1",
                    "-e",
                    "SAVE_VIDEO=0",
                    "-e",
                    "TRACKWAM_ACTOR_BINDING_PROOF=1",
                    "-e",
                    "TRACKWAM_PREWARMUP_DISABLE_ROBOT_COLLISION=1",
                    "-e",
                    "TRACKWAM_RENDER_GPU=0",
                    "-e",
                    f"TRACKWAM_COLLECTOR_LOG_ROOT={ep_dir / 'collector_logs'}",
                    "-e",
                    f"TRACKWAM_EPISODE_ROOT={ep_dir}",
                    "-v",
                    f"{flux_dir}:/workspace/FLUX:ro",
                    "-v",
                    f"{SAGE_UTILS_SRC}:/workspace/FLUX/sage_utils:ro",
                    "-v",
                    sage_mount,
                    "-v",
                    f"{suite_out}:{suite_out}",
                    "-v",
                    f"{shard_work / 'default_logs'}:/workspace/FLUX/logs_formal_v3",
                    "-v",
                    f"{shard_work / 'cache'}:/root/.cache",
                    "-v",
                    f"{shard_work / 'nv_cache'}:/root/.nv",
                    "-v",
                    f"{ep_dir / 'tmp'}:/tmp",
                    "-v",
                    f"{PATCH_SRC}:{CONTAINER_PATCH_TARGET}:ro",
                    "-w",
                    "/workspace",
                    "--entrypoint",
                    "bash",
                    docker_image,
                    "-c",
                    container_script,
                ]
                if prefix_source is not None:
                    # Insert BFT shared-prefix env vars and ensure canonical source is mounted even if outside suite_out
                    idx_w = docker_cmd.index("-w")
                    extra_bft = [
                        "-e",
                        f"TRACKWAM_BFT_CANONICAL_EPISODE={prefix_source}",
                        "-e",
                        f"TRACKWAM_BFT_PREFIX_STEPS={prefix_steps}",
                    ]
                    if not prefix_source.is_relative_to(suite_out):
                        extra_bft.extend(["-v", f"{prefix_source}:{prefix_source}:ro"])
                    docker_cmd[idx_w:idx_w] = extra_bft

                with (ep_dir / "runtime.log").open("x", encoding="utf-8") as log:
                    proc = subprocess.Popen(
                        docker_cmd,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    rc = wait_episode_with_watchdog(
                        proc,
                        ep_dir / "runtime.log",
                        ep_dir / "watchdog_timeout.json",
                        container_name=container_name,
                        hard_seconds=args.episode_timeout,
                    )
            else:
                sim_env = dict(
                    native_base_env,
                    TRACKWAM_ACTOR_BINDING_PROOF="1",
                    TRACKWAM_PREWARMUP_DISABLE_ROBOT_COLLISION="1",
                    TRACKWAM_RENDER_GPU=render_index,
                    TRACKWAM_COLLECTOR_LOG_ROOT=str(ep_dir / "collector_logs"),
                    TRACKWAM_EPISODE_ROOT=str(ep_dir),
                    CUDA_VISIBLE_DEVICES=str(args.sim_gpu_id),
                    ACCEPT_EULA="Y",
                    PRIVACY_CONSENT="Y",
                    EXP_PATH="/isaac-sim/apps",
                    PYTHONNOUSERSITE="1",
                    PYTHONDONTWRITEBYTECODE="1",
                    PYTHONUNBUFFERED="1",
                    SAVE_VIDEO="0",
                    XDG_CACHE_HOME=str(shard_work / "cache"),
                    CUDA_CACHE_PATH=str(shard_work / "nv_cache"),
                    TMPDIR=str(ep_dir / "tmp"),
                )
                if prefix_source is not None:
                    sim_env.update(
                        TRACKWAM_BFT_CANONICAL_EPISODE=str(prefix_source),
                        TRACKWAM_BFT_PREFIX_STEPS=str(prefix_steps),
                    )
                with (ep_dir / "runtime.log").open("x", encoding="utf-8") as log:
                    proc = subprocess.Popen(
                        isaac_cmd,
                        cwd="/workspace",
                        env=sim_env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    rc = wait_episode_with_watchdog(
                        proc,
                        ep_dir / "runtime.log",
                        ep_dir / "watchdog_timeout.json",
                        hard_seconds=args.episode_timeout,
                    )

            (ep_dir / "process_exit.txt").write_text(str(rc) + "\n", encoding="utf-8")
            info.update(process_exit=rc, runtime_wall_seconds=round(time.time() - t_ep, 2))
            save_json(state_path, info)

            scored = score_episode(ep_dir, state_path, suite=suite, save_video=args.save_video)
            if prefix_source is not None and scored.get("status") in ("SUCCESS", "MODEL_FAILED"):
                verify_bft_shared_prefix(
                    prefix_source,
                    ep_dir,
                    prefix_steps,
                    state_path,
                    early_terminal=prefix_early,
                )
        except KeyboardInterrupt:
            stop_process_group(proc, container_name=container_name)
            raise
        except Exception as exc:
            stop_process_group(proc, container_name=container_name)
            (ep_dir / "driver_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            info.update(status="INFRA_FAILED", error=str(exc))
            save_json(state_path, info)

        res = json.loads(state_path.read_text(encoding="utf-8"))
        cur_sum = summarize_suite_results(suite, results_dir)
        prefix_note = f" prefix={res['prefix_audit_status']}" if "prefix_audit_status" in res else ""
        print(
            f"[ForkTrack {suite.upper()} | {idx + 1}/{len(entries)}] {ep_id} -> {res.get('status')} "
            f"(ep_TR={100.0 * float(res.get('following_rate', 0.0)):.1f}%, col={res.get('collision')}, "
            f"steps={res.get('actions')}, {res.get('runtime_wall_seconds', 0):.1f}s{prefix_note}) | "
            f"SR={cur_sum['SR']:.2f}% | TR={cur_sum['TR']:.2f}% | CR={cur_sum['CR']:.2f}%",
            flush=True,
        )

        if res.get("status") == "INFRA_FAILED" and not (ep_dir / "rollout/public/00000.png").exists():
            consecutive_startup_failures += 1
            if consecutive_startup_failures >= 2:
                raise RuntimeError(
                    f"Two consecutive simulator startup failures; inspect {ep_dir / 'runtime.log'}."
                )
        else:
            consecutive_startup_failures = 0

    summary = summarize_suite_results(suite, results_dir)
    save_json(suite_out / "summary.json", summary)
    print(f"[ForkTrack-Bench] {suite.upper()} Summary: {json.dumps(summary)}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Closed-loop ForkTrack-Bench (STT / DT / BFT) evaluation in NVIDIA Isaac Sim 4.5."
    )
    parser.add_argument(
        "--suite",
        choices=("stt", "dt", "bft", "all"),
        default="stt",
        help="Evaluation suite to run (default: stt).",
    )
    parser.add_argument(
        "--forktrack-dir",
        type=Path,
        default=None,
        help="Local ForkTrack-Bench directory (auto-downloaded from Hugging Face if omitted).",
    )
    parser.add_argument(
        "--sage3d-dir",
        type=Path,
        default=Path(os.environ.get("FORKTRACK_SAGE3D_DIR", "/workspace/SAGE-3D_Official")),
        help="Path to SAGE-3D_Official (or SAGE-3D_data) containing 3DGS USDZ scenes and collision meshes.",
    )
    parser.add_argument(
        "--assets-dir",
        "--flux-dir",
        dest="flux_dir",
        type=Path,
        default=Path(os.environ.get("FORKTRACK_ASSETS_DIR", os.environ.get("FORKTRACK_FLUX_DIR", "/workspace/FLUX"))),
        help="Path to SAGE-3D / Isaac Sim 4.5 character & robot USD assets directory.",
    )
    parser.add_argument(
        "--save-path",
        type=Path,
        default=None,
        help="Output directory for episode results, rollout logs, and summary.json (default: outputs/forktrack_<suite>).",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Optional comma-separated GPU IDs for single-command multi-GPU parallel sharding (e.g. '0,1,2,3').",
    )
    parser.add_argument(
        "--policy-url",
        type=str,
        default=None,
        help="URL of a running serve_policy.py instance (e.g. http://127.0.0.1:8765). "
        "If omitted, serve_policy.py is auto-launched locally.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional local trackwam_v1_baseline.pt path (when auto-launching policy server).")
    parser.add_argument("--source", choices=("hf", "modelscope"), default="hf", help="Weight hub when auto-launching policy server.")
    parser.add_argument("--dinov2-weights", type=Path, default=None, help="Optional local dinov2_vits14_pretrain.pth path.")
    parser.add_argument("--model-gpu-id", type=str, default=None, help="GPU ID for auto-launched serve_policy.py (defaults to --sim-gpu-id).")
    parser.add_argument(
        "--sim-gpu-id",
        type=str,
        default=default_gpu_from_env(),
        help="GPU index or UUID for Isaac Sim (defaults to first GPU in CUDA_VISIBLE_DEVICES, or 0).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "docker", "native"),
        default="auto",
        help="Execution backend: 'docker' on host, 'native' when already inside an Isaac Sim 4.5 container.",
    )
    parser.add_argument(
        "--isaac-docker-image",
        type=str,
        default=DEFAULT_ISAAC_DOCKER_IMAGE,
        help="Isaac Sim 4.5 / SAGE-3D Docker image for --backend docker (default: $ISAAC_DOCKER_IMAGE or nvcr.io/nvidia/isaac-sim:4.5.0).",
    )
    parser.add_argument("--split-num", type=int, default=1, help="Total number of evaluation shards (default: 1).")
    parser.add_argument("--split-id", type=int, default=0, help="0-based shard index in [0, split_num - 1] (default: 0).")
    parser.add_argument(
        "--drop-remainder-splits",
        action="store_true",
        help="Truncate total // split_num instead of distributing remainder episodes/groups evenly.",
    )
    parser.add_argument("--max-episodes", type=int, default=0, help="Optional cap on evaluated episodes per suite (0 = full shard).")
    parser.add_argument("--episode-ids", nargs="+", default=None, help="Optional list of specific episode_id values to run.")
    parser.add_argument("--episode-timeout", type=int, default=3600, help="Hard per-episode wall-clock timeout in seconds (default: 3600).")
    parser.add_argument("--save-video", action="store_true", help="Encode 1280x544 dual-view MP4 per episode using ffmpeg.")
    parser.add_argument("--overwrite", action="store_true", help="Re-run episodes even if terminal results/*.json already exist.")
    parser.add_argument("--summarize-only", action="store_true", help="Only aggregate existing results/*.json into summary.json.")
    parser.add_argument("--method-name", type=str, default="TrackWAM-v1", help="Method label recorded in result JSONs.")
    return parser


def run_multi_gpu_forktrack(args: argparse.Namespace, gpu_list: list[str], suites: tuple[str, ...]) -> None:
    """Fan out one shard worker per GPU in `gpu_list` and merge suite summaries automatically."""
    num_shards = len(gpu_list)
    print(
        f"[ForkTrack-Bench] Launching {num_shards}-GPU parallel evaluation on GPUs={gpu_list} for suites={suites}",
        flush=True,
    )
    args.save_path.mkdir(parents=True, exist_ok=True)
    procs: list[subprocess.Popen] = []
    try:
        for sid, gpu_id in enumerate(gpu_list):
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--suite",
                args.suite,
                "--sage3d-dir",
                str(args.sage3d_dir),
                "--assets-dir",
                str(args.flux_dir),
                "--save-path",
                str(args.save_path),
                "--backend",
                args.backend,
                "--isaac-docker-image",
                args.isaac_docker_image,
                "--split-num",
                str(num_shards),
                "--split-id",
                str(sid),
                "--sim-gpu-id",
                gpu_id,
                "--model-gpu-id",
                gpu_id,
                "--source",
                args.source,
                "--episode-timeout",
                str(args.episode_timeout),
                "--method-name",
                args.method_name,
            ]
            if args.forktrack_dir is not None:
                cmd.extend(["--forktrack-dir", str(args.forktrack_dir)])
            if args.policy_url is not None:
                cmd.extend(["--policy-url", args.policy_url])
            if args.checkpoint is not None:
                cmd.extend(["--checkpoint", str(args.checkpoint)])
            if args.dinov2_weights is not None:
                cmd.extend(["--dinov2-weights", str(args.dinov2_weights)])
            if args.drop_remainder_splits:
                cmd.append("--drop-remainder-splits")
            if args.max_episodes > 0:
                cmd.extend(["--max-episodes", str(args.max_episodes)])
            if args.episode_ids:
                cmd.extend(["--episode-ids", *args.episode_ids])
            if args.save_video:
                cmd.append("--save-video")
            if args.overwrite:
                cmd.append("--overwrite")

            log_file = (args.save_path.resolve() / f"worker_gpu{gpu_id}_s{sid}.log").open("a", encoding="utf-8")
            procs.append(subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True))

        print("  [info] Initializing Isaac Sim workers; live SR/TR/CR will print after each episode...", flush=True)
        seen_done: dict[str, set[str]] = {s: set() for s in suites}
        for s in suites:
            s_out = (args.save_path / s).resolve() if args.suite == "all" else args.save_path.resolve()
            for jf in sorted((s_out / "results").glob("*.json")):
                try:
                    rec = json.loads(jf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if rec.get("status") and rec.get("status") != "RUNNING":
                    seen_done[s].add(jf.stem)

        def _drain_forktrack_episodes() -> None:
            for s in suites:
                s_out = (args.save_path / s).resolve() if args.suite == "all" else args.save_path.resolve()
                r_dir = s_out / "results"
                if not r_dir.is_dir():
                    continue
                new_recs: list[dict] = []
                for jf in sorted(r_dir.glob("*.json")):
                    if jf.stem in seen_done[s]:
                        continue
                    try:
                        rec = json.loads(jf.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if rec.get("status") and rec.get("status") != "RUNNING":
                        seen_done[s].add(jf.stem)
                        new_recs.append(rec)
                if new_recs:
                    cur_sum = summarize_suite_results(s, r_dir)
                    for rec in new_recs:
                        p_note = f" prefix={rec['prefix_audit_status']}" if "prefix_audit_status" in rec else ""
                        print(
                            f"[ForkTrack {s.upper()} | {cur_sum['valid_episodes']}] {rec.get('episode_id')} -> {rec.get('status')} "
                            f"(ep_TR={100.0 * float(rec.get('following_rate', 0.0)):.1f}%, col={rec.get('collision')}, "
                            f"steps={rec.get('actions')}{p_note}) | "
                            f"SR={cur_sum['SR']:.2f}% | TR={cur_sum['TR']:.2f}% | CR={cur_sum['CR']:.2f}%",
                            flush=True,
                        )

        while True:
            rcs = [p.poll() for p in procs]
            _drain_forktrack_episodes()
            if all(rc is not None for rc in rcs):
                _drain_forktrack_episodes()
                failed = [(i, rc) for i, rc in enumerate(rcs) if rc != 0]
                if failed:
                    raise RuntimeError(
                        f"Multi-GPU shard worker(s) failed: {failed}. Inspect {args.save_path}/worker_gpu*.log"
                    )
                break
            bad = [(i, rc) for i, rc in enumerate(rcs) if rc is not None and rc != 0]
            if bad:
                raise RuntimeError(f"Shard worker exited early with error {bad}; inspect {args.save_path}/worker_gpu*.log")
            time.sleep(1.0)

        for s in suites:
            suite_out = (args.save_path / s).resolve() if args.suite == "all" else args.save_path.resolve()
            summary = summarize_suite_results(s, suite_out / "results")
            save_json(suite_out / "summary.json", summary)
            print(f"[ForkTrack-Bench DONE] {s.upper()} Summary: {json.dumps(summary)}", flush=True)
    finally:
        for p in procs:
            stop_process_group(p)


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.save_path is None:
        args.save_path = Path("outputs/forktrack") if args.suite == "all" else Path(f"outputs/forktrack_{args.suite}")
    suites = ("stt", "dt", "bft") if args.suite == "all" else (args.suite,)

    if args.summarize_only:
        all_summaries = {}
        for s in suites:
            suite_out = (args.save_path / s).resolve() if args.suite == "all" else args.save_path.resolve()
            summary = summarize_suite_results(s, suite_out / "results")
            save_json(suite_out / "summary.json", summary)
            all_summaries[s] = summary
            print(json.dumps(summary, indent=2), flush=True)
        return

    if args.gpus:
        gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
        if len(gpu_list) > 1 and args.split_num == 1:
            run_multi_gpu_forktrack(args, gpu_list, suites)
            return
        if len(gpu_list) == 1:
            args.sim_gpu_id = gpu_list[0]

    sage3d_dir = args.sage3d_dir.expanduser().resolve()
    flux_dir = args.flux_dir.expanduser().resolve()
    if not sage3d_dir.is_dir():
        raise FileNotFoundError(
            f"--sage3d-dir does not exist: {sage3d_dir}. "
            "Point it to your SAGE-3D_Official / SAGE-3D_data scenes directory."
        )
    if not flux_dir.is_dir():
        raise FileNotFoundError(
            f"--assets-dir does not exist: {flux_dir}. "
            "Point it to your Isaac Sim 4.5 character & robot USD assets directory."
        )

    if args.backend == "auto":
        backend = "native" if Path("/isaac-sim/python.sh").is_file() else "docker"
    else:
        backend = args.backend
    docker_image = detect_docker_image(args.isaac_docker_image) if backend == "docker" else None

    server_proc: subprocess.Popen | None = None
    policy_url = args.policy_url
    args.save_path.mkdir(parents=True, exist_ok=True)
    try:
        if policy_url is None:
            port = find_free_port()
            policy_url = f"http://127.0.0.1:{port}"
            model_gpu = args.model_gpu_id if args.model_gpu_id is not None else args.sim_gpu_id
            srv_cmd = [
                sys.executable,
                "-u",
                str(REPO_ROOT / "serve_policy.py"),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--mode",
                "rgb",
                "--noise-mode",
                "zero",
                "--source",
                args.source,
            ]
            if args.checkpoint is not None:
                srv_cmd.extend(["--checkpoint", str(args.checkpoint.expanduser().resolve())])
            if args.dinov2_weights is not None:
                srv_cmd.extend(["--dinov2-weights", str(args.dinov2_weights.expanduser().resolve())])

            srv_env = os.environ.copy()
            srv_env["CUDA_VISIBLE_DEVICES"] = str(model_gpu)
            srv_env.pop("PYTHONPATH", None)
            srv_log_path = args.save_path.resolve() / f"policy_server_s{args.split_id}.log"
            with srv_log_path.open("a", encoding="utf-8") as srv_log:
                server_proc = subprocess.Popen(
                    srv_cmd,
                    cwd=str(REPO_ROOT),
                    env=srv_env,
                    stdout=srv_log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            print(f"[ForkTrack-Bench] Auto-launching serve_policy.py on {policy_url} (GPU={model_gpu})...", flush=True)

        health = wait_for_policy_server(policy_url, server_proc=server_proc)
        print(f"[ForkTrack-Bench] Connected to policy server {policy_url}: {health}", flush=True)

        for s in suites:
            evaluate_suite(
                s,
                args,
                policy_url=policy_url,
                backend=backend,
                docker_image=docker_image,
                sage3d_dir=sage3d_dir,
                flux_dir=flux_dir,
            )
    finally:
        stop_process_group(server_proc)


if __name__ == "__main__":
    main()
