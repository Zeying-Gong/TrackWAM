#!/usr/bin/env python3
"""Official closed-loop EVT-Bench (Habitat) evaluation harness for TrackWAM-v1.

Supports both:
  1. Single-environment direct PyTorch evaluation (when TrackWAM-v1 and Habitat/EVT-Bench
     share the same conda environment), and
  2. Two-environment HTTP evaluation via ``serve_policy.py`` (``--policy-url``), allowing
     TrackWAM-v1 (Python 3.10+) and EVT-Bench / Habitat-Sim 0.3.1 (Python 3.9) to run in
     separate conda environments with zero dependency conflicts.

All required EVT-Bench / Habitat runtime fixes are built-in and applied automatically:
  - Habitat RearrangeSim-v2 single-substep SE(2) velocity compensation (action_dt / 0.025)
    and true simulator world-clock causal history sampling (sim.get_world_time()).
  - MP3D semantic PLY orientation repair (mp3d_semantic_ply_v1: semantic_up=[0,1,0],
    semantic_front=[0,0,-1]) eliminating false ceiling semantic occlusions & zero-bbox inits.
  - Per-episode humanoid URDF, SMPL-X motion controller, and semantic-ID re-binding for
    upstream TrackTask and MainHumanoidDetectorSensor.
  - Square 384x384 (90 deg HFOV/VFOV) Spot jaw RGB & panoptic sensor alignment.
  - Non-destructive Spot URDF arm-visual sanitizer (prevents standard Habitat hab_spot_arm
    arm meshes from occluding the jaw camera, without mutating shared data/robots files).
  - Crash-safe subprocess chunking (--chunk-size 8) with per-episode JSONL resume.
"""

from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import Any
import http.client
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

os.environ.setdefault("HABITAT_SIM_LOG", "quiet")
os.environ.setdefault("MAGNUM_LOG", "quiet")

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
MP3D_SEMANTIC_CFG = REPO_ROOT / "benchmark" / "assets" / "mp3d_semantic_ply_v1.scene_dataset_config.json"

EVT_ACTION_NAMES = (
    "agent_0_humanoid_navigate_action",
    "agent_1_base_velocity",
    "agent_2_oracle_nav_randcoord_action_obstacle",
    "agent_3_oracle_nav_randcoord_action_obstacle",
    "agent_4_oracle_nav_randcoord_action_obstacle",
    "agent_5_oracle_nav_randcoord_action_obstacle",
)


def decode_habitat_action_np(
    xy: Any,
    yaw: Any,
    target_geometry: Any,
    *,
    action_dt: float = 0.048,
    integration_dt: float = 0.025,
    scales: tuple[float, float, float] = (15.0, 10.0, 6.28),
    waypoint_dt: float = 0.1,
    standoff_m: float = 1.5,
) -> list[float]:
    """NumPy-only SE(2) Habitat action decoder (usable in client mode without torch)."""
    xy_arr = np.asarray(xy, dtype=np.float64)
    yaw_arr = np.asarray(yaw, dtype=np.float64)
    geom = np.asarray(target_geometry, dtype=np.float64)
    scale_arr = np.asarray(scales, dtype=np.float64)

    theta = float(yaw_arr[0])
    dt = max(float(waypoint_dt), 1e-4)
    a_coef = float(np.sinc(theta / np.pi))
    b_coef = (1.0 - math.cos(theta)) / theta if abs(theta) > 1e-5 else 0.5 * theta
    denom = a_coef * a_coef + b_coef * b_coef
    vx = (a_coef * float(xy_arr[0, 0]) + b_coef * float(xy_arr[0, 1])) / (denom * dt)
    vy = (-b_coef * float(xy_arr[0, 0]) + a_coef * float(xy_arr[0, 1])) / (denom * dt)
    desired = np.array([vx, vy, theta / dt], dtype=np.float64)

    eff_action_dt = max(float(action_dt), 1e-3)
    eff_int_dt = max(float(integration_dt), 1e-4)
    raw = np.clip(desired * (eff_action_dt / eff_int_dt) / scale_arr, -1.0, 1.0)

    ray_norm = float(np.linalg.norm(geom[1:3]))
    if 0.5 <= ray_norm <= 1.5:
        radius = float(math.exp(max(-3.0, min(4.0, float(geom[0])))))
        unit = geom[1:3] / ray_norm
        step_xy = raw[:2] * scale_arr[:2] * eff_int_dt
        approach = float(step_xy @ unit)
        allowance = max(0.0, radius - float(standoff_m))
        if approach > allowance:
            step_xy = step_xy - unit * (approach - allowance)
        raw[:2] = np.clip(step_xy / (scale_arr[:2] * eff_int_dt), -1.0, 1.0)

    return [float(raw[0]), float(raw[1]), float(raw[2])]


def is_mp3d_ply_scene(scene_id: str) -> bool:
    path = Path(scene_id)
    return "mp3d" in path.parts and path.suffix == ".glb" and path.parent.name == path.stem


def prepare_episodes(episodes: list[Any], evt_root: Path) -> tuple[list[Any], int]:
    """Apply mandatory MP3D semantic PLY orientation repair without mutating dataset assets."""
    if not MP3D_SEMANTIC_CFG.is_file():
        raise FileNotFoundError(f"Missing bundled MP3D semantic config: {MP3D_SEMANTIC_CFG}")
    repaired: list[Any] = []
    mp3d_count = 0
    for ep in episodes:
        ep_copy = copy.deepcopy(ep)
        if is_mp3d_ply_scene(ep_copy.scene_id):
            scene_path = Path(ep_copy.scene_id)
            if not scene_path.is_absolute():
                candidate = evt_root / scene_path
                if not candidate.is_file():
                    candidate = evt_root / "data" / "scene_datasets" / scene_path
                scene_path = candidate
            sem_ply = scene_path.with_name(scene_path.stem + "_semantic.ply")
            if not sem_ply.is_file():
                raise FileNotFoundError(
                    f"MP3D semantic mesh not found at {sem_ply}; verify EVT-Bench MP3D scene setup."
                )
            ep_copy.scene_dataset_config = str(MP3D_SEMANTIC_CFG)
            mp3d_count += 1
        repaired.append(ep_copy)
    return repaired, mp3d_count


def validate_mp3d_stage(sim: Any, episode: Any) -> None:
    """Verify at runtime that MP3D stage orientation uses repaired semantic frame."""
    if not is_mp3d_ply_scene(episode.scene_id):
        return
    attrs = sim.get_stage_initialization_template()
    expected = {
        "orient_up": (0, 0, 1),
        "orient_front": (0, 1, 0),
        "semantic_orient_up": (0, 1, 0),
        "semantic_orient_front": (0, 0, -1),
    }
    for key, val in expected.items():
        actual = tuple(int(round(float(x))) for x in getattr(attrs, key))
        if actual != val:
            raise RuntimeError(
                f"MP3D stage orientation check failed on {episode.scene_id}: {key}={actual}, expected {val}"
            )


def ensure_armless_visual_spot_urdf(urdf_cfg_path: str, evt_root: Path, runtime_dir: Path) -> str:
    """Ensure Spot URDF does not render arm0.link_* visual meshes across jaw_rgb camera."""
    urdf_path = Path(urdf_cfg_path)
    if not urdf_path.is_absolute():
        urdf_path = (evt_root / urdf_path).resolve()
    if not urdf_path.is_file():
        return urdf_cfg_path

    tree = ET.parse(urdf_path)
    root = tree.getroot()
    removed = 0
    for link in root.findall("link"):
        for visual in list(link.findall("visual")):
            has_arm_mesh = any(
                "arm0.link_" in (mesh.attrib.get("filename", ""))
                for mesh in visual.findall(".//mesh")
            )
            if has_arm_mesh:
                link.remove(visual)
                removed += 1

    if removed == 0:
        return str(urdf_path)

    spot_runtime = runtime_dir / "hab_spot_arm"
    urdf_out_dir = spot_runtime / "urdf"
    urdf_out_dir.mkdir(parents=True, exist_ok=True)
    meshes_src = urdf_path.parent.parent / "meshesColored"
    meshes_dst = spot_runtime / "meshesColored"
    if meshes_src.exists() and not meshes_dst.exists():
        meshes_dst.symlink_to(meshes_src.resolve())

    sanitized_urdf = urdf_out_dir / urdf_path.name
    tree.write(sanitized_urdf, encoding="utf-8", xml_declaration=True)
    return str(sanitized_urdf)


def apply_evt_bench_runtime_fixes() -> None:
    """Patch upstream EVT-Bench TrackTask & MainHumanoidDetectorSensor per-episode bugs."""
    from evt_bench.additional_sensor import MainHumanoidDetectorSensor
    from habitat.articulated_agent_controllers import HumanoidRearrangeController
    from habitat.articulated_agents.humanoids.kinematic_humanoid import KinematicHumanoid
    from habitat.tasks.rearrange.utils import rearrange_logger
    from habitat.tasks.track.track_task import MultiHumanTrackingTask as TrackTask
    from omegaconf import DictConfig

    if not getattr(MainHumanoidDetectorSensor, "_trackwam_patched", False):
        orig_get_obs = MainHumanoidDetectorSensor.get_observation

        def _patched_get_observation(self: Any, observations: Any, episode: Any, *args: Any, **kwargs: Any) -> Any:
            self._human_id = episode.info["main_human_semantic_id"]
            self._first_init = False
            return orig_get_obs(self, observations, episode, *args, **kwargs)

        MainHumanoidDetectorSensor.get_observation = _patched_get_observation
        MainHumanoidDetectorSensor._trackwam_patched = True

    if not getattr(TrackTask, "_trackwam_patched", False):
        def _semantic_id_for_humanoid(self: Any, humanoid_name: str) -> int:
            for semantic_info in self.semantic_file:
                if semantic_info["name"] == humanoid_name:
                    return int(semantic_info["semantic_id"])
            raise KeyError(f"No semantic ID configured for humanoid {humanoid_name!r}")

        def _replace_humanoid(self: Any, sim: Any, agent_idx: int, humanoid_name: str) -> None:
            agent_data = sim.agents_mgr[agent_idx]
            old_humanoid = agent_data.articulated_agent
            if old_humanoid.sim_obj is not None and old_humanoid.sim_obj.is_alive:
                sim.get_articulated_object_manager().remove_object_by_handle(old_humanoid.sim_obj.handle)

            humanoid_dir = f"data/humanoids/humanoid_data/{humanoid_name}"
            motion_data_path = f"{humanoid_dir}/{humanoid_name}_motion_data_smplx.pkl"
            h_cfg = DictConfig(
                {
                    "articulated_agent_urdf": f"{humanoid_dir}/{humanoid_name}.urdf",
                    "motion_data_path": motion_data_path,
                }
            )
            humanoid = KinematicHumanoid(h_cfg, sim=sim)
            humanoid.reconfigure()

            semantic_id = self._semantic_id_for_humanoid(humanoid_name)
            for visual_node in humanoid.sim_obj.visual_scene_nodes:
                visual_node.semantic_id = semantic_id
            agent_data.articulated_agent = humanoid

            for action in self.actions.values():
                if getattr(action, "_agent_index", None) == agent_idx and hasattr(action, "humanoid_controller"):
                    controller = HumanoidRearrangeController(motion_data_path)
                    action_cfg = action._config
                    controller.set_framerate_for_linspeed(
                        action_cfg["lin_speed"],
                        action_cfg["ang_speed"],
                        sim.ctrl_freq,
                    )
                    action.humanoid_controller = controller
                    agent_name = sim.habitat_config.agents_order[agent_idx]
                    setattr(self, f"{agent_name}_humanoid_controller", controller)

            rearrange_logger.debug(f"Switched agent {agent_idx} to {humanoid_name} (semantic_id={semantic_id})")

        def _switch_avatar(self: Any, sim: Any, episode: Any) -> None:
            self._replace_humanoid(sim, 0, episode.info["main_humanoid_name"])
            for i, extra_name in enumerate(episode.info.get("extra_humanoid_names", [])):
                self._replace_humanoid(sim, i + 2, extra_name)

        orig_reset = TrackTask.reset

        def _patched_reset(self: Any, episode: Any, fetch_observations: bool = True) -> Any:
            # Prevent upstream TrackTask.reset from running _switch_avatar before _sim.reset()
            # or skipping avatar updates on subsequent episodes.
            self._first_init = False
            orig_sim_reset = self._sim.reset
            switched = False

            def _sim_reset_then_switch(*s_args: Any, **s_kwargs: Any) -> Any:
                nonlocal switched
                out = orig_sim_reset(*s_args, **s_kwargs)
                if not switched:
                    switched = True
                    self._switch_avatar(self._sim, episode)
                return out

            self._sim.reset = _sim_reset_then_switch
            try:
                return orig_reset(self, episode, fetch_observations=fetch_observations)
            finally:
                self._sim.reset = orig_sim_reset

        TrackTask._semantic_id_for_humanoid = _semantic_id_for_humanoid
        TrackTask._replace_humanoid = _replace_humanoid
        TrackTask._switch_avatar = _switch_avatar
        TrackTask.reset = _patched_reset
        TrackTask._trackwam_patched = True


def polar_from_sim(sim: Any) -> tuple[float, float]:
    """Ideal robot-frame polar UWB reading (range_m, bearing_rad, +left) matching training."""
    robot = sim.agents_mgr[1].articulated_agent
    target = sim.agents_mgr[0].articulated_agent
    p = np.asarray(robot.base_pos, dtype=np.float64)
    r = np.asarray(robot.sim_obj.transformation.rotation(), dtype=np.float64)
    t = np.asarray(target.base_pos, dtype=np.float64)
    local = (t - p) @ r
    return float(np.hypot(local[0], local[2])), float(np.arctan2(-local[2], local[0]))


class HTTPPolicyAdapter:
    """Persistent HTTP/1.1 Keep-Alive client talking to serve_policy.py (/reset, /act)."""

    def __init__(self, base_url: str, *, mode: str, session_id: str = "evt_eval") -> None:
        parsed = urllib.parse.urlparse(base_url.rstrip("/"))
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 8765
        self.mode = mode
        self.session_id = session_id
        self._conn: http.client.HTTPConnection | None = None

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Content-Length": str(len(body)), "Connection": "keep-alive"}
        for attempt in range(3):
            try:
                if self._conn is None:
                    self._conn = http.client.HTTPConnection(self.host, self.port, timeout=60)
                self._conn.request("POST", path, body=body, headers=headers)
                resp = self._conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {raw.decode('utf-8', errors='replace')}")
                return json.loads(raw.decode("utf-8"))
            except Exception:
                if self._conn is not None:
                    try:
                        self._conn.close()
                    except Exception:
                        pass
                    self._conn = None
                if attempt == 2:
                    raise

    def reset(self) -> None:
        self._post("/reset", {"session_id": self.session_id, "mode": self.mode})

    def step(
        self,
        rgb_pil: Image.Image,
        *,
        timestamp_s: float,
        action_dt: float,
        initial_bbox: list[float] | None,
        uwb_polar: tuple[float, float] | None,
    ) -> list[float]:
        buf = io.BytesIO()
        rgb_pil.save(buf, format="JPEG", quality=95)
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "mode": self.mode,
            "rgb_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "timestamp_s": timestamp_s,
            "action_dt": action_dt,
        }
        if initial_bbox is not None:
            payload["initial_bbox"] = initial_bbox
        if uwb_polar is not None:
            payload["uwb"] = {
                "range_m": uwb_polar[0],
                "bearing_rad": uwb_polar[1],
                "timestamp_s": timestamp_s,
                "valid": True,
            }
        resp = self._post("/act", payload)
        if "habitat_action" in resp:
            return [float(v) for v in resp["habitat_action"]]
        return decode_habitat_action_np(resp["xy"], resp["yaw"], resp["target_geometry"], action_dt=action_dt)


class LocalPolicyAdapter:
    """In-process PyTorch TrackWAM-v1 session adapter."""

    def __init__(
        self,
        *,
        mode: str,
        noise_mode: str,
        checkpoint: Path | None,
        source: str,
        dinov2_weights: Path | None,
        device: str,
    ) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from trackwam_v1 import TrackWAMv1Session, load_trackwam_v1, resolve_checkpoint
        from trackwam_v1.session import UWBMeasurement

        self._session_cls = TrackWAMv1Session
        self._uwb_cls = UWBMeasurement
        self.mode = mode
        self.noise_mode = noise_mode
        ckpt = resolve_checkpoint(checkpoint, source=source)
        self.model = load_trackwam_v1(ckpt, device=device, dinov2_weights=dinov2_weights)
        self.session: Any = None

    def reset(self) -> None:
        self.session = self._session_cls(self.model, mode=self.mode, noise_mode=self.noise_mode)

    def step(
        self,
        rgb_pil: Image.Image,
        *,
        timestamp_s: float,
        action_dt: float,
        initial_bbox: list[float] | None,
        uwb_polar: tuple[float, float] | None,
    ) -> list[float]:
        uwb_meas = None
        if uwb_polar is not None:
            uwb_meas = self._uwb_cls(
                range_m=uwb_polar[0],
                bearing_rad=uwb_polar[1],
                timestamp_s=timestamp_s,
                valid=True,
            )
        pred = self.session.step(
            rgb_pil,
            timestamp_s=timestamp_s,
            initial_bbox=initial_bbox,
            uwb=uwb_meas,
            action_dt=action_dt,
        )
        return [float(v) for v in pred["habitat_action"]]


def resolve_exp_config(evt_root: Path, task: str, exp_config: str | None) -> str:
    if exp_config:
        p = Path(exp_config)
        if p.is_file():
            return str(p.resolve())
        cand = evt_root / exp_config
        if cand.is_file():
            return str(cand.resolve())
        return exp_config

    rel = Path(f"habitat-lab/habitat/config/benchmark/nav/track/track_infer_{task}.yaml")
    if (evt_root / rel).is_file():
        return str((evt_root / rel).resolve())
    return f"benchmark/nav/track/track_infer_{task}.yaml"


def build_habitat_config(args: argparse.Namespace, evt_root: Path, runtime_dir: Path) -> Any:
    import habitat
    from habitat.config import read_write

    exp_cfg_path = resolve_exp_config(evt_root, args.task, args.exp_config)
    cfg = habitat.get_config(exp_cfg_path, args.opts or [])

    with read_write(cfg):
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id = int(args.sim_gpu_id)
        cfg.habitat.environment.iterator_options.shuffle = False

        # Resolve dataset and scene_dataset paths relative to evt_root when needed
        data_path = Path(cfg.habitat.dataset.data_path.format(split=cfg.habitat.dataset.split))
        if not data_path.is_absolute() and (evt_root / data_path).is_file():
            cfg.habitat.dataset.data_path = str((evt_root / data_path).resolve())

        scene_ds = Path(cfg.habitat.simulator.scene_dataset)
        if not scene_ds.is_absolute() and (evt_root / scene_ds).is_file():
            cfg.habitat.simulator.scene_dataset = str((evt_root / scene_ds).resolve())

        # Enforce square 384x384 (90 deg FOV) camera alignment matching TrackWAM training
        sim_sensors = cfg.habitat.simulator.agents.agent_1.sim_sensors
        for key in ("jaw_rgb_sensor", "jaw_panoptic_sensor", "jaw_depth_sensor", "third_rgb_sensor"):
            if key in sim_sensors:
                sim_sensors[key].height = 384
                sim_sensors[key].width = 384
                if hasattr(sim_sensors[key], "hfov"):
                    sim_sensors[key].hfov = 90

        # Non-destructively strip Spot arm visual meshes if standard Habitat hab_spot_arm is installed
        urdf_orig = cfg.habitat.simulator.agents.agent_1.articulated_agent_urdf
        cfg.habitat.simulator.agents.agent_1.articulated_agent_urdf = ensure_armless_visual_spot_urdf(
            urdf_orig, evt_root, runtime_dir
        )

    return cfg


def lookup_ref_steps(evt_root: Path, task: str, ref_step_dir: Path | None, scene_key: str, episode_id: str) -> int | None:
    candidates: list[Path] = []
    if ref_step_dir is not None:
        candidates.extend(
            [
                ref_step_dir / scene_key / f"{episode_id}.json",
                ref_step_dir / task / scene_key / f"{episode_id}.json",
            ]
        )
    candidates.extend(
        [
            evt_root / "track_episode_step" / task / scene_key / f"{episode_id}.json",
            evt_root / "track_episode_step" / task.upper() / scene_key / f"{episode_id}.json",
            evt_root / "track_episode_step" / scene_key / f"{episode_id}.json",
        ]
    )
    for p in candidates:
        if p.is_file():
            try:
                return int(json.loads(p.read_text(encoding="utf-8"))["total_step"])
            except Exception:
                return None
    return None


def resolve_evt_workdir(evt_root: Path) -> Path:
    root = evt_root.resolve()
    if not (root / "humanoid_infos.json").is_file() and (root / "source" / "humanoid_infos.json").is_file():
        return root / "source"
    return root


def compute_running_evt_metrics(rows: list[dict[str, Any]]) -> tuple[float, float, float]:
    n = len(rows)
    if n == 0:
        return 0.0, 0.0, 0.0
    sr = 100.0 * sum(int(r["success"]) for r in rows) / n
    has_ref = any(r.get("ref_step") is not None for r in rows)
    denom_key = "revised_step" if has_ref else "total_step"
    tr = 100.0 * sum(int(r["following_step"]) for r in rows) / max(1, sum(int(r[denom_key]) for r in rows))
    cr = 100.0 * sum(float(r["collision"]) for r in rows) / n
    return sr, tr, cr


def format_evt_episode_line(
    task: str,
    rec: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    total_expected: int | None = None,
    elapsed_s: float | None = None,
) -> str:
    sr, tr, cr = compute_running_evt_metrics(rows)
    outcome = "SUCCESS" if int(rec["success"]) == 1 else str(rec["status"]).upper()
    denom = int(rec["revised_step"]) if rec.get("ref_step") is not None else int(rec["total_step"])
    ep_tr = 100.0 * int(rec["following_step"]) / max(1, denom)
    cnt = f"{len(rows)}/{total_expected}" if total_expected else f"{len(rows)}"
    tail = f" ({elapsed_s:.0f}s)" if elapsed_s is not None else ""
    return (
        f"[EVT-Bench {task.upper()} | {cnt}] {rec['scene_key']}/ep{rec['episode_id']} -> {outcome} "
        f"(ep_TR={ep_tr:.1f}%) | SR={sr:.2f}% | TR={tr:.2f}% | CR={cr:.2f}%{tail}"
    )


def count_unique_episodes(jsonl_path: Path) -> list[dict[str, Any]]:
    if not jsonl_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        k = f"{r['scene_key']}/{r['episode_id']}"
        if k not in seen:
            seen.add(k)
            rows.append(r)
    return rows


def setup_evt_imports(evt_root: Path) -> Path:
    workdir = resolve_evt_workdir(evt_root)
    for p in (workdir, workdir / "habitat-lab"):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    os.chdir(workdir)
    return workdir


def run_worker_chunk(args: argparse.Namespace, start_idx: int, end_idx: int) -> None:
    evt_root = args.evt_root.resolve()
    save_path = args.save_path.resolve()
    runtime_dir = save_path / ".runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = save_path / "episodes.jsonl"

    done_keys: set[str] = set()
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done_keys.add(f"{row['scene_key']}/{row['episode_id']}")

    evt_root = setup_evt_imports(evt_root)

    import habitat
    from habitat.datasets import make_dataset
    from habitat_sim.gfx import LightInfo, LightPositionModel
    import evt_bench  # noqa: F401

    apply_evt_bench_runtime_fixes()
    cfg = build_habitat_config(args, evt_root, runtime_dir)

    seed = int(cfg.habitat.simulator.seed)
    random.seed(seed)
    np.random.seed(seed)

    dataset = make_dataset(id_dataset=cfg.habitat.dataset.type, config=cfg.habitat.dataset)
    split = dataset.get_splits(args.split_num, allow_uneven_splits=not args.drop_remainder_splits)[args.split_id]

    pending: list[Any] = []
    for ep in split.episodes[start_idx:end_idx]:
        s_key = Path(ep.scene_id).stem.split(".")[0]
        if f"{s_key}/{ep.episode_id}" not in done_keys:
            pending.append(ep)
    if not pending:
        return

    repaired_eps, _ = prepare_episodes(pending, evt_root)
    sub_dataset = copy.copy(split)
    sub_dataset.episodes = repaired_eps

    if args.policy_url:
        policy: Any = HTTPPolicyAdapter(
            args.policy_url,
            mode=args.mode,
            session_id=f"evt_{args.task}_s{args.split_id}",
        )
    else:
        import torch

        torch.set_num_threads(2)
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        policy = LocalPolicyAdapter(
            mode=args.mode,
            noise_mode=args.noise_mode,
            checkpoint=args.checkpoint,
            source=args.source,
            dinov2_weights=args.dinov2_weights,
            device=device,
        )

    light_setup = [
        LightInfo(vector=[10.0, -2.0, 0.0, 0.0], color=[1.0, 1.0, 1.0], model=LightPositionModel.Global),
        LightInfo(vector=[-10.0, -2.0, 0.0, 0.0], color=[1.0, 1.0, 1.0], model=LightPositionModel.Global),
        LightInfo(vector=[0.0, -2.0, 10.0, 0.0], color=[1.0, 1.0, 1.0], model=LightPositionModel.Global),
        LightInfo(vector=[0.0, -2.0, -10.0, 0.0], color=[1.0, 1.0, 1.0], model=LightPositionModel.Global),
    ]

    action_names = tuple(cfg.habitat.task.actions.keys())

    with habitat.TrackEnv(config=copy.deepcopy(cfg), dataset=sub_dataset) as env:
        sim = env.sim
        for _ in range(len(repaired_eps)):
            env.reset()
            validate_mp3d_stage(sim, env.current_episode)
            sim.set_light_setup(light_setup)

            cur_rgb = sim.get_sensor_observations()["agent_1_articulated_agent_jaw_rgb"]
            cur_det = env.task._get_observations(env.current_episode)["agent_1_main_humanoid_detector_sensor"]

            humanoid_main = sim.agents_mgr[0].articulated_agent
            robot_agent = sim.agents_mgr[1].articulated_agent

            policy.reset()
            init_failed = False
            prev_world_t: float | None = None
            iter_step = 0
            followed_step = 0
            too_far_count = 0
            status = "Normal"
            finished = False
            record_infos: list[dict[str, Any]] = []
            video_frames: list[bytes] = []

            try:
                instruction = env.current_episode.info.get("instruction", None)
            except Exception:
                instruction = None

            while not env.episode_over:
                rgb_pil = Image.fromarray(np.asarray(cur_rgb)[:, :, :3].astype(np.uint8), mode="RGB")
                ts = float(sim.get_world_time())
                if prev_world_t is None:
                    act_dt = 0.048
                else:
                    if ts <= prev_world_t:
                        ts = prev_world_t + 0.048
                    act_dt = max(1e-3, ts - prev_world_t)
                prev_world_t = ts

                bbox: list[float] | None = None
                if iter_step == 0:
                    x1, y1, x2, y2 = [float(v) for v in cur_det["box"]]
                    if not (0.0 <= x1 < x2 <= rgb_pil.width and 0.0 <= y1 < y2 <= rgb_pil.height):
                        init_failed = True
                    else:
                        bbox = [x1, y1, x2, y2]

                if init_failed:
                    action = [0.0, 0.0, 0.0]
                else:
                    uwb_polar = polar_from_sim(sim) if args.mode == "uwb" else None
                    action = policy.step(
                        rgb_pil,
                        timestamp_s=ts,
                        action_dt=act_dt,
                        initial_bbox=bbox,
                        uwb_polar=uwb_polar,
                    )

                iter_step += 1
                env.step({"action": action_names, "action_args": {"agent_1_base_vel": action}})
                cur_rgb = sim.get_sensor_observations()["agent_1_articulated_agent_jaw_rgb"]
                cur_det = env.task._get_observations(env.current_episode)["agent_1_main_humanoid_detector_sensor"]

                info = env.get_metrics()
                if info["human_following"] == 1.0:
                    followed_step += 1
                    too_far_count = 0

                dist = float(np.linalg.norm(robot_agent.base_pos - humanoid_main.base_pos))
                if args.save_video:
                    canvas = Image.new("RGB", (384, 432), "#101620")
                    frame_vis = rgb_pil.copy()
                    draw_f = ImageDraw.Draw(frame_vis)
                    if bbox is not None:
                        draw_f.rectangle(bbox, outline="#55e6ff", width=3)
                    canvas.paste(frame_vis, (0, 24))
                    draw_c = ImageDraw.Draw(canvas)
                    following_now = info["human_following"] == 1.0
                    draw_c.text((6, 4), f"TrackWAM-v1 ({args.mode}) | step {iter_step} | t={ts:.2f}s", fill="white")
                    draw_c.text(
                        (6, 412),
                        f"follow={int(following_now)} dist={dist:.2f}m act=[{action[0]:.2f},{action[1]:.2f},{action[2]:.2f}]",
                        fill="#8ff0a4" if following_now else "#ffb18a",
                    )
                    video_frames.append(canvas.tobytes())

                record_infos.append(
                    {
                        "step": iter_step,
                        "dis_to_human": dist,
                        "facing": float(info["human_following"]),
                        "base_velocity": action,
                    }
                )

                if dist > 4.0:
                    too_far_count += 1
                    if too_far_count > 20:
                        status = "Lost"
                        finished = False
                        break

                if info["human_collision"] == 1.0:
                    status = "Collision"
                    finished = False
                    break

            info = env.get_metrics()
            if env.episode_over:
                finished = True

            max_steps = int(cfg.habitat.environment.max_episode_steps)
            if iter_step < max_steps:
                succ = bool(info["human_following_success"] and info["human_following"])
            else:
                succ = bool(info["human_following"])

            if init_failed:
                succ = False
                status = "InvalidInit"
                followed_step = 0

            ep_id = str(env.current_episode.episode_id)
            scene_key = Path(env.current_episode.scene_id).stem.split(".")[0]
            scene_dir = save_path / scene_key
            scene_dir.mkdir(parents=True, exist_ok=True)

            following_rate = 0.0 if init_failed else float(followed_step) / max(1, iter_step)
            ep_result: dict[str, Any] = {
                "finish": finished,
                "status": status,
                "success": bool(succ),
                "following_rate": following_rate,
                "following_step": int(followed_step),
                "total_step": int(iter_step),
                "collision": float(info["human_collision"]),
            }
            if instruction is not None:
                ep_result["instruction"] = instruction

            (scene_dir / f"{ep_id}_info.json").write_text(json.dumps(record_infos, indent=2), encoding="utf-8")
            (scene_dir / f"{ep_id}.json").write_text(json.dumps(ep_result, indent=2), encoding="utf-8")

            if args.save_video and video_frames:
                ff_bin = shutil.which("ffmpeg")
                if ff_bin is None:
                    try:
                        import imageio_ffmpeg  # type: ignore

                        ff_bin = imageio_ffmpeg.get_ffmpeg_exe()
                    except Exception:
                        ff_bin = None
                if ff_bin is not None:
                    videos_dir = save_path / "videos"
                    videos_dir.mkdir(parents=True, exist_ok=True)
                    tag = "succ" if succ else status.lower()
                    mp4_path = videos_dir / f"{scene_key}_ep{ep_id}_{tag}.mp4"
                    pipe = subprocess.Popen(
                        [
                            ff_bin,
                            "-y",
                            "-v",
                            "error",
                            "-f",
                            "rawvideo",
                            "-pix_fmt",
                            "rgb24",
                            "-s",
                            "384x432",
                            "-r",
                            "20",
                            "-i",
                            "pipe:0",
                            "-an",
                            "-c:v",
                            "libx264",
                            "-crf",
                            "20",
                            "-pix_fmt",
                            "yuv420p",
                            "-movflags",
                            "+faststart",
                            str(mp4_path),
                        ],
                        stdin=subprocess.PIPE,
                    )
                    assert pipe.stdin is not None
                    for raw_frame in video_frames:
                        pipe.stdin.write(raw_frame)
                    pipe.stdin.close()
                    pipe.wait()

            ref_steps = lookup_ref_steps(evt_root, args.task, args.ref_step_dir, scene_key, ep_id)
            revised_step = max(ref_steps, iter_step) if ref_steps is not None else iter_step
            jsonl_row = {
                "scene_key": scene_key,
                "episode_id": ep_id,
                "success": int(succ),
                "collision": float(info["human_collision"]),
                "status": status,
                "finish": finished,
                "following_step": int(followed_step),
                "total_step": int(iter_step),
                "ref_step": ref_steps,
                "revised_step": int(revised_step),
                "following_rate": following_rate,
            }
            with jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(jsonl_row) + "\n")

            if os.environ.get("TRACKWAM_EVT_QUIET_WORKER") != "1":
                cur_rows = count_unique_episodes(jsonl_path)
                tot_env = os.environ.get("TRACKWAM_EVT_TOTAL_EXPECTED")
                tot_exp = int(tot_env) if (tot_env and tot_env.isdigit()) else None
                print(format_evt_episode_line(args.task, jsonl_row, cur_rows, total_expected=tot_exp), flush=True)


def inspect_split_count(args: argparse.Namespace) -> int:
    evt_root = args.evt_root.resolve()
    runtime_dir = args.save_path.resolve() / ".runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    orig_cwd = Path.cwd()
    try:
        evt_root = setup_evt_imports(evt_root)
        from habitat.datasets import make_dataset
        import evt_bench  # noqa: F401

        cfg = build_habitat_config(args, evt_root, runtime_dir)
        seed = int(cfg.habitat.simulator.seed)
        random.seed(seed)
        np.random.seed(seed)
        dataset = make_dataset(id_dataset=cfg.habitat.dataset.type, config=cfg.habitat.dataset)
        split = dataset.get_splits(args.split_num, allow_uneven_splits=not args.drop_remainder_splits)[args.split_id]
        return len(split.episodes)
    finally:
        os.chdir(orig_cwd)


def build_raw_worker_cmd(args: argparse.Namespace, start_idx: int, end_idx: int) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--evt-root",
        str(args.evt_root.resolve()),
        "--task",
        args.task,
        "--split-num",
        str(args.split_num),
        "--split-id",
        str(args.split_id),
        "--mode",
        args.mode,
        "--noise-mode",
        args.noise_mode,
        "--source",
        args.source,
        "--sim-gpu-id",
        str(args.sim_gpu_id),
        "--save-path",
        str(args.save_path.resolve()),
        "--_worker-range",
        str(start_idx),
        str(end_idx),
    ]
    if args.drop_remainder_splits:
        cmd.append("--drop-remainder-splits")
    if args.save_video:
        cmd.append("--save-video")
    if args.exp_config:
        cmd.extend(["--exp-config", args.exp_config])
    if args.policy_url:
        cmd.extend(["--policy-url", args.policy_url])
    if args.checkpoint is not None:
        cmd.extend(["--checkpoint", str(args.checkpoint.resolve())])
    if args.dinov2_weights is not None:
        cmd.extend(["--dinov2-weights", str(args.dinov2_weights.resolve())])
    if args.device:
        cmd.extend(["--device", args.device])
    if args.ref_step_dir is not None:
        cmd.extend(["--ref-step-dir", str(args.ref_step_dir.resolve())])
    if args.opts:
        cmd.extend(args.opts)
    return cmd


def summarize_results(args: argparse.Namespace, total_expected: int, elapsed_s: float) -> dict[str, Any]:
    save_path = args.save_path.resolve()
    jsonl_path = save_path / "episodes.jsonl"
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = f"{r['scene_key']}/{r['episode_id']}"
            if k not in seen:
                seen.add(k)
                rows.append(r)

    n = len(rows)
    if n == 0:
        raise RuntimeError(f"No episodes recorded in {jsonl_path}")

    sr = sum(int(r["success"]) for r in rows) / n
    cr = sum(float(r["collision"]) for r in rows) / n
    has_ref = any(r.get("ref_step") is not None for r in rows)
    tr_revised = sum(int(r["following_step"]) for r in rows) / max(1, sum(int(r["revised_step"]) for r in rows))
    tr_unrev = sum(int(r["following_step"]) for r in rows) / max(1, sum(int(r["total_step"]) for r in rows))
    macro_tr = sum(float(r["following_rate"]) for r in rows) / n

    statuses: dict[str, int] = {}
    for r in rows:
        st = str(r["status"])
        statuses[st] = statuses.get(st, 0) + 1

    summary = {
        "benchmark": "EVT-Bench",
        "task": args.task.upper(),
        "split_num": args.split_num,
        "split_id": args.split_id,
        "mode": args.mode,
        "policy_url": args.policy_url,
        "episodes_evaluated": n,
        "episodes_expected": total_expected,
        "success_count": sum(int(r["success"]) for r in rows),
        "collision_count": int(round(sum(float(r["collision"]) for r in rows))),
        "SR_pct": round(sr * 100.0, 2),
        "TR_pct": round((tr_revised if has_ref else tr_unrev) * 100.0, 2),
        "TR_has_reference_steps": has_ref,
        "TR_unrevised_pct": round(tr_unrev * 100.0, 2),
        "macro_TR_pct": round(macro_tr * 100.0, 2),
        "CR_pct": round(cr * 100.0, 2),
        "status_breakdown": statuses,
        "builtin_fixes": [
            "habitat_se2_single_substep_compensation_and_world_clock",
            "mp3d_semantic_ply_v1_orientation_repair",
            "per_episode_humanoid_avatar_controller_and_semantic_id_reset",
            "square_384x384_hfov90_sensor_alignment",
            "spot_urdf_arm_visual_occlusion_sanitizer",
        ],
        "elapsed_s": round(elapsed_s, 1),
    }
    (save_path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Official closed-loop EVT-Bench (Habitat) evaluator for TrackWAM-v1."
    )
    parser.add_argument(
        "--evt-root",
        type=Path,
        default=Path("data/EVT-Bench") if Path("data/EVT-Bench").exists() else None,
        required=not Path("data/EVT-Bench").exists(),
        help="Path to EVT-Bench root directory containing data/, evt_bench/, and habitat-lab/ (default: ./data/EVT-Bench if present).",
    )
    parser.add_argument(
        "--task",
        choices=("stt", "dt", "at"),
        default="stt",
        help="EVT-Bench evaluation task suite (default: stt).",
    )
    parser.add_argument(
        "--exp-config",
        type=str,
        default=None,
        help="Optional explicit track_infer_*.yaml path (auto-resolved from --evt-root and --task when omitted).",
    )
    parser.add_argument("--split-num", type=int, default=1, help="Number of dataset shards (default: 1 for full val).")
    parser.add_argument("--split-id", type=int, default=0, help="0-indexed shard ID to evaluate (default: 0).")
    parser.add_argument(
        "--drop-remainder-splits",
        action="store_true",
        help="Match legacy Habitat get_splits(allow_uneven_splits=False) truncation (drops N %% split_num episodes).",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional cap on number of episodes from the selected split (for quick smoke tests).",
    )
    parser.add_argument(
        "--mode",
        choices=("rgb", "uwb"),
        default="rgb",
        help="TrackWAM-v1 modality: 'rgb' (RGB-only) or 'uwb' (RGB + simulated polar UWB).",
    )
    parser.add_argument(
        "--policy-url",
        type=str,
        default=None,
        help="Optional serve_policy.py URL (e.g. http://127.0.0.1:8765) for two-environment evaluation.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional local trackwam_v1_baseline.pt path.")
    parser.add_argument(
        "--source",
        choices=("hf", "modelscope"),
        default="hf",
        help="Checkpoint download hub when --checkpoint and --policy-url are omitted (default: hf).",
    )
    parser.add_argument(
        "--dinov2-weights",
        type=Path,
        default=None,
        help="Optional local dinov2_vits14_pretrain.pth path (for offline machines).",
    )
    parser.add_argument("--device", type=str, default=None, help="PyTorch inference device ('cuda' or 'cpu').")
    parser.add_argument(
        "--noise-mode",
        choices=("random", "zero"),
        default="random",
        help="Rectified-flow initial noise mode (default: random).",
    )
    parser.add_argument("--sim-gpu-id", type=int, default=0, help="Habitat-Sim EGL GPU device ID (default: 0).")
    parser.add_argument(
        "-j",
        "--num-workers",
        type=int,
        default=1,
        help="Number of parallel Habitat shard workers sharing one micro-batched policy server (default: 1).",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Optional comma-separated GPU IDs across which parallel workers are distributed (e.g. '0,1,2,3').",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=8,
        help="Episodes per isolated Habitat subprocess chunk to avoid C++ reset leaks (default: 8).",
    )
    parser.add_argument(
        "--ref-step-dir",
        type=Path,
        default=None,
        help="Optional EVT-Bench track_episode_step directory for reference-length TR normalization.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run episodes from scratch instead of resuming from existing episodes.jsonl.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Encode per-episode rollout MP4 videos under <save_path>/videos/ using ffmpeg.",
    )
    parser.add_argument(
        "--save-path",
        type=Path,
        default=None,
        help="Output directory for per-episode JSONs, episodes.jsonl, and summary.json (default: outputs/evt_<task>_<mode>).",
    )
    parser.add_argument(
        "--_worker-range",
        nargs=2,
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="Optional Habitat OmegaConf overrides.",
    )
    return parser.parse_args()


def _stop_proc_group(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
            except Exception:
                pass


def run_parallel_evt_workers(args: argparse.Namespace) -> None:
    t0 = time.time()
    save_path = args.save_path.resolve()
    raw_gpus = args.gpus if args.gpus is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_list = [g.strip() for g in raw_gpus.split(",") if g.strip() and g.strip() not in ("all", "void", "-1")]
    if not gpu_list:
        gpu_list = [str(args.sim_gpu_id)]

    srv_proc: subprocess.Popen | None = None
    workers: list[subprocess.Popen] = []
    policy_url = args.policy_url
    try:
        if policy_url is None:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                port = int(sock.getsockname()[1])
            policy_url = f"http://127.0.0.1:{port}"
            srv_cmd = [
                sys.executable,
                "-u",
                str(REPO_ROOT / "serve_policy.py"),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--mode",
                args.mode,
                "--noise-mode",
                args.noise_mode,
                "--source",
                args.source,
            ]
            if args.checkpoint is not None:
                srv_cmd.extend(["--checkpoint", str(args.checkpoint.expanduser().resolve())])
            if args.dinov2_weights is not None:
                srv_cmd.extend(["--dinov2-weights", str(args.dinov2_weights.expanduser().resolve())])
            if args.device is not None:
                srv_cmd.extend(["--device", args.device])

            srv_env = os.environ.copy()
            srv_env["CUDA_VISIBLE_DEVICES"] = gpu_list[0]
            srv_log_file = (save_path / "policy_server.log").open("a", encoding="utf-8")
            srv_proc = subprocess.Popen(
                srv_cmd,
                cwd=str(REPO_ROOT),
                env=srv_env,
                stdout=srv_log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            deadline = time.monotonic() + 300.0
            while True:
                if srv_proc.poll() is not None:
                    raise RuntimeError(f"serve_policy.py exited early (rc={srv_proc.returncode}); check {save_path / 'policy_server.log'}")
                try:
                    with urllib.request.urlopen(f"{policy_url}/health", timeout=3.0) as resp:
                        if resp.status == 200:
                            break
                except Exception:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for serve_policy.py at {policy_url}/health")
                    time.sleep(1.0)

        num_w = int(args.num_workers)
        print(
            f"[TrackWAM-v1 EVT-Bench] Launching {num_w} parallel workers across GPUs={gpu_list} "
            f"(task={args.task.upper()}, mode={args.mode}, server={policy_url})",
            flush=True,
        )
        shards_root = save_path / "shards"
        shards_root.mkdir(parents=True, exist_ok=True)
        for sid in range(num_w):
            shard_dir = shards_root / f"shard_{sid}"
            shard_dir.mkdir(parents=True, exist_ok=True)
            w_cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--evt-root",
                str(args.evt_root.expanduser().resolve()),
                "--task",
                args.task,
                "--split-num",
                str(num_w),
                "--split-id",
                str(sid),
                "--mode",
                args.mode,
                "--policy-url",
                policy_url,
                "--sim-gpu-id",
                "0",
                "--chunk-size",
                str(args.chunk_size),
                "--save-path",
                str(shard_dir),
            ]
            if args.exp_config is not None:
                w_cmd.extend(["--exp-config", args.exp_config])
            if args.drop_remainder_splits:
                w_cmd.append("--drop-remainder-splits")
            if args.save_video:
                w_cmd.append("--save-video")
            if args.max_episodes is not None:
                w_cmd.extend(["--max-episodes", str(args.max_episodes)])
            if args.ref_step_dir is not None:
                w_cmd.extend(["--ref-step-dir", str(args.ref_step_dir.expanduser().resolve())])
            if args.opts:
                w_cmd.extend(args.opts)

            w_env = os.environ.copy()
            w_env["CUDA_VISIBLE_DEVICES"] = gpu_list[sid % len(gpu_list)]
            w_env["TRACKWAM_EVT_QUIET_WORKER"] = "1"
            w_log = (shard_dir / "worker.log").open("a", encoding="utf-8")
            workers.append(
                subprocess.Popen(
                    w_cmd,
                    env=w_env,
                    stdout=w_log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )

        print("  [info] Initializing Habitat simulators; live SR/TR/CR will print after each episode...", flush=True)
        seen_live: set[str] = set()
        live_rows: list[dict[str, Any]] = []
        # Pre-populate any already-completed episodes when resuming without printing stale lines as brand-new
        for sid in range(num_w):
            for rec in count_unique_episodes(shards_root / f"shard_{sid}/episodes.jsonl"):
                key = f"{rec['scene_key']}/{rec['episode_id']}"
                if key not in seen_live:
                    seen_live.add(key)
                    live_rows.append(rec)
        if live_rows:
            sr0, tr0, cr0 = compute_running_evt_metrics(live_rows)
            print(
                f"  [resume] Loaded {len(live_rows)} previously completed episodes "
                f"(SR={sr0:.2f}% | TR={tr0:.2f}% | CR={cr0:.2f}%)",
                flush=True,
            )

        def _drain_new_episodes() -> None:
            for sid in range(num_w):
                part = shards_root / f"shard_{sid}/episodes.jsonl"
                if not part.is_file():
                    continue
                for line in part.read_text(encoding="utf-8").splitlines(keepends=True):
                    if not line.endswith("\n") or not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    key = f"{rec['scene_key']}/{rec['episode_id']}"
                    if key not in seen_live:
                        seen_live.add(key)
                        live_rows.append(rec)
                        print(
                            format_evt_episode_line(args.task, rec, live_rows, elapsed_s=time.time() - t0),
                            flush=True,
                        )

        while True:
            rcs = [p.poll() for p in workers]
            _drain_new_episodes()
            if all(rc is not None for rc in rcs):
                _drain_new_episodes()
                failed = [(i, rc) for i, rc in enumerate(rcs) if rc != 0]
                if failed:
                    raise RuntimeError(
                        f"Parallel shard worker(s) failed: {failed}. Inspect {shards_root}/shard_*/worker.log"
                    )
                break
            bad = [(i, rc) for i, rc in enumerate(rcs) if rc is not None and rc != 0]
            if bad:
                raise RuntimeError(f"Shard worker exited with error {bad}; inspect {shards_root}/shard_*/worker.log")
            time.sleep(0.5)

        merged_jsonl = save_path / "episodes.jsonl"
        seen: set[str] = set()
        merged_lines: list[str] = []
        for sid in range(num_w):
            part = shards_root / f"shard_{sid}/episodes.jsonl"
            if not part.is_file():
                continue
            for line in part.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = f"{rec['scene_key']}/{rec['episode_id']}"
                if key not in seen:
                    seen.add(key)
                    merged_lines.append(json.dumps(rec, allow_nan=False))
        merged_jsonl.write_text("\n".join(merged_lines) + "\n", encoding="utf-8")

        if args.save_video:
            merged_videos = save_path / "videos"
            merged_videos.mkdir(parents=True, exist_ok=True)
            for sid in range(num_w):
                for mp4 in sorted((shards_root / f"shard_{sid}/videos").glob("*.mp4")):
                    shutil.move(str(mp4), str(merged_videos / mp4.name))

        args.policy_url = policy_url
        summary = summarize_results(args, len(merged_lines), time.time() - t0)
        print(
            f"[TrackWAM-v1 EVT-Bench DONE] {summary['task']} ({summary['episodes_evaluated']} eps, mode={summary['mode']}): "
            f"SR={summary['SR_pct']:.2f}% ({summary['success_count']}/{summary['episodes_evaluated']}) | "
            f"TR={summary['TR_pct']:.2f}% (macro={summary['macro_TR_pct']:.2f}%) | "
            f"CR={summary['CR_pct']:.2f}% ({summary['collision_count']}/{summary['episodes_evaluated']}) | "
            f"statuses={summary['status_breakdown']} | saved to {args.save_path}",
            flush=True,
        )
    finally:
        for p in workers:
            _stop_proc_group(p)
        _stop_proc_group(srv_proc)


def main() -> None:
    args = parse_args()
    if args.save_path is None:
        args.save_path = Path(f"outputs/evt_{args.task}_{args.mode}")
    args.save_path.mkdir(parents=True, exist_ok=True)

    if args.overwrite and args._worker_range is None:
        ep_jsonl = args.save_path.resolve() / "episodes.jsonl"
        if ep_jsonl.is_file():
            ep_jsonl.unlink()
        shards_dir = args.save_path.resolve() / "shards"
        if shards_dir.is_dir():
            shutil.rmtree(shards_dir)

    if args.gpus and args._worker_range is None:
        gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
        if len(gpu_list) == 1:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_list[0]
            args.sim_gpu_id = 0
            args.gpus = None

    if args._worker_range is not None:
        run_worker_chunk(args, args._worker_range[0], args._worker_range[1])
        return

    if args.num_workers > 1 and args.split_num == 1:
        run_parallel_evt_workers(args)
        return

    t0 = time.time()
    total_split = inspect_split_count(args)
    target_total = min(total_split, args.max_episodes) if args.max_episodes is not None else total_split
    chunk = max(1, int(args.chunk_size))

    print(
        f"[TrackWAM-v1 EVT-Bench] task={args.task.upper()} split={args.split_id}/{args.split_num} "
        f"episodes={target_total} mode={args.mode} backend={'http:' + args.policy_url if args.policy_url else 'local'}",
        flush=True,
    )

    os.environ["TRACKWAM_EVT_TOTAL_EXPECTED"] = str(target_total)
    jsonl_path = args.save_path.resolve() / "episodes.jsonl"
    for s in range(0, target_total, chunk):
        e = min(target_total, s + chunk)
        cmd = build_raw_worker_cmd(args, s, e)
        for attempt in range(1, 5):
            prev_cnt = len(count_unique_episodes(jsonl_path))
            rc = subprocess.call(cmd)
            done_cnt = len(count_unique_episodes(jsonl_path))
            if done_cnt >= e:
                break
            if done_cnt == prev_cnt and 0 < rc < 128:
                raise RuntimeError(f"Worker chunk [{s}:{e}] failed immediately with exit code {rc}.")
            print(
                f"  [warn] worker chunk [{s}:{e}] exited (rc={rc}) at {done_cnt}/{target_total} episodes; "
                f"resuming attempt {attempt + 1}/4...",
                flush=True,
            )
        rows = count_unique_episodes(jsonl_path)
        if not rows or len(rows) < e:
            raise RuntimeError(f"Chunk [{s}:{e}] did not complete (recorded {len(rows)}/{e} episodes).")

    summary = summarize_results(args, target_total, time.time() - t0)
    print(
        f"[TrackWAM-v1 EVT-Bench DONE] {summary['task']} split {summary['split_id']}/{summary['split_num']} "
        f"({summary['episodes_evaluated']} eps, mode={summary['mode']}): "
        f"SR={summary['SR_pct']:.2f}% ({summary['success_count']}/{summary['episodes_evaluated']}) | "
        f"TR={summary['TR_pct']:.2f}% (macro={summary['macro_TR_pct']:.2f}%) | "
        f"CR={summary['CR_pct']:.2f}% ({summary['collision_count']}/{summary['episodes_evaluated']}) | "
        f"statuses={summary['status_breakdown']} | saved to {args.save_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
