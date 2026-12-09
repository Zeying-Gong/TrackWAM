#!/usr/bin/env python3
"""JSON-lines HTTP policy bridge connecting Isaac Sim (ForkTrack-Bench) to serve_policy.py.

Implements the official ForkTrack-Bench RGB-only closed-loop interface for STT, DT, and BFT:
  1. Recovers the step-0 target bounding box via exact template match of the simulator's
     step-0 reference crop inside the step-0 640x480 egocentric RGB frame.
  2. Streams RGB frames + timestamps over HTTP Keep-Alive to `serve_policy.py` (`/reset`, `/act`)
     with zero privileged state, text, segmentation, or UWB inputs after frame 0.
  3. Supports BFT shared-prefix canonical replay (`TRACKWAM_BFT_CANONICAL_EPISODE` and
     `TRACKWAM_BFT_PREFIX_STEPS`) so diverging branches share an identical causal prefix
     verified by `verify_shared_prefix.py`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlparse

import numpy as np
from PIL import Image


def initial_bbox(rgb: Image.Image, crop: Image.Image) -> list[int]:
    """Recover exact [x1, y1, x2, y2] target bounding box in frame 0 from reference crop."""
    frame = np.asarray(rgb.convert("RGB"))
    target = np.asarray(crop.convert("RGB"))
    h, w = target.shape[:2]
    if h < 2 or w < 2 or h > frame.shape[0] or w > frame.shape[1]:
        raise ValueError("Invalid initial reference crop dimensions")
    starts = np.all(frame[: frame.shape[0] - h + 1, : frame.shape[1] - w + 1] == target[0, 0], axis=2)
    matches: list[list[int]] = []
    for y, x in zip(*np.where(starts)):
        if np.array_equal(frame[y : y + h, x : x + w], target):
            matches.append([int(x), int(y), int(x + w), int(y + h)])
            if len(matches) > 1:
                break
    if len(matches) != 1:
        raise ValueError(f"Initial reference crop has {len(matches)} exact RGB matches (expected 1)")
    return matches[0]


def decode_isaac_action(xy_seq, yaw_seq, target_geometry, action_dt: float) -> list[float]:
    """Decode TrackWAM-v1 7-step SE(2) trajectory + target geometry into normalized [-1, 1]^3 velocity."""
    xy = np.asarray(xy_seq, dtype=np.float64)
    yaw = np.asarray(yaw_seq, dtype=np.float64)
    target = np.asarray(target_geometry, dtype=np.float64)
    if xy.shape != (7, 2) or yaw.shape != (7,) or target.shape != (3,):
        raise ValueError(f"Unexpected TrackWAM prediction shapes: xy={xy.shape}, yaw={yaw.shape}, target={target.shape}")
    if not (np.isfinite(xy).all() and np.isfinite(yaw).all() and np.isfinite(target).all()):
        raise ValueError("Non-finite TrackWAM prediction")
    if not (0.0 < action_dt <= 0.25):
        raise ValueError(f"Invalid action_dt={action_dt}")

    scales = np.array([15.0, 10.0, 6.28], dtype=np.float64)
    theta = float(yaw[0])
    a = float(np.sinc(theta / np.pi))
    b = (1.0 - math.cos(theta)) / theta if abs(theta) > 1e-5 else theta / 2.0
    denom = a * a + b * b
    vx = (a * xy[0, 0] + b * xy[0, 1]) / (denom * 0.1)
    vy = (-b * xy[0, 0] + a * xy[0, 1]) / (denom * 0.1)
    raw = np.clip(np.array([vx, vy, theta / 0.1], dtype=np.float64) * action_dt / 0.025 / scales, -1.0, 1.0)

    norm = float(np.linalg.norm(target[1:]))
    if 0.5 <= norm <= 1.5:
        radius = float(math.exp(max(-3.0, min(4.0, float(target[0])))))
        unit = target[1:] / norm
        step = raw[:2] * scales[:2] * 0.025
        approach = float(step @ unit)
        allowance = max(0.0, radius - 1.5)
        if approach > allowance:
            step -= unit * (approach - allowance)
        raw[:2] = np.clip(step / (scales[:2] * 0.025), -1.0, 1.0)
    return [float(raw[0]), float(raw[1]), float(raw[2])]


class _KeepAliveClient:
    """Minimal HTTP/1.1 Keep-Alive JSON client for low-latency local policy RPC."""

    def __init__(self, base_url: str, timeout: float = 180.0) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError(f"Expected http://host:port policy URL, got {base_url!r}")
        self.host = parsed.hostname
        self.port = parsed.port or 80
        self.base_path = parsed.path.rstrip("/")
        self.timeout = timeout
        self._conn: http.client.HTTPConnection | None = None

    def post(self, endpoint: str, payload: dict) -> dict:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        path = f"{self.base_path}{endpoint}"
        for attempt in range(2):
            if self._conn is None:
                self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            try:
                self._conn.request("POST", path, body=body, headers=headers)
                resp = self._conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"Policy server HTTP {resp.status} on {endpoint}: {raw.decode('utf-8', 'replace')}")
                return json.loads(raw.decode("utf-8"))
            except (http.client.HTTPException, ConnectionError, OSError):
                self._conn.close()
                self._conn = None
                if attempt == 1:
                    raise
        raise RuntimeError("Unreachable")


def main() -> None:
    parser = argparse.ArgumentParser(description="ForkTrack-Bench JSON-lines HTTP policy client.")
    parser.add_argument("--policy-url", required=True, help="Base URL of serve_policy.py, e.g. http://127.0.0.1:8765.")
    parser.add_argument("--trace", type=Path, required=True, help="Output model_actions.jsonl path.")
    parser.add_argument("--session-id", default="forktrack", help="Session ID on serve_policy.py.")
    parser.add_argument("--noise-mode", choices=("zero", "random"), default="zero", help="ODE initial noise mode.")
    args = parser.parse_args()

    if args.trace.exists():
        raise FileExistsError(args.trace)
    args.trace.parent.mkdir(parents=True, exist_ok=True)

    canonical_env = os.environ.get("TRACKWAM_BFT_CANONICAL_EPISODE")
    canonical = Path(canonical_env) if canonical_env else None
    prefix_steps = int(os.environ.get("TRACKWAM_BFT_PREFIX_STEPS", "0"))
    source_actions: list[dict] = []
    canonical_ref: Path | None = None
    if canonical is not None:
        if not canonical.is_dir() or prefix_steps < 1:
            raise ValueError(f"Invalid shared-prefix source {canonical} (prefix_steps={prefix_steps})")
        source_actions = [
            json.loads(line)
            for line in (canonical / "rollout/private/model_actions.jsonl").read_text().splitlines()
            if line.strip()
        ]
        if len(source_actions) < prefix_steps or [x["frame"] for x in source_actions[:prefix_steps]] != list(
            range(prefix_steps)
        ):
            raise ValueError("Canonical BFT source prefix trace is incomplete")
        canonical_ref = canonical / "rollout/public/reference.png"
        if not canonical_ref.is_file():
            raise FileNotFoundError(canonical_ref)
    elif prefix_steps:
        raise ValueError("TRACKWAM_BFT_PREFIX_STEPS set without TRACKWAM_BFT_CANONICAL_EPISODE")

    client = _KeepAliveClient(args.policy_url)
    client.post(
        "/reset",
        {"session_id": args.session_id, "mode": "rgb", "noise_mode": args.noise_mode},
    )

    last_time: float | None = None
    own_reference: str | None = None
    last_applied = [0.0, 0.0, 0.0]

    with args.trace.open("x", encoding="utf-8") as trace:
        for step, line in enumerate(sys.stdin):
            obs = json.loads(line)
            if set(obs) != {"rgb", "timestamp", "task", "instruction", "reference_rgb"} or obs["task"] not in (
                "stt",
                "dt",
            ):
                raise ValueError(f"Unexpected simulator observation payload keys: {sorted(obs)}")
            timestamp = float(obs["timestamp"])
            if not math.isfinite(timestamp) or (last_time is not None and timestamp <= last_time):
                raise ValueError(f"Non-monotonic or invalid timestamp {timestamp} after {last_time}")

            own_raw = Path(obs["rgb"]).read_bytes()
            replay = bool(canonical is not None and step < prefix_steps)
            if canonical is not None and step == prefix_steps:
                (args.trace.parent / "bft_shared_prefix_complete").touch(exist_ok=False)

            raw = (canonical / "rollout/public" / f"{step:05d}.png").read_bytes() if replay else own_raw
            rgb = Image.open(io.BytesIO(raw)).convert("RGB")
            if rgb.size != (640, 480):
                raise ValueError(f"Expected 640x480 RGB frame, got {rgb.size}")

            if step == 0:
                own_reference = obs["reference_rgb"]
                ref_path = canonical_ref if canonical is not None else (Path(own_reference) if own_reference else None)
                if ref_path is None:
                    raise ValueError("Missing step-0 target reference crop")
                bbox = initial_bbox(rgb, Image.open(ref_path).convert("RGB"))
            else:
                if obs["reference_rgb"] not in (None, own_reference):
                    raise ValueError("Reference crop unexpectedly changed after step 0")
                bbox = None

            action_dt = 0.05 if last_time is None else (timestamp - last_time)
            t0 = time.monotonic()
            prediction = client.post(
                "/act",
                {
                    "session_id": args.session_id,
                    "mode": "rgb",
                    "rgb_b64": base64.b64encode(raw).decode("ascii"),
                    "timestamp_s": timestamp,
                    "action_dt": action_dt,
                    "initial_bbox": bbox,
                },
            )
            proposed = decode_isaac_action(
                prediction["xy"],
                prediction["yaw"],
                prediction["target_geometry"],
                action_dt,
            )
            applied = list(source_actions[step]["action"]) if replay else proposed
            response = source_actions[step]["response"] if replay else {"velocity": applied, "target_pixel": None}
            if response["velocity"] != applied:
                raise ValueError("BFT prefix replay velocity mismatch")

            trace_record = {
                "frame": step,
                "step": step,
                "timestamp": timestamp,
                "previous_applied_action": last_applied,
                "normalized_action": proposed,
                "action": applied,
                "proposed_action": proposed,
                "prefix_replay": replay,
                "prefix_source_episode": str(canonical) if replay else None,
                "sensor_rgb_sha256": hashlib.sha256(raw).hexdigest(),
                "simulator_rgb_sha256": hashlib.sha256(own_raw).hexdigest(),
                "initial_bbox_xyxy": bbox,
                "reference_used": step == 0,
                "prediction": prediction,
                "response": response,
                "latency_ms": 1000.0 * (time.monotonic() - t0),
            }
            trace.write(json.dumps(trace_record, allow_nan=False) + "\n")
            trace.flush()
            print(json.dumps(response, allow_nan=False), flush=True)
            last_time = timestamp
            last_applied = list(applied)


if __name__ == "__main__":
    main()
