#!/usr/bin/env python3
"""Lightweight HTTP policy server for closed-loop TrackWAM-v1 integration.

Supports dynamic micro-batching across concurrent sessions (e.g. multi-shard
Habitat / Isaac Sim evaluation) with zero latency penalty for single-session
real-robot deployment.

Endpoints:
  GET  /health  -> {"status": "ok", "mode": ..., "device": ..., "sessions": N}
  POST /reset   -> {"session_id": "default", "mode": "rgb"|"uwb"}
  POST /act     -> {
      "session_id": "default",
      "rgb_b64": "<base64 JPEG/PNG>",
      "timestamp_s": 0.0,
      "initial_bbox": [x1, y1, x2, y2],            # required on step 0
      "uwb": {"range_m": 2.1, "bearing_rad": 0.0}, # optional when mode == "uwb"
      "action_dt": 0.048                           # optional Habitat step dt (s)
  }
"""

from __future__ import annotations

import argparse
import base64
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import queue
import threading
import time
import traceback
from typing import Any

import numpy as np
from PIL import Image
import torch

from trackwam_v1 import (
    UWBMeasurement,
    decode_habitat_action,
    decode_velocity_command,
    load_trackwam_v1,
    preprocess_rgb,
    resolve_checkpoint,
)


@dataclass
class _SessionState:
    mode: str
    noise_mode: str = "random"
    frame_feats: deque[torch.Tensor] = field(default_factory=lambda: deque(maxlen=40))
    times: deque[float] = field(default_factory=lambda: deque(maxlen=40))
    template_feat: torch.Tensor | None = None
    template_valid: bool = False
    step_count: int = 0


@dataclass
class _ActJob:
    sid: str
    mode: str
    ts: float
    action_dt: float
    cur_img_t: torch.Tensor
    tmpl_img_t: torch.Tensor | None
    has_initial_bbox: bool
    uwb_obj: UWBMeasurement | None
    done: threading.Event = field(default_factory=threading.Event)
    response: dict[str, Any] | None = None
    error: Exception | None = None


class _BatchedPolicyEngine:
    """Thread-safe session manager and dynamic GPU micro-batcher for TrackWAM-v1."""

    def __init__(
        self,
        model: Any,
        *,
        default_mode: str,
        noise_mode: str,
        max_batch_size: int = 16,
        coalesce_ms: float = 4.0,
    ) -> None:
        self.model = model
        self.device = next(model.parameters()).device
        self.default_mode = default_mode
        self.noise_mode = noise_mode
        self.max_batch_size = max(1, int(max_batch_size))
        self.coalesce_s = max(0.0, float(coalesce_ms) / 1000.0)
        self.sessions: OrderedDict[str, _SessionState] = OrderedDict()
        self.lock = threading.Lock()
        self.job_queue: queue.Queue[_ActJob] = queue.Queue()
        self._worker = threading.Thread(target=self._batch_loop, daemon=True)
        self._worker.start()

    def session_count(self) -> int:
        with self.lock:
            return len(self.sessions)

    def reset_session(self, sid: str, mode: str, noise_mode: str | None = None) -> None:
        if mode not in ("rgb", "uwb"):
            raise ValueError(f"Unsupported mode {mode!r}; choose 'rgb' or 'uwb'")
        eff_noise = self.noise_mode if noise_mode is None else noise_mode
        if eff_noise not in ("random", "zero"):
            raise ValueError(f"Unsupported noise_mode {eff_noise!r}")
        with self.lock:
            self.sessions.pop(sid, None)
            self.sessions[sid] = _SessionState(mode=mode, noise_mode=eff_noise)
            while len(self.sessions) > 64:
                self.sessions.popitem(last=False)

    def submit_act(
        self,
        *,
        sid: str,
        mode: str,
        rgb: Image.Image,
        ts: float,
        action_dt: float,
        initial_bbox: list[float] | None,
        uwb_obj: UWBMeasurement | None,
    ) -> dict[str, Any]:
        rgb_img = rgb.convert("RGB")
        tmpl_img_t: torch.Tensor | None = None
        has_bbox = initial_bbox is not None
        if has_bbox:
            x1, y1, x2, y2 = [float(v) for v in initial_bbox]
            if not (0.0 <= x1 < x2 <= rgb_img.width and 0.0 <= y1 < y2 <= rgb_img.height):
                raise ValueError(f"initial_bbox {[x1, y1, x2, y2]} out of bounds for image {rgb_img.size}")
            tmpl_img_t = preprocess_rgb(rgb_img.crop((x1, y1, x2, y2)))

        cur_img_t = preprocess_rgb(rgb_img)
        job = _ActJob(
            sid=sid,
            mode=mode,
            ts=float(ts),
            action_dt=float(action_dt),
            cur_img_t=cur_img_t,
            tmpl_img_t=tmpl_img_t,
            has_initial_bbox=has_bbox,
            uwb_obj=uwb_obj,
        )
        self.job_queue.put(job)
        job.done.wait()
        if job.error is not None:
            raise job.error
        assert job.response is not None
        return job.response

    def _batch_loop(self) -> None:
        while True:
            first = self.job_queue.get()
            batch = [first]
            active_n = self.session_count()
            target_b = min(self.max_batch_size, max(1, active_n))
            if target_b > 1 and self.coalesce_s > 0.0:
                eff_coal = self.coalesce_s * (4.0 if active_n >= 4 else 1.0)
                deadline = time.monotonic() + eff_coal
                while len(batch) < target_b:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    try:
                        nxt = self.job_queue.get(timeout=rem)
                        # Avoid putting two sequential steps of the same session in one batch
                        if any(it.sid == nxt.sid for it in batch):
                            self.job_queue.put(nxt)
                            break
                        batch.append(nxt)
                    except queue.Empty:
                        break

            self._execute_batch(batch)

    def _execute_batch(self, batch: list[_ActJob]) -> None:
        valid_jobs: list[tuple[_ActJob, _SessionState]] = []
        with self.lock:
            for job in batch:
                try:
                    if job.mode not in ("rgb", "uwb"):
                        raise ValueError(f"Unsupported mode {job.mode!r}")
                    sess = self.sessions.get(job.sid)
                    if sess is None:
                        sess = _SessionState(mode=job.mode, noise_mode=self.noise_mode)
                        self.sessions[job.sid] = sess
                    if not math.isfinite(job.ts) or (sess.times and job.ts <= sess.times[-1]):
                        raise ValueError("timestamp_s must be finite and strictly increasing")
                    if sess.template_feat is None:
                        if not job.has_initial_bbox and sess.mode != "uwb":
                            raise ValueError("RGB-only mode requires initial_bbox=[x1, y1, x2, y2] on the first frame")
                    elif job.has_initial_bbox:
                        raise ValueError("initial_bbox should only be passed on the first frame after reset()")
                    if sess.mode == "uwb" and job.uwb_obj is not None and job.uwb_obj.valid:
                        age = job.ts - float(job.uwb_obj.timestamp_s)
                        if not (0.0 <= age <= 0.5):
                            raise ValueError(f"UWB reading is stale or future-dated: age={age:.3f}s")
                    valid_jobs.append((job, sess))
                except Exception as exc:
                    job.error = exc
                    job.done.set()

        if not valid_jobs:
            return

        try:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.monotonic()

            with torch.inference_mode():
                # Collect all images (current frames + any step-0 templates) into one encode() batch
                imgs_to_encode: list[torch.Tensor] = []
                tmpl_indices: list[int | None] = []
                cur_indices: list[int] = []
                for job, sess in valid_jobs:
                    if sess.template_feat is None and job.tmpl_img_t is not None:
                        tmpl_indices.append(len(imgs_to_encode))
                        imgs_to_encode.append(job.tmpl_img_t)
                    else:
                        tmpl_indices.append(None)
                    cur_indices.append(len(imgs_to_encode))
                    imgs_to_encode.append(job.cur_img_t)

                encoded_all = self.model.encode(torch.stack(imgs_to_encode, dim=0).to(self.device))

                vis_list: list[torch.Tensor] = []
                tmpl_list: list[torch.Tensor] = []
                tval_list: list[bool] = []
                pol_list: list[list[float]] = []
                uval_list: list[bool] = []
                uage_list: list[float] = []
                rtime_list: list[np.ndarray] = []
                noise_list: list[torch.Tensor] = []

                with self.lock:
                    for i, (job, sess) in enumerate(valid_jobs):
                        t_idx = tmpl_indices[i]
                        if sess.template_feat is None:
                            if t_idx is not None:
                                sess.template_feat = encoded_all[t_idx]
                                sess.template_valid = True
                            else:
                                sess.template_feat = torch.zeros(
                                    256, self.model.config.visual_dim, device=self.device
                                )
                                sess.template_valid = False

                        sess.frame_feats.append(encoded_all[cur_indices[i]])
                        sess.times.append(job.ts)

                        times_np = np.asarray(sess.times, dtype=np.float64)
                        idx = np.clip(
                            np.searchsorted(times_np, job.ts + np.array([-1.5, -1.0, -0.5, 0.0]), side="right") - 1,
                            0,
                            len(times_np) - 1,
                        )
                        vis_list.append(torch.stack([sess.frame_feats[int(k)] for k in idx], dim=0))
                        assert sess.template_feat is not None
                        tmpl_list.append(sess.template_feat)
                        tval_list.append(sess.template_valid)
                        rtime_list.append((times_np[idx] - job.ts).astype(np.float32))

                        if sess.mode == "uwb" and job.uwb_obj is not None and job.uwb_obj.valid:
                            age = job.ts - float(job.uwb_obj.timestamp_s)
                            pol_list.append([float(job.uwb_obj.range_m), float(job.uwb_obj.bearing_rad)])
                            uval_list.append(True)
                            uage_list.append(age)
                        else:
                            pol_list.append([0.0, 0.0])
                            uval_list.append(False)
                            uage_list.append(0.0)

                        gen = torch.Generator(device=self.device).manual_seed(7 + sess.step_count)
                        n_i = torch.randn((7, 4), generator=gen, device=self.device, dtype=torch.float32)
                        if sess.noise_mode == "zero":
                            n_i.zero_()
                        noise_list.append(n_i)
                        sess.step_count += 1

                pose_b, target_b = self.model.predict_from_features(
                    visual=torch.stack(vis_list, dim=0),
                    tmpl_feat=torch.stack(tmpl_list, dim=0),
                    template_valid=torch.tensor(tval_list, dtype=torch.bool, device=self.device),
                    polar=torch.tensor(pol_list, dtype=torch.float32, device=self.device),
                    uwb_valid=torch.tensor(uval_list, dtype=torch.bool, device=self.device),
                    uwb_age_s=torch.tensor(uage_list, dtype=torch.float32, device=self.device),
                    times=torch.from_numpy(np.stack(rtime_list, axis=0)).to(self.device),
                    noise=torch.stack(noise_list, dim=0),
                )

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed_ms = (time.monotonic() - t0) * 1000.0 / len(valid_jobs)

            pose_np = pose_b.float().cpu().numpy()
            target_np = target_b.float().cpu().numpy()

            for i, (job, _) in enumerate(valid_jobs):
                xy = pose_np[i, :, :2]
                yaw = np.arctan2(pose_np[i, :, 2], pose_np[i, :, 3])
                tgt = target_np[i]
                cmd = decode_velocity_command(xy, yaw, tgt)
                hab_act = decode_habitat_action(xy, yaw, tgt, action_dt=job.action_dt)
                job.response = {
                    "status": "ok",
                    "session_id": job.sid,
                    "command": cmd,
                    "habitat_action": hab_act,
                    "xy": xy.tolist(),
                    "yaw": yaw.tolist(),
                    "target_geometry": tgt.tolist(),
                    "inference_ms": elapsed_ms,
                }
                job.done.set()
        except Exception as exc:
            for job, _ in valid_jobs:
                if not job.done.is_set():
                    job.error = exc
                    job.done.set()


def build_handler(engine: _BatchedPolicyEngine, *, default_mode: str, device: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "mode": default_mode,
                        "device": device,
                        "sessions": engine.session_count(),
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown endpoint {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                sid = str(req.get("session_id", "default"))

                if self.path == "/reset":
                    mode = str(req.get("mode", default_mode))
                    req_noise = req.get("noise_mode")
                    engine.reset_session(sid, mode, None if req_noise is None else str(req_noise))
                    resp: dict[str, Any] = {"status": "ok", "session_id": sid, "mode": mode}
                elif self.path == "/act":
                    mode = str(req.get("mode", default_mode))
                    img_bytes = base64.b64decode(req["rgb_b64"])
                    rgb = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    ts = float(req.get("timestamp_s", 0.0))
                    action_dt = float(req.get("action_dt", 0.048))
                    initial_bbox = req.get("initial_bbox")

                    uwb_obj = None
                    uwb_in = req.get("uwb")
                    if isinstance(uwb_in, dict) and uwb_in.get("valid", True):
                        uwb_obj = UWBMeasurement(
                            range_m=float(uwb_in["range_m"]),
                            bearing_rad=float(uwb_in["bearing_rad"]),
                            timestamp_s=float(uwb_in.get("timestamp_s", ts)),
                            valid=True,
                        )

                    resp = engine.submit_act(
                        sid=sid,
                        mode=mode,
                        rgb=rgb,
                        ts=ts,
                        action_dt=action_dt,
                        initial_bbox=initial_bbox,
                        uwb_obj=uwb_obj,
                    )
                else:
                    self._send_json(404, {"error": f"Unknown endpoint {self.path}"})
                    return

                self._send_json(200, resp)
            except Exception as exc:
                traceback.print_exc()
                self._send_json(500, {"error": str(exc)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve TrackWAM-v1 over HTTP for closed-loop evaluation.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    parser.add_argument("--mode", choices=("rgb", "uwb"), default="rgb", help="Default modality (default: rgb).")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional local trackwam_v1_baseline.pt path.")
    parser.add_argument("--source", choices=("hf", "modelscope"), default="hf", help="Weight hub when --checkpoint is omitted.")
    parser.add_argument("--dinov2-weights", type=Path, default=None, help="Optional local dinov2_vits14_pretrain.pth path.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Target device ('cuda' or 'cpu').",
    )
    parser.add_argument("--noise-mode", choices=("random", "zero"), default="random", help="Rectified-flow initial noise.")
    parser.add_argument("--max-batch-size", type=int, default=16, help="Max dynamic micro-batch size (default: 16).")
    args = parser.parse_args()

    ckpt = resolve_checkpoint(args.checkpoint, source=args.source)
    print(f"[TrackWAM-v1] Loading checkpoint: {ckpt} on {args.device}", flush=True)
    model = load_trackwam_v1(ckpt, device=args.device, dinov2_weights=args.dinov2_weights)

    engine = _BatchedPolicyEngine(
        model,
        default_mode=args.mode,
        noise_mode=args.noise_mode,
        max_batch_size=args.max_batch_size,
    )
    handler = build_handler(engine, default_mode=args.mode, device=args.device)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"[TrackWAM-v1] Policy server listening on http://{args.host}:{args.port} (mode={args.mode})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[TrackWAM-v1] Server stopped.")


if __name__ == "__main__":
    main()
