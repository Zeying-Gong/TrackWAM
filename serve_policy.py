#!/usr/bin/env python3
"""Lightweight HTTP policy server for closed-loop TrackWAM-v1 integration.

Exposes three JSON endpoints for connecting TrackWAM-v1 to any simulator
(Isaac Sim, Habitat / EVT-Bench) or real-robot controller:

  GET  /health  -> {"status": "ok", "mode": ..., "device": ...}
  POST /reset   -> {"session_id": "default", "mode": "rgb"|"uwb"}
  POST /act     -> {
      "session_id": "default",
      "rgb_b64": "<base64 JPEG/PNG>",
      "timestamp_s": 0.0,
      "initial_bbox": [x1, y1, x2, y2],          # required on step 0
      "uwb": {"range_m": 2.1, "bearing_rad": 0.0} # optional when mode == "uwb"
  }
"""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
import traceback

from PIL import Image
import torch

from trackwam_v1 import TrackWAMv1Session, load_trackwam_v1, resolve_checkpoint
from trackwam_v1.session import UWBMeasurement


def build_handler(model, *, default_mode: str, device: str, noise_mode: str):
    sessions: dict[str, TrackWAMv1Session] = {}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(
                    200,
                    {"status": "ok", "mode": default_mode, "device": device, "sessions": len(sessions)},
                )
            else:
                self._send_json(404, {"error": f"Unknown endpoint {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                sid = str(req.get("session_id", "default"))

                with lock:
                    if self.path == "/reset":
                        mode = str(req.get("mode", default_mode))
                        sessions[sid] = TrackWAMv1Session(model, mode=mode, noise_mode=noise_mode)
                        resp = {"status": "ok", "session_id": sid, "mode": mode}
                    elif self.path == "/act":
                        mode = str(req.get("mode", default_mode))
                        sess = sessions.get(sid)
                        if sess is None:
                            sess = TrackWAMv1Session(model, mode=mode, noise_mode=noise_mode)
                            sessions[sid] = sess

                        img_bytes = base64.b64decode(req["rgb_b64"])
                        rgb = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                        ts = float(req.get("timestamp_s", 0.0))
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

                        pred = sess.step(rgb, timestamp_s=ts, initial_bbox=initial_bbox, uwb=uwb_obj)
                        resp = {
                            "status": "ok",
                            "session_id": sid,
                            "command": pred["command"],
                            "xy": pred["xy"],
                            "yaw": pred["yaw"],
                            "target_geometry": pred["target_geometry"],
                            "inference_ms": pred["inference_ms"],
                        }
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
    args = parser.parse_args()

    ckpt = resolve_checkpoint(args.checkpoint, source=args.source)
    print(f"[TrackWAM-v1] Loading checkpoint: {ckpt} on {args.device}", flush=True)
    model = load_trackwam_v1(ckpt, device=args.device, dinov2_weights=args.dinov2_weights)

    handler = build_handler(model, default_mode=args.mode, device=args.device, noise_mode=args.noise_mode)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"[TrackWAM-v1] Policy server listening on http://{args.host}:{args.port} (mode={args.mode})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[TrackWAM-v1] Server stopped.")


if __name__ == "__main__":
    main()
