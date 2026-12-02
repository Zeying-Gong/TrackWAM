#!/usr/bin/env python3
"""Out-of-the-box inference demo for TrackWAM-v1 (Baseline Preview).

Supports:
  1. Bundled 8-frame egocentric clip (`--mode rgb` or `--mode uwb`).
  2. Custom MP4/MOV video input (`--video my_clip.mp4 --bbox x1 y1 x2 y2`).
  3. Automatic checkpoint download from Hugging Face (`--source hf`) or
     ModelScope (`--source modelscope`), or a local `--checkpoint`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
import torch

from trackwam_v1 import (
    TrackWAMv1Session,
    load_trackwam_v1,
    resolve_checkpoint,
)
from trackwam_v1.session import UWBMeasurement


def load_video_frames(video_path: Path, *, sample_hz: float = 4.0, max_frames: int = 24) -> list[tuple[Image.Image, float]]:
    """Decode sampled RGB frames and timestamps from a user video (ffmpeg CLI or cv2 fallback)."""
    import shutil
    import subprocess
    import tempfile

    hz = max(sample_hz, 0.5)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_pattern = str(Path(tmpdir) / "frame_%04d.jpg")
            subprocess.run(
                [
                    ffmpeg_bin, "-y", "-v", "error", "-i", str(video_path),
                    "-vf", f"fps={hz}", "-frames:v", str(max_frames), "-q:v", "2", out_pattern,
                ],
                check=True,
            )
            files = sorted(Path(tmpdir).glob("frame_*.jpg"))
            frames = [(Image.open(p).convert("RGB"), float(i / hz)) for i, p in enumerate(files)]
    else:
        try:
            import cv2
        except ImportError as exc:
            raise ImportError(
                "Passing `--video` requires either `ffmpeg` on PATH or `opencv-python` (`pip install opencv-python`)."
            ) from exc
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        stride = max(1, int(round(fps / hz)))
        frames = []
        idx = 0
        while len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                frames.append((Image.fromarray(bgr[:, :, ::-1]).convert("RGB"), float(idx / fps)))
            idx += 1
        cap.release()

    if not frames:
        raise ValueError(f"No video frames decoded from {video_path}")
    return frames


def render_visualization(
    *,
    first_frame: Image.Image,
    last_frame: Image.Image,
    initial_bbox: list[float],
    result: dict[str, object],
    mode: str,
    uwb_gt: tuple[float, float] | None,
    output_path: Path,
) -> None:
    """Save a crisp 2-panel RGB + Bird's-Eye-View trajectory plot."""
    xy = np.asarray(result["xy"], dtype=np.float64)
    yaw = np.asarray(result["yaw"], dtype=np.float64)
    cmd = result["command"]

    fig, (ax_rgb, ax_bev) = plt.subplots(1, 2, figsize=(10.5, 4.8), dpi=160)
    fig.patch.set_facecolor("#0f172a")

    ax_rgb.imshow(last_frame)
    ax_rgb.set_title(
        f"Egocentric Observation (t = {result['frame_times_s'][-1]:.2f}s) | Mode: {mode.upper()}",
        color="#f8fafc",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_rgb.axis("off")

    x1, y1, x2, y2 = [float(v) for v in initial_bbox]
    crop = first_frame.crop((x1, y1, x2, y2))
    inset = ax_rgb.inset_axes([0.03, 0.62, 0.24, 0.35])
    inset.imshow(crop)
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_edgecolor("#38bdf8")
        spine.set_linewidth(2.0)
    inset.set_title("Init Target", color="#38bdf8", fontsize=8, fontweight="bold", pad=2)

    hud = (
        f"vx={cmd['vx_mps']:+.2f} m/s  vy={cmd['vy_mps']:+.2f} m/s  "
        f"vyaw={cmd['vyaw_radps']:+.2f} rad/s\n"
        f"Est. Target: r={cmd['est_target_range_m']:.2f} m, "
        f"bearing={cmd['est_target_bearing_deg']:+.1f} deg  "
        f"({result['inference_ms']:.1f} ms)"
    )
    ax_rgb.text(
        0.5,
        0.03,
        hud,
        transform=ax_rgb.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#f8fafc",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#334155", alpha=0.88),
    )

    ax_bev.set_facecolor("#1e293b")
    for radius in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        circle = patches.Circle((0.0, 0.0), radius, fill=False, edgecolor="#334155", linestyle="--", linewidth=0.8)
        ax_bev.add_patch(circle)

    ax_bev.scatter([0.0], [0.0], c="#f8fafc", s=70, zorder=5, label="Robot (t=0)")
    ax_bev.annotate("", xy=(0.0, 0.32), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="->", color="#94a3b8", lw=1.5))

    px = np.concatenate([[0.0], xy[:, 0]])
    py = np.concatenate([[0.0], xy[:, 1]])
    ax_bev.plot(-py, px, color="#38bdf8", linewidth=2.5, marker="o", markersize=5.5, zorder=4, label="Predicted 0.7s SE(2) Path")
    for k in range(len(xy)):
        dx = 0.14 * math.cos(float(yaw[k]))
        dy = 0.14 * math.sin(float(yaw[k]))
        ax_bev.arrow(-xy[k, 1], xy[k, 0], -dy, dx, head_width=0.04, head_length=0.05, fc="#7dd3fc", ec="#7dd3fc", zorder=4)

    est_r = cmd["est_target_range_m"]
    est_th = math.radians(cmd["est_target_bearing_deg"])
    tx, ty = est_r * math.cos(est_th), est_r * math.sin(est_th)
    ax_bev.scatter([-ty], [tx], c="#f59e0b", marker="*", s=180, zorder=6, label="Predicted Target Pos")

    if uwb_gt is not None:
        r_u, th_u = uwb_gt
        ux, uy = r_u * math.cos(th_u), r_u * math.sin(th_u)
        ax_bev.scatter([-uy], [ux], facecolors="none", edgecolors="#34d399", marker="o", s=130, linewidths=2.0, zorder=6, label="Input UWB Reading")

    lim = max(2.6, float(np.max(np.abs(xy))) + 0.6, est_r + 0.5)
    ax_bev.set_xlim(-lim * 0.7, lim * 0.7)
    ax_bev.set_ylim(-0.35, lim)
    ax_bev.set_aspect("equal", adjustable="box")
    ax_bev.set_xlabel("Lateral (-Left / +Right) [m]", color="#cbd5e1", fontsize=9.5)
    ax_bev.set_ylabel("Forward (+X) [m]", color="#cbd5e1", fontsize=9.5)
    ax_bev.set_title("Bird's-Eye-View Predicted Trajectory", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=8)
    ax_bev.tick_params(colors="#cbd5e1", labelsize=8.5)
    for spine in ax_bev.spines.values():
        spine.set_edgecolor("#475569")
    ax_bev.grid(True, color="#334155", alpha=0.4, linewidth=0.6)
    ax_bev.legend(loc="upper right", fontsize=7.8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=1.4)
    fig.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TrackWAM-v1 baseline inference on a clip or custom video.")
    parser.add_argument("--mode", choices=("rgb", "uwb"), default="rgb", help="Inference modality (default: rgb).")
    parser.add_argument(
        "--clip",
        type=Path,
        default=Path(__file__).resolve().parent / "assets/sample_clip/clip.json",
        help="Path to clip.json manifest (ignored when --video is provided).",
    )
    parser.add_argument("--video", type=Path, default=None, help="Optional custom MP4/MOV video file.")
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        default=None,
        help="Initial target bounding box [x1 y1 x2 y2] in pixel coordinates (required with --video).",
    )
    parser.add_argument("--sample-hz", type=float, default=4.0, help="Frame sampling rate for --video (default: 4.0 Hz).")
    parser.add_argument("--max-frames", type=int, default=24, help="Maximum sampled frames for --video (default: 24).")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Local path to trackwam_v1_baseline.pt (downloads automatically if omitted).",
    )
    parser.add_argument(
        "--source",
        choices=("hf", "modelscope"),
        default="hf",
        help="Automatic download hub when --checkpoint is omitted (default: hf).",
    )
    parser.add_argument("--dinov2-repo", type=Path, default=None, help="Optional local DINOv2 repo path.")
    parser.add_argument("--dinov2-weights", type=Path, default=None, help="Optional local dinov2_vits14_pretrain.pth path.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Target device ('cuda' or 'cpu').",
    )
    parser.add_argument("--noise-mode", choices=("random", "zero"), default="random", help="Rectified-flow initial noise.")
    parser.add_argument("--output", type=Path, default=None, help="Output PNG visualization path.")
    args = parser.parse_args()

    if args.video is not None:
        if args.bbox is None:
            raise ValueError("Passing --video requires --bbox X1 Y1 X2 Y2 for the first frame.")
        decoded = load_video_frames(args.video, sample_hz=args.sample_hz, max_frames=args.max_frames)
        initial_bbox = [float(v) for v in args.bbox]
        step_items = [(img, ts, None) for img, ts in decoded]
        effective_mode = "rgb"
    else:
        clip_meta = json.loads(args.clip.read_text())
        clip_dir = args.clip.parent
        initial_bbox = [float(v) for v in (args.bbox or clip_meta["initial_bbox_xyxy"])]
        step_items = []
        for entry in clip_meta["frames"]:
            img = Image.open(clip_dir / entry["file"]).convert("RGB")
            uwb_tuple = (
                (float(entry["uwb_range_m"]), float(entry["uwb_bearing_rad"]))
                if ("uwb_range_m" in entry and "uwb_bearing_rad" in entry)
                else None
            )
            step_items.append((img, float(entry["timestamp_s"]), uwb_tuple))
        effective_mode = args.mode

    ckpt_path = resolve_checkpoint(args.checkpoint, source=args.source)
    print(f"[TrackWAM-v1] Loading checkpoint: {ckpt_path} on {args.device}")
    model = load_trackwam_v1(
        ckpt_path,
        device=args.device,
        dinov2_repo=args.dinov2_repo,
        dinov2_weights=args.dinov2_weights,
    )
    session = TrackWAMv1Session(model, mode=effective_mode, noise_mode=args.noise_mode)

    first_img: Image.Image | None = None
    last_img: Image.Image | None = None
    last_result: dict[str, object] | None = None
    last_uwb: tuple[float, float] | None = None

    print(f"[TrackWAM-v1] Running {len(step_items)} causal steps in mode={effective_mode!r}...")
    for idx, (img, ts, uwb_tuple) in enumerate(step_items):
        if first_img is None:
            first_img = img
        last_img = img

        uwb_obj = None
        if effective_mode == "uwb" and uwb_tuple is not None:
            uwb_obj = UWBMeasurement(range_m=uwb_tuple[0], bearing_rad=uwb_tuple[1], timestamp_s=ts, valid=True)
            last_uwb = uwb_tuple

        res = session.step(
            img,
            timestamp_s=ts,
            initial_bbox=initial_bbox if idx == 0 else None,
            uwb=uwb_obj,
        )
        cmd = res["command"]
        print(
            f"  step={idx:02d} t={ts:5.2f}s | "
            f"vx={cmd['vx_mps']:+.2f} vy={cmd['vy_mps']:+.2f} vyaw={cmd['vyaw_radps']:+.2f} | "
            f"est_r={cmd['est_target_range_m']:.2f}m bearing={cmd['est_target_bearing_deg']:+5.1f}deg | "
            f"{res['inference_ms']:5.1f} ms"
        )
        last_result = res

    assert first_img is not None and last_img is not None and last_result is not None
    out_path = args.output or (Path("outputs") / f"demo_{effective_mode}.png")
    render_visualization(
        first_frame=first_img,
        last_frame=last_img,
        initial_bbox=initial_bbox,
        result=last_result,
        mode=effective_mode,
        uwb_gt=last_uwb,
        output_path=out_path,
    )
    print(f"[TrackWAM-v1] Saved visualization to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
