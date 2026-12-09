#!/usr/bin/env python3
"""Post-episode scorer and optional dual-view MP4 encoder for ForkTrack-Bench (STT, DT, BFT)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFont


def score_episode(
    episode_dir: Path,
    state_path: Path,
    *,
    suite: str,
    save_video: bool = False,
) -> dict:
    """Validate episode artifacts and write official ForkTrack-Bench metrics to state_path."""
    info = json.loads(state_path.read_text(encoding="utf-8"))
    rollout = episode_dir / "rollout"
    frames_file = rollout / "private/frames.json"
    rows = json.loads(frames_file.read_text(encoding="utf-8")) if frames_file.is_file() else []

    acts: dict[int, dict] = {}
    actions_file = rollout / "private/model_actions.jsonl"
    if actions_file.is_file():
        for line in actions_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                acts[int(item["frame"])] = item

    term_file = rollout / "private/termination.json"
    term = json.loads(term_file.read_text(encoding="utf-8")) if term_file.is_file() else None
    rc = int((episode_dir / "process_exit.txt").read_text(encoding="utf-8").strip())
    complete = (rc == 0) and (term is not None) and (len(rows) > 0)

    if complete:
        proof = rollout / "private/actor_binding_proof.json"
        if not proof.is_file():
            raise RuntimeError("Completed episode lacks actor_binding_proof.json")
        evidence = json.loads(proof.read_text(encoding="utf-8"))
        recipe_file = episode_dir / "code/episode_override.json"
        recipe_bytes = recipe_file.read_bytes()
        recipe = json.loads(recipe_bytes)["episode"]
        if info.get("episode_id") != episode_dir.name or hashlib.sha256(recipe_bytes).hexdigest() != info.get(
            "recipe_sha256"
        ):
            raise RuntimeError("Manifest episode identity or recipe SHA256 mismatch")
        if (
            evidence.get("episode_id") != recipe["episode_id"]
            or evidence.get("actor_command_binding") != "by_spawned_prim_path_v1"
            or evidence.get("verified") is not True
        ):
            raise RuntimeError("Actor binding proof identity or verification status mismatch")
        info.update(
            actor_command_binding="by_spawned_prim_path_v1",
            actor_binding_evidence_sha256=hashlib.sha256(proof.read_bytes()).hexdigest(),
        )
        if [x["step"] for x in rows] != list(range(len(rows))):
            raise RuntimeError("Non-contiguous simulator observations in frames.json")
        if len(acts) != rows[-1]["step"]:
            raise RuntimeError(f"Model action count ({len(acts)}) differs from simulator steps ({rows[-1]['step']})")
        if not all((rollout / "private" / f"{x['step']:05d}_third.png").is_file() for x in rows):
            raise RuntimeError("Missing third-person inspection frame(s)")

    run_isaac_py = episode_dir / "code/run_isaac.py"
    info.update(
        status=("SUCCESS" if term["task_success"] else "MODEL_FAILED") if complete else "INFRA_FAILED",
        process_exit=rc,
        termination=term,
        frames=len(rows),
        actions=rows[-1]["step"] if rows else 0,
        duration_s=rows[-1]["timestamp"] if rows else 0.0,
        following_rate=sum(bool(x["following"]) for x in rows[1:]) / max(1, len(rows) - 1) if rows else 0.0,
        collision=any(bool(x["collision_counts_as_robot_failure"]) for x in rows),
        non_target_proximity=any(bool(x["non_target_robot_collision_characters"]) for x in rows),
        model_actions=len(acts),
        runtime_sha256=hashlib.sha256(run_isaac_py.read_bytes()).hexdigest() if run_isaac_py.is_file() else None,
    )

    if complete and suite == "bft":
        streak = 0
        max_streak = 0
        for row in rows:
            streak = 0 if row["following"] else (streak + 1)
            max_streak = max(max_streak, streak)
        bft_ratio = sum(bool(row["following"]) for row in rows) / len(rows)
        bft_success = bool(
            term["task_success"] and bft_ratio >= 0.9 and max_streak <= 30 and 200 <= info["actions"] <= 300
        )
        info.update(
            status="SUCCESS" if bft_success else "MODEL_FAILED",
            bft_v4_formal_termination_success=bool(term["task_success"]),
            bft_v4_following_ratio=bft_ratio,
            bft_v4_max_consecutive_failure_frames=max_streak,
            bft_v4_duration_gate_met=200 <= info["actions"] <= 300,
            bft_v4_success=bft_success,
            bft_v4_protocol="BFT_STT_FOLLOW_RECOVERY_V4",
        )

    if rows and save_video:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            _encode_dual_view_video(Path(ffmpeg_bin), episode_dir, rollout, rows, acts, info)
    elif not rows:
        info["error"] = "No valid observation frames; inspect runtime.log"

    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    tmp.replace(state_path)
    return info


def _encode_dual_view_video(
    ffmpeg_bin: Path,
    episode_dir: Path,
    rollout: Path,
    rows: list[dict],
    acts: dict[int, dict],
    info: dict,
) -> None:
    video = episode_dir / "dual_view.mp4"
    cmd = [
        str(ffmpeg_bin),
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x544",
        "-r",
        "20",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video),
    ]
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 16) if font_path.is_file() else ImageFont.load_default()
    pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert pipe.stdin is not None
    method_name = info.get("method", "TrackWAM-v1")
    for row in rows:
        k = int(row["step"])
        left = Image.open(rollout / "public" / f"{k:05d}.png").convert("RGB")
        right = Image.open(rollout / "private" / f"{k:05d}_third.png").convert("RGB")
        canvas = Image.new("RGB", (1280, 544), "#101620")
        canvas.paste(left, (0, 32))
        canvas.paste(right, (640, 32))
        draw = ImageDraw.Draw(canvas)
        act = acts.get(k)
        suffix = ""
        if act:
            action = act["action"]
            suffix = " action " + ",".join(f"{v:.2f}" for v in action) + f" infer {act['latency_ms']:.0f}ms"
        draw.text((8, 6), f"{method_name} | First person | step {k}/300 | t={row['timestamp']:.2f}s", font=font, fill="white")
        draw.text((648, 6), "Third person | robot rear-upper camera", font=font, fill="white")
        text = f"Following={row['following']}  dist3D={row['stt_v2']['distance_3d_m']:.2f}m  pixels={row['visible_pixels']}" + suffix
        if row.get("task_terminal"):
            text += "  END: " + str(row.get("terminal_reason"))
        draw.text((8, 518), text, font=font, fill="#8ff0a4" if row["following"] else "#ffb18a")
        pipe.stdin.write(canvas.tobytes())
        if k == 0:
            canvas.save(episode_dir / "poster.jpg", quality=90)
    pipe.stdin.close()
    if pipe.wait() != 0:
        raise RuntimeError("ffmpeg dual_view.mp4 encoding failed")
    subprocess.run([str(ffmpeg_bin), "-v", "error", "-i", str(video), "-f", "null", "-"], check=True)
    info.update(
        video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
        video_bytes=video.stat().st_size,
        video_full_decode_passed=True,
        video_frames=len(rows),
        video_size=[1280, 544],
        video_fps=20,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a completed ForkTrack-Bench episode.")
    parser.add_argument("episode_dir", type=Path)
    parser.add_argument("state_path", type=Path)
    parser.add_argument("--suite", choices=("stt", "dt", "bft"), required=True)
    parser.add_argument("--save-video", action="store_true")
    args = parser.parse_args()
    score_episode(args.episode_dir, args.state_path, suite=args.suite, save_video=args.save_video)


if __name__ == "__main__":
    main()
