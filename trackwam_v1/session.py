"""Stateful streaming inference session and SE(2) trajectory-to-velocity decoder."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Literal

import numpy as np
from PIL import Image
import torch

from .model import TrackWAMv1Model

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)[:, None, None]
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)[:, None, None]


def preprocess_rgb(image: Image.Image) -> torch.Tensor:
    """Resize an RGB image to 224x224 and apply ImageNet normalization."""
    arr = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    return (tensor - _IMAGENET_MEAN) / _IMAGENET_STD


def decode_velocity_command(
    xy: np.ndarray,
    yaw: np.ndarray,
    target_geometry: np.ndarray,
    *,
    waypoint_dt: float = 0.1,
    standoff_m: float = 1.5,
    max_vx: float = 1.2,
    max_vy: float = 0.5,
    max_vyaw: float = 1.5,
) -> dict[str, float]:
    """Decode predicted 7-step SE(2) trajectory into a smooth body-frame velocity command.

    Args:
        xy: [7, 2] predicted planar positions (m) in body frame (+x forward, +y left).
        yaw: [7] predicted heading angles (rad, +left).
        target_geometry: [3] predicted [log(range_m), cos(bearing), sin(bearing)].
    """
    xy_arr = np.asarray(xy, dtype=np.float64)
    yaw_arr = np.asarray(yaw, dtype=np.float64)
    geom = np.asarray(target_geometry, dtype=np.float64)

    est_range_m = float(math.exp(max(-3.0, min(4.0, float(geom[0])))))
    est_bearing_rad = float(math.atan2(float(geom[2]), float(geom[1])))

    # Use the first 2 waypoints (0.1s..0.2s) for responsive yet smooth velocity estimation.
    vx = float(xy_arr[1, 0] / (2.0 * waypoint_dt))
    vy = float(xy_arr[1, 1] / (2.0 * waypoint_dt))
    vyaw = float(yaw_arr[1] / (2.0 * waypoint_dt))

    # Gentle standoff guard when already within personal-space radius of the target.
    if est_range_m < standoff_m and vx > 0.0:
        vx *= max(0.0, (est_range_m - 0.8) / max(standoff_m - 0.8, 1e-3))

    return {
        "vx_mps": float(np.clip(vx, -max_vx, max_vx)),
        "vy_mps": float(np.clip(vy, -max_vy, max_vy)),
        "vyaw_radps": float(np.clip(vyaw, -max_vyaw, max_vyaw)),
        "est_target_range_m": est_range_m,
        "est_target_bearing_deg": float(math.degrees(est_bearing_rad)),
    }


def decode_habitat_action(
    xy: np.ndarray,
    yaw: np.ndarray,
    target_geometry: np.ndarray,
    *,
    action_dt: float = 0.048,
    integration_dt: float = 0.025,
    scales: tuple[float, float, float] = (15.0, 10.0, 6.28),
    waypoint_dt: float = 0.1,
    standoff_m: float = 1.5,
) -> list[float]:
    """Decode predicted SE(2) trajectory into normalized [-1, 1]^3 Habitat EVT-Bench action.

    Compensates for RearrangeSim-v2 + BaseVelNonCylinderAction integrating velocity over a
    single ``1 / ctrl_freq`` (0.025 s) substep per ``env.step()`` (~0.048 s world_dt), and
    applies a ray-projected personal-space approach guard while preserving learned yaw.
    """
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


@dataclass(frozen=True)
class UWBMeasurement:
    """Robot-frame polar UWB reading: range (m), bearing (rad, +left), timestamp (s)."""

    range_m: float
    bearing_rad: float
    timestamp_s: float
    valid: bool = True


class TrackWAMv1Session:
    """Causal rolling-window inference wrapper for TrackWAM-v1.

    Maintains a 40-frame ring buffer and samples a 4-frame causal history at
    relative offsets ``[-1.5s, -1.0s, -0.5s, 0.0s]`` at every step.

    Modes:
        - ``"rgb"``: RGB-only tracking initialized from a single first-frame bounding box.
        - ``"uwb"``: RGB + optional polar UWB fusion initialized from the first-frame bounding box.
    """

    def __init__(
        self,
        model: TrackWAMv1Model,
        *,
        mode: Literal["rgb", "uwb"] = "rgb",
        noise_mode: Literal["random", "zero"] = "random",
        sampling_steps: int = 4,
    ) -> None:
        if mode not in ("rgb", "uwb"):
            raise ValueError(f"Unsupported mode {mode!r}; choose 'rgb' or 'uwb'")
        if noise_mode not in ("random", "zero"):
            raise ValueError(f"Unsupported noise_mode {noise_mode!r}; choose 'random' or 'zero'")
        self.model = model
        self.mode = mode
        self.noise_mode = noise_mode
        self.sampling_steps = sampling_steps
        self.device = next(model.parameters()).device
        self.reset()

    def reset(self) -> None:
        self._frame_feats: deque[torch.Tensor] = deque(maxlen=40)
        self._times: deque[float] = deque(maxlen=40)
        self._template_feat: torch.Tensor | None = None
        self._template_valid: bool = False
        self.step_count: int = 0

    def step(
        self,
        rgb: Image.Image,
        *,
        timestamp_s: float,
        initial_bbox: tuple[float, float, float, float] | list[float] | None = None,
        uwb: UWBMeasurement | None = None,
        action_dt: float = 0.048,
    ) -> dict[str, object]:
        """Run one causal inference step and return predicted SE(2) trajectory and command."""
        t = float(timestamp_s)
        if not math.isfinite(t) or (self._times and t <= self._times[-1]):
            raise ValueError("timestamp_s must be finite and strictly increasing")

        rgb_img = rgb.convert("RGB")
        need_tmpl_encode = False
        tmpl_img_t: torch.Tensor | None = None
        if self._template_feat is None:
            if initial_bbox is None:
                if self.mode != "uwb":
                    raise ValueError("RGB-only mode requires initial_bbox=[x1, y1, x2, y2] on the first frame")
                self._template_feat = torch.zeros(1, 256, self.model.config.visual_dim, device=self.device)
                self._template_valid = False
            else:
                x1, y1, x2, y2 = [float(v) for v in initial_bbox]
                if not (0.0 <= x1 < x2 <= rgb_img.width and 0.0 <= y1 < y2 <= rgb_img.height):
                    raise ValueError(
                        f"initial_bbox {[x1, y1, x2, y2]} out of bounds for image {rgb_img.size}"
                    )
                tmpl_img_t = preprocess_rgb(rgb_img.crop((x1, y1, x2, y2))).to(self.device)
                self._template_valid = True
                need_tmpl_encode = True
        elif initial_bbox is not None:
            raise ValueError("initial_bbox should only be passed on the first frame after reset()")

        cur_img_t = preprocess_rgb(rgb_img).to(self.device)

        if self.mode == "uwb" and uwb is not None and uwb.valid:
            age = t - float(uwb.timestamp_s)
            if not (0.0 <= age <= 0.5):
                raise ValueError(f"UWB reading is stale or future-dated: age={age:.3f}s (must be in [0, 0.5])")
            polar = torch.tensor([[float(uwb.range_m), float(uwb.bearing_rad)]], dtype=torch.float32, device=self.device)
            uwb_valid = torch.tensor([True], dtype=torch.bool, device=self.device)
            uwb_age_s = torch.tensor([age], dtype=torch.float32, device=self.device)
        else:
            polar = torch.zeros(1, 2, dtype=torch.float32, device=self.device)
            uwb_valid = torch.tensor([False], dtype=torch.bool, device=self.device)
            uwb_age_s = torch.zeros(1, dtype=torch.float32, device=self.device)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.monotonic()

        with torch.inference_mode():
            if need_tmpl_encode and tmpl_img_t is not None:
                both = self.model.encode(torch.stack([tmpl_img_t, cur_img_t], dim=0))
                self._template_feat = both[0:1]
                cur_feat = both[1]
            else:
                cur_feat = self.model.encode(cur_img_t[None])[0]

            self._frame_feats.append(cur_feat)
            self._times.append(t)

            times_np = np.asarray(self._times, dtype=np.float64)
            idx = np.clip(
                np.searchsorted(times_np, t + np.array([-1.5, -1.0, -0.5, 0.0]), side="right") - 1,
                0,
                len(times_np) - 1,
            )

            visual_window = torch.stack([self._frame_feats[int(i)] for i in idx], dim=0)[None]
            rel_times = torch.tensor(times_np[idx] - t, dtype=torch.float32, device=self.device)[None]
            template_valid = torch.tensor([self._template_valid], dtype=torch.bool, device=self.device)

            gen = torch.Generator(device=self.device).manual_seed(7 + self.step_count)
            noise = torch.randn((1, 7, 4), generator=gen, device=self.device, dtype=torch.float32)
            if self.noise_mode == "zero":
                noise.zero_()
            assert self._template_feat is not None
            pose_t, target_t = self.model.predict_from_features(
                visual=visual_window,
                tmpl_feat=self._template_feat,
                template_valid=template_valid,
                polar=polar,
                uwb_valid=uwb_valid,
                uwb_age_s=uwb_age_s,
                times=rel_times,
                noise=noise,
                steps=self.sampling_steps,
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_s = time.monotonic() - t0

        pose = pose_t[0].float().cpu().numpy()
        target = target_t[0].float().cpu().numpy()
        xy = pose[:, :2]
        yaw = np.arctan2(pose[:, 2], pose[:, 3])
        cmd = decode_velocity_command(xy, yaw, target)
        hab_action = decode_habitat_action(xy, yaw, target, action_dt=action_dt)

        self.step_count += 1
        return {
            "step": self.step_count - 1,
            "mode": self.mode,
            "xy": xy.tolist(),
            "yaw": yaw.tolist(),
            "target_geometry": target.tolist(),
            "command": cmd,
            "habitat_action": hab_action,
            "frame_times_s": times_np[idx].tolist(),
            "inference_ms": elapsed_s * 1000.0,
        }
