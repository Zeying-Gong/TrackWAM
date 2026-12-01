<div align="center">

# TrackWAM: Learning Predictive Dynamics for Embodied Visual Tracking

[![arXiv](https://img.shields.io/badge/arXiv-2611.39292-b31b1b.svg)](https://arxiv.org/abs/2611.39292)
[![Project Page](https://img.shields.io/badge/Project-Website-0ea5e9.svg)](https://zeying-gong.github.io/TrackWAM-Web/)
[![Benchmark](https://img.shields.io/badge/%F0%9F%A4%97%20Benchmark-ForkTrack--Bench-f59e0b.svg)](https://huggingface.co/datasets/zgong313/ForkTrack-Bench)
[![Training Data](https://img.shields.io/badge/ModelScope-TrackData%20(837%20Scenes)-6366f1.svg)](https://www.modelscope.cn/datasets/a597836509/TrackData)
[![Baseline Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-TrackWAM--v1--baseline-10b981.svg)](https://huggingface.co/zgong313/TrackWAM-v1-baseline)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Zeying Gong**, Heting Ying, Peng Liu, Yangyi Zhong, Rong Li, **Tiancheng Zhao**<sup>†</sup>, **Junwei Liang**<sup>†</sup>

HKUST(GZ) &middot; Om AI Research &middot; Binjiang Institute of Zhejiang University &middot; HKUST

</div>

---

## Release Scope & Roadmap

> **Note on Pre-Acceptance Release (`TrackWAM-v1` Starter / Baseline Preview)**
> This repository currently provides **ForkTrack-Bench**, **TrackData** pointers, and our out-of-the-box runnable **`TrackWAM-v1` Baseline Preview** (pure-PyTorch inference code + slimmed baseline weights supporting both **RGB-only** and **optional UWB** modes).
>
> `TrackWAM-v1` is an early baseline architecture released so the community can immediately run causal SE(2) trajectory inference, visualize outputs, and build on our data & benchmark pipeline. Its architecture and performance differ from our latest paper SOTA model (in particular, `v1` achieves noticeably stronger tracking when optional UWB cues are provided alongside RGB). **The full SOTA paper architecture, training code, and final paper checkpoints will be released upon paper acceptance.**

- [x] **Evaluation Benchmark (`ForkTrack-Bench`)** — Paper-frozen `STT` / `DT` / `BFT` suites across 75 held-out scenes (900 episodes) on [Hugging Face](https://huggingface.co/datasets/zgong313/ForkTrack-Bench)
- [x] **Training Dataset (`TrackData`)** — 837 InteriorGS 3DGS training scenes (34,103 episodes) on [ModelScope](https://www.modelscope.cn/datasets/a597836509/TrackData)
- [x] **Starter Baseline Code & Weights (`TrackWAM-v1`)** — Standalone inference (`RGB-only` & `RGB+UWB`), streaming velocity decoder, sample clip & visualization demo ([HF Weights](https://huggingface.co/zgong313/TrackWAM-v1-baseline))
- [ ] **Full SOTA TrackWAM Paper Model, Training Pipeline & Checkpoints** — To be released upon paper acceptance

---

## Demo Preview

Running `demo_infer.py` on the bundled egocentric indoor clip produces a 7-step planar SE(2) trajectory (`0.7 s` horizon), predicted target polar geometry, decoded robot velocity commands `(vx, vy, vyaw)`, and a side-by-side RGB + Bird's-Eye-View visualization:

<p align="center">
  <img src="assets/demo_preview_uwb.png" alt="TrackWAM-v1 RGB+UWB Inference Preview" width="88%">
</p>

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/Zeying-Gong/TrackWAM.git
cd TrackWAM
pip install -r requirements.txt
```

### 2. Run Out-of-the-Box Inference Demo

The demo automatically downloads the slimmed baseline checkpoint (`trackwam_v1_baseline.pt`, ~1.32 GB) from [Hugging Face](https://huggingface.co/zgong313/TrackWAM-v1-baseline) and the frozen Meta DINOv2 ViT-S/14 visual encoder via `torch.hub`.

**RGB-only mode** (initialized from a single first-frame target bounding box):
```bash
python demo_infer.py --mode rgb --output outputs/demo_rgb.png
```

**RGB + optional UWB mode** (fuses egocentric RGB history, first-frame target crop, and robot-frame polar UWB `[range_m, bearing_rad]`):
```bash
python demo_infer.py --mode uwb --output outputs/demo_uwb.png
```

<details>
<summary>Offline / custom checkpoint options</summary>

```bash
python demo_infer.py \
  --mode uwb \
  --checkpoint /path/to/trackwam_v1_baseline.pt \
  --dinov2-repo /path/to/local/dinov2 \
  --dinov2-weights /path/to/dinov2_vits14_pretrain.pth \
  --device cuda \
  --output outputs/demo_uwb.png
```

</details>

---

## Python API

```python
from PIL import Image
from trackwam_v1 import TrackWAMv1Session, load_trackwam_v1, resolve_checkpoint
from trackwam_v1.session import UWBMeasurement

ckpt = resolve_checkpoint()  # auto-downloads zgong313/TrackWAM-v1-baseline
model = load_trackwam_v1(ckpt, device="cuda")

# Choose mode="rgb" (RGB-only) or mode="uwb" (RGB + optional UWB)
session = TrackWAMv1Session(model, mode="uwb")

# Step 0: pass first-frame RGB + initial target bounding box [x1, y1, x2, y2]
out0 = session.step(
    Image.open("assets/sample_clip/frame_00.jpg"),
    timestamp_s=0.0,
    initial_bbox=[133, 106, 188, 273],
    uwb=UWBMeasurement(range_m=2.39, bearing_rad=0.13, timestamp_s=0.0),
)
print(out0["command"])  # {'vx_mps': ..., 'vy_mps': ..., 'vyaw_radps': ..., ...}

# Subsequent steps: initial_bbox=None (first-frame appearance template is cached)
out1 = session.step(
    Image.open("assets/sample_clip/frame_01.jpg"),
    timestamp_s=0.24,
    uwb=UWBMeasurement(range_m=1.61, bearing_rad=0.02, timestamp_s=0.24),
)
```

---

## TrackWAM-v1 Architecture Summary

| Component | Specification |
| :--- | :--- |
| Visual Encoder | Frozen Meta DINOv2 ViT-S/14 (`224×224 → 256×384` patch tokens) |
| Causal Observation Window | 4 frames sampled at relative offsets `[-1.5s, -1.0s, -0.5s, 0.0s]` |
| Goal Conditioning | First-frame target crop (`4×4` pooled tokens) + optional robot-frame polar UWB `[r, sin θ, cos θ, age, valid]` |
| Cross-Modal Adapter | 3-layer Read-Write-Read fusion (`64` learned MetaQuery tokens, `384 → 2560` across 16 slots) |
| Action Expert | 16-block alternating Cross/Self-Attention DiT (`d=1024`, 32 heads, QK-Norm, gated AdaLN-Zero) |
| Sampling & Output | 4-step Rectified-Flow Euler integration → `7×4` planar SE(2) waypoints `[x, y, sin yaw, cos yaw]` (`0.7s` horizon) + `[log r, cos θ, sin θ]` target geometry head |
| Inference Latency | ~56 ms (~18 Hz) on a single RTX 4090 (fp32) |

---

## ForkTrack-Bench & TrackData

We release the **Evaluation Benchmark** and **Training Split** separately following standard practice:

| Split | Scenes | Episodes | Host |
| :--- | :---: | :---: | :--- |
| **Evaluation Benchmark (`ForkTrack-Bench`)** | 75 held-out | 900 (`STT` / `DT` / `BFT`) | [🤗 zgong313/ForkTrack-Bench](https://huggingface.co/datasets/zgong313/ForkTrack-Bench) |
| **Training Split (`TrackData`)** | 837 train | 34,103 | [ModelScope a597836509/TrackData](https://www.modelscope.cn/datasets/a597836509/TrackData) |

Download and inspect `ForkTrack-Bench` manifests and scene splits locally:

```bash
python benchmark/load_forktrack.py --local-dir ./data/ForkTrack-Bench
```

---

## Repository Layout

```text
TrackWAM/
├── trackwam_v1/
│   ├── __init__.py          # Public package exports
│   ├── model.py             # Self-contained PyTorch TrackWAM-v1 architecture
│   ├── session.py           # Causal rolling-window session & velocity decoder
│   └── weights.py           # Hugging Face Hub checkpoint resolver
├── benchmark/
│   └── load_forktrack.py    # ForkTrack-Bench downloader & split inspector
├── assets/
│   ├── sample_clip/         # 8-frame egocentric sample clip + clip.json
│   └── demo_preview_uwb.png # Sample visualization output
├── demo_infer.py            # Out-of-the-box RGB / RGB+UWB inference demo
├── requirements.txt
└── LICENSE                  # Apache-2.0
```

---

## Citation

If you find TrackWAM or ForkTrack-Bench useful in your research, please cite:

```bibtex
@article{gong2026trackwam,
  title   = {TrackWAM: Learning Predictive Dynamics for Embodied Visual Tracking},
  author  = {Gong, Zeying and Ying, Heting and Liu, Peng and Zhong, Yangyi
             and Li, Rong and Zhao, Tiancheng and Liang, Junwei},
  journal = {arXiv preprint arXiv:2611.39292},
  year    = {2026}
}
```
