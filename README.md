<div align="center">

# TrackWAM: Learning Predictive Dynamics for Embodied Visual Tracking

[![arXiv](https://img.shields.io/badge/arXiv-2611.39292-b31b1b.svg)](https://arxiv.org/abs/2611.39292)
[![Project Page](https://img.shields.io/badge/Project-Website-0ea5e9.svg)](https://zeying-gong.github.io/TrackWAM-Web/)
[![Benchmark](https://img.shields.io/badge/%F0%9F%A4%97%20Benchmark-ForkTrack--Bench-f59e0b.svg)](https://huggingface.co/datasets/zgong313/ForkTrack-Bench)
[![Training Data](https://img.shields.io/badge/ModelScope-TrackData%20(837%20Scenes)-6366f1.svg)](https://www.modelscope.cn/datasets/a597836509/TrackData)
[![Weights HF](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-TrackWAM--v1-10b981.svg)](https://huggingface.co/zgong313/TrackWAM-v1-baseline)
[![Weights MS](https://img.shields.io/badge/ModelScope-TrackWAM--v1%20Mirror-8b5cf6.svg)](https://www.modelscope.cn/models/a597836509/TrackWAM-v1-baseline)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Zeying Gong**<sup>1</sup>, Heting Ying<sup>2</sup>, Peng Liu<sup>2</sup>, Yangyi Zhong<sup>1</sup>, Rong Li<sup>1</sup>, **Tiancheng Zhao**<sup>2,3†</sup>, **Junwei Liang**<sup>1,4†</sup>

<sup>1</sup>The Hong Kong University of Science and Technology (Guangzhou) &middot;
<sup>2</sup>[Om AI Research](https://om-ai-lab.github.io/) &middot;
<sup>3</sup>Binjiang Institute of Zhejiang University &middot;
<sup>4</sup>HKUST
<br>
<sub><sup>†</sup>Corresponding authors</sub>

</div>

<p align="center">
  <img src="assets/figures/teaser.webp" alt="TrackWAM Teaser: Modular Pipelines vs MLLM-Based Methods vs TrackWAM" width="94%">
</p>

> **TL;DR**: **TrackWAM** formulates embodied visual tracking as a lightweight **World-Action Model** that learns predictive target dynamics and generates smooth planar SE(2) trajectories directly from egocentric observations—avoiding the compounding drift of modular pipelines and the high latency of multi-billion-parameter MLLMs. We also introduce **ForkTrack-Bench**, a 3DGS-based benchmark spanning 912 photorealistic indoor scenes and 35,003 episodes across Single-Target (`STT`), Distracted (`DT`), and counterfactual Branched Future Tracking (`BFT`).

---

## 🔥 News & Release Roadmap

- **[2026-12]** Released **ForkTrack-Bench** (75 held-out scenes / 900 episodes on [Hugging Face](https://huggingface.co/datasets/zgong313/ForkTrack-Bench)), **TrackData** (837 training scenes / 34,103 episodes on [ModelScope](https://www.modelscope.cn/datasets/a597836509/TrackData)), and our out-of-the-box runnable **`TrackWAM-v1` Starter / Baseline Preview** inference code & weights ([🤗 HF](https://huggingface.co/zgong313/TrackWAM-v1-baseline) / [ModelScope](https://www.modelscope.cn/models/a597836509/TrackWAM-v1-baseline)).
- **[2026-11]** Preprint available on [arXiv:2611.39292](https://arxiv.org/abs/2611.39292) and real-robot comparison demos live on our [Project Page](https://zeying-gong.github.io/TrackWAM-Web/).

> **Pre-Acceptance Release Note**: This repository currently ships **`TrackWAM-v1` (Starter / Baseline Preview)**—a self-contained pure-PyTorch inference package and slimmed baseline checkpoint supporting both **RGB-only** and **RGB + optional UWB** tracking out of the box. `TrackWAM-v1` is an early baseline architecture released for immediate community experimentation (with optional UWB conditioning noticeably improving robustness). **The full SOTA paper architecture, training pipeline, and final paper checkpoints will be released upon paper acceptance.**

- [x] **ForkTrack-Bench** paper-frozen evaluation suites (`STT` / `DT` / `BFT`)
- [x] **TrackData** 837-scene training split
- [x] **TrackWAM-v1 (Starter / Baseline Preview)** standalone inference (`RGB-only` & `RGB+UWB`), custom video demo & slimmed weights
- [ ] **Full SOTA TrackWAM Paper Model, Training Pipeline & Checkpoints** *(to be released upon acceptance)*

---

## 🎥 TrackWAM-v1 Closed-Loop Rollout Demos

Closed-loop tracking rollouts executed with the publicly released **`TrackWAM-v1` baseline preview** (`zgong313/TrackWAM-v1-baseline`) across **EVT-Bench** and **ForkTrack-Bench** (`STT` / `DT` / `BFT`). For real-robot Unitree Go2 comparisons (walkway, crowded plaza, indoor corridors), please visit the [Project Page](https://zeying-gong.github.io/TrackWAM-Web/).

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/evt_stt_v1.gif" alt="TrackWAM-v1 on EVT-Bench STT" width="100%"><br>
      <b>EVT-Bench &middot; STT</b><br>
      <sub>Single-Target Tracking (Habitat, RGB + UWB)</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/forktrack_stt_v1.gif" alt="TrackWAM-v1 on ForkTrack-Bench STT" width="100%"><br>
      <b>ForkTrack-Bench &middot; STT</b><br>
      <sub>Single-Target Tracking (3DGS Isaac Sim, 1st + 3rd View)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/forktrack_dt_v1.gif" alt="TrackWAM-v1 on ForkTrack-Bench DT" width="100%"><br>
      <b>ForkTrack-Bench &middot; DT</b><br>
      <sub>Distracted Tracking with Multi-Pedestrian Clutter</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/forktrack_bft_v1.gif" alt="TrackWAM-v1 on ForkTrack-Bench BFT" width="100%"><br>
      <b>ForkTrack-Bench &middot; BFT</b><br>
      <sub>Branched Future Tracking (Shared Prefix &rarr; Diverging Futures)</sub>
    </td>
  </tr>
</table>

---

## 🧠 Method Overview

<p align="center">
  <img src="assets/figures/architecture.webp" alt="TrackWAM Overall Architecture" width="94%">
</p>

*Figure: Overall TrackWAM paper framework combining causal egocentric perception, target appearance & optional geometric conditioning, a predictive World Expert, and a rectified-flow Action Expert. The current pre-acceptance codebase exposes the lightweight `TrackWAM-v1` baseline inference graph (frozen pure-PyTorch DINOv2 ViT-S/14 &rarr; 3-layer Read-Write-Read Goal Adapter &rarr; 16-block Layerwise Rectified-Flow Action Expert).*

### Highlights
- **Predictive World-Action Modeling**: Unifies target-conditioned visual representation and continuous SE(2) trajectory generation (`0.7 s` horizon) via 4-step rectified-flow Euler integration.
- **Flexible Modality Conditioning**: Supports **RGB-only** tracking from a single first-frame bounding box as well as **RGB + optional polar UWB** (`[range_m, bearing_rad]`) fusion.
- **Zero-Friction Pure-PyTorch Inference**: Completely self-contained (`trackwam_v1/model.py`), requiring **no** `xFormers`, **no** `torch.hub` code downloads, and running identically across Python 3.9–3.12 (`~56 ms` on RTX 4090 / `~70 ms` on RTX 3090).
- **ForkTrack-Bench**: 912 photorealistic InteriorGS 3DGS scenes in Isaac Sim with factorized pedestrian appearances and paired counterfactual future branches (`STT` / `DT` / `BFT`).

---

## 📦 Model Zoo

| Model | Modalities | Status | Weights (Global / China Mirror) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`TrackWAM-v1`** *(Baseline Preview)* | RGB-only & RGB+UWB | ✅ Released | [🤗 Hugging Face](https://huggingface.co/zgong313/TrackWAM-v1-baseline) &middot; [ModelScope](https://www.modelscope.cn/models/a597836509/TrackWAM-v1-baseline) | Slimmed fp32 inference checkpoint (`1.32 GB`, 385 tensors, step 59,065) |
| **`TrackWAM`** *(Full Paper SOTA)* | RGB-only & RGB+UWB | ⏳ Pending | *Upon paper acceptance* | Full paper model, training code & final paper checkpoints |

---

## 🚀 Quickstart

### 1. Environment Setup

```bash
conda create -n trackwam python=3.10 -y
conda activate trackwam

git clone https://github.com/Zeying-Gong/TrackWAM.git
cd TrackWAM
pip install -r requirements.txt
```

### 2. Run Out-of-the-Box Inference Demo

On first run, `demo_infer.py` automatically downloads `trackwam_v1_baseline.pt` (`1.32 GB`) from Hugging Face (or use `--source modelscope` in mainland China) and the official Meta DINOv2 ViT-S/14 weights (`84 MB`):

```bash
# RGB-only tracking on the bundled indoor clip (default: --mode rgb)
python demo_infer.py --output outputs/demo_rgb.png

# RGB + optional UWB tracking on the bundled indoor clip
python demo_infer.py --mode uwb --output outputs/demo_uwb.png

# Mainland China mirror (ModelScope, requires `pip install modelscope`)
python demo_infer.py --source modelscope --output outputs/demo_rgb.png
```

Run on **your own MP4/MOV egocentric video** by passing a first-frame target bounding box `[x1 y1 x2 y2]`:

```bash
python demo_infer.py \
  --video /path/to/your_video.mp4 \
  --bbox 180 80 320 340 \
  --sample-hz 4.0 \
  --output outputs/my_video_preview.png
```

<p align="center">
  <img src="assets/demo_preview_uwb.png" alt="TrackWAM-v1 Side-by-Side RGB and BEV Trajectory Visualization" width="88%">
</p>

<details>
<summary>Offline / local weights options</summary>

```bash
python demo_infer.py \
  --mode uwb \
  --checkpoint /path/to/trackwam_v1_baseline.pt \
  --dinov2-weights /path/to/dinov2_vits14_pretrain.pth \
  --device cuda \
  --output outputs/demo_uwb.png
```

</details>

### 3. Python API

```python
from PIL import Image
from trackwam_v1 import TrackWAMv1Session, load_trackwam_v1, resolve_checkpoint
from trackwam_v1.session import UWBMeasurement

ckpt = resolve_checkpoint(source="hf")  # or source="modelscope"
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

## 📊 ForkTrack-Bench & TrackData

We host the **Evaluation Benchmark** and **Training Split** separately following standard practice:

| Split | Scenes | Episodes | Tasks | Host |
| :--- | :---: | :---: | :---: | :--- |
| **Evaluation Benchmark (`ForkTrack-Bench`)** | 75 held-out | 900 | `STT` / `DT` / `BFT` | [🤗 zgong313/ForkTrack-Bench](https://huggingface.co/datasets/zgong313/ForkTrack-Bench) |
| **Training Split (`TrackData`)** | 837 train | 34,103 | `STT` / `DT` / `BFT` | [ModelScope a597836509/TrackData](https://www.modelscope.cn/datasets/a597836509/TrackData) |

Download and inspect `ForkTrack-Bench` manifests and scene splits locally:

```bash
python benchmark/load_forktrack.py --local-dir ./data/ForkTrack-Bench
```

---

## 📂 Repository Layout

```text
TrackWAM/
├── trackwam_v1/
│   ├── __init__.py          # Public package exports
│   ├── model.py             # Self-contained PyTorch DINOv2 + TrackWAM-v1 policy
│   ├── session.py           # Causal rolling-window session & SE(2) velocity decoder
│   └── weights.py           # Hugging Face & ModelScope checkpoint resolver
├── benchmark/
│   └── load_forktrack.py    # ForkTrack-Bench downloader & split inspector
├── assets/
│   ├── figures/             # Paper teaser & architecture overview figures
│   ├── demos/               # TrackWAM-v1 closed-loop rollout GIFs (EVT & ForkTrack)
│   ├── sample_clip/         # 8-frame egocentric sample clip + clip.json
│   └── demo_preview_uwb.png # Sample RGB + BEV trajectory output
├── demo_infer.py            # Out-of-the-box clip & custom --video inference CLI
├── requirements.txt
└── LICENSE                  # Apache-2.0
```

---

## 🙏 Acknowledgements & Links

We thank the open-source communities behind [DINOv2](https://github.com/facebookresearch/dinov2), [NVIDIA Isaac Sim / Isaac Lab](https://developer.nvidia.com/isaac/sim), [InteriorGS](https://interiorgs.github.io/), and [EVT-Bench / TrackVLA](https://github.com/wsakobe/TrackVLA).

- **Om AI Lab (联汇科技)**: [Homepage & Blogs](https://om-ai-lab.github.io/) &middot; [GitHub (`om-ai-lab`)](https://github.com/om-ai-lab) &middot; [Hugging Face (`omlab`)](https://huggingface.co/omlab)
- **Project Page**: [https://zeying-gong.github.io/TrackWAM-Web/](https://zeying-gong.github.io/TrackWAM-Web/)

---

## 📝 Citation

If you find TrackWAM or ForkTrack-Bench useful for your research, please cite:

```bibtex
@article{gong2026trackwam,
  title   = {TrackWAM: Learning Predictive Dynamics for Embodied Visual Tracking},
  author  = {Gong, Zeying and Ying, Heting and Liu, Peng and Zhong, Yangyi
             and Li, Rong and Zhao, Tiancheng and Liang, Junwei},
  journal = {arXiv preprint arXiv:2611.39292},
  year    = {2026}
}
```
