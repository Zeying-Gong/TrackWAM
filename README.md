<div align="center">

# TrackWAM: Learning Predictive Dynamics for Embodied Visual Tracking

[![arXiv](https://img.shields.io/badge/arXiv-2611.39292-b31b1b.svg)](https://arxiv.org/abs/2611.39292)
[![Project Page](https://img.shields.io/badge/Project-Website-0ea5e9.svg)](https://zeying-gong.github.io/TrackWAM-Web/)
[![Dataset](https://img.shields.io/badge/Dataset-ForkTrack--Bench-f59e0b.svg?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/zgong313/ForkTrack-Bench)
[![Om AI Research](https://img.shields.io/badge/Om%20AI-Research-7c3aed.svg)](https://om-ai-lab.github.io/)
[![License](https://img.shields.io/badge/License-Apache--2.0-10b981.svg)](LICENSE)

**English** | [简体中文](README_zh.md)

Zeying Gong<sup>1</sup>, Heting Ying<sup>2</sup>, Peng Liu<sup>2</sup>, Yangyi Zhong<sup>1</sup>, Rong Li<sup>1</sup>, Tiancheng Zhao<sup>2,3†</sup>, Junwei Liang<sup>1,4†</sup>

<sup>1</sup>The Hong Kong University of Science and Technology (Guangzhou) &middot;
<sup>2</sup>Om AI Research
<br>
<sup>3</sup>Binjiang Institute of Zhejiang University &middot;
<sup>4</sup>HKUST
<br>
<sub><sup>†</sup>Corresponding authors</sub>

</div>

<p align="center">
  <img src="assets/figures/teaser.webp" alt="TrackWAM Teaser: Modular Pipelines vs MLLM-Based Methods vs TrackWAM" width="94%">
</p>

> **TL;DR**: **TrackWAM** formulates embodied visual tracking as a lightweight **World-Action Model** that learns predictive target dynamics and generates smooth planar SE(2) trajectories directly from egocentric observations—avoiding the compounding drift of modular pipelines and the high latency of multi-billion-parameter MLLMs. We also introduce **ForkTrack-Bench**, a 3DGS-based benchmark spanning 912 photorealistic 3DGS scenes and 35,003 episodes across Single-Target (`STT`), Distracted (`DT`), and counterfactual Branched Future Tracking (`BFT`).

---

## 🔥 News & Release Roadmap

- **[2026-12]** Released **ForkTrack-Bench** ([Hugging Face](https://huggingface.co/datasets/zgong313/ForkTrack-Bench)), **TrackData** ([ModelScope](https://www.modelscope.cn/datasets/a597836509/TrackData)), and **`TrackWAM-v1`** inference code & weights ([Hugging Face](https://huggingface.co/zgong313/TrackWAM-v1-baseline) / [ModelScope](https://www.modelscope.cn/models/a597836509/TrackWAM-v1-baseline)).
- **[2026-11]** Preprint available on [arXiv:2611.39292](https://arxiv.org/abs/2611.39292) and real-robot demos live on our [Project Page](https://zeying-gong.github.io/TrackWAM-Web/).

> **Note**: This repo currently ships **`TrackWAM-v1`** (a standalone PyTorch baseline supporting RGB-only and RGB + optional UWB inference; UWB improves robustness). Full training code and paper checkpoints are **coming soon**.

- [x] **ForkTrack-Bench** evaluation suites (`STT` / `DT` / `BFT`)
- [x] **TrackData** 837-scene training split
- [x] **TrackWAM-v1** inference code & weights (`RGB-only` & `RGB+UWB`)
- [x] **EVT-Bench (Habitat)** closed-loop evaluation harness (`benchmark/eval_evt_bench.py`)
- [x] **ForkTrack-Bench (Isaac Sim 4.5)** closed-loop evaluation harness (`benchmark/eval_forktrack_bench.py`)
- [ ] **Full TrackWAM** model, training code & checkpoints *(coming soon)*

---

## 🎥 TrackWAM-v1 Closed-Loop Rollout Demos

Closed-loop tracking rollouts executed with **`TrackWAM-v1`** (`zgong313/TrackWAM-v1-baseline`) across **EVT-Bench** and **ForkTrack-Bench** (`STT` / `DT` / `BFT`). For real-robot Unitree Go2 comparisons, please visit the [Project Page](https://zeying-gong.github.io/TrackWAM-Web/).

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

*Figure: Overview of the TrackWAM World-Action framework.*

---

## 📦 Model Zoo

| Model | Modalities | Status | Weights |
| :--- | :---: | :---: | :---: |
| **`TrackWAM-v1`** | RGB-only & RGB+UWB | ✅ Released | [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-TrackWAM--v1-f59e0b.svg?logo=huggingface&logoColor=white)](https://huggingface.co/zgong313/TrackWAM-v1-baseline) [![ModelScope](https://img.shields.io/badge/ModelScope-TrackWAM--v1-624aff.svg?logo=modelscope&logoColor=white)](https://www.modelscope.cn/models/a597836509/TrackWAM-v1-baseline) |
| **`TrackWAM`** *(Full)* | RGB-only & RGB+UWB | ⏳ Coming Soon | — |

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

### 2. Prepare Benchmark & 3DGS Scenes (`ForkTrack-Bench`)

To evaluate on **ForkTrack-Bench**, download the evaluation manifests, scene splits, and episode configs (`~188 MB`):

```bash
# Option 1 (fastest): git clone the benchmark repository and verify all 900 frozen episodes (STT / DT / BFT)
git clone https://huggingface.co/datasets/zgong313/ForkTrack-Bench ./data/ForkTrack-Bench
python benchmark/load_forktrack.py --local-dir ./data/ForkTrack-Bench --inspect-only
for s in stt dt bft; do (cd ./data/ForkTrack-Bench/benchmark/$s && python verify.py); done

# Option 2: download via Hugging Face Hub (supports --suites stt / dt / bft for a single suite)
python benchmark/load_forktrack.py --local-dir ./data/ForkTrack-Bench --suites stt dt bft

# Optional: download the 837-scene TrackData training split from ModelScope
pip install modelscope
modelscope download --dataset a597836509/TrackData --local-dir ./data/TrackData
```

Because `ForkTrack-Bench` does not re-host the underlying 3DGS scene files, closed-loop evaluation in Isaac Sim additionally requires the **InteriorGS** 3DGS (`USDZ`) scenes and collision meshes. Please follow the setup instructions in **[InteriorGS](https://github.com/manycore-research/InteriorGS)** and **[SAGE-3D](https://github.com/Galery23/SAGE-3D)** ([`spatialverse/SAGE-3D_InteriorGS_usdz`](https://huggingface.co/datasets/spatialverse/SAGE-3D_InteriorGS_usdz) &middot; [`spatialverse/SAGE-3D_Collision_Mesh`](https://huggingface.co/datasets/spatialverse/SAGE-3D_Collision_Mesh)).

> *Tip*: Once the 3DGS scenes and Isaac Sim 4.5 character/robot USD assets are prepared, run closed-loop `STT` / `DT` / `BFT` evaluation directly via `benchmark/eval_forktrack_bench.py` (Step 6). For a quick offline check without setting up Isaac Sim, skip straight to Step 3 using the bundled sample clip (`assets/sample_clip/`) or your own video.

### 3. Run Standalone Inference Demo

On first run, `demo_infer.py` automatically downloads `trackwam_v1_baseline.pt` (`1.32 GB`) from Hugging Face (or use `--source modelscope`) and the official Meta DINOv2 ViT-S/14 weights (`84 MB`):

```bash
# RGB-only tracking on the bundled indoor clip (default: --mode rgb)
python demo_infer.py --output outputs/demo_rgb.png

# RGB + optional UWB tracking on the bundled indoor clip
python demo_infer.py --mode uwb --output outputs/demo_uwb.png

# ModelScope mirror (requires `pip install modelscope`)
python demo_infer.py --source modelscope --output outputs/demo_rgb.png
```

Run on **your own MP4/MOV egocentric video** (requires `ffmpeg` or `opencv-python`) by passing a first-frame target bounding box `[x1 y1 x2 y2]`:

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

### 4. Python API & HTTP Policy Server

For closed-loop integration across processes or containers (e.g. Isaac Sim, Habitat, or ROS2), launch the lightweight HTTP server (`GET /health`, `POST /reset`, `POST /act`):

```bash
python serve_policy.py --host 127.0.0.1 --port 8765 --mode rgb
```

Or call `TrackWAMv1Session` directly in Python:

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

### 5. Closed-Loop Evaluation on EVT-Bench (Habitat)

Set up the **EVT-Bench** environment and datasets (`STT` / `DT` / `AT`, MP3D + HM3D scenes, and humanoid assets) following **[TrackVLA / EVT-Bench](https://github.com/wsakobe/TrackVLA)**, then run `benchmark/eval_evt_bench.py`.

**Option A — Two-environment HTTP mode (recommended when Habitat runs in Python 3.9 and TrackWAM runs in Python 3.10+):**

```bash
# Terminal 1 (trackwam env): start the dynamically micro-batched TrackWAM-v1 policy server
python serve_policy.py --host 127.0.0.1 --port 8765 --mode rgb

# Terminal 2 (evt_bench / habitat env): full 1,405-episode STT evaluation (or --mode uwb)
python benchmark/eval_evt_bench.py \
  --evt-root /path/to/TrackVLA \
  --policy-url http://127.0.0.1:8765 \
  --task stt \
  --mode rgb \
  --save-path outputs/evt_stt_rgb

# Multi-worker parallel full 1,405-episode evaluation against one serve_policy.py instance
# (remainder episodes are distributed evenly across shards by default so 0 episodes are dropped)
for sid in $(seq 0 9); do
  python benchmark/eval_evt_bench.py \
    --evt-root /path/to/TrackVLA \
    --policy-url http://127.0.0.1:8765 \
    --task stt --split-num 10 --split-id "$sid" \
    --mode rgb --save-path "outputs/evt_stt_rgb/shard_${sid}" &
done
wait
```

**Option B — Single-environment direct PyTorch mode (vision-only primary, optional UWB & single-shard runs):**

```bash
# Full STT validation split (1,405 episodes, vision-only default: --mode rgb; add --source modelscope in Mainland China)
python benchmark/eval_evt_bench.py \
  --evt-root /path/to/TrackVLA \
  --task stt \
  --mode rgb \
  --save-path outputs/evt_stt_rgb

# Optional UWB modality (1,405 episodes, RGB + simulated polar UWB)
python benchmark/eval_evt_bench.py \
  --evt-root /path/to/TrackVLA \
  --task stt \
  --mode uwb \
  --save-path outputs/evt_stt_uwb

# Single shard test (e.g., shard 0 of 30 -> 47 eps; add --drop-remainder-splits for upstream TrackVLA's 46-ep truncation)
python benchmark/eval_evt_bench.py \
  --evt-root /path/to/TrackVLA \
  --task stt \
  --split-num 30 --split-id 0 \
  --mode rgb \
  --save-path outputs/evt_stt_shard0_rgb
```

**Reference `TrackWAM-v1` (`zgong313/TrackWAM-v1-baseline`) results on EVT-Bench STT** *(via `benchmark/eval_evt_bench.py`; Paper Table 2 reports the full 32-frame `TrackWAM` model)*:

| Split | Modality (`--mode`) | SR (%) &uarr; | TR (%) &uarr; | CR (%) &darr; |
| :--- | :---: | :---: | :---: | :---: |
| **EVT-Bench STT Full Val (`1,405` episodes)** | `rgb` (RGB-only) | **77.86** | **76.96** | **6.76** |
| **EVT-Bench STT Full Val (`1,405` episodes)** | `uwb` (RGB + UWB) | **91.46** | **84.70** | **3.70** |
| **EVT-Bench STT Shard 0 (`--split-num 30 --split-id 0`, `47` eps)** | `rgb` (RGB-only) | **89.36** | **88.49** | **4.26** |
| **EVT-Bench STT Shard 0 (`--split-num 30 --split-id 0`, `47` eps)** | `uwb` (RGB + UWB) | **100.00** | **93.04** | **0.00** |

> **Built-in EVT-Bench runtime alignments**: `benchmark/eval_evt_bench.py` automatically applies all required Habitat simulation alignments out of the box—no manual edits to upstream `TrackVLA` are needed:
> 1. **Habitat SE(2) single-substep velocity scaling & world clock**: Uses `decode_habitat_action()` (`action_dt / 0.025 = 1.92x` compensation for `RearrangeSim-v2` + `BaseVelNonCylinderAction` single-substep integration at `world_dt = 0.048 s`, ~20.83 Hz) and `sim.get_world_time()` for causal history sampling (unlike `decode_velocity_command()`, which is clamped for real-robot Unitree Go2 control).
> 2. **MP3D semantic `.ply` orientation fix**: Automatically applies `benchmark/assets/mp3d_semantic_ply_v1.scene_dataset_config.json` (`semantic_up=[0,1,0], semantic_front=[0,0,-1]`) on MP3D episodes so Habitat-Sim does not double-rotate semantic ceiling meshes across the camera (eliminating false zero-bbox initializations and mid-episode semantic drops).
> 3. **Per-episode avatar, skeleton & camera alignment**: Re-binds each episode's humanoid URDF, SMPL-X controller, and `semantic_id` after `sim.reset()`, enforces square `384x384` (`90°` FOV) Spot jaw sensors, and non-destructively strips arm visual meshes if standard Habitat `hab_spot_arm` assets are installed.


### 6. Closed-Loop Evaluation on ForkTrack-Bench (Isaac Sim 4.5)

`benchmark/eval_forktrack_bench.py` runs official 20 Hz closed-loop rollouts across **`STT`**, **`DT`**, and **`BFT`** (`300` episodes per suite) in NVIDIA Isaac Sim 4.5 (set up following **[SAGE-3D](https://github.com/Galery23/SAGE-3D)**). It supports both **Docker-host mode** (`--isaac-docker-image`, when `/isaac-sim` is not installed on the host) and **native container mode** (when executed directly inside an Isaac Sim 4.5 container).

```bash
# Evaluate STT, DT, or BFT (or --suite all); auto-launches serve_policy.py in deterministic --noise-mode zero
# (Pass --source modelscope in Mainland China, or --policy-url http://127.0.0.1:8765 to reuse an existing server)
python benchmark/eval_forktrack_bench.py \
  --suite stt \
  --forktrack-dir ./data/ForkTrack-Bench \
  --sage3d-dir /path/to/SAGE-3D_Official \
  --assets-dir /path/to/sage3d_assets \
  --isaac-docker-image nvcr.io/nvidia/isaac-sim:4.5.0 \
  --sim-gpu-id 0 \
  --save-path outputs/forktrack_stt

# Evaluate Distracted Tracking (DT, 300 episodes) and Branched Future Tracking (BFT, 300 episodes)
python benchmark/eval_forktrack_bench.py \
  --suite dt \
  --forktrack-dir ./data/ForkTrack-Bench \
  --sage3d-dir /path/to/SAGE-3D_Official \
  --assets-dir /path/to/sage3d_assets \
  --isaac-docker-image nvcr.io/nvidia/isaac-sim:4.5.0 \
  --sim-gpu-id 0 \
  --save-path outputs/forktrack_dt

python benchmark/eval_forktrack_bench.py \
  --suite bft \
  --forktrack-dir ./data/ForkTrack-Bench \
  --sage3d-dir /path/to/SAGE-3D_Official \
  --assets-dir /path/to/sage3d_assets \
  --isaac-docker-image nvcr.io/nvidia/isaac-sim:4.5.0 \
  --sim-gpu-id 0 \
  --save-path outputs/forktrack_bft

# Multi-GPU parallel sharding (e.g. 4 shards across GPUs 0..3; add --save-video to encode 1280x544 dual-view MP4s)
# Remainder episodes/groups are distributed evenly by default (0 dropped episodes), and BFT keeps every
# branching cohort (group_id: branch0 -> branch1 -> branch2) on the same shard for shared-prefix verification.
for sid in 0 1 2 3; do
  python benchmark/eval_forktrack_bench.py \
    --suite bft --split-num 4 --split-id "$sid" \
    --forktrack-dir ./data/ForkTrack-Bench \
    --sage3d-dir /path/to/SAGE-3D_Official \
    --assets-dir /path/to/sage3d_assets \
  --isaac-docker-image nvcr.io/nvidia/isaac-sim:4.5.0 \
    --sim-gpu-id "$sid" --model-gpu-id "$sid" \
    --save-path outputs/forktrack_bft &
done
wait
python benchmark/eval_forktrack_bench.py --suite bft --save-path outputs/forktrack_bft --summarize-only
```

---

## 📊 ForkTrack-Bench & TrackData

We host the **Evaluation Benchmark** and **Training Split** separately following standard practice:

| Split | Scenes | Episodes | Tasks | Host |
| :--- | :---: | :---: | :---: | :---: |
| **Evaluation Benchmark (`ForkTrack-Bench`)** | 75 held-out | 900 | `STT` / `DT` / `BFT` | [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-ForkTrack--Bench-f59e0b.svg?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/zgong313/ForkTrack-Bench) |
| **Training Split (`TrackData`)** | 837 train | 34,103 | `STT` / `DT` / `BFT` | [![ModelScope](https://img.shields.io/badge/ModelScope-TrackData-624aff.svg?logo=modelscope&logoColor=white)](https://www.modelscope.cn/datasets/a597836509/TrackData) |

---

## 📂 Repository Layout

```text
TrackWAM/
├── trackwam_v1/
│   ├── __init__.py          # Public package exports
│   ├── model.py             # Self-contained PyTorch DINOv2 + TrackWAM-v1 policy
│   ├── session.py           # Causal rolling-window session, real-robot & Habitat SE(2) decoders
│   └── weights.py           # Hugging Face & ModelScope checkpoint resolver
├── benchmark/
│   ├── assets/                  # MP3D semantic PLY orientation config for Habitat EVT-Bench
│   ├── forktrack/               # Self-contained Isaac Sim 4.5 runner, scorer & BFT shared-prefix auditor
│   ├── eval_evt_bench.py        # Official closed-loop EVT-Bench (Habitat) evaluator
│   ├── eval_forktrack_bench.py  # Official closed-loop ForkTrack-Bench (Isaac Sim 4.5) evaluator
│   └── load_forktrack.py        # ForkTrack-Bench downloader & split inspector
├── assets/
│   ├── figures/             # Paper teaser & architecture overview figures
│   ├── demos/               # TrackWAM-v1 closed-loop rollout GIFs (EVT & ForkTrack)
│   ├── sample_clip/         # 8-frame egocentric sample clip + clip.json
│   └── demo_preview_uwb.png # Sample RGB + BEV trajectory output
├── demo_infer.py            # Out-of-the-box clip & custom --video inference CLI
├── serve_policy.py          # Lightweight HTTP policy server (/health, /reset, /act)
├── requirements.txt
├── README_zh.md             # Chinese documentation
└── LICENSE                  # Apache-2.0
```

---

## 🙏 Acknowledgements & Links

We thank the open-source communities behind [DINOv2](https://github.com/facebookresearch/dinov2), [NVIDIA Isaac Sim / Isaac Lab](https://developer.nvidia.com/isaac/sim), [InteriorGS](https://github.com/manycore-research/InteriorGS), [SAGE-3D](https://github.com/Galery23/SAGE-3D), and [EVT-Bench / TrackVLA](https://github.com/wsakobe/TrackVLA).

- **Om AI Lab**: [Homepage](https://om-ai-lab.github.io/) &middot; [GitHub](https://github.com/om-ai-lab) &middot; [Hugging Face](https://huggingface.co/omlab)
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
