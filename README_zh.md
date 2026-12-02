<div align="center">

# TrackWAM: Learning Predictive Dynamics for Embodied Visual Tracking

[![arXiv](https://img.shields.io/badge/arXiv-2611.39292-b31b1b.svg)](https://arxiv.org/abs/2611.39292)
[![Project Page](https://img.shields.io/badge/Project-Website-0ea5e9.svg)](https://zeying-gong.github.io/TrackWAM-Web/)
[![Dataset](https://img.shields.io/badge/Dataset-ForkTrack--Bench-f59e0b.svg?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/zgong313/ForkTrack-Bench)
[![Om AI Research](https://img.shields.io/badge/Om%20AI-Research-7c3aed.svg)](https://om-ai-lab.github.io/)
[![License](https://img.shields.io/badge/License-Apache--2.0-10b981.svg)](LICENSE)

[English](README.md) | **简体中文**

Zeying Gong<sup>1</sup>, Heting Ying<sup>2</sup>, Peng Liu<sup>2</sup>, Yangyi Zhong<sup>1</sup>, Rong Li<sup>1</sup>, Tiancheng Zhao<sup>2,3†</sup>, Junwei Liang<sup>1,4†</sup>

<sup>1</sup>香港科技大学（广州） &middot;
<sup>2</sup>Om AI Research
<br>
<sup>3</sup>浙江大学滨江研究院 &middot;
<sup>4</sup>香港科技大学
<br>
<sub><sup>†</sup>通讯作者</sub>

</div>

<p align="center">
  <img src="assets/figures/teaser.webp" alt="TrackWAM Teaser: Modular Pipelines vs MLLM-Based Methods vs TrackWAM" width="94%">
</p>

> **核心简介**：**TrackWAM** 将具身视觉目标跟踪建模为轻量级 **World-Action Model（世界-动作模型）**，直接从第一视角观测学习目标预测动力学并生成平滑的平面 SE(2) 轨迹——既避免传统模块化流水线的级联误差漂移，又摆脱数十亿参数多模态大模型（MLLM）的高推理延迟。同时，我们发布基于 3DGS 的评测与训练基准 **ForkTrack-Bench**，涵盖 912 个高保真室内场景、35,003 条轨迹，覆盖单目标跟踪（`STT`）、干扰行人跟踪（`DT`）与反事实分叉未来跟踪（`BFT`）。

---

## 🔥 最新动态与开源路线图

- **[2026-12]** 开源 **ForkTrack-Bench** 评测集（[Hugging Face](https://huggingface.co/datasets/zgong313/ForkTrack-Bench)）、**TrackData** 训练集（[ModelScope](https://www.modelscope.cn/datasets/a597836509/TrackData)），以及开箱即用的 **`TrackWAM-v1`** 推理代码与权重（[Hugging Face](https://huggingface.co/zgong313/TrackWAM-v1-baseline) / [ModelScope](https://www.modelscope.cn/models/a597836509/TrackWAM-v1-baseline)）。
- **[2026-11]** 论文预印本上线 [arXiv:2611.39292](https://arxiv.org/abs/2611.39292)，真机对比视频发布于[项目主页](https://zeying-gong.github.io/TrackWAM-Web/)。

> **说明**：本仓库当前提供 **`TrackWAM-v1`**（独立纯 PyTorch 基线版本，支持纯 RGB 以及 RGB + 可选 UWB 推理；接入 UWB 可进一步提升稳定性）。完整训练代码与完整论文模型权重 **即将开源（Coming Soon）**。

- [x] **ForkTrack-Bench** 评测集（`STT` / `DT` / `BFT`）
- [x] **TrackData** 837 场景训练集
- [x] **TrackWAM-v1** 推理代码与权重（`RGB-only` & `RGB+UWB`）
- [ ] **完整版 TrackWAM** 模型、训练代码与权重 *（Coming Soon）*

---

## 🎥 TrackWAM-v1 闭环跟踪演示

以下为公开版 **`TrackWAM-v1`**（`zgong313/TrackWAM-v1-baseline`）在 **EVT-Bench** 与 **ForkTrack-Bench**（`STT` / `DT` / `BFT`）上的真实闭环运行效果。更多 Unitree Go2 真机对比演示请访问[项目主页](https://zeying-gong.github.io/TrackWAM-Web/)。

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/evt_stt_v1.gif" alt="TrackWAM-v1 on EVT-Bench STT" width="100%"><br>
      <b>EVT-Bench &middot; STT</b><br>
      <sub>单目标跟踪（Habitat，RGB + UWB）</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/forktrack_stt_v1.gif" alt="TrackWAM-v1 on ForkTrack-Bench STT" width="100%"><br>
      <b>ForkTrack-Bench &middot; STT</b><br>
      <sub>单目标跟踪（3DGS Isaac Sim，第一 + 第三视角）</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demos/forktrack_dt_v1.gif" alt="TrackWAM-v1 on ForkTrack-Bench DT" width="100%"><br>
      <b>ForkTrack-Bench &middot; DT</b><br>
      <sub>多行人高密度干扰跟踪</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demos/forktrack_bft_v1.gif" alt="TrackWAM-v1 on ForkTrack-Bench BFT" width="100%"><br>
      <b>ForkTrack-Bench &middot; BFT</b><br>
      <sub>分叉未来跟踪（相同前缀 &rarr; 左右反事实分支）</sub>
    </td>
  </tr>
</table>

---

## 🧠 方法框架

<p align="center">
  <img src="assets/figures/architecture.webp" alt="TrackWAM Overall Architecture" width="94%">
</p>

*图：TrackWAM 世界-动作（World-Action）整体框架示意图。*

---

## 📦 模型库（Model Zoo）

| 模型 | 支持模态 | 状态 | 权重下载 |
| :--- | :---: | :---: | :---: |
| **`TrackWAM-v1`** | RGB-only & RGB+UWB | ✅ 已发布 | [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-TrackWAM--v1-f59e0b.svg?logo=huggingface&logoColor=white)](https://huggingface.co/zgong313/TrackWAM-v1-baseline) [![ModelScope](https://img.shields.io/badge/ModelScope-TrackWAM--v1-624aff.svg?logo=modelscope&logoColor=white)](https://www.modelscope.cn/models/a597836509/TrackWAM-v1-baseline) |
| **`TrackWAM`** *（完整版）* | RGB-only & RGB+UWB | ⏳ Coming Soon | — |

---

## 🚀 快速开始

### 1. 环境配置

```bash
conda create -n trackwam python=3.10 -y
conda activate trackwam

git clone https://github.com/Zeying-Gong/TrackWAM.git
cd TrackWAM
pip install -r requirements.txt
```

### 2. 准备评测集与 3DGS 场景（`ForkTrack-Bench`）

如需在 **ForkTrack-Bench** 上进行闭环评测，请下载评测集清单、场景划分与任务配置（约 `188 MB`）：

```bash
# 方式 1（推荐，最快）：直接 git clone 评测集仓库
git clone https://huggingface.co/datasets/zgong313/ForkTrack-Bench ./data/ForkTrack-Bench
python benchmark/load_forktrack.py --local-dir ./data/ForkTrack-Bench --inspect-only

# 方式 2：通过 Hugging Face Hub 按子集下载（支持 --suites stt / dt / bft）
python benchmark/load_forktrack.py --local-dir ./data/ForkTrack-Bench --suites stt
```

由于 `ForkTrack-Bench` 不重复托管底层 3DGS 场景资产，在 Isaac Sim 中运行闭环仿真还需要配套的 **InteriorGS** 3DGS（`USDZ`）场景与碰撞网格文件。请参考 **[InteriorGS](https://github.com/manycore-research/InteriorGS)** 与 **[SAGE-3D](https://github.com/Galery23/SAGE-3D)** 官方仓库完成场景获取与仿真环境配置（[`spatialverse/SAGE-3D_InteriorGS_usdz`](https://huggingface.co/datasets/spatialverse/SAGE-3D_InteriorGS_usdz) &middot; [`spatialverse/SAGE-3D_Collision_Mesh`](https://huggingface.co/datasets/spatialverse/SAGE-3D_Collision_Mesh)）。

> *说明*：目前即可通过第 4 步的 `serve_policy.py` 或 `TrackWAMv1Session` 将 `TrackWAM-v1` 接入任意仿真或真机控制循环；独立解耦版 Isaac Sim 闭环评测套件 **Coming Soon**。如果你只想快速体验离线推理（无需下载 `ForkTrack-Bench` 或配置 Isaac Sim），可直接跳到第 3 步使用仓库自带样例片段（`assets/sample_clip/`）或你自己的视频。

### 3. 运行独立推理 Demo

首次运行时，`demo_infer.py` 会自动从 Hugging Face（或加 `--source modelscope` 使用国内魔搭镜像）下载 `trackwam_v1_baseline.pt`（`1.32 GB`）以及 Meta 官方 DINOv2 ViT-S/14 权重（`84 MB`）：

```bash
# 在自带样例片段上运行纯 RGB 推理（默认即 --mode rgb）
python demo_infer.py --output outputs/demo_rgb.png

# 运行 RGB + 可选 UWB 融合推理
python demo_infer.py --mode uwb --output outputs/demo_uwb.png

# 使用国内魔搭 ModelScope 镜像下载权重（需先 pip install modelscope）
python demo_infer.py --source modelscope --output outputs/demo_rgb.png
```

也支持直接输入**你自己的 MP4/MOV 第一视角视频**（需系统安装 `ffmpeg` 或 `pip install opencv-python`），只需指定首帧目标边界框 `[x1 y1 x2 y2]`：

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
<summary>离线 / 本地权重运行参数</summary>

```bash
python demo_infer.py \
  --mode uwb \
  --checkpoint /path/to/trackwam_v1_baseline.pt \
  --dinov2-weights /path/to/dinov2_vits14_pretrain.pth \
  --device cuda \
  --output outputs/demo_uwb.png
```

</details>

### 4. Python API 与 HTTP 策略服务

如需跨进程或跨容器对接仿真器（如 Isaac Sim、Habitat）或真机 ROS2 控制节点，可直接启动轻量 HTTP 策略服务（提供 `GET /health`、`POST /reset`、`POST /act`）：

```bash
python serve_policy.py --host 127.0.0.1 --port 8765 --mode rgb
```

或在 Python 中直接调用 `TrackWAMv1Session`：

```python
from PIL import Image
from trackwam_v1 import TrackWAMv1Session, load_trackwam_v1, resolve_checkpoint
from trackwam_v1.session import UWBMeasurement

ckpt = resolve_checkpoint(source="hf")  # 国内可使用 source="modelscope"
model = load_trackwam_v1(ckpt, device="cuda")

# 可选 mode="rgb"（纯视觉）或 mode="uwb"（RGB + UWB）
session = TrackWAMv1Session(model, mode="uwb")

# 第 0 步：传入首帧 RGB 与初始目标框 [x1, y1, x2, y2]
out0 = session.step(
    Image.open("assets/sample_clip/frame_00.jpg"),
    timestamp_s=0.0,
    initial_bbox=[133, 106, 188, 273],
    uwb=UWBMeasurement(range_m=2.39, bearing_rad=0.13, timestamp_s=0.0),
)
print(out0["command"])  # {'vx_mps': ..., 'vy_mps': ..., 'vyaw_radps': ..., ...}

# 后续步骤无需再传 initial_bbox（首帧外观模板已自动缓存）
out1 = session.step(
    Image.open("assets/sample_clip/frame_01.jpg"),
    timestamp_s=0.24,
    uwb=UWBMeasurement(range_m=1.61, bearing_rad=0.02, timestamp_s=0.24),
)
```

---

## 📊 ForkTrack-Bench 与 TrackData 数据集

我们按照惯例将**评测基准**与**训练集**分开托管：

| 划分 | 场景数 | 轨迹数 | 任务类型 | 托管地址 |
| :--- | :---: | :---: | :---: | :---: |
| **评测基准（`ForkTrack-Bench`）** | 75 个测试场景 | 900 | `STT` / `DT` / `BFT` | [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-ForkTrack--Bench-f59e0b.svg?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/zgong313/ForkTrack-Bench) |
| **训练集（`TrackData`）** | 837 个训练场景 | 34,103 | `STT` / `DT` / `BFT` | [![ModelScope](https://img.shields.io/badge/ModelScope-TrackData-624aff.svg?logo=modelscope&logoColor=white)](https://www.modelscope.cn/datasets/a597836509/TrackData) |

---

## 📂 仓库结构

```text
TrackWAM/
├── trackwam_v1/
│   ├── __init__.py          # 公开 API 导出
│   ├── model.py             # 纯 PyTorch 自包含 DINOv2 + TrackWAM-v1 策略模型
│   ├── session.py           # 因果滑窗会话管理与 SE(2) 速度解码器
│   └── weights.py           # Hugging Face 与 ModelScope 权重自动解析器
├── benchmark/
│   └── load_forktrack.py    # ForkTrack-Bench 下载与划分查看脚本
├── assets/
│   ├── figures/             # 论文 Teaser 与整体架构图
│   ├── demos/               # TrackWAM-v1 闭环跟踪演示动图（EVT 与 ForkTrack）
│   ├── sample_clip/         # 仓库内置 8 帧第一视角样例片段 + clip.json
│   └── demo_preview_uwb.png # RGB + 鸟瞰轨迹输出示例图
├── demo_infer.py            # 样例片段与自定义 --video 视频推理脚本
├── serve_policy.py          # 轻量 HTTP 策略服务（/health, /reset, /act）
├── requirements.txt
├── README.md                # 英文主文档
└── LICENSE                  # Apache-2.0
```

---

## 🙏 致谢与相关链接

感谢 [DINOv2](https://github.com/facebookresearch/dinov2)、[NVIDIA Isaac Sim / Isaac Lab](https://developer.nvidia.com/isaac/sim)、[InteriorGS](https://github.com/manycore-research/InteriorGS)、[SAGE-3D](https://github.com/Galery23/SAGE-3D) 与 [EVT-Bench / TrackVLA](https://github.com/wsakobe/TrackVLA) 等开源社区工作。

- **Om AI Lab**: [Homepage](https://om-ai-lab.github.io/) &middot; [GitHub](https://github.com/om-ai-lab) &middot; [Hugging Face](https://huggingface.co/omlab)
- **项目主页**: [https://zeying-gong.github.io/TrackWAM-Web/](https://zeying-gong.github.io/TrackWAM-Web/)

---

## 📝 引用

如果 TrackWAM 或 ForkTrack-Bench 对你的研究有所帮助，欢迎引用：

```bibtex
@article{gong2026trackwam,
  title   = {TrackWAM: Learning Predictive Dynamics for Embodied Visual Tracking},
  author  = {Gong, Zeying and Ying, Heting and Liu, Peng and Zhong, Yangyi
             and Li, Rong and Zhao, Tiancheng and Liang, Junwei},
  journal = {arXiv preprint arXiv:2611.39292},
  year    = {2026}
}
```
