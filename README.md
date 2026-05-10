# Geometrically Constrained Stenosis Editing in Coronary Angiography via Entropic Optimal Transport

[![ICML 2026](https://img.shields.io/badge/ICML%202026-Accepted%20Poster-blue)](#)
[![License](https://img.shields.io/badge/License-TBD-lightgrey)](#license)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green)](#installation)

Official implementation of:

**Geometrically Constrained Stenosis Editing in Coronary Angiography via Entropic Optimal Transport**

Accepted as a **poster presentation at ICML 2026**.

> Pixel-accurate synthetic coronary angiography editing for better stenosis detection.

---

## Overview

High-quality coronary angiography (CAG) stenosis data is scarce and expensive to annotate. Synthetic stenosis generation provides a practical way to improve data diversity, distributional coverage, and detector robustness.

However, existing diffusion-based editors often rely on soft guidance and noise-initialized reverse processes, which can limit pixel-level precision and disturb non-target vessel anatomy.

We propose **OT-Bridge Editor**, a geometry-constrained CAG stenosis editing framework that formulates localized image editing as **constrained entropic optimal transport** and solves it using a **Schrödinger Bridge**. To achieve pixel-level geometric control, we introduce **Geometric Generation-Path Guidance (GPG)**, which enforces explicit geometric constraints along the full generation trajectory.

---

## Key Ideas

- **Constrained transport instead of noise-first generation**  
  Editing is modeled as transporting the source angiogram toward a target that differs only locally.

- **Vessel-structure composite domain**  
  The start state combines edited masks, vessel edges, and boundary cues for topology-preserving stenosis edits.

- **Geometric Generation-Path Guidance (GPG)**  
  GPG imposes path-level geometric supervision, keeping intermediate states inside a feasible geometry corridor.

- **Synthetic data for better detection**  
  Generated angiograms are used to augment stenosis detector training and improve performance on real test data.

---

## Method

Given an input angiogram `x_0`, an editing mask `M`, and a target geometry `S^*`, OT-Bridge Editor performs localized stenosis editing while preserving non-edited anatomy.

The feasible set is defined as:

```math
\mathcal{F} =
\left\{
x \mid x \odot \bar{M} = x_0 \odot \bar{M},\ 
S(x \odot M) = S^*
\right\}.
```

The constrained editing problem is solved through a Schrödinger Bridge:

```math
P^* =
\arg\min_{P: P_0=\mu_0, P_1=\mu_1}
\mathrm{KL}(P \| R),
```

where `R` is a reference diffusion process and `P^*` is the constrained bridge process.

During sampling, GPG applies a projection-like update:

```math
x_{k+1} \leftarrow \Pi_{\mathcal{F}}(\tilde{x}_{k+1}),
```

which encourages geometric compliance inside the editing region and structure preservation outside it.

---

## Pipeline

```text
Input CAG x0
    |
    |-- Edited mask m
    |-- Masked edges e ⊙ m
    |-- Boundary ∂m
    v
Vessel-structure composite start state S*
    |
    v
Constrained Schrödinger Bridge / Entropic OT
    |
    v
GPG path-level geometric supervision
    |
    v
Edited angiogram x1
```

---

## Main Results

### Geometry-Constrained Editing

| Method | mIoU ↑ | Dice ↑ |
|---|---:|---:|
| Pix2PixHD | 0.801 | 0.621 |
| SPADE | 0.726 | 0.595 |
| SDEdit | 0.781 | 0.645 |
| SDM | 0.783 | 0.644 |
| SiameseDiff | 0.837 | 0.722 |
| **OT-Bridge Editor** | **0.892** | **0.774** |

### Image Quality

| Method | FID ↓ | IS ↑ | LPIPS ↓ | SSIM ↑ |
|---|---:|---:|---:|---:|
| Pix2PixHD | 52.874 | 4.150 | 0.704 | 0.676 |
| SPADE | 78.636 | 2.831 | 0.600 | 0.577 |
| SDEdit | 46.900 | 3.120 | 0.410 | 0.705 |
| SDM | 39.417 | 2.708 | 0.485 | 0.616 |
| SiameseDiff | 34.200 | 2.710 | 0.281 | 0.790 |
| **OT-Bridge Editor** | **16.747** | **4.63** | **0.248** | **0.878** |

### Downstream Stenosis Detection

#### ARCADE

| Detector | Training | mAP@0.5 ↑ | F1 ↑ |
|---|---|---:|---:|
| YOLOv8 | Real-only | 0.525 | 0.664 |
| YOLOv8 | Synth-only | 0.662 | 0.737 |
| YOLOv8 | Real+Synth | **0.727** | **0.775** |
| DINO-DETR | Real-only | 0.508 | 0.645 |
| DINO-DETR | Synth-only | 0.615 | 0.697 |
| DINO-DETR | Real+Synth | **0.720** | **0.766** |
| Grounding DINO | Real-only | 0.276 | 0.453 |
| Grounding DINO | Synth-only | 0.330 | 0.505 |
| Grounding DINO | Real+Synth | **0.418** | **0.564** |
| RTMDet | Real-only | 0.545 | 0.687 |
| RTMDet | Synth-only | 0.625 | 0.726 |
| RTMDet | Real+Synth | **0.675** | **0.749** |

#### Multi-center Dataset

| Detector | Training | mAP@0.5 ↑ | F1 ↑ |
|---|---|---:|---:|
| YOLOv8 | Real-only | 0.654 | 0.725 |
| YOLOv8 | Synth-only | 0.582 | 0.648 |
| YOLOv8 | Real+Synth | **0.731** | **0.779** |
| DINO-DETR | Real-only | 0.638 | 0.710 |
| DINO-DETR | Synth-only | 0.565 | 0.635 |
| DINO-DETR | Real+Synth | **0.725** | **0.768** |
| Grounding DINO | Real-only | 0.385 | 0.532 |
| Grounding DINO | Synth-only | 0.312 | 0.485 |
| Grounding DINO | Real+Synth | **0.442** | **0.588** |
| RTMDet | Real-only | 0.615 | 0.695 |
| RTMDet | Synth-only | 0.548 | 0.622 |
| RTMDet | Real+Synth | **0.688** | **0.754** |

---

## Installation

```bash
git clone https://github.com/your-username/ot-bridge-editor.git
cd ot-bridge-editor

conda create -n otbridge python=3.9
conda activate otbridge

pip install -r requirements.txt
```

> Code, pretrained checkpoints, and environment files will be released soon.

---

## Dataset Preparation

The project supports experiments on:

- **ARCADE** coronary angiography benchmark
- A multi-center clinical CAG dataset

Example directory structure:

```text
data/
├── arcade/
│   ├── images/
│   ├── masks/
│   ├── annotations/
│   └── splits/
├── multicenter/
│   ├── images/
│   ├── masks/
│   ├── annotations/
│   └── splits/
└── synthetic/
    ├── images/
    ├── masks/
    └── annotations/
```

Please download the ARCADE dataset from its official source and organize it following the structure above.

---

## Usage

### 1. Build Vessel-Structure Composite Conditions

```bash
python tools/build_composite_domain.py \
    --image_dir data/arcade/images \
    --mask_dir data/arcade/masks \
    --output_dir data/arcade/composite
```

### 2. Generate Synthetic Stenosis Images

```bash
python generate.py \
    --config configs/ot_bridge_editor.yaml \
    --input_dir data/arcade/images \
    --condition_dir data/arcade/composite \
    --output_dir outputs/synthetic_arcade
```

### 3. Train Stenosis Detector with Synthetic Data

```bash
python train_detector.py \
    --config configs/detection/yolov8_real_synth.yaml \
    --real_data data/arcade \
    --synthetic_data outputs/synthetic_arcade \
    --output_dir outputs/detectors/yolov8_real_synth
```

### 4. Evaluate on Real Test Data

```bash
python evaluate_detector.py \
    --checkpoint outputs/detectors/yolov8_real_synth/best.pt \
    --data data/arcade \
    --split test
```

---

## Repository Structure

```text
ot-bridge-editor/
├── configs/
│   ├── ot_bridge_editor.yaml
│   └── detection/
├── datasets/
│   ├── arcade.py
│   └── multicenter.py
├── models/
│   ├── bridge.py
│   ├── gpg.py
│   ├── composite_domain.py
│   └── editor.py
├── tools/
│   ├── build_composite_domain.py
│   ├── visualize_editing.py
│   └── prepare_detection_data.py
├── experiments/
│   ├── train_editor.py
│   ├── generate.py
│   ├── train_detector.py
│   └── evaluate_detector.py
├── assets/
│   ├── pipeline.png
│   └── qualitative_results.png
├── requirements.txt
└── README.md
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{li2026otbridge,
  title     = {Geometrically Constrained Stenosis Editing in Coronary Angiography via Entropic Optimal Transport},
  author    = {Li, Jialin and Zhang, Zhuo and Cao, Yue and Lan, Guipeng and Wen, Jiabao and Shuai, Xiao and Yang, Jiachen},
  booktitle = {International Conference on Machine Learning},
  year      = {2026},
  note      = {Accepted as poster}
}
```

---

## License

The license will be updated upon code release.

---

## Acknowledgements

This repository is intended for research on controllable medical image synthesis and stenosis detection. Synthetic images generated by this framework should be validated carefully before any clinical use.

---

## Contact

For questions, please open an issue in this repository.
