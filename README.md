# Geometrically Constrained Stenosis Editing in Coronary Angiography via Entropic Optimal Transport

[![ICML 2026](https://img.shields.io/badge/ICML%202026-Accepted%20Poster-blue)](#)
[![License](https://img.shields.io/badge/License-NVIDIA%20I2SB%20NC-lightgrey)](#license)
[![Python](https://img.shields.io/badge/Python-3.8%2B-green)](#installation)

Official implementation of:

**Geometrically Constrained Stenosis Editing in Coronary Angiography via Entropic Optimal Transport**

Accepted as a **poster presentation at ICML 2026**.

> Pixel-accurate synthetic coronary angiography editing for better stenosis detection.

---

## Overview

High-quality coronary angiography (CAG) stenosis data is scarce and expensive to annotate. Synthetic stenosis generation provides a practical way to improve data diversity, distributional coverage, and detector robustness.

We propose **OT-Bridge Editor**, a geometry-constrained CAG stenosis editing framework that formulates localized image editing as **constrained entropic optimal transport** and solves it using a **Schrodinger Bridge**. To achieve pixel-level geometric control, we introduce **Geometric Generation-Path Guidance (GPG)**, which enforces explicit geometric constraints along the full generation trajectory.

This release is distilled from an I2SB research codebase and removes experiment outputs, logs, caches, checkpoints, and unrelated downstream runs. The paper-specific implementation is concentrated in:

- `ot_bridge_editor/composite_domain.py`: Vessel-structure Composite Domain, implementing `Stack(m, E(x) * m, boundary(m))`.
- `ot_bridge_editor/gpg.py`: Geometric Generation-Path Guidance (GPG), a projection-like callback applied during bridge rollout.
- `corruption/vessel_composite.py`: training-time corruption that builds the composite start state from image-mask pairs.
- `infer_ot_bridge_editor.py`: single-case CAG editing inference with optional GPG.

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

The constrained editing problem is solved through a Schrodinger Bridge:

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
    |-- Masked edges e * m
    |-- Boundary dm
    v
Vessel-structure composite start state S*
    |
    v
Constrained Schrodinger Bridge / Entropic OT
    |
    v
GPG path-level geometric supervision
    |
    v
Edited angiogram x1
```

---

## Installation

```bash
git clone https://github.com/LiJialin001/OT-Bridge-Editor.git
cd OT-Bridge-Editor

conda env create --file requirements.yaml
conda activate i2sb
```

The first training run downloads the I2SB/ADM bootstrap files under `data/` through the original I2SB helper.

---

## Dataset Preparation

For LMDB training, keep the original I2SB layout and place vessel masks next to the split annotations:

```text
DATA_DIR/
  train_faster_imagefolder.lmdb
  train_faster_imagefolder.lmdb.pt
  val_faster_imagefolder.lmdb
  val_faster_imagefolder.lmdb.pt
  train_annotations/
    0/*.png
  val_annotations/
    0/*.png
```

The `SegmentationLMDBWrapper` auto-detects `train_annotations` and `val_annotations`. Masks can be foreground-white or foreground-black; the composite builder includes an automatic minority-foreground polarity check.

---

## Train OT-Bridge Editor

```bash
CUDA_VISIBLE_DEVICES=0,1 python train.py \
  --name ot_bridge_editor_cag_512 \
  --n-gpu-per-node 2 \
  --corrupt "vessel_composite:edge_source=image;boundary_width=3" \
  --cond-x1 \
  --image-size 512 \
  --dataset-dir /path/to/CAG_512 \
  --batch-size 4 \
  --microbatch 1 \
  --num-itr 500000 \
  --lr 1e-4 \
  --beta-max 10 \
  --log-writer tensorboard \
  --log-dir logs/ot_bridge_editor_cag_512
```

The helper script exposes the same command with environment-variable overrides:

```bash
DATA_DIR=/path/to/CAG_512 N_GPU=2 bash scripts/train_ot_bridge_editor.sh
```

`vessel_composite` uses the edited or paired vessel mask to construct the bridge start condition. Unlike older `dogm_seg` and `medical_structure_prior` branches, it does not feed the raw mask as an extra UNet channel by default; the three composite channels are the explicit condition.

---

## Single-Case Inference

```bash
python infer_ot_bridge_editor.py \
  --ckpt results/ot_bridge_editor_cag_512 \
  --image examples/cag.png \
  --source-mask examples/source_vessel.png \
  --target-mask examples/edited_vessel.png \
  --out-dir outputs/case_001 \
  --nfe 50 \
  --gpg-frequency 5 \
  --lambda-out 10
```

Outputs include `vessel_composite.png`, `edited.png`, `trajectory.png`, and `pred_x0_trajectory.png`.

Use `--no-gpg` to ablate path-level guidance.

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

## Repository Structure

```text
OT-Bridge-Editor/
  corruption/                 # I2SB corruption and composite-domain builders
  dataset/                    # LMDB and segmentation wrappers
  guided_diffusion/           # upstream guided-diffusion UNet components
  i2sb/                       # Schrodinger-bridge runner, diffusion, network
  ot_bridge_editor/           # paper-specific GPG and composite-domain modules
  scripts/                    # training helper scripts
  tests/                      # lightweight geometry module tests
  infer_ot_bridge_editor.py   # single-case inference
  train.py                    # training entry
```

Large files are intentionally ignored: `data/`, `results/`, `logs/`, `outputs/`, checkpoints, and generated samples should not be committed.

---

## Validation

Static syntax checks were run with:

```bash
python3 -m py_compile ot_bridge_editor/__init__.py \
  ot_bridge_editor/composite_domain.py \
  ot_bridge_editor/gpg.py \
  corruption/vessel_composite.py \
  infer_ot_bridge_editor.py \
  i2sb/diffusion.py \
  i2sb/runner.py \
  train.py
```

The local machine used for packaging did not have `torch`, so tensor-level tests should be run after creating the conda environment:

```bash
python tests/test_geometry_modules.py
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

The I2SB backbone code is adapted from NVIDIA I2SB and remains under the license in `LICENSE`. The bundled guided-diffusion files keep their upstream license in `guided_diffusion/LICENSE_GUIDED_DIFFUSION`.

---

## Acknowledgements

This repository is intended for research on controllable medical image synthesis and stenosis detection. Synthetic images generated by this framework should be validated carefully before any clinical use.

---

## Contact

For questions, please open an issue in this repository.
