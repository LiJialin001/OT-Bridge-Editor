# Geometrically Constrained Stenosis Editing in Coronary Angiography via Entropic Optimal Transport

[![Paper](https://img.shields.io/badge/ICML%202026-Accepted%20Poster-blue)](#)
[![License](https://img.shields.io/badge/License-TBD-lightgrey)](#license)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green)](#installation)

Official implementation of:

**Geometrically Constrained Stenosis Editing in Coronary Angiography via Entropic Optimal Transport**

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

Given an input angiogram \(x_0\), an editing mask \(M\), and a target geometry \(S^*\), OT-Bridge Editor performs localized stenosis editing while preserving non-edited anatomy.

The feasible set is defined as:

\[
\mathcal{F} =
\left\{
x \mid x \odot \bar{M} = x_0 \odot \bar{M},\ 
S(x \odot M) = S^*
\right\}.
\]

The constrained editing problem is solved through a Schrödinger Bridge:

\[
P^* =
\arg\min_{P: P_0=\mu_0, P_1=\mu_1}
\mathrm{KL}(P \| R),
\]

where \(R\) is a reference diffusion process and \(P^*\) is the constrained bridge process.

During sampling, GPG applies a projection-like update:

\[
x_{k+1} \leftarrow \Pi_{\mathcal{F}}(\tilde{x}_{k+1}),
\]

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
