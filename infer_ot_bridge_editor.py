#!/usr/bin/env python3
"""Single-case OT-Bridge Editor inference with vessel-composite condition and GPG."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torchvision.utils as tu
from PIL import Image

from i2sb import Runner
from logger import Logger
from ot_bridge_editor import (
    GPGConfig,
    GeometricPathGuidance,
    VesselCompositeConfig,
    build_vessel_composite,
)


def _load_rgb(path: Path, image_size: int) -> torch.Tensor:
    with Image.open(path) as img:
        img = img.convert("RGB").resize((image_size, image_size), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img)).float() / 255.0
    x = x.permute(2, 0, 1).unsqueeze(0)
    return x * 2.0 - 1.0


def _load_mask(path: Path, image_size: int) -> torch.Tensor:
    with Image.open(path) as img:
        img = img.convert("L").resize((image_size, image_size), Image.NEAREST)
    x = torch.from_numpy(np.asarray(img)).float() / 255.0
    return x.unsqueeze(0).unsqueeze(0)


def _save_image(path: Path, tensor: torch.Tensor, nrow: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tu.save_image((tensor.detach().cpu().clamp(-1, 1) + 1.0) * 0.5, path, nrow=nrow)


def _save_mask(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tu.save_image(tensor.detach().cpu().clamp(0, 1), path)


def _load_options(ckpt: Path, device: torch.device, use_fp16: bool) -> SimpleNamespace:
    if ckpt.is_dir():
        ckpt_file = ckpt / "latest.pt"
        options_file = ckpt / "options.pkl"
    else:
        ckpt_file = ckpt
        options_file = ckpt.parent / "options.pkl"

    if not options_file.exists():
        raise FileNotFoundError(f"Missing options.pkl next to checkpoint: {options_file}")
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Missing checkpoint file: {ckpt_file}")

    with options_file.open("rb") as handle:
        opt = pickle.load(handle)

    opt.load = ckpt_file
    opt.device = device
    opt.use_fp16 = use_fp16
    opt.distributed = False
    opt.global_rank = 0
    opt.local_rank = 0
    opt.global_size = 1
    opt.ckpt_path = ckpt_file.parent
    return opt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("OT-Bridge Editor single-case inference")
    parser.add_argument("--ckpt", required=True, type=Path, help="Checkpoint file or checkpoint directory.")
    parser.add_argument("--image", required=True, type=Path, help="Input CAG image.")
    parser.add_argument("--target-mask", required=True, type=Path, help="Edited vessel mask m_tilde.")
    parser.add_argument("--source-mask", type=Path, default=None, help="Original vessel mask m, used to derive edit region.")
    parser.add_argument("--edit-mask", type=Path, default=None, help="Optional explicit editing region M.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ot_bridge_editor_case"))
    parser.add_argument("--image-size", type=int, default=None, help="Override checkpoint image size.")
    parser.add_argument("--nfe", type=int, default=50, help="Sampling function evaluations.")
    parser.add_argument("--log-count", type=int, default=10, help="Trajectory frames to save.")
    parser.add_argument("--clip-denoise", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--use-fp16", action="store_true")
    parser.add_argument("--no-gpg", action="store_true")
    parser.add_argument("--gpg-frequency", type=int, default=5)
    parser.add_argument("--gpg-steps", type=int, default=2)
    parser.add_argument("--gpg-step-size", type=float, default=0.15)
    parser.add_argument("--lambda-out", type=float, default=10.0)
    parser.add_argument("--lambda-geo", type=float, default=1.0)
    parser.add_argument("--edit-dilate-radius", type=int, default=12)
    parser.add_argument("--boundary-width", type=int, default=3)
    parser.add_argument("--edge-source", choices=["image", "mask", "none"], default="image")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    opt = _load_options(args.ckpt, device=device, use_fp16=args.use_fp16)
    if args.image_size is not None:
        opt.image_size = args.image_size

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(0, args.out_dir)
    runner = Runner(opt, log, save_opt=False)

    source_image = _load_rgb(args.image, opt.image_size)
    target_mask = _load_mask(args.target_mask, opt.image_size)
    source_mask = _load_mask(args.source_mask, opt.image_size) if args.source_mask else None
    edit_mask = _load_mask(args.edit_mask, opt.image_size) if args.edit_mask else None

    composite = build_vessel_composite(
        source_image,
        target_mask,
        VesselCompositeConfig(boundary_width=args.boundary_width, edge_source=args.edge_source),
    )
    x1 = composite.to(device)
    cond = x1 if getattr(opt, "cond_x1", False) else None
    seg = target_mask.to(device) * 2.0 - 1.0 if getattr(opt, "use_seg", False) else None

    guidance = None
    if not args.no_gpg:
        guidance = GeometricPathGuidance(
            source_image,
            target_mask,
            source_mask=source_mask,
            edit_mask=edit_mask,
            config=GPGConfig(
                frequency=args.gpg_frequency,
                num_projection_steps=args.gpg_steps,
                step_size=args.gpg_step_size,
                lambda_geo=args.lambda_geo,
                lambda_out=args.lambda_out,
                edit_dilate_radius=args.edit_dilate_radius,
                boundary_width=args.boundary_width,
            ),
        ).to(device)

    xs, pred_x0 = runner.ddpm_sampling(
        opt,
        x1,
        cond=cond,
        seg=seg,
        clip_denoise=args.clip_denoise or getattr(opt, "clip_denoise", False),
        nfe=args.nfe,
        log_count=args.log_count,
        verbose=True,
        guidance_fn=guidance,
    )
    edited = xs[:, 0].to(device)

    _save_image(args.out_dir / "input.png", source_image)
    _save_mask(args.out_dir / "target_mask.png", target_mask)
    if source_mask is not None:
        _save_mask(args.out_dir / "source_mask.png", source_mask)
    _save_image(args.out_dir / "vessel_composite.png", composite)
    _save_image(args.out_dir / "edited.png", edited)
    _save_image(args.out_dir / "trajectory.png", xs.reshape(-1, *xs.shape[2:]), nrow=xs.shape[1])
    _save_image(args.out_dir / "pred_x0_trajectory.png", pred_x0.reshape(-1, *pred_x0.shape[2:]), nrow=pred_x0.shape[1])
    log.info(f"Saved OT-Bridge Editor outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
