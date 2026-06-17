"""Geometric Generation-Path Guidance (GPG).

GPG is implemented as a projection-like operator that can be called after each
Schrodinger-bridge sampling transition. It combines:

1. geometric compliance inside the editable region, using a vessel-mask proxy;
2. protected-region consistency outside the edit mask.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import cv2
import numpy as np
import torch

from .composite_domain import binarize_mask, dilate, mask_boundary, sobel_edges


@dataclass
class GPGConfig:
    """Configuration for the GPG projection."""

    frequency: int = 5
    num_projection_steps: int = 2
    step_size: float = 0.15
    lambda_geo: float = 1.0
    lambda_out: float = 10.0
    lambda_boundary: float = 0.25
    edit_dilate_radius: int = 12
    boundary_width: int = 3
    dark_vessels: bool = True
    vessel_threshold: float = 0.0
    vessel_temperature: float = 0.15
    hard_preserve_outside: bool = True
    blend_strength: float = 0.35
    foreground_threshold: float = 0.5
    auto_polarity: bool = True


def make_edit_mask(
    target_mask: torch.Tensor,
    source_mask: Optional[torch.Tensor] = None,
    radius: int = 12,
) -> torch.Tensor:
    """Build an editing region from changed vessel pixels."""

    if source_mask is None:
        changed = target_mask
    else:
        changed = (target_mask - source_mask).abs().clamp(0.0, 1.0)
        empty = changed.flatten(1).sum(dim=1).view(-1, 1, 1, 1) < 1.0
        changed = torch.where(empty, target_mask, changed)
    return dilate((changed > 0.0).float(), radius).clamp(0.0, 1.0)


def _match_batch(x: torch.Tensor, batch: int) -> torch.Tensor:
    if x.shape[0] == batch:
        return x
    if x.shape[0] == 1:
        return x.repeat(batch, 1, 1, 1)
    raise ValueError(f"Cannot broadcast batch {x.shape[0]} to {batch}")


def _distance_to_boundary(boundary: torch.Tensor) -> torch.Tensor:
    """Unsigned distance transform to the target boundary, normalized per item."""

    boundary_cpu = boundary.detach().float().cpu().numpy()
    outs = []
    for b in range(boundary_cpu.shape[0]):
        bd = (boundary_cpu[b, 0] > 0.5).astype(np.uint8)
        if bd.max() == 0:
            dist = np.zeros_like(bd, dtype=np.float32)
        else:
            inv = (1 - bd).astype(np.uint8)
            dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5).astype(np.float32)
            max_val = float(dist.max())
            if max_val > 0:
                dist = dist / max_val
        outs.append(dist[None, ...])
    return torch.from_numpy(np.stack(outs, axis=0)).to(boundary.device, boundary.dtype)


class GeometricPathGuidance:
    """Projection-like GPG operator for I2SB sampling."""

    def __init__(
        self,
        source_image: torch.Tensor,
        target_mask: torch.Tensor,
        source_mask: Optional[torch.Tensor] = None,
        edit_mask: Optional[torch.Tensor] = None,
        config: Optional[GPGConfig] = None,
    ) -> None:
        self.config = config or GPGConfig()
        self.source_image = source_image.detach().float()
        self.target_mask = binarize_mask(
            target_mask.detach().float(),
            threshold=self.config.foreground_threshold,
            auto_polarity=self.config.auto_polarity,
        )
        self.source_mask = None
        if source_mask is not None:
            self.source_mask = binarize_mask(
                source_mask.detach().float(),
                threshold=self.config.foreground_threshold,
                auto_polarity=self.config.auto_polarity,
            )
        if edit_mask is None:
            self.edit_mask = make_edit_mask(
                self.target_mask,
                source_mask=self.source_mask,
                radius=self.config.edit_dilate_radius,
            )
        else:
            self.edit_mask = binarize_mask(
                edit_mask.detach().float(),
                threshold=self.config.foreground_threshold,
                auto_polarity=False,
            )
        self.target_boundary = mask_boundary(self.target_mask, width=self.config.boundary_width)
        self.target_sdt = _distance_to_boundary(self.target_boundary)

    def to(self, device: Union[torch.device, str]) -> "GeometricPathGuidance":
        self.source_image = self.source_image.to(device)
        self.target_mask = self.target_mask.to(device)
        self.edit_mask = self.edit_mask.to(device)
        self.target_boundary = self.target_boundary.to(device)
        self.target_sdt = self.target_sdt.to(device)
        if self.source_mask is not None:
            self.source_mask = self.source_mask.to(device)
        return self

    def _vessel_probability(self, x: torch.Tensor) -> torch.Tensor:
        gray = x.mean(dim=1, keepdim=True)
        threshold = float(self.config.vessel_threshold)
        temp = max(float(self.config.vessel_temperature), 1e-4)
        if self.config.dark_vessels:
            return torch.sigmoid((threshold - gray) / temp)
        return torch.sigmoid((gray - threshold) / temp)

    def _hard_preserve(self, x: torch.Tensor, edit_mask: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        if not self.config.hard_preserve_outside:
            return x
        return x * edit_mask + source * (1.0 - edit_mask)

    def _blend_projection(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        edit_mask: torch.Tensor,
        source: torch.Tensor,
    ) -> torch.Tensor:
        vessel_value = -1.0 if self.config.dark_vessels else 1.0
        geo_band = (target + self.target_boundary.to(x.device) * 0.5).clamp(0.0, 1.0) * edit_mask
        strength = float(self.config.blend_strength)
        desired = x * (1.0 - strength * geo_band) + vessel_value * strength * geo_band
        desired = self._hard_preserve(desired, edit_mask, source)
        return desired.clamp(-1.0, 1.0)

    def __call__(
        self,
        x: torch.Tensor,
        *,
        prev_step: Optional[int] = None,
        step: Optional[int] = None,
        pred_x0: Optional[torch.Tensor] = None,
        index: int = 0,
    ) -> torch.Tensor:
        """Apply GPG to a bridge state.

        The extra keyword arguments make the object compatible with
        ``Diffusion.ddpm_sampling`` callbacks.
        """

        del prev_step, step, pred_x0
        freq = max(int(self.config.frequency), 1)
        if index % freq != 0:
            return x

        batch = x.shape[0]
        source = _match_batch(self.source_image.to(x.device, x.dtype), batch)
        target = _match_batch(self.target_mask.to(x.device, x.dtype), batch)
        edit_mask = _match_batch(self.edit_mask.to(x.device, x.dtype), batch)
        target_sdt = _match_batch(self.target_sdt.to(x.device, x.dtype), batch)

        if int(self.config.num_projection_steps) <= 0:
            return self._blend_projection(x, target, edit_mask, source)

        with torch.enable_grad():
            y = x.detach().clone().requires_grad_(True)
            for _ in range(int(self.config.num_projection_steps)):
                vessel_prob = self._vessel_probability(y)
                denom_in = edit_mask.sum().clamp_min(1.0)
                geo_loss = ((vessel_prob - target).square() * edit_mask).sum() / denom_in

                edge_mag = sobel_edges(vessel_prob)
                edge_mass = (edge_mag * edit_mask).sum().clamp_min(1.0)
                boundary_loss = (edge_mag * target_sdt * edit_mask).sum() / edge_mass

                outside = 1.0 - edit_mask
                denom_out = (outside.sum() * y.shape[1]).clamp_min(1.0)
                out_loss = ((y - source).square() * outside).sum() / denom_out

                loss = (
                    float(self.config.lambda_geo) * geo_loss
                    + float(self.config.lambda_boundary) * boundary_loss
                    + float(self.config.lambda_out) * out_loss
                )
                grad = torch.autograd.grad(loss, y, only_inputs=True)[0]
                y = (y - float(self.config.step_size) * grad).detach().clamp(-1.0, 1.0)
                y = self._hard_preserve(y, edit_mask, source).detach().requires_grad_(True)

        return y.detach()
