"""Vessel-structure composite domain construction.

The paper defines the editable condition as

    y = Stack(m, E(x) * m, boundary(m)).

This module keeps that representation explicit and reusable from both
training corruptions and standalone inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class VesselCompositeConfig:
    """Configuration for the vessel-structure composite condition."""

    boundary_width: int = 3
    edge_source: str = "image"
    auto_polarity: bool = True
    foreground_threshold: float = 0.5
    eps: float = 1e-6


def to_unit_range(x: torch.Tensor) -> torch.Tensor:
    """Convert either [-1, 1] or [0, 1] tensors to [0, 1]."""

    x = x.float()
    if x.numel() == 0:
        return x
    if float(x.detach().amin()) < -0.05:
        x = (x + 1.0) * 0.5
    return x.clamp(0.0, 1.0)


def binarize_mask(
    mask: torch.Tensor,
    threshold: float = 0.5,
    auto_polarity: bool = True,
) -> torch.Tensor:
    """Return a foreground=1 binary mask with optional minority-foreground fix."""

    mask01 = to_unit_range(mask)
    if mask01.dim() == 3:
        mask01 = mask01.unsqueeze(1)
    if mask01.shape[1] != 1:
        mask01 = mask01[:, :1]
    binary = (mask01 > threshold).float()
    if auto_polarity:
        mean = binary.flatten(1).mean(dim=1).view(-1, 1, 1, 1)
        binary = torch.where(mean > 0.5, 1.0 - binary, binary)
    return binary


def _kernel_size(width: int) -> int:
    width = max(1, int(width))
    return width if width % 2 == 1 else width + 1


def dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Binary dilation implemented with max pooling."""

    radius = int(radius)
    if radius <= 0:
        return mask
    kernel = radius * 2 + 1
    return F.max_pool2d(mask, kernel_size=kernel, stride=1, padding=radius)


def erode(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Binary erosion implemented with max pooling on the inverse mask."""

    radius = int(radius)
    if radius <= 0:
        return mask
    return 1.0 - dilate(1.0 - mask, radius)


def mask_boundary(mask: torch.Tensor, width: int = 3) -> torch.Tensor:
    """Extract a thin boundary band from a binary mask."""

    radius = max(1, _kernel_size(width) // 2)
    return (dilate(mask, radius) - erode(mask, radius)).clamp(0.0, 1.0)


def _channel_conv(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    channels = x.shape[1]
    weight = kernel.to(device=x.device, dtype=x.dtype).view(1, 1, *kernel.shape)
    weight = weight.repeat(channels, 1, 1, 1)
    return F.conv2d(x, weight, padding=kernel.shape[-1] // 2, groups=channels)


def sobel_edges(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute normalized Sobel edge magnitude for a [B, C, H, W] tensor."""

    if x.shape[1] > 1:
        x = x.mean(dim=1, keepdim=True)
    kx = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8.0
    ky = x.new_tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]) / 8.0
    gx = _channel_conv(x, kx)
    gy = _channel_conv(x, ky)
    mag = torch.sqrt(gx.square() + gy.square() + eps)
    denom = mag.flatten(1).amax(dim=1).view(-1, 1, 1, 1).clamp_min(eps)
    return (mag / denom).clamp(0.0, 1.0)


def build_vessel_composite(
    image: torch.Tensor,
    vessel_mask: torch.Tensor,
    config: Optional[VesselCompositeConfig] = None,
) -> torch.Tensor:
    """Build the 3-channel vessel-structure composite condition.

    Args:
        image: Angiogram tensor [B, 3, H, W] or [B, 1, H, W], normalized to
            [-1, 1] or [0, 1].
        vessel_mask: Vessel mask [B, 1, H, W], normalized to [-1, 1] or [0, 1].
        config: Construction options.

    Returns:
        Tensor [B, 3, H, W] normalized to [-1, 1] with channels
        (vessel mask, image edge inside vessel mask, vessel boundary).
    """

    cfg = config or VesselCompositeConfig()
    mask = binarize_mask(
        vessel_mask,
        threshold=cfg.foreground_threshold,
        auto_polarity=cfg.auto_polarity,
    )

    if cfg.edge_source == "mask":
        edge = mask_boundary(mask, width=cfg.boundary_width)
    elif cfg.edge_source == "none":
        edge = torch.zeros_like(mask)
    elif cfg.edge_source == "image":
        edge = sobel_edges(to_unit_range(image), eps=cfg.eps)
    else:
        raise ValueError(f"Unsupported edge_source={cfg.edge_source!r}")

    edge_in_vessel = edge * mask
    boundary = mask_boundary(mask, width=cfg.boundary_width)
    composite01 = torch.cat([mask, edge_in_vessel, boundary], dim=1).clamp(0.0, 1.0)
    return composite01 * 2.0 - 1.0
