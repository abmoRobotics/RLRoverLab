"""Depth image preparation without simulation or optional perception dependencies."""

from __future__ import annotations

import math

import torch


@torch.no_grad()
def normalized_depth_proximity(depth: torch.Tensor, max_distance: float = 10.0) -> torch.Tensor:
    """Map NHWC axial depth in metres to proximity: near=1, far/no hit=0.

    Distances at or beyond ``max_distance`` and invalid/non-positive samples map
    to zero. The fixed metric scale is shared by every image and environment.
    """
    if not math.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("The proximity distance must be finite and positive.")
    if depth.ndim != 4 or depth.shape[-1] != 1 or min(depth.shape[:3]) < 1:
        raise ValueError(f"Expected an (N, H, W, 1) depth image, got {depth.shape}.")
    depth = depth.to(dtype=torch.float32)
    proximity = (1.0 - depth / max_distance).clamp(0.0, 1.0)
    return torch.where(torch.isfinite(depth) & (depth > 0), proximity, 0.0).contiguous()


@torch.no_grad()
def normalized_stereo_depth(left: torch.Tensor, right: torch.Tensor, max_depth: float) -> torch.Tensor:
    """Pack axial depth in metres as NHWC left/right channels normalized to [0, 1].

    Non-finite and non-positive samples represent missing hits and map to the far
    limit. A new tensor is returned without changing either camera's buffer.
    """
    if not math.isfinite(max_depth) or max_depth <= 0:
        raise ValueError("The depth camera far limit must be finite and positive.")
    if left.ndim != 4 or left.shape[-1] != 1 or min(left.shape[:3]) < 1 or right.shape != left.shape:
        raise ValueError(f"Expected matching (N, H, W, 1) depth images, got {left.shape} and {right.shape}.")
    channels = []
    for image in (left, right):
        image = image.to(dtype=torch.float32)
        image = torch.where(torch.isfinite(image) & (image > 0), image, max_depth)
        channels.append(image.clamp(max=max_depth) / max_depth)
    return torch.cat(channels, dim=-1)
