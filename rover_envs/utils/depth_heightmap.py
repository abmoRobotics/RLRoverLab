"""Depth-to-grid geometry, independent of Isaac Sim and usable on CPU or CUDA.

Rotations are matrices: optical ROS axes are +X right, +Y down, +Z forward.
The grid has the same xy ordering and signed height values as height_scan_rover.
"""

from __future__ import annotations

import math

import torch

GRID_SIZE = 5.0
GRID_RESOLUTION = 0.05
GRID_SIDE = 101
HEIGHT_OFFSET = 0.26878


def _grid_side(size: float, resolution: float) -> int:
    if not math.isfinite(size) or not math.isfinite(resolution) or size <= 0 or resolution <= 0:
        raise ValueError("Grid size and resolution must be finite and positive.")
    intervals = round(size / resolution)
    if intervals < 1 or not math.isclose(intervals * resolution, size, abs_tol=1e-6):
        raise ValueError("Grid size must be an integer multiple of resolution.")
    return intervals + 1


@torch.no_grad()
def project_depth_heightmap(
    depth: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_positions: torch.Tensor,
    camera_rotations: torch.Tensor,
    body_positions: torch.Tensor,
    yaw_rotations: torch.Tensor,
    *,
    min_depth: float = 0.1,
    max_depth: float = 10.0,
    size: float = GRID_SIZE,
    resolution: float = GRID_RESOLUTION,
    height_offset: float = HEIGHT_OFFSET,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project NHWC axial depth into (N, side**2) heights and validity.

    Camera rotations map optical ROS coordinates to world coordinates. Yaw
    rotations map grid coordinates to world coordinates. Invalid, far and
    unobserved values are zero; valid flat ground may also legitimately be zero.
    No interpolation, hidden-surface completion or temporal accumulation occurs.
    """
    side = _grid_side(size, resolution)
    if (not math.isfinite(min_depth) or not math.isfinite(max_depth)
            or min_depth <= 0 or max_depth <= min_depth or not math.isfinite(height_offset)):
        raise ValueError("Depth limits and height offset must be finite, with 0 < min_depth < max_depth.")
    if depth.ndim != 4 or depth.shape[-1] != 1 or min(depth.shape[:3]) < 1:
        raise ValueError(f"Expected depth shape (N,H,W,1), got {tuple(depth.shape)}.")
    count, height, width, _ = depth.shape
    expected = ((camera_positions, (count, 3)), (camera_rotations, (count, 3, 3)),
                (body_positions, (count, 3)), (yaw_rotations, (count, 3, 3)))
    if any(tuple(tensor.shape) != shape for tensor, shape in expected):
        raise ValueError("Camera/body positions and rotation matrices must match the depth batch.")
    if tuple(intrinsics.shape) not in ((3, 3), (count, 3, 3)):
        raise ValueError("Intrinsics must have shape (3,3) or (N,3,3).")
    depth = depth.to(dtype=torch.float32)
    intrinsics, camera_positions, camera_rotations, body_positions, yaw_rotations = (
        tensor.to(device=depth.device, dtype=torch.float32)
        for tensor in (intrinsics, camera_positions, camera_rotations, body_positions, yaw_rotations)
    )
    v, u = torch.meshgrid(torch.arange(height, device=depth.device, dtype=depth.dtype),
                         torch.arange(width, device=depth.device, dtype=depth.dtype), indexing="ij")
    # Match Isaac Lab's unproject_depth pixel convention, without its optional
    # simulation imports or width-major point ordering.
    pixels = torch.stack((u, v, torch.ones_like(u))).reshape(3, -1)
    rays = torch.linalg.solve(intrinsics, pixels.expand(count, -1, -1)).transpose(1, 2)
    samples = depth.reshape(count, -1)
    valid_depth = torch.isfinite(samples) & (samples >= min_depth) & (samples < max_depth)
    optical = rays * torch.where(valid_depth, samples, 0).unsqueeze(-1)
    world = optical @ camera_rotations.transpose(1, 2) + camera_positions.unsqueeze(1)
    local = (world - body_positions.unsqueeze(1)) @ yaw_rotations
    xy = local[..., :2]
    valid = (valid_depth & torch.isfinite(world).all(-1) & torch.isfinite(xy).all(-1)
             & (xy >= -size / 2 - 1e-6).all(-1) & (xy <= size / 2 + 1e-6).all(-1))
    indices = torch.floor((xy + size / 2) / resolution + 0.5).long().clamp(0, side - 1)
    # patterns.grid_pattern(ordering="xy") flattens X fastest, then Y.
    cells = torch.where(valid, indices[..., 1] * side + indices[..., 0], 0)
    surface = torch.full((count, side * side), -torch.inf, dtype=depth.dtype, device=depth.device)
    surface.scatter_reduce_(1, cells, torch.where(valid, world[..., 2], -torch.inf),
                            reduce="amax", include_self=True)
    observed = torch.isfinite(surface)
    heights = torch.where(observed, body_positions[:, 2:3] - surface - height_offset, 0.0)
    return heights.contiguous(), observed


@torch.no_grad()
def heightmap_world_points(
    heights: torch.Tensor, valid: torch.Tensor, body_positions: torch.Tensor, yaw_rotations: torch.Tensor,
    *, size: float = GRID_SIZE, resolution: float = GRID_RESOLUTION, height_offset: float = HEIGHT_OFFSET,
) -> torch.Tensor:
    """World-space cell centres for the valid values actually supplied to PPO."""
    side = _grid_side(size, resolution)
    if heights.ndim != 2 or heights.shape[1] != side * side or valid.shape != heights.shape:
        raise ValueError("Heights and validity must match the flattened grid.")
    axis = torch.arange(side, device=heights.device, dtype=heights.dtype) * resolution - size / 2
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((x, y, torch.zeros_like(x)), -1).reshape(1, -1, 3)
    points = grid @ yaw_rotations.transpose(1, 2) + body_positions.unsqueeze(1)
    points[..., 2] = body_positions[:, 2:3] - heights - height_offset
    return points[valid & torch.isfinite(points).all(-1)]
