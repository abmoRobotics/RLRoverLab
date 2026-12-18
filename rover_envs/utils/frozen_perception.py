"""Frozen exported-model loading and recorded-camera checks shared by manual and RL perception."""

import time

import numpy as np
import torch


def as_torch(value):
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (np.ndarray, int, float, list, tuple)):
        return torch.as_tensor(value)
    import warp as wp
    return wp.to_torch(value)


def load_frozen_model(path, device):
    start = time.perf_counter()
    print(f'[StoneLab] Reading {path}...', flush=True)
    program = torch.export.load(path)
    print(f'[StoneLab] Archive read in {time.perf_counter()-start:.2f}s; creating inference module...', flush=True)
    model = program.module().requires_grad_(False)
    print(f'[StoneLab] Moving {path.name} to {device}...', flush=True)
    model = model.to(device)
    print(f'[StoneLab] {path.name} ready in {time.perf_counter()-start:.2f}s.', flush=True)
    return model


def validate_recorded_cameras(contract, scene, names, *, required=False):
    recorded = contract.get('geometry', {}).get('recorded_calibration', {})
    if not recorded:
        if required:
            raise ValueError('This model requires recorded stereo camera calibration.')
        return
    from isaaclab.utils.math import matrix_from_quat
    intrinsics, transforms = [], []
    for name in names:
        sensor = scene.sensors[name]
        intrinsics.append(as_torch(sensor.data.intrinsic_matrices)[0].double().cpu())
        transform = torch.eye(4, dtype=torch.float64)
        rotation = matrix_from_quat(torch.tensor(sensor.cfg.offset.rot, dtype=torch.float64))
        transform[:3, :3] = rotation @ torch.diag(torch.tensor([1., -1., -1.], dtype=torch.float64))
        transform[:3, 3] = torch.tensor(sensor.cfg.offset.pos, dtype=torch.float64)
        transforms.append(transform)
    k, t = torch.stack(intrinsics), torch.stack(transforms)
    if not any(cal.get('calibration_valid')
               and torch.allclose(k, torch.tensor(cal['intrinsics'], dtype=torch.float64), atol=1e-4, rtol=0)
               and torch.allclose(t, torch.tensor(cal['body_from_optical'], dtype=torch.float64), atol=1e-5, rtol=0)
               for cal in recorded.values()):
        raise ValueError('Live camera calibration differs from the StoneLab export.')
