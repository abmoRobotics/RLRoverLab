"""Shared frozen stereo CD depth inference and reproducible height-map policy pairing."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import torch

from rover_envs.utils.frozen_perception import load_frozen_model, validate_recorded_cameras


def inspect_depth_export(directory):
    directory = Path(directory).expanduser().resolve()
    if not (directory/'depth.pt2').is_file() or not (directory/'contract.json').is_file():
        raise ValueError('Supply a depth export directory containing depth.pt2 and contract.json.')
    contract = json.loads((directory/'contract.json').read_text())
    expected = {'dtype': 'float32', 'layout': 'BCHW', 'shape': [None, 2, 180, 320],
                'channels': ['left', 'right'], 'values': {'off': 0., 'neutral': .5, 'on': 1.},
                'internal_normalization': '2 * cd - 1', 'resize': 'none'}
    if (contract.get('format_version') != 1 or contract.get('architecture') != 'stereo_depth_v1'
            or contract.get('representation') != 'stereo_cd_ternary_v1'
            or any(contract.get('input', {}).get(key) != value for key, value in expected.items())
            or contract.get('depth_range_m') != [.1, 10.] or contract.get('smoke_only')
            or contract.get('trained_epochs', 0) < 1):
        raise ValueError('Depth inference requires a trained 320x180 stereo CD depth export for 0.1–10 m.')
    units = {'depth_m': 'axial metres', 'error_scale_px': 'native disparity pixels; Laplace scale',
             'in_range_probability': 'probability of an in-range surface; not error confidence'}
    for name, unit in units.items():
        output = contract.get('outputs', {}).get(name, {})
        if (output.get('shape') != [None, 2, 180, 320] or output.get('channels') != ['left', 'right']
                or output.get('view') != 'both' or output.get('dtype') != 'float32' or output.get('units') != unit):
            raise ValueError('Re-export depth with --target depth --depth_views both for stereo depth inference.')
    geometry = contract.get('geometry', {})
    fb = geometry.get('focal_baseline_px_m', 0.)
    if not math.isfinite(fb) or fb <= 0 or not geometry.get('recorded_calibration'):
        raise ValueError('Depth export requires recorded stereo calibration.')
    return directory, contract


class FrozenDepth:
    def __init__(self, directory, device):
        directory, self.contract = inspect_depth_export(directory)
        self.device = torch.device(device)
        self.model = load_frozen_model(directory/'depth.pt2', self.device)
        self.calls = 0

    def validate_cameras(self, scene, names):
        validate_recorded_cameras(self.contract, scene, names, required=True)

    @torch.no_grad()
    def __call__(self, cd):
        if cd.ndim != 4 or tuple(cd.shape[1:]) != (180, 320, 2) or cd.shape[0] < 1:
            raise ValueError('Depth requires packed (N,180,320,2) left/right CD inputs.')
        if not ((cd == 0) | (cd == .5) | (cd == 1)).all():
            raise ValueError('Depth inputs must be ternary CD images.')
        output = self.model(cd.to(self.device, dtype=torch.float32).permute(0, 3, 1, 2).contiguous())
        expected = {'depth_m', 'error_scale_px', 'in_range_probability'}
        if (set(output) != expected
                or any(value.shape != (len(cd), 2, 180, 320) or not torch.isfinite(value).all()
                       for value in output.values())
                or (output['depth_m'] <= 0).any() or (output['error_scale_px'] <= 0).any()
                or (output['in_range_probability'] < 0).any() or (output['in_range_probability'] > 1).any()):
            raise RuntimeError('Invalid StoneLab stereo depth output.')
        self.calls += 1
        return output


def valid_depth(value):
    return torch.isfinite(value) & (value >= .1) & (value < 10.)


def accepted_depth(depth, probability):
    return valid_depth(depth) & (probability >= .5)


TASK_ID = "AAURoverStereoDepthHeightmapSimOriEnv-v0"
SIGNATURE_BUFFER = "stereo_depth_perception_signature"
PROJECTION_SETTINGS = {
    "view": "left", "min_depth_m": .1, "max_depth_m": 10., "in_range_threshold": .5,
    "grid_size_m": 5., "grid_resolution_m": .05, "height_offset_m": .26878,
    "orientation": "simulator", "overlap": "highest_surface", "unknown_height": 0.,
}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_depth_perception(directory):
    """Fingerprint the actual standalone export and the task's projection settings."""
    directory, contract = inspect_depth_export(directory)
    manifest = {
        "format_version": 1, "depth_sha256": _sha256(directory / "depth.pt2"),
        "contract_sha256": _sha256(directory / "contract.json"), "projection": dict(PROJECTION_SETTINGS),
    }
    manifest["signature"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    bundle = directory / "bundle.json"
    if bundle.exists() and json.loads(bundle.read_text()) != manifest:
        raise ValueError("Stereo depth perception bundle checksum or projection settings mismatch.")
    return {**manifest, "directory": str(directory), "contract": contract}


def resolve_depth_export(directory=None, checkpoint=None):
    if directory is not None:
        return Path(directory).expanduser().resolve()
    if checkpoint is not None:
        checkpoint = Path(checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Stereo depth checkpoint not found: {checkpoint}")
        candidates = [parent / "perception" for parent in (checkpoint.parent, checkpoint.parent.parent)]
        for candidate in candidates:
            if (candidate / "bundle.json").is_file() and (candidate / "depth.pt2").is_file():
                return candidate
        searched = ", ".join(str(path) for path in candidates)
        raise ValueError(f"No depth bundle for {checkpoint}. Searched: {searched}. "
                         "Supply --depth_export with the matching perception directory.")
    raise ValueError(f"{TASK_ID} requires --depth_export, or --checkpoint with its perception/ bundle.")


def bundle_depth_export(info, destination):
    """Keep the frozen export with its PPO run; exclude snapshots and validation artifacts."""
    destination = Path(destination).resolve()
    if destination.exists():
        if inspect_depth_perception(destination)["signature"] != info["signature"]:
            raise ValueError("This run already contains a different stereo depth model.")
        return destination
    destination.mkdir(parents=True)
    for name in ("depth.pt2", "contract.json"):
        shutil.copyfile(Path(info["directory"]) / name, destination / name)
    manifest = {key: value for key, value in info.items() if key not in ("directory", "contract")}
    (destination / "bundle.json").write_text(json.dumps(manifest, indent=2) + "\n")
    inspect_depth_perception(destination)
    return destination


def bind_depth_models(models, info):
    """Persist perception identity in both PPO models and guard direct checkpoint loads."""
    signature = torch.tensor(list(bytes.fromhex(info["signature"])), dtype=torch.uint8)
    for model in models.values():
        model.register_buffer(SIGNATURE_BUFFER, signature.to(next(model.parameters()).device))

        def verify(module, state, prefix, metadata, strict, missing, unexpected, errors):
            found = state.get(prefix + SIGNATURE_BUFFER)
            expected = getattr(module, SIGNATURE_BUFFER)
            if found is None or not torch.equal(found.cpu(), expected.cpu()):
                errors.append("PPO checkpoint has a different or unspecified stereo depth perception identity.")

        model.register_load_state_dict_pre_hook(verify)


def verify_depth_checkpoint(checkpoint, info):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected = torch.tensor(list(bytes.fromhex(info["signature"])), dtype=torch.uint8)
    for name in ("policy", "value"):
        found = state.get(name, {}).get(SIGNATURE_BUFFER)
        if found is None or not torch.equal(found.cpu(), expected):
            raise ValueError(f"Checkpoint {name} has a different or unspecified stereo depth perception identity.")


def configure_depth_observation(env_cfg, directory=None, checkpoint=None):
    """Apply --depth_export only to the stereo depth height-map task."""
    term = getattr(env_cfg.observations.policy, "height_scan", None)
    if term is None or "export_directory" not in term.params:
        if directory is not None:
            raise ValueError(f"--depth_export requires {TASK_ID}.")
        return None
    directory = resolve_depth_export(directory or term.params["export_directory"], checkpoint)
    info = inspect_depth_perception(directory)
    if checkpoint is not None:
        verify_depth_checkpoint(checkpoint, info)
    term.params["export_directory"] = str(directory)
    return info
