"""Frozen LightStereo-S inference and configuration, imported without optional dependencies."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

LOGGER = logging.getLogger(__name__)
MAX_DISPARITY = 192
CHECKPOINT_REVISION = "93a317f76e577f71d2bf3dba58feba3ee0b6cc0a"
CHECKPOINT_SHA256 = "e34b6aaa646217d03abcaa4f438dd02404711fe2bcee10eb59a6aff71f2ca02f"
CHECKPOINT_URL = (
    f"https://huggingface.co/XiandaGuo/OpenStereo/resolve/{CHECKPOINT_REVISION}/"
    "checkpoint/LightStereo/LightStereo-S-SceneFlow.ckpt"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_lightstereo_checkpoint(checkpoint_path: str | None = None) -> Path:
    """Find explicit weights or download the pinned, checksum-verified official checkpoint."""
    if checkpoint_path is not None:
        path = Path(checkpoint_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"LightStereo-S weights not found: {path}")
        return path

    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    path = cache_root / "rlroverlab/models/pretrained_checkpoints/LightStereo-S/LightStereo-S-SceneFlow.ckpt"
    if path.is_file():
        if _sha256(path) != CHECKPOINT_SHA256:
            raise RuntimeError(f"LightStereo-S cache checksum mismatch. Remove {path} and retry.")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        temporary_path = Path(stream.name)
    try:
        LOGGER.info("Downloading pretrained LightStereo-S weights to %s", path)
        torch.hub.download_url_to_file(CHECKPOINT_URL, str(temporary_path), progress=True)
        if _sha256(temporary_path) != CHECKPOINT_SHA256:
            raise RuntimeError("Downloaded LightStereo-S weights failed checksum verification.")
        temporary_path.replace(path)
    except Exception as error:
        raise RuntimeError(
            "Could not download pretrained LightStereo-S. Check network access or pass"
            " --lightstereo_checkpoint /path/to/LightStereo-S-SceneFlow.ckpt."
        ) from error
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


class _ModelConfig(dict):
    def __getattr__(self, name):
        return self[name]


class FrozenLightStereoS:
    """One pretrained stereo model, shared across a batch of rover observations.

    ``__call__`` takes packed NHWC CD images with left/right in the last dimension.
    ``infer_rgb`` takes separate NHWC RGB images in [0, 1].
    Outputs are left-aligned NHWC float32 disparity maps in [0, 1] (pixel disparity / 192).
    """

    def __init__(self, device: str | torch.device, checkpoint_path: str | None = None, batch_size: int = 8):
        if batch_size < 1:
            raise ValueError("LightStereo inference batch size must be at least 1.")
        try:
            from rover_envs.third_party.lightstereo.lightstereo import LightStereo
        except ImportError as error:
            raise ImportError(
                "LightStereo-S dependencies are missing. Install them with: pip install -e '.[lightstereo]'"
            ) from error

        self.device = torch.device(device)
        self.batch_size = batch_size
        self.checkpoint_path = resolve_lightstereo_checkpoint(checkpoint_path)
        self.checkpoint_sha256 = _sha256(self.checkpoint_path)
        config = _ModelConfig(MAX_DISP=MAX_DISPARITY, LEFT_ATT=True, AGGREGATION_BLOCKS=[1, 2, 4], EXPANSE_RATIO=4)
        self.model = LightStereo(config)
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        state = checkpoint.get("model_state", checkpoint.get("state_dict", checkpoint))
        state = {name.removeprefix("module."): value for name, value in state.items()}
        try:
            self.model.load_state_dict(state, strict=True)
        except RuntimeError as error:
            raise ValueError(f"Checkpoint is incompatible with LightStereo-S: {self.checkpoint_path}") from error
        self.model.requires_grad_(False).eval().to(self.device)
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        LOGGER.info(
            "Frozen LightStereo-S loaded: %s | SHA256 %s | device %s | inference batch %d",
            self.checkpoint_path, self.checkpoint_sha256, self.device, self.batch_size,
        )

    def _prepare_pair(self, images: torch.Tensor):
        images = images.to(device=self.device, dtype=torch.float32).permute(0, 3, 1, 2)
        height, width = images.shape[-2:]
        pad_top, pad_right = (-height) % 32, (-width) % 32
        images = F.pad(images, (0, pad_right, pad_top, 0), mode="replicate")
        left = (images[:, 0:1].repeat(1, 3, 1, 1) - self._mean) / self._std
        right = (images[:, 1:2].repeat(1, 3, 1, 1) - self._mean) / self._std
        return {"left": left, "right": right}, pad_top

    def _prepare_rgb_pair(self, left: torch.Tensor, right: torch.Tensor):
        height, width = left.shape[1:3]
        pad_top, pad_right = (-height) % 32, (-width) % 32
        pair = {}
        for name, image in (("left", left), ("right", right)):
            image = image.to(device=self.device, dtype=torch.float32).permute(0, 3, 1, 2)
            image = F.pad(image, (0, pad_right, pad_top, 0), mode="replicate")
            pair[name] = (image - self._mean) / self._std
        return pair, pad_top

    @torch.no_grad()
    def infer_rgb(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """Predict disparity from matching (N, H, W, 3) RGB tensors in [0, 1]."""
        if (left.ndim != 4 or left.shape[-1] != 3 or min(left.shape[:3]) < 1
                or right.shape != left.shape):
            raise ValueError(f"LightStereo-S expects matching (N, H, W, 3) RGB pairs, got {left.shape}, {right.shape}.")
        for image in (left, right):
            if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
                raise ValueError("LightStereo-S RGB input must be finite and normalized to [0, 1].")
        height, width = left.shape[1:3]
        self.model.eval()
        predictions = []
        with torch.backends.cudnn.flags(allow_tf32=False):
            for left_batch, right_batch in zip(left.split(self.batch_size), right.split(self.batch_size)):
                pair, pad_top = self._prepare_rgb_pair(left_batch, right_batch)
                disparity = self.model(pair)["disp_pred"][:, :, pad_top : pad_top + height, :width]
                predictions.append(disparity)
        disparity = torch.cat(predictions, dim=0)
        if not torch.isfinite(disparity).all():
            raise RuntimeError("LightStereo-S produced non-finite disparity predictions.")
        return (disparity.clamp(0, MAX_DISPARITY) / MAX_DISPARITY).permute(0, 2, 3, 1).contiguous().to(
            device=left.device, dtype=torch.float32
        )

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[-1] != 2 or images.shape[0] < 1:
            raise ValueError(f"LightStereo-S expects (num_envs, height, width, 2) CD frames, got {images.shape}.")
        if not torch.isfinite(images).all():
            raise ValueError("LightStereo-S received non-finite CD input.")
        height, width = images.shape[1:3]
        self.model.eval()
        predictions = []
        # Keep FP32 matching stable across inference batch sizes. Restore the caller's
        # precision settings before PPO runs its own networks.
        with torch.backends.cudnn.flags(allow_tf32=False):
            for batch in images.split(self.batch_size):
                pair, pad_top = self._prepare_pair(batch)
                disparity = self.model(pair)["disp_pred"][:, :, pad_top : pad_top + height, :width]
                predictions.append(disparity)
        disparity = torch.cat(predictions, dim=0)
        if not torch.isfinite(disparity).all():
            raise RuntimeError("LightStereo-S produced non-finite disparity predictions.")
        return (disparity.clamp(0, MAX_DISPARITY) / MAX_DISPARITY).permute(0, 2, 3, 1).contiguous().to(
            device=images.device, dtype=torch.float32
        )


def configure_lightstereo_observation(env_cfg, checkpoint_path=None, batch_size=None):
    """Apply optional CLI overrides without importing timm or loading any weights."""
    term = getattr(env_cfg.observations.policy, "stereo_disparity", None)
    if term is None:
        if checkpoint_path is not None or batch_size is not None:
            raise ValueError("--lightstereo_* options require the AAURoverCDStereoLightStereoEnv-v0 task.")
        return
    if checkpoint_path is not None:
        term.params["checkpoint_path"] = str(Path(checkpoint_path).expanduser().resolve())
    if batch_size is not None:
        if batch_size < 1:
            raise ValueError("--lightstereo_batch_size must be at least 1.")
        term.params["inference_batch_size"] = batch_size
