"""Camera selection, stereo processing, and previews for manual rover driving.

Simulation/UI and optional perception dependencies are imported only when used.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraOptions:
    enabled: bool = False
    source: str = "event"
    stereo: bool = False
    lightstereo: bool = False
    num_envs: int = 1
    view_mode: str = "tiled"
    env_index: int = 0
    device: str = "cuda:0"
    checkpoint_path: str | None = None
    batch_size: int = 8

    @property
    def sensor_names(self) -> tuple[str, ...]:
        return ("tiled_camera_left", "tiled_camera_right") if self.stereo else ("tiled_camera",)


def add_camera_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("manual camera pipeline")
    group.add_argument("--camera_source", choices=("rgb", "event"), default=None,
                       help="Enable RGB or event cameras (legacy --enable_cameras defaults to event).")
    group.add_argument("--stereo", action="store_true", help="Use the training left/right stereo camera pair.")
    group.add_argument("--lightstereo", action="store_true",
                       help="Predict disparity from the selected source; automatically enables stereo cameras.")
    group.add_argument("--lightstereo_checkpoint", default=None, help="Optional frozen LightStereo-S weights.")
    group.add_argument("--lightstereo_batch_size", type=int, default=8, help="Stereo inference batch size (default: 8).")
    group.add_argument("--view_mode", choices=("single", "tiled"), default="tiled",
                       help="Show one environment or a tiled grid, independently of mono/stereo cameras.")
    group.add_argument("--env_index", type=int, default=0, help="Zero-based environment shown in single view mode.")


def resolve_camera_options(args: argparse.Namespace, parser: argparse.ArgumentParser) -> CameraOptions:
    if args.num_envs < 1:
        parser.error("--num_envs must be at least 1.")
    if not 0 <= args.env_index < args.num_envs:
        parser.error("--env_index must be between 0 and --num_envs - 1.")
    if args.lightstereo_batch_size < 1:
        parser.error("--lightstereo_batch_size must be at least 1.")
    checkpoint = args.lightstereo_checkpoint
    if checkpoint is not None:
        if not args.lightstereo:
            parser.error("--lightstereo_checkpoint requires --lightstereo.")
        checkpoint = str(Path(checkpoint).expanduser().resolve())
        if not Path(checkpoint).is_file():
            parser.error(f"LightStereo weights not found: {checkpoint}")
    enabled = bool(args.enable_cameras or args.camera_source is not None or args.stereo or args.lightstereo)
    return CameraOptions(
        enabled=enabled, source=args.camera_source or "event", stereo=bool(args.stereo or args.lightstereo),
        lightstereo=args.lightstereo, num_envs=args.num_envs, view_mode=args.view_mode,
        env_index=args.env_index, device=args.device, checkpoint_path=checkpoint,
        batch_size=args.lightstereo_batch_size,
    )


@dataclass(frozen=True)
class CameraFrameBatch:
    inputs: dict[str, torch.Tensor]
    disparity: torch.Tensor | None
    frame_index: int


def events_to_cd(events: torch.Tensor) -> torch.Tensor:
    """Use the training CD encoding; event preview colors are never model input."""
    return 0.5 + 0.5 * (events[..., 1:2] - events[..., 0:1])


def preview_rgba(images: torch.Tensor, *, source: str, view_mode: str, env_index: int,
                 disparity: bool = False) -> np.ndarray:
    """Create display pixels without changing source tensors or inference values."""
    values = images.detach().to(device="cpu", dtype=torch.float32).numpy()
    if disparity:
        minimum = values.min(axis=(1, 2), keepdims=True)
        span = values.max(axis=(1, 2), keepdims=True) - minimum
        values = np.divide(values - minimum, span, out=np.zeros_like(values), where=span > 1e-8)
        rgb = np.repeat(np.rint(values * 255).astype(np.uint8), 3, axis=-1)
    elif source == "event":
        rgb = np.full(values.shape, 125, dtype=np.uint8)
        rgb[values[..., 0] > 0] = (255, 0, 0)
        rgb[values[..., 1] > 0] = (0, 255, 0)
    else:
        rgb = np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)
    if view_mode == "single":
        image = rgb[env_index]
    else:
        count, height, width = rgb.shape[:3]
        columns = math.ceil(math.sqrt(count))
        rows = math.ceil(count / columns)
        image = np.zeros((rows * height, columns * width, 3), dtype=np.uint8)
        for index, tile in enumerate(rgb):
            row, column = divmod(index, columns)
            image[row * height:(row + 1) * height, column * width:(column + 1) * width] = tile
    alpha = np.full((*image.shape[:2], 1), 255, dtype=np.uint8)
    return np.ascontiguousarray(np.concatenate((image, alpha), axis=-1))


class ManualCameraPreview:
    def __init__(self, options: CameraOptions):
        import omni.ui as ui

        self.options = options
        self._providers = {}
        self._last_time = None
        self._fps = 0.0
        self._window = ui.Window("Manual Camera Preview", width=1100 if options.lightstereo else 760, height=380)
        with self._window.frame:
            with ui.VStack(spacing=8):
                layout = "stereo" if options.stereo else "mono"
                ui.Label(f"{options.source.upper()} | {layout} | {options.view_mode} environment view", height=24)
                with ui.HStack(spacing=10):
                    labels = ("Left", "Right") if options.stereo else ("Camera",)
                    panels = list(zip(options.sensor_names, labels))
                    if options.lightstereo:
                        panels.append(("disparity", "LightStereo disparity (display contrast)"))
                    for name, label in panels:
                        with ui.VStack(spacing=5):
                            ui.Label(label, height=22)
                            provider = ui.ByteImageProvider()
                            self._providers[name] = provider
                            ui.ImageWithProvider(provider, height=260,
                                                 fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)
                self._status = ui.Label("Waiting for camera frames...", height=36, word_wrap=True)
        self.clear()

    @staticmethod
    def _set_image(provider, rgba):
        provider.set_bytes_data(rgba.reshape(-1).data, [rgba.shape[1], rgba.shape[0]])

    def clear(self):
        self._last_time = None
        self._fps = 0.0
        self._status.text = "Waiting for camera frames..."
        black = np.array([[[0, 0, 0, 255]]], dtype=np.uint8)
        for provider in self._providers.values():
            self._set_image(provider, black)

    def update(self, frame: CameraFrameBatch):
        if self._window is None or not self._window.visible:
            return
        now = time.perf_counter()
        if self._last_time is not None and now > self._last_time:
            fps = 1.0 / (now - self._last_time)
            self._fps = fps if self._fps == 0 else 0.9 * self._fps + 0.1 * fps
        self._last_time = now
        for name, images in frame.inputs.items():
            self._set_image(self._providers[name], preview_rgba(
                images, source=self.options.source, view_mode=self.options.view_mode,
                env_index=self.options.env_index,
            ))
        info = f"Frame {frame.frame_index} | {self.options.num_envs} environments | {self._fps:.1f} FPS"
        if frame.disparity is not None:
            self._set_image(self._providers["disparity"], preview_rgba(
                frame.disparity, source=self.options.source, view_mode=self.options.view_mode,
                env_index=self.options.env_index, disparity=True,
            ))
            info += f" | disparity / 192: {frame.disparity.min().item():.4f} to {frame.disparity.max().item():.4f}"
        self._status.text = info

    def close(self):
        if self._window is not None:
            self._window.visible = False
            self._window = None
        self._providers.clear()


def _event_interface(**kwargs):
    from EventCameraInterfaceGPU import EventCameraInterfaceGPU
    return EventCameraInterfaceGPU(**kwargs)


def _stereo_model(**kwargs):
    from rover_envs.utils.lightstereo import FrozenLightStereoS
    return FrozenLightStereoS(**kwargs)


class ManualCameraPipeline:
    def __init__(self, scene, sim, options: CameraOptions, *, event_factory=None,
                 stereo_factory=None, preview_factory=None):
        self.scene, self.sim, self.options = scene, sim, options
        self._event_factory = event_factory or _event_interface
        self._interfaces = {}
        self.perception = None
        self.preview = None
        self.latest = None
        self._frame_index = 0
        if not options.enabled:
            return
        if options.lightstereo and not options.stereo:
            raise ValueError("LightStereo requires the stereo camera pair.")
        missing = set(options.sensor_names) - set(scene.sensors)
        if missing:
            raise ValueError(f"Camera sensors missing from the scene: {sorted(missing)}")
        try:
            self._create_event_interfaces()
            if options.lightstereo:
                self.perception = (stereo_factory or _stereo_model)(
                    device=options.device, checkpoint_path=options.checkpoint_path, batch_size=options.batch_size,
                )
            self.preview = (preview_factory or ManualCameraPreview)(options)
        except Exception:
            self.close()
            raise

    def _create_event_interfaces(self):
        if self.options.enabled and self.options.source == "event":
            for name in self.options.sensor_names:
                self._interfaces[name] = self._event_factory(
                    scene=self.scene, sim=self.sim, enable_ui=False,
                    device=self.options.device, sensor_name=name,
                )

    def _close_event_interfaces(self):
        interfaces, self._interfaces = self._interfaces, {}
        for interface in interfaces.values():
            try:
                interface.close()
            except Exception:
                LOGGER.exception("Could not close an event-camera interface")

    def update(self, *, dt_us: int) -> CameraFrameBatch | None:
        if not self.options.enabled:
            return None
        raw = {name: self.scene.sensors[name].data.output.get("rgb") for name in self.options.sensor_names}
        if any(image is None for image in raw.values()):
            self.latest = None
            return None
        sizes = []
        for image in raw.values():
            if image.ndim != 4 or image.shape[-1] < 3 or image.shape[0] != self.options.num_envs:
                raise ValueError(f"Expected batched RGB camera output, got {image.shape}.")
            sizes.append(image.shape[:3])
        if len(set(sizes)) != 1:
            raise ValueError("Stereo camera frames must have matching shapes.")
        if self.options.source == "event":
            for interface in self._interfaces.values():
                interface.update(dt_us=dt_us)
            inputs = {name: interface.get_cached_events() for name, interface in self._interfaces.items()}
        else:
            inputs = {name: image[..., :3].to(dtype=torch.float32) / 255.0 for name, image in raw.items()}
        if any(image is None for image in inputs.values()):
            self.latest = None
            return None
        disparity = None
        if self.perception is not None:
            left, right = (inputs[name] for name in self.options.sensor_names)
            if self.options.source == "rgb":
                disparity = self.perception.infer_rgb(left, right)
            else:
                disparity = self.perception(torch.cat((events_to_cd(left), events_to_cd(right)), dim=-1))
        self._frame_index += 1
        frame = CameraFrameBatch(inputs, disparity, self._frame_index)
        self.latest = frame
        self.preview.update(frame)
        return frame

    def reset(self):
        self.latest = None
        self._frame_index = 0
        self._close_event_interfaces()
        try:
            self._create_event_interfaces()
            if self.preview is not None:
                self.preview.clear()
        except Exception:
            self.close()
            raise

    def close(self):
        try:
            if self.preview is not None:
                self.preview.close()
        finally:
            self.preview = None
            self._close_event_interfaces()
            self.perception = None
            self.latest = None
