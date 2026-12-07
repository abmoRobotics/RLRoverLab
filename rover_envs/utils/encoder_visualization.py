"""Optional inspection of the CD policy encoder during real rollout forwards."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class EncoderSnapshot:
    input_image: torch.Tensor
    feature_maps: torch.Tensor
    latent: torch.Tensor
    env_index: int
    stage_index: int
    forward_index: int


class EncoderActivationCapture:
    """Capture one rover during inference without retaining graphs or running the encoder again."""

    def __init__(self, policy: nn.Module, num_envs: int, env_index: int = 0, update_interval: int = 10):
        encoder = getattr(policy, "encoder", None)
        if not isinstance(encoder, nn.Module) or not all(
            hasattr(encoder, name) for name in ("encoder_layers", "input_height", "input_width", "input_channels")
        ):
            raise ValueError("Encoder visualization requires a CD CNN policy, such as AAURoverCDStereoEnv-v0.")
        self._stages = [layer for layer in encoder.encoder_layers if isinstance(layer, nn.MaxPool2d)]
        if not self._stages:
            raise ValueError("The policy encoder has no convolution pooling stages to visualize.")
        if num_envs < 1 or not 0 <= env_index < num_envs:
            raise ValueError(f"Encoder visualization rover index must be between 0 and {num_envs - 1}.")
        if update_interval < 1:
            raise ValueError("Encoder visualization update interval must be at least 1.")

        self.num_envs = num_envs
        self.env_index = env_index
        self.stage_index = len(self._stages) - 1
        self.update_interval = update_interval
        self.input_shape = (encoder.input_height, encoder.input_width, encoder.input_channels)
        self.enabled = True
        self.latest_snapshot: EncoderSnapshot | None = None
        self._forward_index = 0
        self._force_capture = False
        self._capture_forward = False
        self._pending_input = None
        self._pending_maps = None
        self._handles = [encoder.register_forward_pre_hook(self._begin_forward)]
        for stage_index, stage in enumerate(self._stages):
            self._handles.append(stage.register_forward_hook(self._stage_hook(stage_index)))
        self._handles.append(encoder.register_forward_hook(self._end_forward))

    def set_env_index(self, env_index: int):
        if not 0 <= env_index < self.num_envs:
            raise ValueError(f"Rover index must be between 0 and {self.num_envs - 1}.")
        self.env_index = env_index
        self._force_capture = True

    def set_stage_index(self, stage_index: int):
        if not 0 <= stage_index < len(self._stages):
            raise ValueError(f"Stage index must be between 0 and {len(self._stages) - 1}.")
        self.stage_index = stage_index
        self._force_capture = True

    def _is_enabled(self):
        return self.enabled

    def _begin_forward(self, module, inputs):
        self._capture_forward = False
        if torch.is_grad_enabled() or not self._is_enabled():
            return
        encoder_input = inputs[0]
        if encoder_input.shape[0] != self.num_envs:
            return
        self._forward_index += 1
        if not self._force_capture and (self._forward_index - 1) % self.update_interval:
            return
        self._force_capture = False
        self._capture_forward = True
        self._pending_input = encoder_input[self.env_index].detach().reshape(self.input_shape).to(
            device="cpu", dtype=torch.float32, copy=True
        )
        self._pending_maps = None

    def _stage_hook(self, stage_index: int):
        def capture_stage(module, inputs, output):
            if self._capture_forward and stage_index == self.stage_index:
                self._pending_maps = output[self.env_index].detach().to(device="cpu", dtype=torch.float32, copy=True)

        return capture_stage

    def _end_forward(self, module, inputs, output):
        if not self._capture_forward:
            return
        self._capture_forward = False
        if self._pending_maps is not None:
            self.latest_snapshot = EncoderSnapshot(
                input_image=self._pending_input,
                feature_maps=self._pending_maps,
                latent=output[self.env_index].detach().to(device="cpu", dtype=torch.float32, copy=True),
                env_index=self.env_index,
                stage_index=self.stage_index,
                forward_index=self._forward_index,
            )
            self.on_snapshot(self.latest_snapshot)
        self._pending_input = None
        self._pending_maps = None

    def on_snapshot(self, snapshot: EncoderSnapshot):
        """Handle a captured sample; subclasses can display it without recomputing the policy."""

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.latest_snapshot = None
        self._pending_input = None
        self._pending_maps = None
        self._capture_forward = False
        self.enabled = False


def feature_maps_to_rgba(feature_maps: np.ndarray) -> np.ndarray:
    """Tile channels in row-major order with independent per-channel contrast normalization."""
    maps = np.nan_to_num(np.asarray(feature_maps, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    channel_count, height, width = maps.shape
    minimum = maps.min(axis=(1, 2), keepdims=True)
    extent = maps.max(axis=(1, 2), keepdims=True) - minimum
    normalized = np.divide(maps - minimum, extent, out=np.zeros_like(maps), where=extent > 0)
    grayscale = np.rint(normalized * 255).astype(np.uint8)
    columns = math.ceil(math.sqrt(channel_count))
    rows = math.ceil(channel_count / columns)
    padding = 2
    rgba = np.full((rows * (height + padding), columns * (width + padding), 4), 30, dtype=np.uint8)
    rgba[..., 3] = 255
    for channel_index, image in enumerate(grayscale):
        row, column = divmod(channel_index, columns)
        row_start, column_start = row * (height + padding), column * (width + padding)
        rgba[row_start : row_start + height, column_start : column_start + width, :3] = image[..., None]
    return rgba


def latent_to_rgba(latent: np.ndarray) -> np.ndarray:
    """Draw a signed bar for each latent component using a symmetric per-frame scale."""
    values = np.nan_to_num(np.asarray(latent, dtype=np.float32).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    height, bar_width = 100, 10
    rgba = np.full((height, len(values) * bar_width, 4), 30, dtype=np.uint8)
    rgba[..., 3] = 255
    center = height // 2
    rgba[center, :, :3] = 120
    scale = max(float(np.abs(values).max()), 1e-8)
    for feature_index, value in enumerate(values):
        bar_height = int(round(abs(float(value)) / scale * (center - 1)))
        column = feature_index * bar_width
        if value >= 0:
            rgba[center - bar_height : center, column : column + bar_width - 2, :3] = (40, 190, 255)
        else:
            rgba[center + 1 : center + 1 + bar_height, column : column + bar_width - 2, :3] = (255, 120, 70)
    return rgba


class EncoderVisualizer(EncoderActivationCapture):
    """Show policy activations inside the environment's Scene Debug Visualization panel."""

    def __init__(
        self, policy: nn.Module, num_envs: int, env_window, env_index: int = 0, update_interval: int = 10,
        input_label: str | None = None,
    ):
        elements = getattr(env_window, "ui_window_elements", {})
        if "debug_vstack" not in elements or "viewer_env_index" not in elements:
            raise ValueError(
                "Encoder visualization requires the IsaacLab Scene Debug Visualization panel."
                " Run with --viz kit and an environment UI window enabled."
            )

        import omni.ui as ui

        self._env_window = env_window
        self._input_label = input_label
        self._section_frame = None
        self._content_frame = None
        self._env_selection_model = elements["viewer_env_index"]
        self._env_selection_callback = None
        self._toggle_model = ui.SimpleBoolModel(True)
        self._toggle_callback = None
        self._stage_model = None
        self._stage_callback = None
        super().__init__(policy, num_envs, env_index, update_interval)
        try:
            self._input_provider = ui.ByteImageProvider()
            self._feature_provider = ui.ByteImageProvider()
            self._latent_provider = ui.ByteImageProvider()
            # The environment UI already exists by the time the training script creates the policy.
            # Append to its debug stack without rebuilding the other managers or creating a window.
            with elements["debug_vstack"]:
                self._section_frame = ui.Frame(height=0)
                with self._section_frame:
                    with ui.VStack(spacing=5, height=0):
                        with ui.HStack(height=24):
                            ui.Label("Policy Encoder", width=150)
                            ui.CheckBox(
                                self._toggle_model,
                                width=20,
                                tooltip="Show live policy encoder activations for the selected environment.",
                            )
                        self._content_frame = ui.Frame(height=0)
                        with self._content_frame:
                            self._build_content(ui)
            self._toggle_callback = self._toggle_model.add_value_changed_fn(
                lambda model: self.set_debug_vis(model.get_value_as_bool())
            )
            self._env_selection_callback = self._env_selection_model.add_value_changed_fn(
                lambda model: self.set_env_index(model.get_value_as_int() - 1)
            )
            # Isaac Lab's shared Environment Index control is 1-based; the CLI and capture are 0-based.
            if self._env_selection_model.get_value_as_int() != env_index + 1:
                self._env_selection_model.set_value(env_index + 1)
            elements["policy_encoder_panel"] = self._section_frame
        except Exception:
            self.close()
            raise

    def _build_content(self, ui):
        with ui.VStack(spacing=8, height=0):
            ui.Label("Live actor encoder; follows Environment Index in Viewer Settings.", height=40, word_wrap=True)
            with ui.HStack(height=24):
                ui.Label("Stage", width=60)
                stage_selector = ui.ComboBox(
                    self.stage_index, *(f"Stage {index + 1}" for index in range(len(self._stages)))
                )
                self._stage_model = stage_selector.model
                self._stage_callback = self._stage_model.add_item_changed_fn(
                    lambda model, item: self.set_stage_index(model.get_item_value_model().get_value_as_int())
                )
            self._status_label = ui.Label("Waiting for a policy rollout...", height=50, word_wrap=True)
            input_label = self._input_label or ("CD input: left | right" if self.input_shape[-1] == 2 else "CD input")
            ui.Label(input_label, height=40 if self._input_label else 20, word_wrap=True)
            self._image_widget(ui, self._input_provider, 180)
            self._feature_label = ui.Label("Convolution feature maps", height=40, word_wrap=True)
            self._image_widget(ui, self._feature_provider, 320)
            ui.Label(
                "Tiles are channels in row-major order, starting at 0. Each tile has its own contrast scale.",
                height=50,
                word_wrap=True,
            )
            self._latent_label = ui.Label("Encoder latent vector", height=50, word_wrap=True)
            self._image_widget(ui, self._latent_provider, 120)
            ui.Label(
                "Latent bars: cyan positive, orange negative; zero at center. Scale adjusts per frame."
                " These are learned features, not a depth map or obstacle mask.",
                height=70,
                word_wrap=True,
            )

    def set_debug_vis(self, enabled: bool):
        self.enabled = enabled
        self._content_frame.visible = enabled
        if enabled:
            self._force_capture = True

    @staticmethod
    def _image_widget(ui, provider, height):
        return ui.ImageWithProvider(
            provider,
            height=height,
            fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT,
        )

    def _is_enabled(self):
        return self.enabled and self._section_frame is not None and self._env_window.ui_window.visible

    @staticmethod
    def _set_image(provider, rgba):
        provider.set_bytes_data(rgba.reshape(-1).data, [rgba.shape[1], rgba.shape[0]])

    def on_snapshot(self, snapshot: EncoderSnapshot):
        image = snapshot.input_image.numpy()
        image = np.concatenate([image[..., channel] for channel in range(image.shape[-1])], axis=1)
        grayscale = np.rint(np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
        rgba = np.repeat(grayscale[..., None], 4, axis=-1)
        rgba[..., 3] = 255
        self._set_image(self._input_provider, rgba)
        self._set_image(self._feature_provider, feature_maps_to_rgba(snapshot.feature_maps.numpy()))
        self._set_image(self._latent_provider, latent_to_rgba(snapshot.latent.numpy()))
        self._status_label.text = (
            f"Rover {snapshot.env_index} | policy forward {snapshot.forward_index} | "
            f"capture every {self.update_interval} rollout forwards; optimizer minibatches are excluded"
        )
        channels, height, width = snapshot.feature_maps.shape
        self._feature_label.text = (
            f"Stage {snapshot.stage_index + 1}: {channels} channels, each {height} x {width} | "
            f"raw range [{snapshot.feature_maps.min().item():.4g}, {snapshot.feature_maps.max().item():.4g}]"
        )
        self._latent_label.text = (
            f"Latent: {snapshot.latent.numel()} values | min {snapshot.latent.min().item():.4g} | "
            f"max {snapshot.latent.max().item():.4g} | mean {snapshot.latent.mean().item():.4g} | "
            f"std {snapshot.latent.std(unbiased=False).item():.4g}"
        )

    def close(self):
        super().close()
        if self._env_selection_callback is not None:
            self._env_selection_model.remove_value_changed_fn(self._env_selection_callback)
            self._env_selection_callback = None
        if self._toggle_callback is not None:
            self._toggle_model.remove_value_changed_fn(self._toggle_callback)
            self._toggle_callback = None
        if self._stage_callback is not None:
            self._stage_model.remove_item_changed_fn(self._stage_callback)
            self._stage_callback = None
        if self._section_frame is not None:
            elements = self._env_window.ui_window_elements
            if elements.get("policy_encoder_panel") is self._section_frame:
                elements.pop("policy_encoder_panel")
            self._section_frame.visible = False
            self._section_frame.clear()
            self._section_frame.destroy()
            self._section_frame = None
