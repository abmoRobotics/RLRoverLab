"""CPU-only regression checks; no Isaac Sim, UI, weights, or CUDA initialization."""

import argparse
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "07_gpu_event_RGB"))

import numpy as np
import torch

from manual_camera_pipeline import (
    CameraOptions,
    ManualCameraPipeline,
    add_camera_arguments,
    events_to_cd,
    preview_rgba,
    resolve_camera_options,
)
from rover_envs.utils.lightstereo import FrozenLightStereoS

torch.set_num_threads(1)


def options_for(*arguments):
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--enable_cameras", action="store_true")
    parser.add_argument("--device", default="cpu")
    add_camera_arguments(parser)
    return resolve_camera_options(parser.parse_args(arguments), parser)


def make_scene(options):
    sensors = {}
    for index, name in enumerate(options.sensor_names):
        rgba = torch.zeros((options.num_envs, 2, 3, 4), dtype=torch.uint8)
        rgba[..., :3] = torch.tensor([255, 128, 0] if index == 0 else [0, 64, 255], dtype=torch.uint8)
        rgba[..., 3] = 17
        sensors[name] = SimpleNamespace(data=SimpleNamespace(output={"rgb": rgba}))
    return SimpleNamespace(sensors=sensors)


class PreviewSpy:
    def __init__(self, options):
        self.frames = []
        self.cleared = 0
        self.closed = False

    def update(self, frame):
        self.frames.append(frame)

    def clear(self):
        self.cleared += 1

    def close(self):
        self.closed = True


class EventSpy:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.updates = []
        self.closed = False
        raw = kwargs["scene"].sensors[kwargs["sensor_name"]].data.output["rgb"]
        self.cached = torch.zeros((*raw.shape[:3], 3))
        self.cached[:, 0, 0] = torch.tensor([1, 0, 1])
        self.cached[:, 0, 1] = torch.tensor([0, 1, 1])

    def update(self, *, dt_us):
        self.updates.append(dt_us)

    def get_cached_events(self):
        return self.cached

    def get_events(self):
        raise AssertionError("Reading the preview must not advance event processing again")

    def close(self):
        self.closed = True


class StereoSpy:
    def __init__(self, **kwargs):
        self.rgb_calls = []
        self.cd_calls = []

    def infer_rgb(self, left, right):
        self.rgb_calls.append((left.clone(), right.clone()))
        return torch.zeros((*left.shape[:3], 1))

    def __call__(self, cd):
        self.cd_calls.append(cd.clone())
        return torch.zeros((*cd.shape[:3], 1))


class CameraOptionsTests(unittest.TestCase):
    def test_six_modes(self):
        for source in ["rgb", "event"]:
            for flags, stereo, lightstereo in [((), False, False), (("--stereo",), True, False),
                                               (("--lightstereo",), True, True)]:
                with self.subTest(source=source, flags=flags):
                    result = options_for("--camera_source", source, *flags)
                    self.assertTrue(result.enabled)
                    self.assertEqual((result.source, result.stereo, result.lightstereo),
                                     (source, stereo, lightstereo))

    def test_legacy_and_camera_free_modes(self):
        self.assertFalse(options_for().enabled)
        legacy = options_for("--enable_cameras")
        self.assertEqual((legacy.source, legacy.stereo), ("event", False))
        self.assertTrue(legacy.enabled)
        self.assertTrue(options_for("--lightstereo").stereo)

    def test_view_mode_is_independent_of_camera_layout(self):
        result = options_for("--camera_source", "rgb", "--num_envs", "3", "--view_mode", "single", "--env_index", "2")
        self.assertEqual(result.env_index, 2)
        self.assertFalse(result.stereo)
        self.assertEqual(options_for("--stereo").view_mode, "tiled")

    def test_invalid_options(self):
        for flags in [("--num_envs", "0"), ("--env_index", "1"), ("--lightstereo_batch_size", "0"),
                      ("--lightstereo_checkpoint", "/missing.ckpt"),
                      ("--lightstereo", "--lightstereo_checkpoint", "/missing.ckpt")]:
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options_for(*flags)

    def test_local_weights_override(self):
        with tempfile.NamedTemporaryFile() as weights:
            result = options_for("--lightstereo", "--lightstereo_checkpoint", weights.name,
                                 "--lightstereo_batch_size", "2")
            self.assertEqual(result.checkpoint_path, str(Path(weights.name).resolve()))
            self.assertEqual(result.batch_size, 2)


class CameraPipelineTests(unittest.TestCase):
    def make_pipeline(self, options, **overrides):
        scene = make_scene(options)
        events = Mock(side_effect=EventSpy)
        stereo = Mock(side_effect=StereoSpy)
        factories = dict(event_factory=events, stereo_factory=stereo, preview_factory=PreviewSpy)
        factories.update(overrides)
        pipeline = ManualCameraPipeline(scene, None, options, **factories)
        self.addCleanup(pipeline.close)
        return pipeline, scene, events, stereo

    def test_six_modes_process_only_selected_source(self):
        for source in ["rgb", "event"]:
            for flags in [(), ("--stereo",), ("--lightstereo",)]:
                with self.subTest(source=source, flags=flags):
                    options = options_for("--camera_source", source, "--num_envs", "3", *flags)
                    pipeline, _, events, stereo = self.make_pipeline(options)
                    frame = pipeline.update(dt_us=16667)
                    self.assertEqual(tuple(frame.inputs), options.sensor_names)
                    self.assertEqual(events.call_count, len(options.sensor_names) if source == "event" else 0)
                    self.assertEqual(stereo.call_count, int(options.lightstereo))
                    self.assertEqual(frame.disparity is not None, options.lightstereo)
                    for interface in pipeline._interfaces.values():
                        self.assertEqual(interface.updates, [16667])
                        self.assertFalse(interface.kwargs["enable_ui"])

    def test_rgb_colors_preserved_and_alpha_removed(self):
        pipeline, _, events, _ = self.make_pipeline(options_for("--camera_source", "rgb", "--lightstereo"))
        frame = pipeline.update(dt_us=10000)
        left, right = pipeline.perception.rgb_calls[0]
        torch.testing.assert_close(left[0, 0, 0], torch.tensor([1, 128 / 255, 0]))
        torch.testing.assert_close(right[0, 0, 0], torch.tensor([0, 64 / 255, 1]))
        self.assertEqual(frame.inputs["tiled_camera_left"].shape[-1], 3)
        events.assert_not_called()
        self.assertEqual(pipeline.perception.cd_calls, [])

    def test_event_inference_uses_signed_cd_encoding(self):
        pipeline, _, _, _ = self.make_pipeline(options_for("--camera_source", "event", "--lightstereo"))
        pipeline.update(dt_us=10000)
        cd = pipeline.perception.cd_calls[0]
        torch.testing.assert_close(cd[0, 0, 0], torch.tensor([0.0, 0.0]))
        torch.testing.assert_close(cd[0, 0, 1], torch.tensor([1.0, 1.0]))
        torch.testing.assert_close(cd[0, 1, 2], torch.tensor([0.5, 0.5]))
        self.assertEqual(pipeline.perception.rgb_calls, [])

    def test_waits_for_both_cameras_before_advancing_events(self):
        pipeline, scene, _, _ = self.make_pipeline(options_for("--camera_source", "event", "--lightstereo"))
        right = scene.sensors["tiled_camera_right"].data.output
        image, right["rgb"] = right["rgb"], None
        self.assertIsNone(pipeline.update(dt_us=16667))
        self.assertTrue(all(not interface.updates for interface in pipeline._interfaces.values()))
        right["rgb"] = image
        self.assertIsNotNone(pipeline.update(dt_us=16667))

    def test_reset_recreates_events_but_keeps_model_and_preview(self):
        pipeline, _, events, stereo = self.make_pipeline(options_for("--camera_source", "event", "--lightstereo"))
        pipeline.update(dt_us=16667)
        old = list(pipeline._interfaces.values())
        model, preview = pipeline.perception, pipeline.preview
        pipeline.reset()
        self.assertTrue(all(interface.closed for interface in old))
        self.assertEqual(events.call_count, 4)
        self.assertEqual(stereo.call_count, 1)
        self.assertIs(pipeline.perception, model)
        self.assertIs(pipeline.preview, preview)
        self.assertIsNone(pipeline.latest)
        self.assertEqual(pipeline.preview.cleared, 1)
        self.assertEqual(pipeline.update(dt_us=16667).frame_index, 1)

    def test_cleanup_is_idempotent(self):
        pipeline, _, _, _ = self.make_pipeline(options_for("--stereo"))
        old, preview = list(pipeline._interfaces.values()), pipeline.preview
        pipeline.close()
        pipeline.close()
        self.assertTrue(preview.closed)
        self.assertTrue(all(interface.closed for interface in old))

    def test_model_startup_failure_closes_event_interfaces(self):
        options = options_for("--lightstereo")
        interfaces = []
        def create_event(**kwargs):
            interface = EventSpy(**kwargs)
            interfaces.append(interface)
            return interface
        with self.assertRaisesRegex(RuntimeError, "missing weights"):
            ManualCameraPipeline(make_scene(options), None, options, event_factory=create_event,
                                 stereo_factory=Mock(side_effect=RuntimeError("missing weights")))
        self.assertEqual(len(interfaces), 2)
        self.assertTrue(all(interface.closed for interface in interfaces))

    def test_disabled_pipeline_initializes_nothing(self):
        events, stereo, preview = Mock(), Mock(), Mock()
        pipeline = ManualCameraPipeline(None, None, CameraOptions(), event_factory=events,
                                        stereo_factory=stereo, preview_factory=preview)
        self.assertIsNone(pipeline.update(dt_us=1))
        pipeline.reset()
        pipeline.close()
        events.assert_not_called()
        stereo.assert_not_called()
        preview.assert_not_called()


class PreviewTests(unittest.TestCase):
    def test_single_and_tiled_environment_views(self):
        images = torch.zeros(3, 2, 3, 3)
        images[1, ..., 0] = 1
        single = preview_rgba(images, source="rgb", view_mode="single", env_index=1)
        self.assertEqual(single.shape, (2, 3, 4))
        np.testing.assert_array_equal(single[0, 0], [255, 0, 0, 255])
        tiled = preview_rgba(images, source="rgb", view_mode="tiled", env_index=0)
        self.assertEqual(tiled.shape, (4, 6, 4))
        np.testing.assert_array_equal(tiled[3, 5], [0, 0, 0, 255])

    def test_event_colors_and_disparity_are_display_only(self):
        events = torch.zeros(1, 2, 3, 3)
        events[0, 0, 0, 0] = 1
        events[0, 0, 1, 1] = 1
        original = events.clone()
        rgba = preview_rgba(events, source="event", view_mode="single", env_index=0)
        np.testing.assert_array_equal(rgba[0, 0], [255, 0, 0, 255])
        np.testing.assert_array_equal(rgba[0, 1], [0, 255, 0, 255])
        torch.testing.assert_close(events, original)
        disparity = torch.tensor([[[[0.2], [0.4]]]])
        original = disparity.clone()
        rgba = preview_rgba(disparity, source="rgb", view_mode="single", env_index=0, disparity=True)
        np.testing.assert_array_equal(rgba[0, 0], [0, 0, 0, 255])
        np.testing.assert_array_equal(rgba[0, 1], [255, 255, 255, 255])
        torch.testing.assert_close(disparity, original)


class RecordingModel(torch.nn.Module):
    def __init__(self, non_finite=False):
        super().__init__()
        self.calls = []
        self.non_finite = non_finite

    def forward(self, pair):
        self.calls.append(({k: v.clone() for k, v in pair.items()}, torch.is_grad_enabled()))
        count, _, height, width = pair["left"].shape
        output = torch.arange(height, dtype=torch.float32).reshape(1, 1, height, 1).expand(count, 1, height, width)
        if self.non_finite:
            output = torch.full_like(output, float("nan"))
        return {"disp_pred": output}


def fake_lightstereo(batch_size=2, non_finite=False):
    model = object.__new__(FrozenLightStereoS)
    model.device = torch.device("cpu")
    model.batch_size = batch_size
    model._mean = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    model._std = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
    model.model = RecordingModel(non_finite)
    return model


class LightStereoRGBTests(unittest.TestCase):
    def test_rgb_channels_padding_cropping_batching_and_no_grad(self):
        model = fake_lightstereo()
        left = torch.tensor([1.0, 0.0, 0.0]).expand(5, 33, 35, 3).requires_grad_()
        right = torch.tensor([0.0, 0.0, 1.0]).expand(5, 33, 35, 3)
        output = model.infer_rgb(left, right)
        self.assertEqual(tuple(output.shape), (5, 33, 35, 1))
        self.assertEqual(output.dtype, torch.float32)
        self.assertFalse(output.requires_grad)
        self.assertFalse(model.model.training)
        self.assertEqual([call[0]["left"].shape[0] for call in model.model.calls], [2, 2, 1])
        prepared, gradients = model.model.calls[0]
        self.assertFalse(gradients)
        self.assertEqual(tuple(prepared["left"].shape), (2, 3, 64, 64))
        torch.testing.assert_close(prepared["left"][0, :, 0, 0], (torch.tensor([1., 0., 0.]) - model._mean.flatten()) / model._std.flatten())
        torch.testing.assert_close(prepared["right"][0, :, -1, -1], (torch.tensor([0., 0., 1.]) - model._mean.flatten()) / model._std.flatten())
        self.assertAlmostEqual(output[0, 0, 0, 0].item(), 31 / 192)
        self.assertAlmostEqual(output[0, -1, -1, 0].item(), 63 / 192)

    def test_legacy_cd_matches_equivalent_grayscale_rgb(self):
        cd = torch.empty(3, 33, 35, 2)
        cd[..., 0], cd[..., 1] = 0.25, 0.75
        old, rgb = fake_lightstereo(), fake_lightstereo()
        cd_output = old(cd)
        rgb_output = rgb.infer_rgb(cd[..., 0:1].repeat(1, 1, 1, 3), cd[..., 1:2].repeat(1, 1, 1, 3))
        torch.testing.assert_close(cd_output, rgb_output, rtol=0, atol=0)
        for (old_pair, _), (rgb_pair, _) in zip(old.model.calls, rgb.model.calls):
            for side in ["left", "right"]:
                torch.testing.assert_close(old_pair[side], rgb_pair[side], rtol=0, atol=0)

    def test_invalid_rgb_inputs_and_predictions(self):
        model = fake_lightstereo()
        valid = torch.zeros(1, 4, 5, 3)
        for left, right in [(valid[..., :2], valid), (valid[:0], valid[:0]), (valid, valid[:, :2]),
                            (valid + 2, valid), (valid - 1, valid), (valid, valid + float("nan"))]:
            with self.subTest(shapes=(left.shape, right.shape)), self.assertRaises(ValueError):
                model.infer_rgb(left, right)
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            fake_lightstereo(non_finite=True).infer_rgb(valid, valid)

    def test_no_cuda_context_was_initialized(self):
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
