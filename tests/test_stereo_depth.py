"""CPU depth/task checks without Isaac Sim, skrl, pretrained weights or CUDA."""

import ast
import copy
import math
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import yaml

from rover_envs.utils.depth import normalized_stereo_depth

torch.set_num_threads(1)
CAMERA_CFG = "rover_envs/envs/navigation/rover_env_camera_cfg.py"
AAU_CFG = "rover_envs/envs/navigation/robots/aau_rover/env_cfg.py"
PRESETS = ROOT / "rover_envs/envs/navigation/learning/skrl/configs"


def definitions(path, names, namespace):
    """Execute selected real definitions; keep unavailable SDK imports out of CPU tests."""
    tree = ast.parse((ROOT / path).read_text())
    body = [node for node in tree.body if getattr(node, "name", None) in names]
    assert {node.name for node in body} == set(names)
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), namespace)
    return namespace


class Config:
    """Minimal independent per-instance defaults for testing SDK configuration contracts."""

    def __init__(self, **kwargs):
        for cls in reversed(type(self).__mro__):
            for name, value in vars(cls).items():
                if not name.startswith("_") and not callable(value):
                    setattr(self, name, copy.deepcopy(value))
        self.__dict__.update(kwargs)
        self.__post_init__()

    def __post_init__(self):
        pass


def camera_configs():
    class CameraConfig(SimpleNamespace):
        OffsetCfg = SimpleNamespace

    namespace = {
        "configclass": lambda cls: cls, "TiledCameraCfg": CameraConfig,
        "sim_utils": SimpleNamespace(PinholeCameraCfg=SimpleNamespace), "RoverSceneCfg": Config,
        # Both configurations use the unchanged training factory and installed SDK rotation.
        # An orthonormal stand-in suffices to check reuse and the baseline on the CPU host.
        "matrix_from_quat": lambda _: torch.eye(3, dtype=torch.float64), "torch": torch,
    }
    return definitions(CAMERA_CFG, ["_cd_camera_cfg", "_stereo_cd_camera", "RoverCDStereoCameraEnvCfg",
                                    "RoverDepthStereoCameraEnvCfg"], namespace)


def depth_observation():
    return definitions("rover_envs/mdp/stereo_observations.py", ["stereo_depth_image"], {
        "torch": torch, "SceneEntityCfg": lambda name: SimpleNamespace(name=name),
    })["stereo_depth_image"]


def observations():
    mdp = SimpleNamespace(**{name: Mock() for name in [
        "last_action", "distance_to_target_euclidean", "angle_to_target_observation", "angle_diff",
    ]})
    return definitions(CAMERA_CFG, ["RoverCDObservationsCfg", "RoverDepthStereoObservationsCfg"], {
        "configclass": lambda cls: cls, "ObsGroup": Config, "ObsTerm": SimpleNamespace,
        "SceneEntityCfg": lambda name: SimpleNamespace(name=name), "mdp": mdp, "math": math,
        "cd_image": Mock(side_effect=AssertionError("CD generation must not be used")),
        "stereo_depth_image": depth_observation(),
    })["RoverDepthStereoObservationsCfg"]()


def sensor(depth, far=100.0):
    return SimpleNamespace(data=SimpleNamespace(output={"distance_to_image_plane": depth}),
                           cfg=SimpleNamespace(spawn=SimpleNamespace(clipping_range=(0.1, far))))


class DepthObservationTests(unittest.TestCase):
    def test_metric_scaling_clipping_and_left_right_order(self):
        left = torch.tensor([[[[0.1], [10.0], [100.0], [200.0]]]], dtype=torch.float64)
        right = torch.tensor([[[[5.0], [20.0], [30.0], [40.0]]]], dtype=torch.float64)
        output = normalized_stereo_depth(left, right, 100.0)
        expected = torch.tensor([[[[0.001, 0.05], [0.1, 0.2], [1.0, 0.3], [1.0, 0.4]]]])
        torch.testing.assert_close(output, expected)
        self.assertEqual(output.dtype, torch.float32)
        self.assertTrue(output.is_contiguous())

    def test_invalid_and_missing_samples_map_to_far(self):
        left = torch.tensor([[[[float("nan")], [float("inf")], [float("-inf")], [0.0], [-1.0]]]])
        output = normalized_stereo_depth(left, left, 100.0)
        torch.testing.assert_close(output, torch.ones_like(output))

    def test_camera_buffers_are_not_modified_or_aliased(self):
        left = torch.tensor([[[[0.0], [120.0], [20.0]]]])
        right = torch.full_like(left, 10.0)
        original_left, original_right = left.clone(), right.clone()
        output = normalized_stereo_depth(left, right, 100.0)
        output.zero_()
        torch.testing.assert_close(left, original_left)
        torch.testing.assert_close(right, original_right)

    def test_invalid_shapes_and_far_limits(self):
        valid = torch.ones(2, 4, 5, 1)
        for left, right in [(valid[..., 0], valid), (valid, valid[:1]), (valid[:0], valid[:0]),
                            (valid.repeat(1, 1, 1, 2), valid.repeat(1, 1, 1, 2))]:
            with self.subTest(shapes=(left.shape, right.shape)), self.assertRaises(ValueError):
                normalized_stereo_depth(left, right, 100.0)
        for far in [0.0, -1.0, float("nan"), float("inf")]:
            with self.subTest(far=far), self.assertRaises(ValueError):
                normalized_stereo_depth(valid, valid, far)

    def test_observation_reads_depth_without_perception_imports(self):
        env = SimpleNamespace(scene=SimpleNamespace(sensors={
            "tiled_camera_left": sensor(torch.full((2, 180, 320, 1), 10.0)),
            "tiled_camera_right": sensor(torch.full((2, 180, 320, 1), 20.0)),
        }))
        import_builtin = __import__
        def guarded_import(name, *args, **kwargs):
            if any(part in name.lower() for part in ["lightstereo", "eventcamera", "cd_frame", "timm"]):
                raise AssertionError(f"Unexpected perception import: {name}")
            return import_builtin(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=guarded_import):
            output = depth_observation()(env)
        self.assertEqual(output.shape, (2, 180, 320, 2))
        torch.testing.assert_close(output[..., 0], torch.full((2, 180, 320), 0.1))
        torch.testing.assert_close(output[..., 1], torch.full((2, 180, 320), 0.2))
        env.scene.sensors["tiled_camera_right"].cfg.spawn.clipping_range = (0.1, 50.0)
        with self.assertRaisesRegex(ValueError, "same far"):
            depth_observation()(env)


class DepthTaskTests(unittest.TestCase):
    def test_camera_geometry_matches_stereo_cd_and_defaults_are_isolated(self):
        configs = camera_configs()
        cd = configs["RoverCDStereoCameraEnvCfg"]()
        before = copy.deepcopy(cd)
        depth = configs["RoverDepthStereoCameraEnvCfg"]()
        for name in ["tiled_camera_left", "tiled_camera_right"]:
            cd_camera, depth_camera = getattr(cd, name), getattr(depth, name)
            self.assertEqual((depth_camera.width, depth_camera.height), (320, 180))
            self.assertEqual(vars(depth_camera.offset), vars(cd_camera.offset))
            self.assertEqual(vars(depth_camera.spawn), vars(cd_camera.spawn))
            self.assertEqual(depth_camera.prim_path, cd_camera.prim_path)
            self.assertEqual(depth_camera.data_types, ["distance_to_image_plane"])
            self.assertEqual(depth_camera.depth_clipping_behavior, "max")
            self.assertEqual(vars(cd_camera), vars(getattr(before, name)))
        delta = torch.tensor(depth.tiled_camera_right.offset.pos) - torch.tensor(depth.tiled_camera_left.offset.pos)
        self.assertAlmostEqual(delta.norm().item(), 0.12, places=6)
        self.assertEqual(configs["RoverCDStereoCameraEnvCfg"]().tiled_camera_left.data_types, ["rgb"])

    def test_task_uses_normal_rover_environment_settings_and_camera_rate(self):
        configs = camera_configs()
        class AAUBase(Config):
            def __post_init__(self):
                self.sim = SimpleNamespace(dt=1 / 30)
                self.decimation = 6
        task = definitions(AAU_CFG, ["AAURoverDepthStereoEnvCfg"], {
            "configclass": lambda cls: cls, "AAURoverEnvCfg": AAUBase,
            "RoverDepthStereoCameraEnvCfg": configs["RoverDepthStereoCameraEnvCfg"],
            "RoverDepthStereoObservationsCfg": observations().__class__,
        })["AAURoverDepthStereoEnvCfg"]()
        self.assertIsNone(task.scene.height_scanner)
        self.assertEqual(task.num_rerenders_on_reset, 1)
        self.assertFalse(hasattr(task, "event_camera_sensor_names"))
        self.assertEqual(task.scene.tiled_camera_left.update_period, task.sim.dt)
        self.assertEqual(task.scene.tiled_camera_right.update_period, task.sim.dt)

    def test_only_scalars_precede_the_depth_image(self):
        policy = observations().policy
        terms = {name: value for name, value in vars(policy).items() if isinstance(value, SimpleNamespace)}
        self.assertEqual(list(terms), ["actions", "distance", "heading", "angle_diff", "stereo_depth"])
        self.assertEqual(sorted(terms)[-1], "stereo_depth")
        self.assertIsNone(policy.rgb_image)
        self.assertFalse(policy.concatenate_terms)
        self.assertFalse(policy.enable_corruption)
        self.assertEqual(5 + math.prod((180, 320, 2)), 115205)

    def test_ppo_and_models_match_stereo_cd_except_logging(self):
        cd = yaml.safe_load((PRESETS / "rover_cd_stereo_ppo.yaml").read_text())
        depth = yaml.safe_load((PRESETS / "rover_depth_stereo_ppo.yaml").read_text())
        self.assertEqual(depth["models"], cd["models"])
        self.assertEqual(depth["seed"], cd["seed"])
        self.assertEqual(depth["trainer"], cd["trainer"])
        depth_experiment = depth["agent"].pop("experiment")
        cd["agent"].pop("experiment")
        self.assertEqual(depth["agent"], cd["agent"])
        self.assertEqual(depth_experiment["checkpoint_interval"], 4000)
        self.assertEqual(depth_experiment["directory"], "rover_depth_stereo")
        self.assertEqual(depth_experiment["experiment_name"], "depth_stereo")

    def test_registration_loads_when_optional_fov_class_is_disabled(self):
        path = ROOT / "rover_envs/envs/navigation/robots/aau_rover/__init__.py"
        source = ast.parse(path.read_text())
        body = [node for node in source.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
        classes = [node.name for node in ast.parse((ROOT / AAU_CFG).read_text()).body
                   if isinstance(node, ast.ClassDef)]
        env_cfg = SimpleNamespace(**{name: type(name, (), {}) for name in classes})
        registrations = {}
        def register(id, **kwargs):
            registrations[id] = kwargs
        exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), {
            "gym": SimpleNamespace(register=register), "env_cfg": env_cfg, "os": os, "__file__": str(path),
        })
        depth = registrations["AAURoverDepthStereoEnv-v0"]
        self.assertEqual(depth["entry_point"], "rover_envs.envs.navigation.entrypoints:RoverEnv")
        self.assertIs(depth["kwargs"]["env_cfg_entry_point"], env_cfg.AAURoverDepthStereoEnvCfg)
        self.assertTrue(Path(depth["kwargs"]["skrl_cfgs"]["PPO"]).is_file())
        self.assertNotIn("AAURoverHeightmapFOVEnv-v0", registrations)
        self.assertIn("AAURoverCDStereoEnv-v0", registrations)
        self.assertIn("AAURoverCDStereoLightStereoEnv-v0", registrations)

    def test_existing_encoder_accepts_depth_and_backpropagates_on_cpu(self):
        namespace = definitions("rover_envs/learning/models/base_models.py", ["get_activation"], {"nn": torch.nn})
        # The class is isolated from optional skrl/SDK imports, but its actual torch layers execute.
        encoder_namespace = definitions("rover_envs/envs/navigation/learning/skrl/models.py", ["ConvCDmapEncoder"], {
            "nn": torch.nn, "torch": torch, "math": math, "get_activation": namespace["get_activation"],
        })
        params = yaml.safe_load((PRESETS / "rover_depth_stereo_ppo.yaml").read_text())["models"]["policy"]["params"]
        encoder = encoder_namespace["ConvCDmapEncoder"](
            params["encoder_input_size"], params["encoder_layers"], params["encoder_activation"],
            input_shape=params["encoder_input_shape"],
        )
        left = torch.linspace(0.1, 100, 2 * 180 * 320).reshape(2, 180, 320, 1)
        images = normalized_stereo_depth(left, left.flip(2), 100.0)
        latent = encoder(images.flatten(1))
        self.assertEqual(latent.shape, (2, encoder.out_features))
        latent.square().mean().backward()
        gradient = encoder.encoder_layers[0].weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
