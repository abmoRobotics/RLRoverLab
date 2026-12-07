"""Camera observations from rendered depth or frozen stereo perception."""

from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg


def depth_proximity_image(
    env,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("tiled_camera"),
    max_distance: float = 10.0,
) -> torch.Tensor:
    """Read one rendered depth camera as a fixed-range proximity image."""
    from rover_envs.utils.depth import normalized_depth_proximity

    depth = env.scene.sensors[sensor_cfg.name].data.output["distance_to_image_plane"]
    return normalized_depth_proximity(depth, max_distance)


def stereo_depth_image(
    env,
    left_sensor_cfg: SceneEntityCfg = SceneEntityCfg("tiled_camera_left"),
    right_sensor_cfg: SceneEntityCfg = SceneEntityCfg("tiled_camera_right"),
) -> torch.Tensor:
    """Read rendered axial depth as normalized NHWC left/right image channels."""
    from rover_envs.utils.depth import normalized_stereo_depth

    left = env.scene.sensors[left_sensor_cfg.name]
    right = env.scene.sensors[right_sensor_cfg.name]
    max_depth = left.cfg.spawn.clipping_range[1]
    if right.cfg.spawn.clipping_range[1] != max_depth:
        raise ValueError("Stereo depth cameras must have the same far clipping limit.")
    return normalized_stereo_depth(
        left.data.output["distance_to_image_plane"], right.data.output["distance_to_image_plane"], max_depth,
    )


class LightStereoDisparity(ManagerTermBase):
    """Estimate disparity from cached NIGHTRIDER CD frames using a frozen stereo model."""

    def __init__(self, cfg: ObservationTermCfg, env):
        super().__init__(cfg, env)
        from rover_envs.utils.lightstereo import FrozenLightStereoS

        self.perception = FrozenLightStereoS(
            device=cfg.params.get("model_device") or env.device,
            checkpoint_path=cfg.params.get("checkpoint_path"),
            batch_size=cfg.params.get("inference_batch_size", 8),
        )
        self._cached_step = None
        self._cached_disparity = None

    def reset(self, env_ids: torch.Tensor | None = None):
        # A reset may change camera contents without advancing the physics counter.
        self._cached_step = None
        self._cached_disparity = None

    def __call__(
        self,
        env,
        left_sensor_cfg: SceneEntityCfg,
        right_sensor_cfg: SceneEntityCfg,
        checkpoint_path: str | None = None,
        inference_batch_size: int = 8,
        model_device: str | None = None,
    ) -> torch.Tensor:
        from rover_envs.envs.navigation.entrypoints.cd_frame_env import stereo_cd_image

        step = getattr(env, "_sim_step_counter", None)
        if step is None or self._cached_disparity is None or step != self._cached_step:
            images = stereo_cd_image(env, left_sensor_cfg=left_sensor_cfg, right_sensor_cfg=right_sensor_cfg)
            self._cached_disparity = self.perception(images).detach()
            self._cached_step = step
        # The observation manager may apply noise/scaling in place; keep the cached prediction separate.
        return self._cached_disparity.clone()
