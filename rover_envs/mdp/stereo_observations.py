"""Frozen stereo perception observation terms."""

from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg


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
