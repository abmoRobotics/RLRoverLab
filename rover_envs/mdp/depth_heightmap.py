"""Simulator-orientation-assisted depth observation; no terrain queries."""

import torch
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat, yaw_quat

from rover_envs.utils.depth_heightmap import heightmap_world_points, project_depth_heightmap


class DepthHeightmapSimOrientation(ManagerTermBase):
    """One current-frame projected grid, with cached geometry for debug views."""

    def __init__(self, cfg: ObservationTermCfg, env):
        super().__init__(cfg, env)
        self.heights = self.valid = self.body_positions = self.yaw_rotations = None
        self.revision = 0
        env._depth_heightmap_projection = self

    @staticmethod
    def _tensor(value):
        if isinstance(value, torch.Tensor):
            return value
        import warp as wp
        return wp.to_torch(value)

    def reset(self, env_ids=None):
        if self.valid is not None:
            if env_ids is None:
                self.valid.zero_()
            else:
                self.valid[env_ids] = False
        self.revision += 1

    @torch.no_grad()
    def __call__(
        self, env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg,
        min_depth: float = 0.1, max_depth: float = 10.0,
    ):
        camera = env.scene.sensors[sensor_cfg.name].data
        robot = env.scene[asset_cfg.name].data
        if len(asset_cfg.body_ids) != 1:
            raise ValueError("The projected heightmap requires exactly one rover Body link.")
        body_id = asset_cfg.body_ids[0]
        positions = self._tensor(robot.body_link_pos_w)[:, body_id]
        rotations = matrix_from_quat(yaw_quat(self._tensor(robot.body_link_quat_w)[:, body_id]))
        self.heights, self.valid = project_depth_heightmap(
            camera.output["distance_to_image_plane"], camera.intrinsic_matrices,
            camera.pos_w, matrix_from_quat(camera.quat_w_ros), positions, rotations,
            min_depth=min_depth, max_depth=max_depth,
        )
        self.body_positions, self.yaw_rotations = positions.clone(), rotations.clone()
        self.revision += 1
        # Observation managers can apply transformations in place; debug data
        # must retain the exact unmodified signed-height convention.
        return self.heights.clone()

    def world_points(self):
        if self.heights is None:
            return None
        return heightmap_world_points(self.heights, self.valid, self.body_positions, self.yaw_rotations)
