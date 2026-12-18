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
        sensor = env.scene.sensors[sensor_cfg.name]
        camera = sensor.data
        robot = env.scene[asset_cfg.name].data
        if len(asset_cfg.body_ids) != 1:
            raise ValueError("The projected heightmap requires exactly one rover Body link.")
        body_id = asset_cfg.body_ids[0]
        positions = self._tensor(robot.body_link_pos_w)[:, body_id]
        body_quaternions = self._tensor(robot.body_link_quat_w)[:, body_id]
        body_rotations = matrix_from_quat(body_quaternions)
        rotations = matrix_from_quat(yaw_quat(body_quaternions))
        # RTX images follow the USD camera, but its cached world pose can stay
        # at initialization under Fabric. This camera is rigidly mounted on Body:
        # compose its pose from the current physics link pose and fixed mount.
        offset = sensor.cfg.offset
        if offset.convention != "opengl":
            raise ValueError("The SimOri depth camera requires its configured OpenGL mount.")
        mount_position = torch.tensor(offset.pos, device=positions.device, dtype=positions.dtype)
        mount_rotation = matrix_from_quat(torch.tensor(offset.rot, device=positions.device, dtype=positions.dtype))
        optical_axes = torch.diag(positions.new_tensor([1., -1., -1.]))
        camera_positions = positions + body_rotations @ mount_position
        camera_rotations = body_rotations @ mount_rotation @ optical_axes
        self.heights, self.valid = project_depth_heightmap(
            camera.output["distance_to_image_plane"], camera.intrinsic_matrices,
            camera_positions, camera_rotations, positions, rotations,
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
