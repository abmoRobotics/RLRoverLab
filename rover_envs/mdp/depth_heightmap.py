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
        depth = env.scene.sensors[sensor_cfg.name].data.output["distance_to_image_plane"]
        self.heights, self.valid, self.body_positions, self.yaw_rotations = self._project_depth(
            env, depth, sensor_cfg, asset_cfg, min_depth, max_depth,
        )
        self.revision += 1
        return self.heights.clone()

    def _project_depth(self, env, depth, sensor_cfg, asset_cfg, min_depth=0.1, max_depth=10.0, env_ids=None):
        """Use identical geometry for rendered depth and predicted axial metres."""
        sensor = env.scene.sensors[sensor_cfg.name]
        camera = sensor.data
        robot = env.scene[asset_cfg.name].data
        if len(asset_cfg.body_ids) != 1:
            raise ValueError("The projected heightmap requires exactly one rover Body link.")
        body_id = asset_cfg.body_ids[0]
        positions = self._tensor(robot.body_link_pos_w)[:, body_id]
        body_quaternions = self._tensor(robot.body_link_quat_w)[:, body_id]
        intrinsics = self._tensor(camera.intrinsic_matrices)
        if env_ids is not None:
            positions, body_quaternions = positions[env_ids], body_quaternions[env_ids]
            if intrinsics.ndim == 3:
                intrinsics = intrinsics[env_ids]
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
        heights, valid = project_depth_heightmap(
            depth, intrinsics,
            camera_positions, camera_rotations, positions, rotations,
            min_depth=min_depth, max_depth=max_depth,
        )
        return heights, valid, positions.clone(), rotations.clone()

    def world_points(self):
        if self.heights is None:
            return None
        return heightmap_world_points(self.heights, self.valid, self.body_positions, self.yaw_rotations)


class StereoDepthHeightmapSimOrientation(DepthHeightmapSimOrientation):
    """The manual driver's frozen stereo depth, projected with simulator pose."""

    def __init__(self, cfg: ObservationTermCfg, env):
        super().__init__(cfg, env)
        from rover_envs.utils.stereo_depth import FrozenDepth

        self.perception = FrozenDepth(cfg.params["export_directory"], env.device)
        self._fresh = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._cached_step = None
        self._calibration_checked = False

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if env_ids is None:
            self._fresh.zero_()
        else:
            self._fresh[env_ids] = False

    @torch.no_grad()
    def __call__(
        self, env, sensor_cfg: SceneEntityCfg, right_sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg, export_directory: str | None = None,
    ):
        from rover_envs.envs.navigation.entrypoints.cd_frame_env import stereo_cd_image
        from rover_envs.utils.stereo_depth import accepted_depth

        if not self._calibration_checked:
            names = (sensor_cfg.name, right_sensor_cfg.name)
            for name in names:
                camera_cfg = env.scene.sensors[name].cfg
                if (camera_cfg.height, camera_cfg.width) != (180, 320) or camera_cfg.offset.convention != "opengl":
                    raise ValueError("Stereo depth requires the recorded 320x180 OpenGL camera pair.")
            self.perception.validate_cameras(env.scene, names)
            self._calibration_checked = True

        step = getattr(env, "_sim_step_counter", None)
        if step is None or step != self._cached_step:
            self._fresh.zero_()
        ids = (~self._fresh).nonzero(as_tuple=False).flatten()
        if ids.numel():
            cd = stereo_cd_image(env, left_sensor_cfg=sensor_cfg, right_sensor_cfg=right_sensor_cfg)[ids]
            prediction = self.perception(cd)
            depth = prediction["depth_m"][:, 0, ..., None]
            probability = prediction["in_range_probability"][:, 0, ..., None]
            depth = torch.where(accepted_depth(depth, probability), depth, torch.nan)
            projected = self._project_depth(env, depth, sensor_cfg, asset_cfg, env_ids=ids)
            for name, value in zip(("heights", "valid", "body_positions", "yaw_rotations"), projected):
                if getattr(self, name) is None:
                    setattr(self, name, torch.zeros((env.num_envs, *value.shape[1:]),
                                                   dtype=value.dtype, device=value.device))
                getattr(self, name)[ids] = value
            self._fresh[ids] = True
            self.revision += 1
        self._cached_step = step
        # Managers may transform observations in place; retain the exact cached grid.
        return self.heights.clone()
