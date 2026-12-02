from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import MultiMeshRayCaster, RayCaster
from isaaclab.utils.math import convert_camera_frame_orientation_convention, matrix_from_quat
from isaaclab.utils.warp import raycast_dynamic_meshes

# from isaaclab.command_generators import UniformPoseCommandGenerator

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def angle_to_target_observation(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Calculate the angle to the target."""

    # Get vector(x,y) from rover to target, in base frame of the rover.
    target_vector_b = env.command_manager.get_command(command_name)[:, :2]

    # Calculate the angle between the rover's heading [1, 0] and the vector to the target.
    angle = torch.atan2(target_vector_b[:, 1], target_vector_b[:, 0])

    return angle.unsqueeze(-1)


def distance_to_target_euclidean(env: ManagerBasedRLEnv, command_name: str):
    """Calculate the euclidean distance to the target."""
    target = env.command_manager.get_command(command_name)
    target_position = target[:, :2]
    distance: torch.Tensor = torch.norm(target_position, p=2, dim=-1)
    return distance.unsqueeze(-1)


def height_scan_rover(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Calculate the height scan of the rover.

    This function uses a ray caster to generate a height scan of the rover's surroundings.
    The height scan is normalized by the maximum range of the ray caster.
    """
    # extract the used quantities (to enable type-hinting)
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    # height scan: height = sensor_height - hit_point_z - 0.26878
    # Note: 0.26878 is the distance between the sensor and the rover's base
    return sensor.data.pos_w[:, 2].unsqueeze(1) - sensor.data.ray_hits_w[..., 2] - 0.26878


def height_scan_rover_camera_fov(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    cameras: tuple[dict, ...],
) -> torch.Tensor:
    """Keep original height values only where either stereo camera can see them."""
    sensor = env.scene.sensors[sensor_cfg.name]
    hits = sensor.data.ray_hits_w
    heights = height_scan_rover(env, sensor_cfg)
    robot_data = env.scene[asset_cfg.name].data
    body_positions, body_quaternions = robot_data.body_link_pos_w, robot_data.body_link_quat_w
    if not isinstance(body_positions, torch.Tensor):
        body_positions, body_quaternions = wp.to_torch(body_positions), wp.to_torch(body_quaternions)
    body_id = asset_cfg.body_ids[0]
    body_position = body_positions[:, body_id]
    body_rotation = matrix_from_quat(body_quaternions[:, body_id])
    visible = torch.zeros_like(heights, dtype=torch.bool)

    for camera in cameras:
        offset = hits.new_tensor(camera["position"])
        quaternion = hits.new_tensor(camera["rotation"]).unsqueeze(0)
        optical_rotation = matrix_from_quat(convert_camera_frame_orientation_convention(
            quaternion, origin=camera["convention"], target="ros"
        ))[0]
        position_w = body_position + torch.matmul(body_rotation, offset)
        rotation_w = torch.matmul(body_rotation, optical_rotation)
        delta = hits - position_w.unsqueeze(1)
        optical_hits = torch.matmul(delta, rotation_w)
        x, y, z = optical_hits.unbind(dim=-1)
        near, far = camera["clipping_range"]
        half_width = z * camera["width"] / (2 * camera["focal_length_px"])
        half_height = z * camera["height"] / (2 * camera["focal_length_px"])
        in_view = (
            torch.isfinite(optical_hits).all(dim=-1) & torch.isfinite(heights)
            & (z >= near) & (z <= far)
            & (x >= -half_width) & (x < half_width)
            & (y >= -half_height) & (y < half_height)
        )

        # Start visibility rays on the near plane. Missed/out-of-view grid hits
        # use finite dummy rays, so invalid sensor values never enter Warp.
        ray_delta = torch.where(in_view.unsqueeze(-1), delta, rotation_w[:, :, 2].unsqueeze(1))
        distance = torch.linalg.vector_norm(ray_delta, dim=-1).clamp_min(1e-8)
        direction = ray_delta / distance.unsqueeze(-1)
        depth = torch.where(in_view, z, torch.ones_like(z))
        near_distance = near * distance / depth.clamp_min(1e-8)
        starts = position_w.unsqueeze(1) + near_distance.unsqueeze(-1) * direction
        _, first_distance, _, _, _ = raycast_dynamic_meshes(
            starts.contiguous(), direction.contiguous(),
            mesh_ids_wp=sensor._mesh_ids_wp,
            mesh_positions_w=sensor._mesh_positions_w,
            mesh_orientations_w=sensor._mesh_orientations_w,
            max_dist=far,
            return_distance=True,
        )
        # A closer terrain/obstacle hit hides the cell; a miss is unobstructed.
        visible |= in_view & (first_distance >= distance - near_distance - 0.01)

    sensor.policy_visibility_mask = visible
    return torch.where(visible, heights, 0.0)


class CameraFOVHeightmapRayCaster(MultiMeshRayCaster):
    """Use the existing scanner debug toggle to show only active height cells."""

    policy_visibility_mask = None

    def _debug_vis_callback(self, event):
        hits, mask = self._data.ray_hits_w, self.policy_visibility_mask
        if hits is None or mask is None:
            self.ray_visualizer.set_visibility(False)
            return
        points = hits[mask & torch.isfinite(hits).all(dim=-1)]
        self.ray_visualizer.set_visibility(len(points) > 0)
        if len(points) > 0:
            self.ray_visualizer.visualize(points)


def angle_diff(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Calculate the angle difference between the rover's heading and the target."""
    # Get the angle to the target
    heading_angle_diff = env.command_manager.get_command(command_name)[:, 3]

    return heading_angle_diff.unsqueeze(-1)
