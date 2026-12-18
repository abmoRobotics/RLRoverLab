from __future__ import annotations

from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg
import rover_envs.mdp as mdp
from rover_envs.assets.robots.aau_rover import AAU_ROVER_CFG
from rover_envs.assets.robots.aau_rover_simple import AAU_ROVER_SIMPLE_CFG
from rover_envs.envs.navigation.rover_env_cfg import RoverEnvCfg
from rover_envs.envs.navigation.rover_env_camera_cfg import (
    RoverCosmosEnvCfg,
    RoverRGBDRawEnvCfg,
    RoverRGBDRawHD720EnvCfg,
    RoverRGBDRawTempEnvCfg,
    RoverRGBDRawWVGAEnvCfg,
    RoverRGBResnetEnvCfg,
    RoverCDEnvCfg,
    RoverCDStereoCameraEnvCfg,
    RoverCDStereoObservationsCfg,
    RoverCDStereoLightStereoObservationsCfg,
    RoverDepthCameraEnvCfg,
    RoverDepthObservationsCfg,
    RoverDepthHeightmapSimOriObservationsCfg,
    RoverStereoDepthHeightmapSimOriObservationsCfg,
    RoverDepthStereoCameraEnvCfg,
    RoverDepthStereoObservationsCfg,
    _stereo_cd_camera,
)
from rover_envs.envs.navigation.rover_env_cfg import RoverEnvDictCfg
#from rover_envs.envs.navigation.mdp.observations import (
#    CameraFOVHeightmapRayCaster,
#    height_scan_rover_camera_fov,
#)


@configclass
class AAURoverEnvCfgSimple(RoverEnvCfg):
    """Configuration for the AAU rover environment (simple version)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = AAU_ROVER_SIMPLE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )

@configclass
class AAURoverEnvCfg(RoverEnvCfg):
    """Configuration for the AAU rover environment."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )
        self.sim.dt = 1 / 30
        self.decimation = 6
        self.sim.physics.solver_type = 0  # 0: PGS, 1: TGS
        self.sim.physics.enable_external_forces_every_iteration = 0

@configclass
class AAURoverEnvDictCfg(RoverEnvDictCfg):
    """Configuration for the AAU rover environment with dictionary-based observation and action spaces."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )
        self.sim.dt = 1 / 30
        self.decimation = 6
        self.sim.physics.solver_type = 0  # 0: PGS, 1: TGS
        self.sim.physics.enable_external_forces_every_iteration = 0

@configclass
class AAURoverRGBResnetEnvCfg(RoverRGBResnetEnvCfg):
    """Configuration for the AAU rover environment with RGB ResNet."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )

@configclass
class AAURoverRGBCosmosEnvCfg(RoverCosmosEnvCfg):
    """Configuration for the AAU rover environment with RGB Cosmos tokenizer."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )

@configclass
class AAURoverRGBDRawEnvCfg(RoverRGBDRawEnvCfg):
    """Configuration for the AAU rover environment with RGB-D raw observations, will be used for learning by cheating."""

    def __post_init__(self):
        super().__post_init__()
        # Make robot invisible to its own sensors and other robots
        robot_cfg = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        robot_cfg.spawn.visible = True
        self.scene.robot = robot_cfg
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )
        self.sim.dt = 1 / 45
        self.decimation = 9

@configclass
class AAURoverRGBDRawHD720EnvCfg(RoverRGBDRawHD720EnvCfg):
    """Configuration for the AAU rover with ZED2i HD720 RGB-D raw observations."""

    def __post_init__(self):
        super().__post_init__()
        robot_cfg = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        robot_cfg.spawn.visible = True
        self.scene.robot = robot_cfg
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )
        self.sim.dt = 1 / 45
        self.decimation = 9

@configclass
class AAURoverRGBDRawWVGAEnvCfg(RoverRGBDRawWVGAEnvCfg):
    """Configuration for the AAU rover with ZED2i WVGA RGB-D raw observations."""

    def __post_init__(self):
        super().__post_init__()
        robot_cfg = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        robot_cfg.spawn.visible = True
        self.scene.robot = robot_cfg
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )
        self.sim.dt = 1 / 45
        self.decimation = 9

@configclass
class AAURoverRGBDRawTempEnvCfg(RoverRGBDRawTempEnvCfg):
    """Temporary configuration for the AAU rover environment with RGB-D raw observations, will be used for learning by cheating."""
    
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )
        
### CD ###

@configclass
class AAURoverCDEnvCfg(RoverCDEnvCfg):
    """Configuration for the AAU rover CD-frame environment."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = AAU_ROVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.actions = mdp.AckermannActionCfg(
            asset_name="robot",
            wheelbase_length=0.849,
            middle_wheel_distance=0.894,
            rear_and_front_wheel_distance=0.77,
            wheel_radius=0.1,
            min_steering_radius=0.8,
            steering_joint_names=[".*Steer_Revolute"],
            drive_joint_names=[".*Drive_Continuous"],
            offset=-0.0135
        )
        self.sim.dt = 1 / 30
        self.decimation = 6
        self.sim.physics.solver_type = 0  # 0: PGS, 1: TGS
        self.sim.physics.enable_external_forces_every_iteration = 0


@configclass
class AAURoverCDStereoEnvCfg(AAURoverCDEnvCfg):
    """AAU rover with independent left/right CD frames packed as two image channels."""

    observations: RoverCDStereoObservationsCfg = RoverCDStereoObservationsCfg()
    scene: RoverCDStereoCameraEnvCfg = RoverCDStereoCameraEnvCfg(
        num_envs=8, env_spacing=4.0, replicate_physics=False
    )
    scene.height_scanner = None
    event_camera_sensor_names: tuple[str, ...] = ("tiled_camera_left", "tiled_camera_right")


@configclass
class AAURoverCDStereoLightStereoEnvCfg(AAURoverCDStereoEnvCfg):
    """Stereo CD rover with frozen LightStereo-S disparity observations."""

    observations: RoverCDStereoLightStereoObservationsCfg = RoverCDStereoLightStereoObservationsCfg()


@configclass
class AAURoverDepthStereoEnvCfg(AAURoverEnvCfg):
    """AAU rover with rendered stereo depth and the StereoCD CNN/PPO layout."""

    observations: RoverDepthStereoObservationsCfg = RoverDepthStereoObservationsCfg()
    scene: RoverDepthStereoCameraEnvCfg = RoverDepthStereoCameraEnvCfg(
        num_envs=8, env_spacing=4.0, replicate_physics=False
    )
    scene.height_scanner = None
    # Isaac Lab 3.x refreshes RTX sensor data after resetting rover poses.
    num_rerenders_on_reset: int = 1

    def __post_init__(self):
        super().__post_init__()
        for camera in (self.scene.tiled_camera_left, self.scene.tiled_camera_right):
            camera.update_period = self.sim.dt


@configclass
class AAURoverDepthEnvCfg(AAURoverEnvCfg):
    """AAU rover with one left-mounted depth camera and 0–10 m proximity input."""

    observations: RoverDepthObservationsCfg = RoverDepthObservationsCfg()
    scene: RoverDepthCameraEnvCfg = RoverDepthCameraEnvCfg(
        num_envs=8, env_spacing=4.0, replicate_physics=False
    )
    scene.height_scanner = None
    num_rerenders_on_reset: int = 1

    def __post_init__(self):
        super().__post_init__()
        self.scene.tiled_camera.update_period = self.sim.dt


@configclass
class AAURoverDepthHeightmapSimOriEnvCfg(AAURoverEnvDictCfg):
    """Mono depth -> height grid, privileged simulator orientation (SimOri)."""

    observations: RoverDepthHeightmapSimOriObservationsCfg = RoverDepthHeightmapSimOriObservationsCfg()
    scene: RoverDepthCameraEnvCfg = RoverDepthCameraEnvCfg(
        num_envs=40, env_spacing=4.0, replicate_physics=False,
    )
    scene.height_scanner = None
    num_rerenders_on_reset: int = 1

    def __post_init__(self):
        super().__post_init__()
        self.scene.tiled_camera.update_period = self.sim.dt
        self.commands.target_pose.debug_vis = False
        self.scene.terrain.debug_vis = False


@configclass
class AAURoverStereoDepthHeightmapSimOriEnvCfg(AAURoverEnvDictCfg):
    """Stereo CD -> frozen left depth -> height grid, with simulator pose."""

    observations: RoverStereoDepthHeightmapSimOriObservationsCfg = RoverStereoDepthHeightmapSimOriObservationsCfg()
    scene: RoverCDStereoCameraEnvCfg = RoverCDStereoCameraEnvCfg(
        num_envs=8, env_spacing=4.0, replicate_physics=False,
    )
    scene.height_scanner = None
    event_camera_sensor_names: tuple[str, ...] = ("tiled_camera_left", "tiled_camera_right")
    num_rerenders_on_reset: int = 1

    def __post_init__(self):
        super().__post_init__()
        for name in self.event_camera_sensor_names:
            getattr(self.scene, name).update_period = self.sim.dt
        self.commands.target_pose.debug_vis = False
        self.scene.terrain.debug_vis = False


# @configclass
# class AAURoverHeightmapFOVEnvCfg(AAURoverEnvDictCfg):
#     """Original dictionary heightmap task, restricted to either CD camera's view."""

#     def __post_init__(self):
#         super().__post_init__()
#         self.scene.height_scanner.class_type = CameraFOVHeightmapRayCaster
#         self.observations.policy.height_scan.func = height_scan_rover_camera_fov
#         cameras = (
#             _stereo_cd_camera("CDCameraLeft", -0.06),
#             _stereo_cd_camera("CDCameraRight", 0.06),
#         )
#         self.observations.policy.height_scan.params.update(
#             asset_cfg=SceneEntityCfg("robot", body_names=["Body"]),
#             cameras=tuple({
#                 "position": tuple(camera.offset.pos),
#                 "rotation": tuple(camera.offset.rot),
#                 "convention": camera.offset.convention,
#                 "width": camera.width,
#                 "height": camera.height,
#                 "focal_length_px": camera.width * camera.spawn.focal_length / camera.spawn.horizontal_aperture,
#                 "clipping_range": tuple(camera.spawn.clipping_range),
#             } for camera in cameras),
#         )
