import os

import gymnasium as gym

from . import env_cfg
from rover_envs.envs.navigation.learning.skrl import impala_models as _impala_models  # noqa: F401

gym.register(
    id="AAURoverEnv-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverEnvCfg,
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo.yaml",
            "TRPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_trpo.yaml",
            "TD3": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_td3.yaml",
            "SAC": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_sac.yaml",
            "RPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_rpo.yaml",
        },
    }
)

gym.register(
    id="AAURoverEnvSimple-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverEnvCfgSimple,
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo.yaml",
            "TRPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_trpo.yaml",
            "TD3": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_td3.yaml",
            "SAC": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_sac.yaml",
            "RPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_rpo.yaml",
        },
    }
)

gym.register(
    id="AAURoverEnvDict-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverEnvDictCfg,
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_dict.yaml",
        },
    }
)

gym.register(
    id="AAURoverEnvCamera-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverRGBResnetEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_camera_resnet.yaml",
        },
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_camera_resnet.pt",
    }
)

gym.register(
    id="AAURoverEnvCosmos-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverRGBCosmosEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_camera_cosmos.yaml",
        },
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_camera_cosmos.pt",
    }
)

gym.register(
    id="AAURoverEnvRGBDRaw-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverRGBDRawEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_dict.yaml",
        },
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
    }
)

gym.register(
    id="AAURoverEnvRGBDRawHD720-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverRGBDRawHD720EnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_dict.yaml",
        },
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
    }
)

gym.register(
    id="AAURoverEnvRGBDRawWVGA-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverRGBDRawWVGAEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_dict.yaml",
        },
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
    }
)

gym.register(
    id="AAURoverEnvRGBDRawTemp-v0",
    entry_point='rover_envs.envs.navigation.entrypoints:RoverEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverRGBDRawTempEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_dict.yaml",
        },
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_heightmap.pt",
    }
)



### CD frame ###
gym.register(
    id="AAURoverCDEnv-v0",
    entry_point='rover_envs.envs.navigation.entrypoints.cd_frame_env:CDFrameEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverCDEnvCfg,
        "best_model_path": f"{os.path.dirname(__file__)}/policies/best_agent_cd.pt",
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_cd_ppo.yaml",

        },
    }
)

gym.register(
    id="AAURoverCDStereoEnv-v0",
    entry_point='rover_envs.envs.navigation.entrypoints.cd_frame_env:CDFrameEnv',
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverCDStereoEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_cd_stereo_ppo.yaml",
        },
    },
)

gym.register(
    id="AAURoverCDStereoImpalaEnv-v0",
    entry_point="rover_envs.envs.navigation.entrypoints.cd_frame_env:CDFrameEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverCDStereoEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_cd_stereo_impala_ppo.yaml",
        },
    },
)

gym.register(
    id="AAURoverCDStereoLightStereoEnv-v0",
    entry_point="rover_envs.envs.navigation.entrypoints.cd_frame_env:CDFrameEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverCDStereoLightStereoEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_cd_stereo_lightstereo_ppo.yaml",
        },
    },
)

gym.register(
    id="AAURoverDepthStereoEnv-v0",
    entry_point="rover_envs.envs.navigation.entrypoints:RoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverDepthStereoEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_depth_stereo_ppo.yaml",
        },
    },
)

gym.register(
    id="AAURoverDepthEnv-v0",
    entry_point="rover_envs.envs.navigation.entrypoints:RoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverDepthEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_depth_ppo.yaml",
        },
    },
)

gym.register(
    id="AAURoverDepthHeightmapSimOriEnv-v0",
    entry_point="rover_envs.envs.navigation.entrypoints.depth_heightmap_env:DepthHeightmapSimOriEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverDepthHeightmapSimOriEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_depth_heightmap_simori_ppo.yaml",
        },
    },
)

gym.register(
    id="AAURoverStereoDepthHeightmapSimOriEnv-v0",
    entry_point="rover_envs.envs.navigation.entrypoints.depth_heightmap_env:StereoDepthHeightmapSimOriEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": env_cfg.AAURoverStereoDepthHeightmapSimOriEnvCfg,
        "skrl_cfgs": {
            "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_stereo_depth_heightmap_simori_ppo.yaml",
        },
    },
)

# The optional FOV configuration may be disabled locally by commenting out its class.
if hasattr(env_cfg, "AAURoverHeightmapFOVEnvCfg"):
    gym.register(
        id="AAURoverHeightmapFOVEnv-v0",
        entry_point="rover_envs.envs.navigation.entrypoints:RoverEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": env_cfg.AAURoverHeightmapFOVEnvCfg,
            "skrl_cfgs": {
                "PPO": f"{os.path.dirname(__file__)}/../../learning/skrl/configs/rover_ppo_dict.yaml",
            },
        },
    )
