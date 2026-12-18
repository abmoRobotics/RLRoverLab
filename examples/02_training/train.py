import argparse
import math
import os
import random
import sys
from datetime import datetime

# Temporary work around for --viz=none
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser("Welcome to Isaac Lab: Omniverse Robotics Environments!")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="AAURoverEnvSimple-v0", help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--agent", type=str, default="PPO", help="Name of the agent.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint to resume training.")
parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True,
                    help="Enable Weights & Biases logging; --no-wandb keeps logging local.")
parser.add_argument("--terrain", type=str, default=None, help="Registered terrain name, e.g. 'mars' or 'debug'.")
parser.add_argument("--list-terrains", action="store_true", default=False, help="List available terrain types and exit.")
parser.add_argument("--rollouts", type=int, default=None, help="Override PPO rollout steps per environment.")
parser.add_argument("--learning_epochs", type=int, default=None, help="Override PPO learning epochs per rollout update.")
parser.add_argument("--mini_batches", type=int, default=None, help="Override PPO minibatches per learning epoch.")
parser.add_argument("--depth_export", type=str, default=None, help="Stereo depth export; resumes default to the run's bundle.")

# Handle --list-terrains before AppLauncher to avoid starting simulation
if "--list-terrains" in sys.argv:
    from rover_envs.assets.terrains import list_terrains, get_terrain
    print("\nAvailable terrains:")
    for name in list_terrains():
        terrain = get_terrain(name)
        print(f"  - {name}: {terrain.description}")
    sys.exit(0)

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
for option in ("rollouts", "learning_epochs", "mini_batches"):
    value = getattr(args_cli, option)
    if value is not None and value < 1:
        parser.error(f"--{option} must be at least 1.")
if args_cli.checkpoint is not None:
    args_cli.checkpoint = os.path.abspath(os.path.expanduser(args_cli.checkpoint))
    if not os.path.isfile(args_cli.checkpoint):
        parser.error(f"Checkpoint not found: {args_cli.checkpoint}")

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# app_launcher = AppLauncher(launcher_args=args_cli, experience=app_experience)

app_launcher = AppLauncher(args_cli)

import gymnasium as gym  # noqa: E402
from isaaclab_rl.skrl import SkrlVecEnvWrapper  # noqa: E402

simulation_app = app_launcher.app

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from skrl.agents.torch.base import Agent  # noqa: E402
from skrl.trainers.torch import SequentialTrainer  # noqa: E402
from skrl.utils import set_seed  # noqa: E402, F401

import rover_envs.envs.navigation.robots  # noqa: E402, F401
# Import the general agent factory
from rover_envs.learning.agents import create_agent  # noqa: E402
from rover_envs.utils.config import parse_skrl_cfg  # noqa: E402
from rover_envs.utils.logging_utils import log_setup, video_record  # noqa: E402
from rover_envs.utils.skrl_wandb import patch_skrl_summary_writer_for_wandb  # noqa: E402
from rover_envs.utils.terrain_utils import handle_terrain_config  # noqa: E402
from rover_envs.utils.stereo_depth import (  # noqa: E402
    bind_depth_models, bundle_depth_export, configure_depth_observation,
)


def train():
    args_cli_seed = args_cli.seed if args_cli.seed is not None else random.randint(0, 100000000)
    env_cfg = parse_env_cfg(args_cli.task, device="cuda:0" if not args_cli.cpu else "cpu", num_envs=args_cli.num_envs)
    depth_perception = configure_depth_observation(env_cfg, args_cli.depth_export, args_cli.checkpoint)
    if depth_perception is not None:
        env_cfg.seed = args_cli_seed
    
    # Handle terrain configuration.
    terrain_name = handle_terrain_config(args_cli.terrain)
    if terrain_name is not None:
        env_cfg.scene.set_terrain(terrain_name)
    
    # key = agent name, value = path to config file
    experiment_cfg_file = gym.spec(args_cli.task).kwargs.get("skrl_cfgs")[args_cli.agent.upper()]
    experiment_cfg = parse_skrl_cfg(experiment_cfg_file)
    if depth_perception is not None:
        experiment_cfg["seed"] = args_cli_seed
    for option in ("rollouts", "learning_epochs", "mini_batches"):
        value = getattr(args_cli, option)
        if value is not None:
            if args_cli.agent.upper() != "PPO":
                raise ValueError(f"--{option} is a PPO override and requires --agent PPO.")
            experiment_cfg["agent"][option] = value
    if args_cli.agent.upper() == "PPO":
        rollout_samples = experiment_cfg["agent"]["rollouts"] * env_cfg.scene.num_envs
        if experiment_cfg["agent"].get("mini_batches", 1) > rollout_samples:
            raise ValueError("PPO mini_batches cannot exceed rollouts * num_envs.")
    experiment_cfg.setdefault("agent", {}).setdefault("experiment", {})["wandb"] = bool(args_cli.wandb)
    if args_cli.wandb:
        patch_skrl_summary_writer_for_wandb()

    log_dir = log_setup(experiment_cfg, env_cfg, args_cli.agent)
    if depth_perception is not None:
        from isaaclab.utils.io import dump_yaml

        directory = bundle_depth_export(depth_perception, os.path.join(log_dir, "perception"))
        env_cfg.observations.policy.height_scan.params["export_directory"] = str(directory)
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)

    env = None
    try:
        # Create the environment
        render_mode = "rgb_array" if args_cli.video else None
        env = gym.make(args_cli.task, cfg=env_cfg, viewport=args_cli.video, render_mode=render_mode)
        env = video_record(env, log_dir, args_cli.video, args_cli.video_length, args_cli.video_interval)
        env = SkrlVecEnvWrapper(env, ml_framework="torch")
        set_seed(args_cli_seed if args_cli_seed is not None else experiment_cfg["seed"])

        trainer_cfg = experiment_cfg["trainer"].copy()
        trainer_cfg["headless"] = bool(env.unwrapped.sim.get_setting("/app/window/hideUi"))

        agent: Agent = create_agent(args_cli.agent, env, experiment_cfg)
        if depth_perception is not None:
            bind_depth_models(agent.models, depth_perception)
        trainer = SequentialTrainer(cfg=trainer_cfg, agents=agent, env=env)
        if args_cli.checkpoint is not None:
            print(f"[INFO] Loading agent checkpoint: {args_cli.checkpoint}", flush=True)
            agent.load(args_cli.checkpoint)
        trainer.train()
    except Exception as error:
        print(f"[ERROR] Training failed: {error}", file=sys.stderr, flush=True)
        raise
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            simulation_app.close()


if __name__ == "__main__":
    train()
