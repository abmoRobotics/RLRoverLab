"""Fresh mono LTE11 PPO with four-group GroupNorm in both heightmap encoders.

From examples/02_training run /isaac-sim/python.sh mono_groupnorm.py --viz none
Use --num_envs 200 --mini_batches 80 --steps 18000 for the shorter comparison.
For a local smoke run set WANDB_MODE=offline and pass --steps 120.
Checkpoints require the same GroupNorm conversion before loading.
"""

import argparse
from datetime import datetime
import inspect
import os
from pathlib import Path
import sys

TASK = "AAURoverDepthHeightmapSimOriEnv-v0"
GROUPS = 4


def build_agent(env, experiment):
    """Replace only the heightmap layers before PPO constructs its optimizer."""
    from torch import nn
    from rover_envs.learning.agents.skrl import PPO_agent
    from rover_envs.learning.models import ModelFactory

    spaces = (env.observation_space, env.action_space)
    models = ModelFactory.create_models(env, *spaces, experiment["models"])
    for role in ("policy", "value"):
        layers = models[role].encoder.encoder_layers
        indices = [i for i, layer in enumerate(layers) if isinstance(layer, nn.BatchNorm2d)]
        if len(indices) != 8:
            raise RuntimeError(f"Unexpected {role} encoder. Expected eight BatchNorm layers.")
        for i in indices:
            layers[i] = nn.GroupNorm(GROUPS, layers[i].num_features, device=env.device)
    return PPO_agent(experiment, *spaces, env, models=models)


def configure(args):
    import gymnasium as gym
    from rover_envs.utils.config import parse_skrl_cfg

    experiment = parse_skrl_cfg(gym.spec(TASK).kwargs["skrl_cfgs"]["PPO"])
    experiment["seed"] = args.seed
    experiment["trainer"].update(timesteps=args.steps, headless=True, close_environment_at_exit=False)
    experiment["agent"].update(rollouts=60, learning_epochs=4, mini_batches=args.mini_batches)
    metadata = dict(task=TASK, terrain="lunar_lte11", normalization="GroupNorm", groups=GROUPS,
                    num_envs=args.num_envs, seed=args.seed, initialization="fresh")
    experiment["agent"]["experiment"].update(
        directory="rover_mono_groupnorm",
        experiment_name=f"GN4_mono_{args.num_envs}env_{datetime.now():%Y%m%d_%H%M%S}",
        wandb=True, wandb_kwargs={"project": "RLRoverLab-examples_02_training", "config": metadata},
    )
    return experiment


def train(args):
    import gymnasium as gym
    from isaaclab_rl.skrl import SkrlVecEnvWrapper
    from isaaclab_tasks.utils import parse_env_cfg
    from skrl.trainers.torch import SequentialTrainer
    from skrl.utils import set_seed

    import rover_envs.envs.navigation.robots  # noqa: F401
    from rover_envs.utils.logging_utils import log_setup
    from rover_envs.utils.skrl_wandb import patch_skrl_summary_writer_for_wandb

    os.chdir(Path(__file__).resolve().parent)
    set_seed(args.seed)
    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.scene.set_terrain("lunar_lte11")
    experiment = configure(args)
    log_setup(experiment, cfg, "PPO")
    # Older checkouts only expose the zero-argument TensorBoard adapter.
    if "num_envs" in inspect.signature(patch_skrl_summary_writer_for_wandb).parameters:
        patch_skrl_summary_writer_for_wandb(num_envs=args.num_envs)
    else:
        patch_skrl_summary_writer_for_wandb()
    env = SkrlVecEnvWrapper(gym.make(TASK, cfg=cfg), ml_framework="torch")
    try:
        set_seed(args.seed)
        agent = build_agent(env, experiment)
        trainer = SequentialTrainer(cfg=experiment["trainer"], agents=agent, env=env)
        print(f"Fresh GroupNorm PPO, {args.num_envs} environments, {args.steps} steps", flush=True)
        trainer.train()
        agent.writer.close()
        import wandb
        wandb.finish()
    finally:
        env.close()


def main():
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=100)
    parser.add_argument("--mini_batches", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000000)
    parser.add_argument("--seed", type=int, default=42)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.steps < 60 or not 1 <= args.mini_batches <= args.num_envs * 60:
        parser.error("Use at least one rollout and 1 to num_envs * 60 minibatches.")
    args.enable_cameras = True
    sys.argv = [sys.argv[0]]
    app = AppLauncher(args).app
    try:
        train(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)  # Kit fast shutdown can otherwise report success after an exception.
    app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
