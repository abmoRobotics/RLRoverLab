# Depth camera training

## Single-camera proximity

`AAURoverDepthEnv-v0` uses **one active depth camera**, placed at the left
StereoCD/LightStereo camera mount with the same orientation, intrinsics and
320×180 resolution. There is no right camera, RGB observation, event generation
or LightStereo inference. The height scanner is disabled.

The renderer supplies axial depth in metres (`distance_to_image_plane`). The
policy receives a single proximity channel:

```text
proximity = clamp(1 - depth_metres / 10, 0, 1)
```

| Depth | Proximity input |
| --- | --- |
| 0.5 m | 0.95 |
| 1 m | 0.90 |
| 2 m | 0.80 |
| 5 m | 0.50 |
| 10 m or farther | 0.00 |

Non-finite/non-positive samples also map to zero. This fixed metric scale is
shared across all environments and frames, without per-image contrast scaling.
The camera's physical clipping range remains 0.1–100 m. Larger input values mean
closer surfaces, including nearby ground; proximity is not an obstacle/danger label.

The image has shape `[N,180,320,1]`, after the same five scalar observations,
giving **57,605 inputs**. The CNN architecture and PPO settings match the
stereo-depth task, with one input channel. Weights start fresh unless
`--checkpoint` is explicitly supplied. Two-channel stereo-depth checkpoints
cannot load directly into this one-channel model.

The preset is
`rover_envs/envs/navigation/learning/skrl/configs/rover_depth_ppo.yaml`, with log
directory `rover_depth`, experiment name `depth_proximity_10m`, and checkpoint
interval `4000`.

From `examples/02_training`, using the Isaac Sim Python environment:

```bash
python train.py --enable_cameras --headless \
  --task AAURoverDepthEnv-v0 --num_envs 1 --terrain lunar_lte11
```

Choose `--num_envs` for the available GPU capacity; this task has not been GPU
benchmarked. To resume, add `--checkpoint /path/to/proximity_run/checkpoints/best_agent.pt`.

After training, from `examples/03_inference`:

```bash
python eval.py --enable_cameras --viz=kit --encoder_vis \
  --task AAURoverDepthEnv-v0 --num_envs 1 --terrain lunar_lte11 \
  --checkpoint /path/to/proximity_run/checkpoints/best_agent.pt
```

The encoder viewer shows the actual policy input with a fixed 0–1 display scale,
labelled `Depth proximity: 0–10 m; near=white, far/no hit=black`.

Before a long run, verify the input changes as the rover moves and refreshes
after reset. To assess a trained policy's use of depth, compare matched
evaluations with normal proximity and with the image inputs zeroed while
retaining the five scalar observations. Compare navigation success and
collisions; CNN activations alone do not establish that depth improves behavior.
The representation change is a hypothesis to test, not a diagnosis of a failed run.

CPU-only checks for both depth tasks, from the repository root:

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
```

## Stereo depth baseline

`AAURoverDepthStereoEnv-v0` replaces StereoCD's event images with two Isaac Sim
rendered depth images. It keeps the same 320×180 cameras, mounts, orientation,
intrinsics, 12 cm baseline, rover behavior, CNN architecture and PPO settings.
It uses the normal rover environment, without event generation or LightStereo.

Each image contains axial depth (`distance_to_image_plane`) in metres. The
policy receives left then right as `[N,180,320,2]`, divided by the cameras' 100 m
far limit and clamped to `[0,1]`. Non-finite/non-positive samples map to 1 (far).
The five scalar observations precede the flattened image, giving 115,205 inputs.

The CNN and PPO start with **fresh weights** unless `--checkpoint` is explicitly
provided. The preset is
`rover_envs/envs/navigation/learning/skrl/configs/rover_depth_stereo_ppo.yaml`.
It logs to `rover_depth_stereo`, uses experiment name `depth_stereo`, and saves
periodic checkpoints every 4000 steps while retaining skrl's best-agent saving.

From `examples/02_training`, using the Isaac Sim Python environment:

```bash
python train.py --enable_cameras --headless \
  --task AAURoverDepthStereoEnv-v0 --num_envs 1 --terrain lunar_lte11
```

Choose `--num_envs` for the available GPU capacity; this task has not been GPU
benchmarked. Terrain defaults remain the same as StereoCD when `--terrain` is
omitted. To resume a depth run, add `--checkpoint /path/to/checkpoints/best_agent.pt`.

After training, from `examples/03_inference`:

```bash
python eval.py --enable_cameras --viz=kit --encoder_vis \
  --task AAURoverDepthStereoEnv-v0 --num_envs 1 --terrain lunar_lte11 \
  --checkpoint /path/to/depth_run/checkpoints/best_agent.pt
```

The policy encoder panel labels its inputs `Depth input: left | right`. Supply
the depth run's checkpoint explicitly; this new task has no bundled trained agent.

CPU-only regression checks from the repository root:

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p test_stereo_depth.py -v
```
