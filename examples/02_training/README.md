# Stereo depth training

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
