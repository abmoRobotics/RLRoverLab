# Manual rover cameras

Run these commands from the repository root using the Isaac Sim Python environment.

| Mode | Command |
| --- | --- |
| RGB mono | `python 07_gpu_event_RGB/manual_event_drive.py --camera_source rgb` |
| RGB stereo | `python 07_gpu_event_RGB/manual_event_drive.py --camera_source rgb --stereo` |
| Event mono | `python 07_gpu_event_RGB/manual_event_drive.py --camera_source event` |
| Event stereo | `python 07_gpu_event_RGB/manual_event_drive.py --camera_source event --stereo` |
| RGB with LightStereo | `python 07_gpu_event_RGB/manual_event_drive.py --camera_source rgb --lightstereo` |
| Event with LightStereo | `python 07_gpu_event_RGB/manual_event_drive.py --camera_source event --lightstereo` |

These flags automatically enable camera rendering. `--lightstereo` also enables
the stereo pair. Each invocation selects one source, RGB or events. Without
camera flags, the script runs without cameras; the legacy `--enable_cameras`
flag selects mono events.

All modes reuse the training camera configuration at 320×180. Mono uses the
center mount; stereo uses the parallel left/right pair with a 12 cm baseline.
The preview shows the selected input(s), plus disparity when LightStereo is on.
Disparity is normalized by 192 internally and contrast-stretched per environment
for display. Event inputs use the training CD encoding (OFF=0, neutral=0.5,
ON=1); the red/green preview colors are only for display. RGB inputs retain all
three color channels.

Use `--num_envs 3 --view_mode tiled` to view all three environments, or
`--num_envs 3 --view_mode single --env_index 1` to view the second environment.
The environment view is independent of mono/stereo selection.

LightStereo uses the existing frozen pretrained LightStereo-S model and cached
weights. To override them, add
`--lightstereo_checkpoint /path/to/LightStereo-S-SceneFlow.ckpt`; this is the
stereo model checkpoint, not a PPO agent checkpoint. Adjust inference batching
with `--lightstereo_batch_size 8`. LightStereo dependencies are needed only when
it is enabled; install the repository extra with `pip install -e '.[lightstereo]'`.

The existing `--robot {aau_rover_simple,aau_rover,exomy}` selection and W/S, A/D,
X (stop), R (reset) controls remain available. Reset clears event history and
the preview while retaining the loaded frozen model.

CPU-only regression checks (no simulation, pretrained weights or CUDA context):

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s 07_gpu_event_RGB/tests -v
```
