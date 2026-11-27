
We provide a number of examples on how to use the suite, these can be found in the examples directory. Below we show how to run the files.
## Training a new agent
In the example we show how to train a new agent using the suite:
```bash
# Run training script or evaluate pre-trained policy
cd examples/02_training/train.py
python train.py --task="AAURoverEnv-v0" --num_envs=128
python train.py --task="AAURoverEnvSimple-v0" --num_envs=128
```

### Stereo CD-frame training

The `AAURoverCDStereoEnv-v0` task uses two parallel pinhole cameras with a 12 cm baseline centered on the
existing CD camera mount. Each camera runs an independent GPU event simulation at physics rate. The policy
receives a `180×320×2` CD image, with the left camera in channel 0 and the right camera in channel 1, plus the
existing five navigation/action inputs. CD values remain OFF=0.0, no event=0.5, and ON=1.0.

Run from the repository root:

```bash
python examples/02_training/train.py --task AAURoverCDStereoEnv-v0 --agent PPO --enable_cameras --num_envs 8
```

The task selects `rover_cd_stereo_ppo.yaml`, which configures the existing CD CNNs for two image channels.
The live observation viewer shows separate `policy-rgb_image-left` and `policy-rgb_image-right` images,
with OFF events in black, no events in gray, and ON events in white. Training still receives the combined
two-channel floating-point observation.
The single-camera `AAURoverCDEnv-v0` task remains available with its existing training configuration.
Stereo offsets use the installed Isaac Lab quaternion convention. This corrects the earlier baseline
placement on Isaac Lab 3.x, affecting both the raw stereo-CD task and the LightStereo task below.

### Stereo CD with pretrained LightStereo-S

`AAURoverCDStereoLightStereoEnv-v0` uses the same two CD cameras and rewards, with this observation pipeline:

`left/right CD frames -> frozen LightStereo-S -> disparity image -> PPO-trained CNN -> action network`

Install the optional inference dependency from the repository root (using Isaac Sim's Python environment):

```bash
python -m pip install -e '.[lightstereo]'
```

Train the new task:

```bash
python examples/02_training/train.py \
  --task AAURoverCDStereoLightStereoEnv-v0 \
  --terrain lunar_lte11 \
  --agent PPO \
  --num_envs 8 \
  --enable_cameras \
  --viz kit \
  --encoder_vis
```

The official `LightStereo-S-SceneFlow.ckpt` (about 14 MB) downloads automatically on first use to
`~/.cache/rlroverlab/models/pretrained_checkpoints/LightStereo-S/` (or under `XDG_CACHE_HOME`).
Its source revision and SHA256 are fixed, and the file is verified before loading. All stereo weights,
including the MobileNet backbone, are loaded from this checkpoint; there is no separate ImageNet download.
The adapted upstream inference code and its usage terms are recorded in
`rover_envs/third_party/lightstereo/README.md`.

Each CD image is repeated across three channels and ImageNet-normalized. The 320x180 pair is edge-padded
to 320x192 for inference, then cropped back without resizing. The policy receives the five navigation
values followed by a 180x320x1 predicted disparity image, scaled as pixel disparity / 192. No simulator
depth is supplied. LightStereo remains frozen in evaluation mode; PPO updates the downstream actor and
critic CNNs. The new task selects `rover_cd_stereo_lightstereo_ppo.yaml` and logs to a separate
`logs/skrl/rover_cd_stereo_lightstereo/` directory. Start a new PPO run: raw stereo-CD checkpoints have
different observation dimensions and cannot be reused for this task.

Both training and evaluation accept these optional overrides:

- `--lightstereo_checkpoint /path/to/weights.ckpt`: use a local LightStereo-S checkpoint, including offline.
  This is distinct from `--checkpoint`, which selects a trained PPO agent during evaluation.
  Use the same LightStereo weights for training and evaluation.
- `--lightstereo_batch_size 8`: maximum number of rover pairs processed simultaneously, to bound GPU memory.
  This controls inference only. One frozen model is shared across all rovers in the environment instance.

For evaluation from `examples/03_inference`, use a checkpoint trained on the new task:

```bash
python eval.py \
  --task AAURoverCDStereoLightStereoEnv-v0 \
  --terrain lunar_lte11 \
  --agent PPO \
  --num_envs 1 \
  --enable_cameras \
  --viz kit \
  --checkpoint /path/to/new_ppo_agent.pt \
  --encoder_vis \
  --encoder_vis_interval 1
```

In **Scene Debug Visualization > Observations**, `policy-stereo_disparity` displays the prediction with
contrast scaled for viewing. The policy's numerical observation is unchanged by that display scaling.
**Policy Encoder** shows the downstream trainable CNN and labels its input as LightStereo-S disparity.
The pretrained model was trained on intensity images; useful disparity on CD inputs and obstacle-avoidance
learning must be evaluated rather than assumed.

### Live policy encoder visualization

Add `--encoder_viz` (or its equivalent `--encoder_vis`) when training or evaluating a mono or stereo CD task
with the Kit GUI. Both `examples/02_training/train.py` and `examples/03_inference/eval.py` support the option:

```bash
python examples/02_training/train.py \
  --task AAURoverCDStereoEnv-v0 \
  --agent PPO \
  --num_envs 8 \
  --enable_cameras \
  --viz kit \
  --encoder_viz \
  --encoder_vis_interval 5
```

Open **IsaacLab > Scene Debug Visualization > Policy Encoder**. Its checkbox starts checked, and the panel
shows the actual CD input, a grid of convolution feature maps, and the final 60-value latent vector passed
to the policy's action network. Use the existing **Environment Index** control in **Viewer Settings** to
select the rover, and the encoder's stage selector to inspect different pooling stages (the last stage is
selected initially). The UI numbers environments from 1, while `--encoder_vis_env` uses indices from 0.
Feature maps are fused stereo features, not separate
left/right images. Tiles have independent contrast normalization; latent bars use a symmetric per-frame
scale, with cyan for positive values and orange for negative values. Raw feature ranges and latent statistics
are displayed alongside the plots. These visualizations are learned activations, not depth or obstacle masks.

The CNN is part of the policy and is updated by PPO's optimizer. The viewer samples existing rollout forwards
using the current weights, skips optimizer minibatches, and introduces no extra encoder passes or gradient
changes. `--encoder_vis_interval` defaults to 10 rollout forwards; use 1 for every rollout forward, or increase
it to reduce display overhead. `--encoder_vis_env` selects the initial rover, defaulting to 0, and sets the
shared Environment Index control accordingly. Uncheck **Policy Encoder** to stop capture and hide its plots;
rechecking resumes capture on the next rollout. There is no separate encoder window. Without either enabling
flag, no encoder hooks or panel are created. A visible Kit GUI and the environment debug panel are required.

To inspect an existing checkpoint, run from `examples/03_inference`:

```bash
python eval.py \
  --task AAURoverCDStereoEnv-v0 \
  --agent PPO \
  --num_envs 1 \
  --enable_cameras \
  --viz kit \
  --checkpoint /path/to/agent.pt \
  --encoder_vis \
  --encoder_vis_interval 1
```

The evaluation viewer uses the loaded policy weights. Evaluation does not update the encoder.

## Using pre-trained agent
```bash
# Run training script or evaluate pre-trained policy
cd examples/03_inference
python eval.py --task="AAURoverEnv-v0" --num_envs=32
python eval.py --task="AAURoverEnvSimple-v0" --num_envs=32
```
## Recording data
```bash
# Run training script or evaluate pre-trained policy
cd examples/03_inference
python eval.py --task="AAURoverEnv-v0" --num_envs=32 --dataset_name="dataset_name" --dataset_dir="../../datasets"
python eval.py --task="AAURoverEnvSimple-v0" --num_envs=32 --dataset_name="dataset_name" --dataset_dir="../../datasets"
