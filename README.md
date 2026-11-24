# UMI Policy

A bimanual diffusion policy for two 2-DoF grippers. The policy uses RGB from both wrists, wrist poses, joint angles, and four fingertip ADC histories to predict 16 actions at 10 Hz. Each action contains 26 values. For each hand, it predicts a wrist pose relative to the latest observation, two absolute joint angles in degrees, and two fingertip readings in ADC counts.

Pretrained policies are available for `pick_and_place`, `paper_rubbing`, and `screw_turning`. The data pipeline also supports `bottle_opening`. [Checkpoints and validation results on Hugging Face](https://huggingface.co/wangzizhuo/UMI_Policy)

The calibrated bottle-cap release adds `cap_open_newton` and `cap_close_newton`. They take four signed fingertip histories in newtons and return absolute force predictions in newtons. Each task has a core-success and an expanded training configuration. [Newton data and experiment commands](tools/cap_newton/README.md)

## Train on the R55 server

Run these commands from the checkout root on a Linux host with NVIDIA Docker. Set `UMI_IMAGE` to your CUDA training image. By default the checkout, UMI-FT, reviewed datasets, and run storage are siblings in the same workspace. To use another location, set `UMI_WORKSPACE` or override individual paths. [Workspace layout and configuration](docs/setup.md)

```bash
export UMI_IMAGE=your-cuda-training-image
source scripts/runtime.sh
bash scripts/dp.sh setup
bash scripts/dp.sh prepare pick_and_place
run="$UMI_RUNS/pick_and_place_retrain"
bash scripts/dp.sh train --task pick_and_place --rolling --output "$run"
bash scripts/dp.sh evaluate --task pick_and_place --checkpoint "$run/step-30000.pt" --output "$run/eval"
```

The pick-and-place preset uses batch size 12, a policy learning rate of `4e-4`, a vision learning rate of `1e-5`, and 30,000 updates on a 40,000-step schedule. It learns joint and ADC changes from the latest observation and adds those values back at inference. Task defaults are in [tasks.json](wzz_dp/tasks.json). To reproduce the released paper-rubbing or screw-turning configuration, use [the task baseline runner](wzz_dp/experiments/baselines/task_baseline.py).

## Predict from an observation

Download the matching EMA checkpoint from the model repository. From the same directory, run the following command with input and output paths accessible to the container.

```bash
task=pick_and_place
bash scripts/dp.sh predict --task "$task" \
  --checkpoint "./checkpoints/$task/${task}_joint_adc_delta_ema_30k_seed42.pt" \
  --observation "$UMI_RUNS/observation.npz" \
  --output "$UMI_RUNS/prediction"
```

| NPZ key | Shape | Contents |
|---|---|---|
| `rgb` | `[2, 2, H, W, 3]` | Two observations 0.1 s apart, left and right RGB, uint8 |
| `state` | `[2, 31]` | Both wrists and joint angles, plus the right wrist pose in the left wrist frame |
| `hist` | `[4, 32]` | Raw ADC counts for left fingers 0/1 then right fingers 0/1, oldest sample first |

The result is written to `prediction/predict.json`. Evaluation reports translation error in mm, rotation and joint errors in degrees, and per-finger ADC error in counts against a hold-current-state baseline.

## Repository guide

- [Policy](wzz_dp/policy.py), [data adapter](wzz_dp/data.py), and [training and inference CLI](wzz_dp/run.py)
- [Hexfellow controller](control/hexfellow/src/hexfellow_deploy/control/umi_ik.py), [IK solver](control/hexfellow/src/hexfellow_deploy/robotics/control/ik_core.py), and [robot models](control/hexfellow/robot_resources/urdf/)
- [MuJoCo scenes](sim_scenes/scenes/) and [checkpoint-to-IK bottle-cap simulation](sim_scenes/cap_policy/README.md)
- [Training and experiment launchers](scripts/) and [experiment modules](wzz_dp/experiments/)
- [Dataset review guide](docs/data-review.md) and [v2 release tools](tools/release_v2/)
- [Detailed experiment notes](docs/experiments.md) and [audit tests](tests/)
