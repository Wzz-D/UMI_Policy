# UMI Policy

A bimanual diffusion policy for two 2-DoF grippers. The policy uses RGB from both wrists, wrist poses, joint angles, and four fingertip ADC histories to predict 16 actions at 10 Hz. Each action contains 26 values. For each hand, it predicts a wrist pose relative to the latest observation, two absolute joint angles in degrees, and two fingertip readings in ADC counts.

Pretrained policies are available for `pick_and_place`, `paper_rubbing`, and `screw_turning`. The data pipeline also supports `bottle_opening`. [Checkpoints and validation results on Hugging Face](https://huggingface.co/wangzizhuo/UMI_Policy)

## Train on the R55 server

The launcher expects this checkout at `/root/Wzz/gripper-dp`, the upstream UMI-FT checkout at `/root/Wzz/UMI-FT`, and the reviewed R55 v2 data, raw recordings, and v1 audit on the server. It uses the existing CUDA Docker image, local dependency wheels, and CLIP ViT-B/32 weights. See [the launcher](wzz_dp/dp.sh) for the mounts and image.

```bash
cd /root/Wzz/gripper-dp/wzz_dp
bash dp.sh setup
bash dp.sh prepare pick_and_place
run=/root/Wzz/dp_runs/pick_and_place_retrain
bash dp.sh train --task pick_and_place --rolling --output "$run"
bash dp.sh evaluate --task pick_and_place --checkpoint "$run/step-30000.pt" --output "$run/eval"
```

The pick-and-place preset uses batch size 12, a policy learning rate of `4e-4`, a vision learning rate of `1e-5`, and 30,000 updates on a 40,000-step schedule. It learns joint and ADC changes from the latest observation and adds those values back at inference. Task defaults are in [tasks.json](wzz_dp/tasks.json). To reproduce the released paper-rubbing or screw-turning configuration, use [the task baseline runner](wzz_dp/task_baseline.py).

## Predict from an observation

Download the matching EMA checkpoint from the model repository. From the same directory, run the following command with input and output paths accessible to the container.

```bash
task=pick_and_place
bash dp.sh predict --task "$task" \
  --checkpoint "/root/Wzz/gripper-dp/checkpoints/$task/${task}_joint_adc_delta_ema_30k_seed42.pt" \
  --observation /root/Wzz/dp_runs/observation.npz \
  --output /root/Wzz/dp_runs/prediction
```

| NPZ key | Shape | Contents |
|---|---|---|
| `rgb` | `[2, 2, H, W, 3]` | Two observations 0.1 s apart, left and right RGB, uint8 |
| `state` | `[2, 31]` | Both wrists and joint angles, plus the right wrist pose in the left wrist frame |
| `hist` | `[4, 32]` | Raw ADC counts for left fingers 0/1 then right fingers 0/1, oldest sample first |

The result is written to `prediction/predict.json`. Evaluation reports translation error in mm, rotation and joint errors in degrees, and per-finger ADC error in counts against a hold-current-state baseline.

## Repository guide

- [Policy](wzz_dp/policy.py), [data adapter](wzz_dp/data.py), and [training and inference CLI](wzz_dp/run.py)
- [Dataset review guide](docs/data-review.md) and [v2 release tools](v2/)
- [Detailed experiment notes](wzz_dp/README.md) and [audit tests](tests/)
