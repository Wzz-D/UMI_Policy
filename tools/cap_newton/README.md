# Bottle-cap policies with calibrated force

The two tasks share a session split across UMI005–008. Core uses reviewed successful demonstrations. Expanded training adds directional examples supported by the training reference library and connected approach or withdrawal intervals. Validation and test use the same core-success windows for both variants of each task.

## Selected open policy

The open-task inference preset loads `checkpoints/cap_open_newton/cap_open_newton_first4x3_ema_5000_seed42.pt`. This EMA checkpoint predicts clean actions with three times the loss weight on the first four of 16 steps. On 3,430 held-out successful demonstration windows, its first-four-step score was 0.8257 against 0.8474 for the previous 5k checkpoint. Holding the observed state scores 1.000.

To reproduce the selected checkpoint, use the core split, the standard CLIP initialization and the original 40,000-step learning-rate schedule.

```sh
python -m wzz_dp.run train --task cap_open_newton --variant core --cache /runs \
  --output /runs/open-first4x3-reproduction --steps 40000 --stop-after 5000 --seed 42 \
  --batch 12 --policy-lr 2e-4 --vision-lr 1e-5 --joint-loss-weight 1 \
  --first4-loss-weight 3 --prediction-type sample --action-target joint_force_delta --rolling
```

## Data and preparation

Use the November bottle-cap audit including its reviewed manifests, calibrated grids and native sensor histories. The preparation tools reuse the audit's calibration check, pose convention, MCAP reader, paired-image feature extraction and reference window builder. Store model outputs and caches separately from the audit. In the commands below, `CAP_AUDIT` is the audit folder, `CAP_RUNS` is the experiment folder, and the training container mounts them at `/audit` and `/runs`. Make the scripts and the matching `wzz_dp` package available on its Python path.

1. Freeze assignments with `python split.py "$CAP_AUDIT" "$CAP_RUNS/split.json"` or use the frozen split.json. The script accepts the server audit layout and the local report layout. All four jobs share this assignment.
2. On the host, run `python rgb.py "$CAP_AUDIT" "$CAP_RUNS"` and `python verify_axes.py "$CAP_AUDIT" "$CAP_RUNS"`. The image cache uses selected native packet timestamps for both wrists and a 224-pixel image height.
3. In the training container, run `python prepare.py` to build train-only retrieval references and numeric caches. Run `python manifest_report.py /runs` for the exact anchor lists and per-device coverage.
4. Run `dispatch.py` inside a persistent host tmux session with the experiment path in `CAP_RUNS`. The deployed server session is `wzz-cap-newton-dp`. Use `python status.py "$CAP_RUNS"` to inspect progress. Each job saves separate smoke, training, validation and held-out test outputs. The dispatcher resumes from the most recent formal checkpoint in the run directory.

## Policy entry points

From the deployed training container:

```bash
python -m wzz_dp.run predict --task cap_open_newton --variant core \
  --cache /runs --checkpoint /runs/open-core/step-30000.pt \
  --observation observation.npz --output /runs/prediction
```

Provide uint8 RGB with shape `[2 times, 2 wrists, H, W, 3]`, `state[2,31]` and `tactile_N[4,32]`. The four tactile rows are left 0/1 then right 0/1, oldest sample first. The checkpoint contains the task-specific training normalizer. Each of the 16 actions predicts both wrist poses relative to the latest observation and returns four absolute joint angles in degrees and four absolute normal forces in N.

For a checkpoint from the history and batch experiment, read `config.obs_lags` and pass the same integer array as `obs_lags` in the observation NPZ. Lags are ages in 0.1-second ticks, ordered oldest first. With `[6, 1, 0]`, supply paired wrist images at −0.6, −0.1 and 0 seconds as `rgb[3,2,H,W,3]`, with `state[3,31]` at the same query times. The optional `observation_times_ns` field holds those grid query times. Supply the four most recent consecutive right wrist poses as `right_pose_history[4,9]` when `config.right_first` is `motion`. Each row contains XYZ followed by the first two columns of the rotation matrix. The deployed control loop applies the first action and replans at 10 Hz.

The validation score weights wrist, joint and force hold-relative errors by 40%, 40% and 20%. Within each channel, the 16-step mean weighs 75% and the first step weighs 25%. The final comparison reports each physical channel and horizon separately. Test error measures offline prediction on held-out sessions.

## Open-core stability experiment

The `wzz-cap-open-stability` tmux session checks the original 5k and 10k EMA weights before comparing three policy learning rates. Each run uses the same 40k schedule, stops at 12k and keeps a complete 5k state for replay. The dispatcher uses the existing Newton cache mounted at `/runs`; install the code under `/runs/open_stability_v1/code` and run `tools/cap_newton/stability_dispatch.py` from its corresponding host path with `CAP_RUNS` set to the experiment folder.

`stability_eval.py` measures all 3,266 core validation windows and a fixed 480-window observation-shuffling probe. Noise and physical decoding anchors are paired. The primary score uses the mean of the first four steps for each hand and channel, divided by the corresponding hold error. Each result also stores sufficient statistics per collection block for paired intervals. Run `python tools/cap_newton/stability_report.py EXPERIMENT_FOLDER` after syncing the metrics, training logs and completion markers to generate the plots and tables.

The `--replay` dispatcher option restores the 5k states and checks the losses and gradient norms at six original updates. The `--compare-targets` option waits for the learning-rate comparison. It evaluates epsilon prediction against the paired clean-action runs if both training seeds retain a shuffled-observation gap above 0.02 at 8k, 10k and 12k.

`stability_phases.py` builds a training-only manifest of windows fully contained in annotated intervals. The phase probe starts each branch from the same 5k state and samples the same 2,400 core windows over 200 updates. Auxiliary branches add 400 draws from a single phase, using the original core normalizer. Coverage and per-channel clipping fractions are recorded alongside the validation errors. The phase dispatcher keeps the phase-specific trainer in a separate `phase_code` directory.

## Batch 128 and 300 complete epochs

The server run directory `open_b128_e300_v1` contains a frozen copy of the policy and the reviewed history index. From that directory, `python3 tools/epoch_dispatch.py launch` starts or reattaches the supervisor to its saved milestones. Use `tmux attach -t wzz-cap-b128-e300` to inspect the jobs. The trainer's `--epochs 300` option uses one permutation of all 26,997 common windows per epoch, a batch of 128, and a final batch of 117. Validation uses the measured number of windows.

Seven variants and the primary configuration run with seed 42. The primary configuration uses adjacent observations and a policy learning rate of `2e-4 * sqrt(10)`. Epoch 300 determines which configuration gets an independent seed-73 run. The report compares epochs 9 and 300 on identical demonstrations. On the workstation, `python tools/cap_newton/epoch_collect.py --wait` fetches status and the verified report bundle. Both training and evaluation continue on the server while the workstation is offline.
