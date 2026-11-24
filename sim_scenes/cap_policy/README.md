# Bottle-cap policies in MuJoCo

## Run cap closing from this checkout

From the checkout root on Linux, build the bundled Hexfellow controller with
`bash control/hexfellow/scripts/setup_sim.sh`. Install FFmpeg on the host.
The GPU inference container must have the policy dependencies, this checkout
mounted at `/workspace/UMI_Policy`, and access to the closing EMA checkpoint.
Set `POLICY_CKPT` to the checkpoint path inside that container and
`GPU_UUID` to its assigned GPU.

```bash
control/hexfellow/.venv/bin/python sim_scenes/cap_policy/film_close.py \
  sim_scenes/cap_policy dp_runs/cap_close_replay --contact \
  --robot-model control/hexfellow/runs/actuated_grippers_2dof/actuated.xml \
  --scene sim_scenes/scenes/bottle_opening.xml \
  --container wzz-cap-newton-train --gpu "$GPU_UUID" --checkpoint "$POLICY_CKPT" \
  --code /workspace/UMI_Policy \
  --worker /workspace/UMI_Policy/sim_scenes/cap_policy/policy_worker.py
```

The replay writes a video, the exact wrist encoder images, the executed targets,
and a JSON outcome. The wrist cameras are attached to the CAD apertures.
The tracked demonstration frames are mapped to flange targets for Pink IK.
The controller snapshot includes the deployed changes on top of Hexfellow
revision `9ba8ea5f0aa7115a9d2f9b905c8a456904f92dd9`. Its source attribution
is in [NOTICE.md](../../control/hexfellow/NOTICE.md).

The deployment runs the learned policy at 10 Hz through the Hexfellow dual-arm Pink IK controller. At each tick the policy samples 16 actions and executes the first. Its observations come from the two wrist cameras, measured wrist poses, four finger encoders and four normal-force sensors. Each sensor provides 32 causal samples at 120 Hz. Wrist targets are relative to the observed tracker. The two fingers on each hand receive angle commands. The predicted forces are logged alongside the next measured values.

## Environment

Use the robot repository's simulation environment with its native IK extension. Put the composed two-arm MJCF at `runs/actuated_grippers_2dof/actuated.xml`. The cap task directory contains the reconstructed bottle scene at `bottle/scenes/bottle_opening.xml`, its relative mesh and texture assets, `table.png`, `label.png`, `calibration.json`, and `cases.json`. Use the accepted `contact_calibration.json` from the scene report as the runtime `calibration.json`.

The contact model approximates the thread with a coupled hinge and slide. It releases after 1.25 turns, with at least 3.5 mm of thread travel. Success requires at least 40 mm of subsequent axial clearance with the cap and bottle held and bottle tilt under 30° for 0.5 s. Bottle mass, friction and thread parameters are model estimates.

## Run a policy

The following commands assume the cap scripts were copied to the task directory. Set `CAP_RUN` to that directory, `CAP_DATA` to the Newton training cache, `POLICY_CKPT` to the checkpoint path inside the inference container, and `GPU_UUID` to the assigned GPU.

```bash
python "$CAP_RUN/robot_checks.py" "$CAP_RUN" open --registered-yaw 270
python "$CAP_RUN/accept_registered_resets.py" "$CAP_RUN" "$CAP_DATA"
python "$CAP_RUN/rollout.py" "$CAP_RUN" "$POLICY_CKPT" registered-H20 "$GPU_UUID" \
  --registered-yaw 270 --verify-registered
```

Use the checkpoint's matching policy source inside the container through `--policy-code`. The worker reads observation ages from the checkpoint. A motion-conditioned policy also receives the four most recent right wrist poses. Every checkpoint gets the same physically settled observation history and diffusion seed on each paired reset. Each case has a filesystem lock and a JSON completion record. Multiple workers may use `--shards N --shard I` for parallel execution.

## Evaluate and replay

Each trial saves the measured and requested wrists, commanded and reached angles, measured force histories, predicted forces, thread angle and axial lift at each control tick. The primary benchmark uses 20 grasped-cap resets and 20 approach resets per checkpoint. The unregistered poses serve as a separate domain-shift comparison. The two sets use separate result directories.

```bash
python "$CAP_RUN/summarize_rollouts.py" "$CAP_RUN" registered-H20 registered-H30
python "$CAP_RUN/render_action_replays.py" "$CAP_RUN" registered-H20 registered-H30
```

The replay renders a third-person view beside both wrist cameras. It re-executes the saved actuator targets in the same physics simulation and verifies wrist, finger and object state on every step before publishing an H.264 file. The [scene acceptance report](../../reports/cap_sim_v1/SCENE_ACCEPTANCE.md) gives the calibration checks and the measured distance from the demonstrations.
