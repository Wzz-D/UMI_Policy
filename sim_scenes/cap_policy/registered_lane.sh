#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$(dirname "$(dirname "$root")")"
side=$1
lane=$2
case "$side" in
 H20) device=6; part=$lane; uuid=GPU-c0d0dc29-8c42-966f-f0a3-f45a3119b486 ;;
 H30) device=7; part=$((lane+4)); uuid=GPU-8bef3516-c3e7-3716-051d-c2d1324173cc ;;
 *) exit 2 ;;
esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$device
case $((part % 3)) in
  0) queue=(H20 H30 A20) ;;
  1) queue=(H30 A20 H20) ;;
  2) queue=(A20 H20 H30) ;;
esac
wait_for=(--wait-for-shard "$side:$lane:4")
for name in "${queue[@]}"; do
    if [[ "$name" == A20 ]]; then
        .venv/bin/python -u "$root/start_candidate.py" "$root" \
          /mnt/local_data/Wzz/dp_runs/cap_newton/right_first_v1/report/decision.json \
          --gpu "$uuid" --egl "$device" --shards 8 --shard "$part" --registered "${wait_for[@]}"
    else
        if [[ "$name" == H20 ]]; then step=20000; else step=30000; fi
        .venv/bin/python -u "$root/rollout.py" "$root" "/runs/open_sweep40_v1/H42/step-$step.pt" \
          "registered-$name" "$uuid" --registered-yaw 270 --verify-registered --shards 8 --shard "$part" "${wait_for[@]}"
    fi
    wait_for=()
done
