#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$(dirname "$(dirname "$root")")"
case "$1" in
  H20) steps=20000; device=6; uuid=GPU-c0d0dc29-8c42-966f-f0a3-f45a3119b486 ;;
  H30) steps=30000; device=7; uuid=GPU-8bef3516-c3e7-3716-051d-c2d1324173cc ;;
  *) exit 2 ;;
esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$device
checkpoint=/runs/open_sweep40_v1/H42/step-$steps.pt
.venv/bin/python -u "$root/rollout.py" "$root" "$checkpoint" "registered-$1" "$uuid" \
    --case-seeds 1100 1101 --registered-yaw 270
