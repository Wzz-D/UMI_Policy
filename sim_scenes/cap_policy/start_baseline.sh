#!/usr/bin/env bash
set -euo pipefail
run=$(cd "$(dirname "$0")" && pwd)
repo=$(dirname "$(dirname "$run")")
cd "$repo"
case "$1" in
  H20) steps=20000; device=6; uuid=GPU-c0d0dc29-8c42-966f-f0a3-f45a3119b486 ;;
  H30) steps=30000; device=7; uuid=GPU-8bef3516-c3e7-3716-051d-c2d1324173cc ;;
  *) exit 2 ;;
esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$device PYTHONUNBUFFERED=1
checkpoint=/runs/open_sweep40_v1/H42/step-$steps.pt
python=.venv/bin/python
"$python" "$run/rollout.py" "$run" "$checkpoint" smoke-"$1" "$uuid" --case 0 --steps 3
"$python" "$run/rollout.py" "$run" "$checkpoint" smoke-"$1" "$uuid" --case 20 --steps 3
shards=${SIM_SHARDS:-4}
jobs=()
for ((shard=0; shard<shards; shard++)); do
    "$python" "$run/rollout.py" "$run" "$checkpoint" "$1" "$uuid" --shard "$shard" --shards "$shards" \
        > "$run/$1-$shard.log" 2>&1 &
    jobs+=("$!")
done
status=0
for job in "${jobs[@]}"; do wait "$job" || status=$?; done
if ((status)); then exit "$status"; fi
"$python" "$run/check_baselines.py" "$run"
