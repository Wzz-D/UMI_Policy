#!/usr/bin/env bash
set -euo pipefail
src=/root/Wzz/gripper-dp/wzz_dp
out=/mnt/local_data/Wzz/dp_runs/pnp_sweep_v2
link=/root/Wzz/dp_runs/pnp_sweep_v2
name=wzz-pnp-sweep-v2
mkdir -p "$out"
if [[ ! -e "$link" && ! -L "$link" ]]; then ln -s "$out" "$link"; fi
[[ "$(readlink -f "$link")" == "$out" ]]
if ! docker container inspect "$name" >/dev/null 2>&1; then
    docker run -d --name "$name" --gpus all --shm-size=16g \
       -v /root/Wzz:/root/Wzz:ro -v "$out:$out:rw" -w "$src" \
       --entrypoint /bin/sh dac37be233ee -c 'exec sleep infinity'
fi
docker start "$name" >/dev/null
docker exec "$name" pip install --no-index --find-links=/root/Wzz/dp_runs/wheels \
    timm==1.0.22 diffusers==0.35.2 einops==0.8.1 >"$out/setup.log" 2>&1
driver="python3 -Bu sweep_driver.py >> '$out/scheduler.log' 2>&1"
if ! tmux has-session -t "=$name" 2>/dev/null; then
    tmux new-session -d -s "$name" -n scheduler -c "$src" "$driver"
elif ! tmux list-windows -t "$name" -F '#{window_name}' | grep -qx scheduler; then
    tmux new-window -d -t "$name" -n scheduler -c "$src" "$driver"
fi
if ! tmux list-windows -t "$name" -F '#{window_name}' | grep -qx status; then
    tmux new-window -d -t "$name" -n status -c "$src" 'watch -n 8 python3 -B sweep_driver.py status'
fi
if [[ ! -s "$out/delivery-complete.json" ]] && ! tmux list-windows -t "$name" -F '#{window_name}' | grep -qx delivery; then
    tmux new-window -d -t "$name" -n delivery -c "$src" "bash finish_sweep.sh >> '$out/delivery.log' 2>&1"
fi
tmux list-windows -t "$name"

