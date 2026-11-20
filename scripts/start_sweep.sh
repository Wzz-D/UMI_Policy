#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
out=$UMI_SWEEP
name=$UMI_SWEEP_CONTAINER
mkdir -p -- "$out"
ensure_container "$name" all 16g yes >"$out/setup.log" 2>&1
tmux_env=()
for var in "${path_vars[@]}"; do tmux_env+=(-e "$var=${!var}"); done
driver='exec python3 -Bu -m wzz_dp.experiments.sweep.sweep_driver >> "$UMI_SWEEP/scheduler.log" 2>&1'
if ! tmux has-session -t "=$name" 2>/dev/null; then
    tmux new-session "${tmux_env[@]}" -d -s "$name" -n scheduler -c "$repo" "$driver"
elif ! tmux list-windows -t "$name" -F '#{window_name}' | grep -qx scheduler; then
    tmux new-window "${tmux_env[@]}" -d -t "$name" -n scheduler -c "$repo" "$driver"
fi
if ! tmux list-windows -t "$name" -F '#{window_name}' | grep -qx status; then
    tmux new-window "${tmux_env[@]}" -d -t "$name" -n status -c "$repo" 'watch -n 8 python3 -B -m wzz_dp.experiments.sweep.sweep_driver status'
fi
if [[ ! -s "$out/delivery-complete.json" ]] && ! tmux list-windows -t "$name" -F '#{window_name}' | grep -qx delivery; then
    tmux new-window "${tmux_env[@]}" -d -t "$name" -n delivery -c "$repo" 'exec bash scripts/finish_sweep.sh >> "$UMI_SWEEP/delivery.log" 2>&1'
fi
tmux list-windows -t "$name"
