#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
side=$1
if [[ $side != H20 && $side != H30 ]]; then exit 2; fi
jobs=()
for ((lane=0;lane<4;lane++)); do
    bash "$root/registered_lane.sh" "$side" "$lane" > "$root/formal-$side-$lane.log" 2>&1 &
    jobs+=("$!")
done
status=0
for job in "${jobs[@]}"; do wait "$job" || status=$?; done
exit "$status"
