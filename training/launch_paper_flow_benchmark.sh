#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p /runout/flow_comparison
exec 9>/runout/flow_comparison/benchmark.lock
flock -n 9
ready() {
    local model
    for model in A FM-A C FM-C; do
        [[ -s "/runout/$model/completed.json" ]] || return 1
    done
}
while ! ready; do
    python paper_flow_report.py
    sleep 60
done
# Run in a container exposing one GPU and wait for exclusive compute access.
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; do
    sleep 30
done
python paper_flow_benchmark.py
python paper_flow_report.py
echo "Benchmark and final English report complete."
