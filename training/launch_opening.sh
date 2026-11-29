#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd /runout
exec 9>training.lock
flock -n 9
export NCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
run() {
    python -u -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29623 \
        --nnodes=1 --nproc-per-node=8 "$src/opening_full.py" "$@"
}
if [[ "${1:-}" == "--resume" ]]; then
    m=$(cat micro.txt)
    run train --micro "$m" --resume >> train.log 2>&1
else
    if run probe --micro 32 > probe.log 2>&1; then
        m=32
    elif grep -qi "out of memory" probe.log; then
        m=16
        run probe --micro 16 > probe16.log 2>&1
    else
        exit 1
    fi
    echo "$m" > micro.txt
    run probe-reload --micro "$m" > reload.log 2>&1
    run train --micro "$m" > train.log 2>&1
fi
python "$src/opening_report.py" > report.log 2>&1
