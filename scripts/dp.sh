#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
mode=${1:?use setup, prepare, verify, train, evaluate or predict}
shift
if [[ "$mode" == setup ]]; then
    ensure_container "$container" "device=${WZZ_GPU:-0}" 2g no
    exit
fi
export UMIFT_COMMIT
UMIFT_COMMIT=$(git -C "$UMIFT_ROOT" rev-parse HEAD)
runtime=(docker exec -w "$repo" -e UMIFT_COMMIT "$container" python -u -m)
case "$mode" in
    prepare)
        task=${1:?provide a task or all}
        "${runtime[@]}" wzz_dp.data --task "$task"
        tasks=("$task")
        if [[ "$task" == all ]]; then tasks=(pick_and_place bottle_opening paper_rubbing screw_turning); fi
        for task in "${tasks[@]}"; do
            (cd -- "$repo" && python3 -m wzz_dp.prepare_rgb --task "$task")
        done ;;
    verify) exec "${runtime[@]}" wzz_dp.verify "$@" ;;
    train|evaluate|predict) exec "${runtime[@]}" wzz_dp.run "$mode" "$@" ;;
    *) echo "Unknown command: $mode" >&2; exit 2 ;;
esac
