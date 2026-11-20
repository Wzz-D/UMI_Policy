#!/usr/bin/env bash
set -euo pipefail
workspace=/root/Wzz
container=wzz-dp-r55-train
src="$workspace/gripper-dp/wzz_dp"
release="$workspace/datasets/review_r55_bimanual_v2"
output="$workspace/dp_runs"
mode=${1:?use setup, prepare, verify, train, evaluate or predict}
shift

if [[ "$mode" == setup ]]; then
    mkdir -p "$output"
    if ! docker container inspect "$container" >/dev/null 2>&1; then
        docker run -d --name "$container" --gpus "device=${WZZ_GPU:-0}" --shm-size=2g \
            -v "$workspace:$workspace:ro" -v "$output:$output:rw" -w "$src" \
            --entrypoint /bin/sh dac37be233ee -c 'exec sleep infinity'
    elif [[ "$(docker inspect -f '{{.State.Running}}' "$container")" != true ]]; then
        docker start "$container"
    fi
    docker exec "$container" pip install --no-index --find-links="$output/wheels" \
        timm==1.0.22 diffusers==0.35.2 einops==0.8.1
    exit
fi

export UMIFT_COMMIT
UMIFT_COMMIT=$(git -C "$workspace/UMI-FT" rev-parse HEAD)
runtime=(docker exec -e UMIFT_COMMIT "$container" python -u)
case "$mode" in
    prepare)
        task=${1:?provide a task or all}
        "${runtime[@]}" data.py --release "$release" --task "$task"
        tasks=("$task")
        if [[ "$task" == all ]]; then
            tasks=(pick_and_place bottle_opening paper_rubbing screw_turning)
        fi
        for task in "${tasks[@]}"; do
            python3 "$src/prepare_rgb.py" --release "$release" --task "$task"
        done ;;
    verify) exec "${runtime[@]}" verify.py "$@" ;;
    train|evaluate|predict) exec "${runtime[@]}" run.py "$mode" "$@" ;;
    *) echo "Unknown command: $mode" >&2; exit 2 ;;
esac
