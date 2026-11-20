# Shared by the Bash entry points. Python owns path resolution on both hosts.
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
settings=$(cd -- "$repo" && python3 -m wzz_dp.paths)
eval "$settings"
container=${UMI_TRAIN_CONTAINER:-wzz-dp-r55-train}
path_vars=(UMI_WORKSPACE UMI_RUNS UMI_RELEASE UMI_AUDIT UMI_CACHE UMI_SWEEP UMIFT_ROOT UMI_CLIP_WEIGHTS UMI_RAW_ROOT UMI_SWEEP_CONTAINER)

ensure_container() {
    local name=$1 gpu=$2 shm=$3 write_sweep=$4 path var signature existing
    local -a options=()
    local -A mounts=()
    mkdir -p -- "$UMI_RUNS" "$UMI_CACHE"
    for path in "$repo" "$UMI_WORKSPACE" "$UMI_RELEASE" "$UMI_AUDIT" "$UMIFT_ROOT" "$UMI_CLIP_WEIGHTS" "$UMI_RAW_ROOT"; do
        if [[ -e "$path" ]]; then mounts["$path"]=ro; fi
    done
    mounts["$UMI_RUNS"]=rw
    mounts["$UMI_CACHE"]=rw
    if [[ "$write_sweep" == yes ]]; then
        mkdir -p -- "$UMI_SWEEP"
        mounts["$UMI_SWEEP"]=rw
    fi
    for path in "${!mounts[@]}"; do options+=(-v "$path:$path:${mounts[$path]}"); done
    for var in "${path_vars[@]}"; do options+=(-e "$var"); done
    signature=$(printf '%s\0' "$repo" "$gpu" "$shm" "${UMI_IMAGE:-}" "$settings" "${options[@]}" | sha256sum | cut -d' ' -f1)
    if existing=$(docker inspect --format '{{ index .Config.Labels "umi.policy.layout" }}' "$name" 2>/dev/null); then
        if [[ "$existing" != "$signature" ]]; then
            echo "Container $name uses different settings. Choose a new UMI_TRAIN_CONTAINER or UMI_SWEEP_CONTAINER for this checkout." >&2
            return 1
        fi
        docker start "$name" >/dev/null
    else
        docker run -d --name "$name" --gpus "$gpu" --shm-size="$shm" "${options[@]}" -w "$repo" \
            --label "umi.policy.layout=$signature" --entrypoint /bin/sh "${UMI_IMAGE:?Set UMI_IMAGE to your CUDA training image}" -c 'exec sleep infinity'
    fi
    docker exec "$name" pip install --no-index --find-links="$UMI_RUNS/wheels" timm==1.0.22 diffusers==0.35.2 einops==0.8.1
}
