#!/usr/bin/env bash
set -euo pipefail
run=${1:?Pass the experiment directory}
cd /root/Wzz/gripper-dp/wzz_dp
while :; do
    status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$run/status.json")
    case "$status" in
        done) break ;;
        failed) cat "$run/status.json" >&2; exit 1 ;;
    esac
    sleep 20
done
docker exec -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 \
    wzz-pnp-sweep-v2 python -B task_baseline_report.py "$run"
dest="$run/delivery"
ffmpeg -nostdin -y -loglevel error -framerate 10 -i "$run/replay_frames/%02d.jpg" -frames:v 17 \
    -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart "$dest/replay.mp4"
[[ "$(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of csv=p=0 "$dest/replay.mp4")" == 17 ]]
(cd "$dest" && sha256sum *.csv *.json *.md *.png *.mp4 > SHA256SUMS)
tar -czf "$run/delivery.tar.gz.tmp" -C "$dest" .
mv "$run/delivery.tar.gz.tmp" "$run/delivery.tar.gz"
