#!/usr/bin/env bash
set -euo pipefail
cd /root/Wzz/gripper-dp/wzz_dp
r=/mnt/local_data/Wzz/dp_runs/pnp_sweep_v2/target_ablation
suffix=
args=()
case "${1:-}" in
  --combined) suffix=-combined; args=(--combined) ;;
  '') ;;
  *) echo 'Expected --combined or no argument' >&2; exit 2 ;;
esac
d="$r/delivery$suffix"
while [[ ! -s "$r/trained$suffix.json" ]]; do sleep 15; done
cpu=(docker exec -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 wzz-pnp-sweep-v2 python -B)
"${cpu[@]}" target_results.py "${args[@]}"
for name in grasp handoff upright; do
    ffmpeg -nostdin -y -loglevel error -framerate 10 -i "$r/replay_work$suffix/$name/%02d.jpg" -frames:v 17 \
        -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart "$d/$name.mp4"
    [[ "$(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of csv=p=0 "$d/$name.mp4")" == 17 ]]
done
"${cpu[@]}" target_report.py "${args[@]}"
(cd "$d" && sha256sum *.csv *.gz *.md *.png *.mp4 *.json > SHA256SUMS)
tar -czf "$d.tar.gz.tmp" -C "$d" .
mv "$d.tar.gz.tmp" "$d.tar.gz"
echo 'Report and replays verified.'

