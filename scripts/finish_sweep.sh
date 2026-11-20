#!/usr/bin/env bash
# Package only a frozen winner. This tmux worker can be restarted after an interruption.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
cd -- "$repo"
out=$UMI_SWEEP
name=$UMI_SWEEP_CONTAINER
delivery="$out/delivery"
exec 9>"$out/delivery.lock"
flock -n 9 || exit 0
while [[ ! -s "$out/selection.json" ]]; do sleep 30; done
if [[ -s "$out/delivery-complete.json" ]]; then exit 0; fi
mkdir -p "$delivery"
cpu=(docker exec -e CUDA_VISIBLE_DEVICES= -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 "$name" python -B)
"${cpu[@]}" -m wzz_dp.experiments.sweep.sweep_results
"${cpu[@]}" -m wzz_dp.experiments.sweep.sweep_phases
for phase in grasp handoff upright; do
    ffmpeg -nostdin -y -loglevel error -framerate 10 -i "$out/replay_work/$phase/%02d.jpg" \
        -frames:v 17 -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart "$delivery/$phase.tmp.mp4"
    frames=$(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of csv=p=0 "$delivery/$phase.tmp.mp4")
    [[ "$frames" == 17 ]]
    mv -f "$delivery/$phase.tmp.mp4" "$delivery/$phase.mp4"
done
until uuid=$(python3 -B -c 'from wzz_dp.experiments.sweep.sweep_driver import free_gpus; print(next(iter(free_gpus()))[1])' 2>/dev/null); do sleep 15; done
docker exec -e CUDA_VISIBLE_DEVICES="$uuid" -e OMP_NUM_THREADS=2 "$name" python -Bu -m wzz_dp.run predict \
    --task pick_and_place --checkpoint "$out/best.pt" --index 0 --seed 42 --output "$out/inference_check" >"$out/inference_check.log" 2>&1
cp "$out/inference_check/predict.json" "$delivery/inference.json"
read -r winner step < <(python3 -B -c 'from wzz_dp.experiments.sweep.sweep_score import ROOT,read; s=read(ROOT/"selection.json"); print(s["winner"],s["step"])')
champ="$out/runs/$winner/seed-42"
ln -f "$champ/final-$step/samples.npz" "$delivery/best_predictions.npz"
ln -f "$champ/step-$step.pt" "$delivery/best.pt"
cp "$out/grid.json" "$out/promoted.json" "$out/legacy_scores.json" "$delivery/"
if [[ -f "$out/preflight/loss_check.json" ]]; then cp "$out/preflight/loss_check.json" "$delivery/"; fi
cp "$out/finalists.json" "$delivery/frozen_steps.json"
(cd "$delivery" && sha256sum best.pt > best.sha256)
"${cpu[@]}" -m wzz_dp.experiments.sweep.sweep_report
python3 -B - <<'PY'
import hashlib
import re
from pathlib import Path
from wzz_dp.experiments.sweep.sweep_score import ROOT, read, write
out=ROOT/'delivery'
linked=re.findall(r'\]\(([^)]+)\)',(out/'REPORT.md').read_text())
for name in set(linked)|{'best.pt','best.sha256','inference.json','phase_errors.csv','finalists.csv','final_errors.csv'}:
    if not (out/name).is_file() or (out/name).stat().st_size==0:
        raise ValueError(f'Missing delivery file {name}')
rows=[]
for path in sorted(out.iterdir()):
    if not path.is_file() or path.name=='SHA256SUMS':
        continue
    with path.open('rb') as f:
        digest=hashlib.sha256()
        for block in iter(lambda:f.read(4*1024*1024),b''):
            digest.update(block)
    rows.append(f'{digest.hexdigest()}  {path.name}')
(out/'SHA256SUMS').write_text('\n'.join(rows)+'\n')
selection=read(ROOT/'selection.json')
write(ROOT/'delivery-complete.json',dict(winner=selection['winner'],step=selection['step'],files=len(rows)))
PY
echo "Published $winner at $step in $delivery"
