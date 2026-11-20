#!/usr/bin/env bash
# On the Wzz host, select the best fully evaluated run and render the recorded clips.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
R=${1:?provide experiment root}
out="$R/delivery"
docker exec "$container" python -m wzz_dp.experiments.trajectory.trajectory_report "$R"
step=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["step"])' "$out/selection.json")
sha256sum "$R/full_x0/step-$step.pt" > "$out/best.sha256"
docker exec "$container" python -m wzz_dp.experiments.trajectory.trajectory_replay --samples "$R/full_x0/eval-$step/samples.npz" \
    --indices 533 552 593 --video-frames --output "$out/replays"
docker exec "$container" python -m wzz_dp.experiments.trajectory.trajectory_replay --samples "$R/full_x0/eval-$step/samples.npz" \
    --challenge --video-frames --output "$out/replays"
challenge=$(python3 -c 'import json,sys; print("%04d" % json.load(open(sys.argv[1]))["index"])' "$out/replays/challenge.json")
for pair in 0533:01_grasp 0552:02_transport 0593:03_release "$challenge:04_challenge"; do
    id=${pair%:*}
    name=${pair#*:}
    ffmpeg -nostdin -loglevel error -y -framerate 10 -i "$out/replays/frames-$id/%02d.jpg" \
        -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart "$out/$name.mp4"
done
python3 - "$R" <<'PY'
import json,sys,zipfile
from pathlib import Path
r=Path(sys.argv[1])
with zipfile.ZipFile(r/'delivery'/'overfit-64.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for name in ['overfit','overfit_x0']:
        images=sorted((r/name/'charts').glob('*.png'))
        if len(images)!=64: raise ValueError(f'Expected 64 charts for {name}')
        for path in images: z.write(path,f'{name}/{path.name}')
        for step in [500,1000,2000]:
            for f in ['metrics.json','samples.npz']:
                path=r/name/f'eval-{step}'/f
                z.write(path,path.relative_to(r))
    raw=r/'overfit/raw-2000'
    for p in [r/'windows.json',r/'diagnosis.json',raw/'metrics.json',raw/'samples.npz',
              *sorted((raw/'charts').glob('*.png'))]:
        z.write(p,p.relative_to(r))
PY
