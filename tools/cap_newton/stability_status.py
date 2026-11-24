"""Print the current experiment steps and most recent full validation scores."""
import json
from pathlib import Path
import sys


def last_step(path):
    if not path.exists(): return ''
    with path.open('rb') as f:
        end=f.seek(0,2);f.seek(max(0,end-65536))
        for line in reversed(f.read().splitlines()):
            if line.startswith(b'{"step":'):
                try:return str(json.loads(line)['step'])
                except ValueError:continue
    return ''


def main(root):
    for folder in (root,root/'targets',root/'phases'):
        marker=folder/'state.json'
        if marker.exists():
            v=json.loads(marker.read_text())
            print(f'{folder.name}: {v["status"]}   {v.get("failures",{})}')
    print(f'{"Run":34} {"Step":>6} {"Probes":>6} {"Last full score":>19}  Status')
    for f in [root,root/'targets',root/'phases']:
        for d in sorted(f.glob('*')):
            if not d.is_dir():continue
            if not any((d/s).exists() for s in ('train.log','worker.log','eval.log')):continue
            full=sorted(d.glob('full-*.json'),key=lambda p:int(p.stem.split('-')[-1]))
            latest=''
            if full:
                doc=json.loads(full[-1].read_text());latest=f"{doc['step']} / {doc['first4'][0]:.4f}"
            train=d/'train.log' if (d/'train.log').exists() else d/'worker.log'
            status='complete' if (d/'complete').exists() else 'in progress'
            print(f'{str(d.relative_to(root)):34} {last_step(train):>6} {len(list(d.glob("probe-*.json"))):>6} {latest:>19}  {status}')


if __name__=='__main__':
    main(Path(sys.argv[1]))

