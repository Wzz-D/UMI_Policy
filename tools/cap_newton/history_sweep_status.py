"""Show tmux progress directly from committed metrics, training logs, and live GPU state."""
import json
from pathlib import Path
import sys
import time


def show(root):
    state=json.loads((root/'status.json').read_bytes()) if (root/'status.json').exists() else {}
    print(time.strftime('%F %T'),state.get('stage','starting'),state.get('error',''))
    print(f"{'configuration':30s} {'seed':4s} {'stage':12s} {'updates':>8s} {'draws':>9s} {'val score':>10s}")
    for status in sorted(root.glob('jobs/*/s*/status.json')):
        v=json.loads(status.read_bytes());folder=status.parent
        training=folder/'train.log';step=0
        if training.exists():
            with training.open('rb') as f:
                f.seek(max(0,training.stat().st_size-32000))
                for l in reversed(f.read().splitlines()):
                    if l.startswith(b'{"step":'):
                        try:step=json.loads(l)['step'];break
                        except ValueError:pass
        scores=sorted((root/'metrics'/v['config']).glob(f"s{v['seed']}-validation-*.json"),
                      key=lambda p:int(p.stem.rsplit('-',1)[1]))
        score=f"{json.loads(scores[-1].read_bytes())['score']:.3f}" if scores else '-'
        batch=int(v['config'].split('-')[0][1:])
        print(f"{v['config']:30s} {v['seed']:4} {v['stage']:12s} {step:8} {step*batch:9} {score:>10s}")
        if v.get('error'):print('   ',v['error'])


if __name__=='__main__':show(Path(sys.argv[1]))
