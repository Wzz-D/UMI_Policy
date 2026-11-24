"""Live, read-only tmux dashboard for the 40k experiments."""
import argparse
import json
from pathlib import Path
import time
import subprocess

from sweep40_spec import CONFIGS, load


def get(path):
    try:return load(path)
    except (FileNotFoundError,json.JSONDecodeError):return {}


def last_train(path):
    if not path.is_file():return 0
    with path.open('rb') as f:
        f.seek(max(0,f.seek(0,2)-16384))
        for line in reversed(f.read().splitlines()):
            if line.startswith(b'{"step":'):
                try:return int(json.loads(line)['step'])
                except ValueError:pass
    return 0


def display(root,once):
    while True:
        state=get(root/'state.json');dispatch=get(root/'dispatch.json')
        lines=[f"Open-cap 40k  |  {state.get('stage','starting')}  |  tmux wzz-cap-open-40k",
               'Run   GPU  batch   policy LR    stage                 step / target       latest validation']
        card_rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,index','--format=csv,noheader'],text=True)
        cards=dict(r.split(', ') for r in card_rows.splitlines())
        names=[k+'42' for k in CONFIGS]+[r['config']+'73' for r in get(root/'finalists.json').get('finalists',[])]
        for name in names:
            out=root/name;c=CONFIGS[name[0]]
            s=get(out/'status.json');latest=get(out/'latest.json')
            stage=s.get('stage','queued')
            step=max(last_train(out/'train.log'),latest.get('step',0))
            uid=dispatch.get('active',{}).get(name,'')
            value=f"{latest['score']:.4f} @ {latest['step']}" if latest else '-'
            lines.append(f"{name:<5} {cards.get(uid,'-'):>3} {c.batch:>6} {c.lr:>11.1e}    {stage:<20} {step:>6} / {s.get('target',40000):<6}      {value}")
        if dispatch.get('failures'):lines.append('Worker retries '+str(dispatch['failures']))
        if 'error' in state:lines.append('Error '+state['error'])
        if state.get('stage')=='complete':
            w=state['decision']['winner'];lines.append(f"Winner {w['config']} @ {w['step']}; score {w['score']:.4f}")
        print(('' if once else '\033[2J\033[H')+'\n'.join(lines),flush=True)
        if once or state.get('stage')=='complete':return
        time.sleep(10)


def watch_events(root):
    """Print completed validations and failures, even if the client disconnects and reconnects."""
    seen = set()
    prev = None
    heartbeat = 0.
    while True:
        state = get(root/'state.json')
        dispatch = get(root/'dispatch.json')
        stage = state.get('stage', 'starting')
        changed = (stage, str(dispatch.get('failures', {})), state.get('error'))
        if changed != prev:
            print(f'Stage {stage} | retries {dispatch.get("failures", {})} | {state.get("error", "")}', flush=True)
            prev = changed
        for path in sorted(root.glob('[A-H][0-9][0-9]/eval-*.json')):
            if path in seen:
                continue
            metric = get(path)
            if 'score' in metric:
                print(f'{path.parent.name} {metric["step"]:5d} {metric["score"]:.5f}', flush=True)
                seen.add(path)
        if stage in ('complete','error'):
            return
        if time.monotonic() >= heartbeat:
            jobs = ' '.join(f'{p.parent.name}={last_train(p)}' for p in sorted(root.glob('[A-H][0-9][0-9]/train.log')))
            print('Current steps '+jobs, flush=True)
            heartbeat = time.monotonic() + 300
        time.sleep(30)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--once',action='store_true')
    p.add_argument('--events',action='store_true')
    root=Path(__file__).resolve().parents[1]
    args=p.parse_args()
    if args.events:watch_events(root)
    else:display(root,args.once)
