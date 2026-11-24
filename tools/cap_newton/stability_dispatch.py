"""Run the stability checks in tmux, assigning at most one worker per idle GPU."""
import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

from dispatch import gpu_rows
from stability_spec import FULL, LATE, PROBE, RATES

CONTAINER = 'wzz-cap-newton-train'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MOUNT = '/runs/' + ROOT.name
CODE = MOUNT + '/code'
TOOLS = CODE + '/tools/cap_newton'


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def python_command(uuid,code=CODE):
    upstream = subprocess.check_output(['docker','inspect','--format',
        '{{range .Mounts}}{{if eq .Destination "/umi"}}{{.Source}}{{end}}{{end}}',CONTAINER],text=True).strip()
    sha = subprocess.check_output(['git','-c','safe.directory='+upstream,'-C',upstream,'rev-parse','HEAD'],text=True).strip()
    return ['docker','exec','-w',code,'-e','PYTHONPATH='+code,'-e','CUDA_VISIBLE_DEVICES='+uuid,
              '-e','UMIFT_COMMIT='+sha,CONTAINER,'python','-u']


def worker(job, uuid):
    dest = ROOT/job
    dest.mkdir(parents=True,exist_ok=True)
    inside = MOUNT+'/'+job
    prefix = python_command(uuid)
    def run(cmd, name):
        with (dest/name).open('a') as log:
            subprocess.run(prefix+list(map(str,cmd)), stdout=log, stderr=subprocess.STDOUT, check=True)
    man = MOUNT+'/manifest.json'
    if job=='reference':
        run([TOOLS+'/stability_eval.py','/runs/open-core','--out',inside,'--manifest',man,
             '--reference','--steps',5000,10000],'eval.log')
    else:
        rate, seed = dest.name.split('-')
        target_run=Path(job).parent.name=='targets'
        prediction_type='epsilon' if target_run else 'sample'
        steps=FULL if target_run else PROBE
        if not (dest/'step-12000.pt').exists():
            args=['-m','wzz_dp.run','train','--task','cap_open_newton','--variant','core','--cache','/runs',
                  '--output',inside,'--rolling','--steps',40000,'--stop-after',12000,'--batch',12,
                  '--micro-batch',12,'--seed',seed,'--policy-lr',RATES[rate],'--vision-lr',1e-5,
                  '--prediction-type',prediction_type,'--action-target','joint_force_delta','--stability-log',
                  '--save-steps',*steps,'--keep-resume-steps',5000]
            if (dest/'resume.pt').exists():
                args+=['--checkpoint',inside+'/resume.pt']
            run(args,'train.log')
        run([TOOLS+'/stability_eval.py',inside,'--out',inside,'--manifest',man,'--steps',*steps],'eval.log')
    (dest/'complete').touch()


def ranks():
    ranking={}
    for name in RATES:
        path=ROOT/(name+'-42')
        probes=[json.loads((path/f'probe-{k}.json').read_text())['first4'] for k in LATE]
        gaps=[v[1]-v[0] for v in probes]
        scores=[json.loads((path/f'full-{k}.json').read_text())['first4'][0] for k in LATE]
        ranking[name]=dict(mean=sum(scores)/3, gaps=gaps, responsive=all(v>.02 for v in gaps))
    return ranking


def replay_spike():
    """Use an idle card once the screen has launched its three workers."""
    for name in ('control-42','medium-42'):
        trace=ROOT/('replay-'+name)
        if (trace/'trace.json').exists():
            continue
        while True:
            state=json.loads((ROOT/'state.json').read_text())
            active=set(state.get('active',{}).values())
            free=[u for i,u in gpu_rows() if u not in active]
            if free and (ROOT/name/'resume-5000.pt').exists() and (ROOT/'low-42/train.log').exists():
                break
            time.sleep(15)
        subprocess.run(python_command(free[0])+[TOOLS+'/stability_replay.py',
                       MOUNT+'/'+name,MOUNT+'/replay-'+name],check=True)


def compare_targets():
    """Advance only after the lower LR remains responsive at three late points in both seeds."""
    target_root=ROOT/'targets'
    target_root.mkdir(exist_ok=True)
    lock=(target_root/'dispatch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while json.loads((ROOT/'state.json').read_text())['status']!='complete':
        time.sleep(20)
    winner=json.loads((ROOT/'selection.json').read_text())['repeat']
    gaps={}
    if winner:
        for seed in (42,73):
            path=ROOT/f'{winner}-{seed}'
            rows=[json.loads((path/f'probe-{s}.json').read_text())['first4'] for s in LATE]
            gaps[seed]=[r[1]-r[0] for r in rows]
    if not gaps or min(min(v) for v in gaps.values())<=.02:
        save(target_root/'state.json',dict(status='insufficient_stability',gaps=gaps))
        return
    jobs=[f'targets/{winner}-{seed}' for seed in (42,73)]
    active={};failures={}
    while not all((ROOT/j/'complete').is_file() for j in jobs):
        for job,(child,uid) in list(active.items()):
            if child.poll() is None: continue
            if child.returncode: failures[job]=failures.get(job,0)+1
            del active[job]
        free=[u for _,u in gpu_rows() if u not in {v[1] for v in active.values()}]
        for job in jobs:
            if free and job not in active and not (ROOT/job/'complete').exists() and failures.get(job,0)<2:
                uid=free.pop(0)
                active[job]=(subprocess.Popen([sys.executable,__file__,'--job',job,'--gpu',uid]),uid)
        save(target_root/'state.json',dict(status='running',rate=winner,active=list(active),failures=failures))
        if not active and max(failures.values(),default=0)>=2: raise RuntimeError(failures)
        time.sleep(12)
    save(target_root/'state.json',dict(status='complete',rate=winner,gaps=gaps))


def supervise():
    lock=(ROOT/'dispatch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    active={}; failures={}
    while True:
        for job,(p,uid) in list(active.items()):
            if p.poll() is None:
                continue
            if p.returncode:
                failures[job]=failures.get(job,0)+1
            del active[job]
        jobs=['reference']
        if (ROOT/'reference/complete').exists():
            jobs += [r+'-42' for r in RATES]
        if all((ROOT/(r+'-42')/'complete').exists() for r in RATES):
            rank=ranks()
            candidates=[r for r in ('medium','low') if rank[r]['responsive'] and
                        (not rank['control']['responsive'] or rank[r]['mean']<rank['control']['mean'])]
            winner=min(candidates,key=lambda r:rank[r]['mean']) if candidates else None
            save(ROOT/'selection.json',dict(ranking=rank,repeat=winner))
            if winner:
                jobs.extend(['control-73',winner+'-73'])
        if all((ROOT/j/'complete').exists() for j in jobs) and len(jobs)>1:
            save(ROOT/'state.json',dict(status='complete',jobs=jobs))
            break
        free=[u for i,u in gpu_rows() if u not in {v[1] for v in active.values()}]
        for j in jobs:
            if not free or j in active or (ROOT/j/'complete').exists() or failures.get(j,0)>=2:
                continue
            uid=free.pop(0)
            active[j]=(subprocess.Popen([sys.executable,__file__,'--job',j,'--gpu',uid]),uid)
        save(ROOT/'state.json',dict(status='running',active={k:v[1] for k,v in active.items()},jobs=jobs,failures=failures))
        if not active and any(failures.get(j,0)>=2 for j in jobs):
            raise RuntimeError(f'Worker stopped after two attempts: {failures}')
        time.sleep(12)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--job');p.add_argument('--gpu');p.add_argument('--replay',action='store_true')
    p.add_argument('--compare-targets',action='store_true')
    a=p.parse_args()
    if a.job: worker(a.job,a.gpu)
    elif a.replay: replay_spike()
    elif a.compare_targets: compare_targets()
    else: supervise()

