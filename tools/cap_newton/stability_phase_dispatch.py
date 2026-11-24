"""Run matched short phase probes after the two-seed training-target comparison."""
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

from stability_dispatch import ROOT, MOUNT, TOOLS, gpu_rows, python_command, save
from stability_spec import LATE

PHASES=('core_only','approach_or_grasp','twist_candidate','contact_or_hold','release_or_retract')


def read(path):
    return json.loads(path.read_text())


def work(phase,uid,start):
    out=ROOT/'phases'/phase;out.mkdir(parents=True,exist_ok=True)
    dest=MOUNT+'/phases/'+phase;cmd=python_command(uid,MOUNT+'/phase_code')
    with (out/'worker.log').open('a') as log:
        if not (out/'exposure.json').exists():
            subprocess.run(cmd+[TOOLS+'/stability_phase_probe.py',phase,start,dest,MOUNT+'/phases/phase_windows.csv.gz'],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run(cmd+[TOOLS+'/stability_eval.py',dest,'--out',dest,'--manifest',MOUNT+'/manifest.json',
                            '--steps','5200','--full'],stdout=log,stderr=subprocess.STDOUT,check=True)
    (out/'complete').touch()


def supervise():
    root=ROOT/'phases';root.mkdir(exist_ok=True)
    lock=(root/'phase.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        status=ROOT/'targets/state.json'
        state=read(status) if status.exists() else {}
        if state.get('status') in ('complete','insufficient_stability'):break
        time.sleep(20)
    if state['status']!='complete':
        save(root/'state.json',dict(status='deferred_until_stable'))
        return
    rate=state['rate']
    delta={}
    for seed in [42,73]:
        base=ROOT/f'{rate}-{seed}'
        eps=ROOT/'targets'/base.name
        delta[seed]=sum(read(eps/f'full-{s}.json')['first4'][0]-read(base/f'full-{s}.json')['first4'][0] for s in LATE)/len(LATE)
    eps_ok=all(d<0 for d in delta.values())
    if eps_ok:
        for seed in (42,73):
            for s in LATE:
                vals=read(ROOT/'targets'/f'{rate}-{seed}'/f'probe-{s}.json')['first4']
                eps_ok &= vals[1]-vals[0]>.02
    source=('targets/' if eps_ok else '')+rate+'-42'
    start=MOUNT+'/'+source+'/resume-5000.pt'
    active={};fails={}
    while not all((root/p/'complete').exists() for p in PHASES):
        for p,(proc,uid) in list(active.items()):
            if proc.poll() is None:continue
            if proc.returncode: fails[p]=fails.get(p,0)+1
            del active[p]
        free=[u for i,u in gpu_rows() if u not in {v[1] for v in active.values()}]
        for p in PHASES:
            if free and p not in active and not (root/p/'complete').exists() and fails.get(p,0)<2:
                uid=free.pop(0)
                active[p]=(subprocess.Popen([sys.executable,__file__,p,uid,start]),uid)
        save(root/'state.json',dict(status='running',parent=source,active=list(active),failures=fails))
        if not active and max(fails.values(),default=0)>=2:raise RuntimeError(fails)
        time.sleep(12)
    save(root/'state.json',dict(status='complete',parent=source,epsilon_minus_x0=delta))


if __name__=='__main__':
    if len(sys.argv)==1:supervise()
    else:work(*sys.argv[1:])

