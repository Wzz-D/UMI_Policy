"""Run the paired current-force trial inside its own server-side tmux session."""
import subprocess
import sys
from pathlib import Path
import time
import json

from targeted_dispatch import ROOT, MOUNT, PARENT, container, free_gpus


def worker(seed,gpu):
    name='direct'+seed
    dest=ROOT/name
    dest.mkdir(exist_ok=True)
    if not (dest/'step-8000.pt').is_file():
        args=['-m','wzz_dp.run','train','--task','cap_open_newton','--cache','/runs','--output',MOUNT+'/'+name,
              '--rolling','--stop-after','8000','--current-force','--stability-log']
        if (dest/'resume.pt').is_file():
            args+=['--checkpoint',MOUNT+'/'+name+'/resume.pt']
        else:
            args+=['--checkpoint',PARENT+'/medium-'+seed+'/resume-5000.pt','--fork-current-force']
        container(args,gpu)
    if not (ROOT/(name+'.npz')).exists():
        container([MOUNT+'/tools/physical_replay.py',MOUNT+'/'+name+'/step-8000.pt',MOUNT+'/'+name+'.npz'],gpu)


if __name__=='__main__':
    if sys.argv[1:]==['test']:
        if not json.loads((ROOT/'decision.json').read_text())['test_eligible']:
            raise RuntimeError('Held-out test is gated by validation')
        idle=free_gpus()
        if not idle:
            raise RuntimeError('No idle GPU')
        for name,ck in [('direct42_test',MOUNT+'/direct42/step-8000.pt'),
                        ('control42_test',PARENT+'/medium-42/step-8000.pt'),
                        ('old_test','/runs/open-core/step-5000.pt')]:
            if not (ROOT/(name+'.npz')).exists():
                container([MOUNT+'/tools/physical_replay.py',ck,MOUNT+'/'+name+'.npz','--split','test'],idle[0])
    elif sys.argv[1:]==['verify']:
        while not (ROOT/'direct42'/'step-8000.pt').exists():
            time.sleep(10)
        while not (idle:=free_gpus()):
            time.sleep(10)
        ck=MOUNT+'/direct42/step-8000.pt'
        container(['-m','wzz_dp.run','predict','--task','cap_open_newton','--observation','/runs/open-core/smoke/obs.npz',
                   '--checkpoint',ck,'--output',MOUNT+'/predict-check','--seed','42'],idle[0])
        container([MOUNT+'/tools/physical_replay.py',ck,MOUNT+'/disabled42.npz','--disable-current-force'],idle[0])
    elif len(sys.argv)==3:
        worker(*sys.argv[1:])
    else:
        gpus=free_gpus()
        if len(gpus)<2:
            raise RuntimeError('Two idle GPUs required for concurrent trials')
        children=[]
        for seed,gpu in zip(('42','73'),gpus):
            with (ROOT/('direct'+seed+'.log')).open('a') as log:
                children.append(subprocess.Popen([sys.executable,str(Path(__file__).resolve()),seed,gpu],
                                                 stdout=log,stderr=subprocess.STDOUT))
        results=[p.wait() for p in children]
        if any(results):
            raise SystemExit(f'Paired workers exited with codes {results}')
