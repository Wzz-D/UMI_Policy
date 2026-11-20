"""Host scheduler for six paired action-target experiments, with restartable milestones."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import json
import math
import sys
import time
import traceback

from wzz_dp.experiments.sweep.sweep_driver import free_gpus, last_update, lock
from wzz_dp.experiments.sweep.sweep_score import FINAL_SEEDS, ROOT, SCREEN, read, write
from wzz_dp.experiments.sweep.sweep_worker import Worker

OUT = ROOT/'target_ablation'
CHAMPION = ROOT/'runs/b12-lr4-q1'
MODES = ('joint_delta','adc_delta')
SEEDS = (42,73,101)
STEPS = (*SCREEN,20000,30000)


def folder(mode,seed):
    return OUT/mode/f'seed-{seed}'


def run_job(mode,seed,gpu,uuid,probe):
    name=f"{'probe-' if probe else ''}{mode}-{seed}"
    cfg=dict(id=mode,batch=12,joint_loss_weight=1.,policy_lr=.0004,vision_lr=1e-5,action_target=mode)
    worker=Worker(dict(job=name,kind='probe' if probe else 'train',config=cfg,seed=seed),gpu,uuid)
    worker.state_path=OUT/'jobs'/f'{name}.json'
    path=OUT/'preflight'/mode if probe else folder(mode,seed)
    try:
        worker.update(folder=str(path))
        if probe:
            worker.execute(['wzz_dp.verify_targets','--mode',mode,'--output',path],path/'verify.log')
            worker.train(path,2,12,['--save-steps',1,'--fingerprint-step',2,'--probe'])
            worker.train(path,2,12,['--fingerprint-step',2,'--compare',path/'update-2.json'],checkpoint=path/'step-1.pt')
            worker.execute(['wzz_dp.run','predict','--task','pick_and_place','--checkpoint',path/'step-2.pt',
                            '--observation',path/'obs.npz','--output',path],path/'predict.log')
            pred=read(path/'predict.json')['prediction']
            assert len(pred)==16 and all(len(row)==26 and all(map(math.isfinite,row)) for row in pred)
        else:
            for step in STEPS:
                dest=path/f'eval-{step}'
                if not (dest/'metrics.json').exists():
                    worker.train(path,step,12,rolling=True)
                worker.evaluate(path/f'step-{step}.pt',dest,step)
            worker.evaluate(path/'step-30000.pt',path/'final-30000',30000,FINAL_SEEDS)
        worker.update(status='done')
    except Exception as e:
        worker.update(status='failed',error=str(e)[-3000:])
        raise


def stage(jobs,probe):
    pending=[]
    for mode,seed in jobs:
        name=f"{'probe-' if probe else ''}{mode}-{seed}"
        status=OUT/'jobs'/f'{name}.json'
        if not status.exists() or read(status)['status']!='done':
            pending.append((mode,seed))
    attempts={}
    active={}
    with ThreadPoolExecutor(max_workers=6) as pool:
        while pending or active:
            for gpu,(future,guard,job) in list(active.items()):
                if future.done():
                    guard.close()
                    del active[gpu]
                    try:
                        future.result()
                    except Exception:
                        traceback.print_exc()
                        if attempts[job]>=2:
                            raise
                        pending.append(job)
            for gpu,uuid in free_gpus() if pending else ():
                if not pending or gpu in active:
                    continue
                guard=lock(ROOT/'locks'/f'gpu-{gpu}')
                if guard is None:
                    continue
                job=pending.pop(0)
                attempts[job]=attempts.get(job,0)+1
                active[gpu]=(pool.submit(run_job,*job,gpu,uuid,probe),guard,job)
            if active or pending:
                time.sleep(5)


def status():
    for p in sorted((OUT/'jobs').glob('*.json')):
        s=read(p)
        print(p.stem,s['status'],'GPU',s['gpu'],s.get('operation',''),last_update(s['folder']),
              'target',s.get('target'),s.get('error','')[-180:])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('run','status'),default='run',nargs='?')
    parser.add_argument('--combined',action='store_true')
    args=parser.parse_args()
    (OUT/'jobs').mkdir(parents=True,exist_ok=True)
    if args.command=='status':
        status()
    else:
        modes=('joint_adc_delta',) if args.combined else MODES
        suffix='-combined' if args.combined else ''
        guard=lock(OUT/f'scheduler{suffix}.lock')
        if not guard:
            raise SystemExit('Scheduler already running')
        with guard:
            stage([(m,42) for m in modes],True)
            stage([(m,s) for s in SEEDS for m in modes],False)
            write(OUT/f'trained{suffix}.json',dict(modes=modes,seeds=SEEDS,steps=STEPS))

