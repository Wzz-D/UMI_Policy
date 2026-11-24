"""Tmux supervisor for the two paired first-step candidates and one conditional repeat."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import time
import traceback

from sweep40_job import ROOT, CACHE, execute, free_gpus, inside, lockfile, script
from sweep40_spec import load,save


def wait_cards(n):
    while True:
        available=free_gpus()
        if len(available)>=n:return available[:n]
        time.sleep(10)


def replay(checkpoint,dest,card,split):
    if dest.exists():return
    execute([script('physical_replay.py'),inside(checkpoint),inside(dest),'--split',split,
             '--history-index',inside(ROOT/'history.npz')],card,dest.parent/'evaluate.log')


def train(candidate,seed,stop,card):
    out=ROOT/f'{candidate}{seed}'
    out.mkdir(exist_ok=True)
    for milestone in (5000,10000,20000):
        if milestone>stop:break
        weight=out/f'step-{milestone}.pt'
        if not weight.is_file():
            save(out/'status.json',dict(stage='training',target=milestone,gpu=card))
            extra=[]
            if (out/'resume.pt').exists():extra=['--checkpoint',inside(out/'resume.pt')]
            if candidate=='B' and seed!=42:
                extra+=['--right-pose-coefficient',str(load(ROOT/'coefficient.json')['value'])]
            execute(['-m','wzz_dp.run','train','--task','cap_open_newton','--variant','core',
                     '--cache','/runs','--output',inside(out),'--steps',40000,'--stop-after',milestone,
                     '--batch',12,'--micro-batch',12,'--policy-lr',2e-4,'--vision-lr',1e-5,'--seed',seed,
                     '--rolling','--first4-loss-weight',3,'--action-target','joint_force_delta',
                     '--prediction-type','sample','--right-first',{'A':'motion','B':'pose'}[candidate],
                     '--history-index',inside(ROOT/'history.npz'),*extra],card,out/'train.log')
        if candidate=='B' and seed==42 and not (ROOT/'coefficient.json').exists():
            text=(out/'train.log').read_text()
            lines=[l for l in text.splitlines() if l.startswith('Fixed right first pose gradient coefficient ')]
            assert lines and float(lines[-1].split()[-1])>0
            save(ROOT/'coefficient.json',dict(value=float(lines[-1].split()[-1]),seed=42,batch_step=1))
        save(out/'status.json',dict(stage='validation',step=milestone,gpu=card))
        replay(weight,out/f'eval-{milestone}.npz',card,'validation')
    save(out/'status.json',dict(stage='complete',step=stop))


def wait_file(name):
    path=ROOT/name
    while not path.is_file():time.sleep(10)
    return load(path)


def manage():
    with lockfile(ROOT/'training.lock'):
        save(ROOT/'training_status.json',dict(stage='coverage'))
        execute([script('right_first_train_index.py'),inside(ROOT)],None,ROOT/'history.log')
        a,b=wait_cards(2)
        save(ROOT/'training_status.json',dict(stage='screen',cards={'A42':a,'B42':b}))
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(train,name,42,20000,card) for name,card in [('A',a),('B',b)]]
            for f in jobs:f.result()
        save(ROOT/'training_status.json',dict(stage='await_validation_gate'))
        gate=wait_file('frozen.json');winner=gate['candidate']
        if winner:
            step=int(gate['step'])
            assert winner in ('A','B') and step in (5000,10000,20000)
            card=wait_cards(1)[0]
            save(ROOT/'training_status.json',dict(stage='replication',candidate=winner,step=step))
            train(winner,73,step,card)
            save(ROOT/'training_status.json',dict(stage='await_test_gate'))
            if wait_file('confirmed.json')['test']:
                a,b=wait_cards(2)
                test=ROOT/'test'
                test.mkdir(exist_ok=True)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    jobs=[pool.submit(replay,ROOT/f'{winner}42'/f'step-{step}.pt',test/f'{winner}42-{step}.npz',a,'test'),
                          pool.submit(replay,CACHE/'open_sweep40_v1/H42/step-20000.pt',test/'H42-20000.npz',b,'test')]
                    for f in jobs:f.result()
        save(ROOT/'training_status.json',dict(stage='complete',candidate=winner))


if __name__=='__main__':
    try:manage()
    except Exception as e:
        save(ROOT/'training_status.json',dict(stage='error',error=str(e),trace=traceback.format_exc()))
        raise
