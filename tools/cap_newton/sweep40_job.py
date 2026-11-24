"""Host-side training, replay, and tmux scheduling for the bounded eight-configuration sweep."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from sweep40_spec import CONFIGS, STEPS, NOISE, LEFT_LIMITS, RIGHT_LIMITS, CONTACT_LIMIT_N, load, save
from targeted_dispatch import free_gpus

HERE=Path(__file__).resolve()
ROOT=HERE.parents[1]
CACHE=ROOT.parent
STABILITY=CACHE/'open_stability_v1'
CONTAINER='wzz-cap-newton-train'
SESSION='wzz-cap-open-40k'


def inside(path):
    return '/runs/'+str(Path(path).relative_to(CACHE))


def execute(args,gpu,log):
    mounts=json.loads(subprocess.check_output(['docker','inspect','--format','{{json .Mounts}}',CONTAINER],text=True))
    source=next(m['Source'] for m in mounts if m['Destination']=='/umi')
    commit=subprocess.check_output(['git','-c','safe.directory='+source,'-C',source,'rev-parse','HEAD'],text=True).strip()
    code=inside(ROOT/'code')
    cmd=['docker','exec','-w',code,'-e','PYTHONPATH='+code,'-e','UMIFT_COMMIT='+commit,
         '-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=2']
    if gpu:cmd+=['-e','CUDA_VISIBLE_DEVICES='+gpu]
    cmd += [CONTAINER,'python','-u',*map(str,args)]
    log.parent.mkdir(exist_ok=True,parents=True)
    with log.open('a') as f:
        f.write('RUN '+json.dumps(cmd)+'\n');f.flush()
        subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)


def script(name):
    return inside(ROOT/'tools'/name)


@contextmanager
def lockfile(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def unique_link(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if not os.path.samefile(source,dest):raise RuntimeError(f'Unexpected checkpoint alias: {dest}')
    else:os.link(source,dest)


def history(key,seed):
    """Return the last compatible full parent and the location of its original milestones."""
    rate={'A':'control','B':'medium','C':'low','D':'medium'}.get(key)
    previous=STABILITY/f'{rate}-{seed}' if rate else None
    if key=='A' and seed==42:return CACHE/'open-core',30000
    if key=='D':return previous,5200
    if previous and (previous/'resume.pt').exists():return previous,12000
    return None,0


def train(key,seed,gpu,out,stop,checkpoint=None,extra=(),micro=None,log=None):
    cfg=CONFIGS[key]
    if micro is None:
        micro=load(ROOT/'batch24.json')['micro_batch'] if key=='E' else cfg.batch
    args=['-m','wzz_dp.run','train','--task','cap_open_newton','--variant','core','--cache','/runs',
          '--rolling','--output',inside(out),'--steps',40000,'--stop-after',stop,'--seed',seed,'--batch',cfg.batch,
          '--micro-batch',micro,'--vision-lr',cfg.vision_lr,'--policy-lr',cfg.lr,'--first4-loss-weight',cfg.first4,
          '--action-target','joint_force_delta','--prediction-type','sample','--joint-loss-weight',1.,*extra]
    if checkpoint:args+=['--checkpoint',inside(checkpoint)]
    execute(args,gpu,log or out/'train.log')


def last_json(path,step):
    with path.open() as f:
        return next(json.loads(s) for s in f if s.startswith('{"step": '+str(step)+','))


def phase_parent(seed,gpu):
    if seed==42:return STABILITY/'phases/approach_or_grasp'
    dest=ROOT/f'D{seed}'/'phase'
    if not (dest/'exposure.json').exists():
        execute([script('stability_phase_probe.py'),'approach_or_grasp',
                 inside(STABILITY/f'medium-{seed}'/'resume-5000.pt'),inside(dest),
                 inside(STABILITY/'phases/phase_windows.csv.gz')],gpu,dest/'train.log')
    return dest


def check_phase(seed,gpu):
    out=ROOT/f'D{seed}'
    if (out/'core_batch_check.json').exists():return
    parent=phase_parent(seed,gpu)
    train('D',seed,gpu,out,5201,parent/'resume.pt',['--continue-after-approach','--fingerprint-step',5201])
    execute([script('sweep40_check.py'),inside(ROOT),'--core-batch',seed],gpu,out/'check.log')


def preflight(gpu):
    pre=ROOT/'preflight'
    execute([script('sweep40_check.py'),inside(ROOT)],gpu,pre/'parents.log')
    out=pre/'repro'
    train('B',42,gpu,out,5001,STABILITY/'medium-42/resume-5000.pt',['--probe','--stability-log'])
    a=last_json(out/'train.log',5001);b=last_json(STABILITY/'medium-42/train.log',5001)
    assert a['channel_mse']==b['channel_mse'] and a['weighted_mse']==b['weighted_mse']
    check_phase(42,gpu)
    out=ROOT/'E42'
    if not (ROOT/'batch24.json').exists():
        micro=24
        try:
            train('E',42,gpu,out,1,micro=micro)
        except subprocess.CalledProcessError:
            if 'out of memory' not in (out/'train.log').read_text().lower():raise
            micro=12
            train('E',42,gpu,out,1,micro=micro)
        save(ROOT/'batch24.json',dict(effective_batch=24,micro_batch=micro))
    if not (ROOT/'H42/resume.pt').exists():train('H',42,gpu,ROOT/'H42',1)
    sample=last_json(ROOT/'H42/train.log',1)
    assert sample['weighted_mse']!=sample['action_mse']
    save(pre/'passed.json',dict(control_step=5001,loss=a['weighted_mse'],unchanged_channels=26,
         first4_fraction=.5,core_batch_verified=True,batch24=load(ROOT/'batch24.json')))


def old_snapshot(key,seed,step,folder,gpu):
    if key=='D' and step==5200:return phase_parent(seed,gpu)/'step-5200.pt'
    if step!=5200:return folder/f'step-{step}.pt'
    out=ROOT/f'{key}{seed}'/'early'
    if not (out/'resume.pt').exists():
        phase={'A':'control','B':'medium','C':'low'}[key]
        train(key,seed,gpu,out,5200,STABILITY/f'{phase}-{seed}'/'resume-5000.pt')
    return out/'step-5200.pt'


def replay(checkpoint,out,gpu,noise=42,split='validation'):
    if not out.is_file():
        execute([script('physical_replay.py'),inside(checkpoint),inside(out),'--split',split,
                 '--inference-seed',noise],gpu,out.parent/'evaluate.log')
    summary=out.with_suffix('.json')
    if not summary.is_file():
        execute([script('sweep40_metrics.py'),inside(out),inside(CACHE/'split.json')],gpu,out.parent/'evaluate.log')


def job(key,seed,gpu):
    out=ROOT/f'{key}{seed}';out.mkdir(exist_ok=True)
    with lockfile(out/'worker.lock'):
        previous,previous_step=history(key,seed)
        if key=='D':check_phase(seed,gpu)
        for step in STEPS:
            status=dict(config=key,seed=seed,gpu=gpu,target=step)
            ck=out/f'step-{step}.pt'
            if step<=previous_step:
                save(out/'status.json',dict(**status,stage='recovering_milestone'))
                unique_link(old_snapshot(key,seed,step,previous,gpu),ck)
            elif not ck.exists():
                save(out/'status.json',dict(**status,stage='training'))
                parent=out/'resume.pt'
                if not parent.exists():
                    parent=previous/'resume.pt' if previous else None
                train(key,seed,gpu,out,step,parent)
            save(out/'status.json',dict(**status,stage='validating'))
            replay(ck,out/f'eval-{step}.npz',gpu)
            metric=load(out/f'eval-{step}.json')
            save(out/'latest.json',dict(step=step,score=metric['score'],windows=metric['windows']))
        save(out/'status.json',dict(config=key,seed=seed,stage='complete',target=40000))
        (out/'complete').touch()


def schedule(pairs):
    active={};failures={}
    while not all((ROOT/f'{k}{s}/complete').exists() for k,s in pairs):
        for k,(proc,gpu) in list(active.items()):
            rc=proc.poll()
            if rc is None:continue
            if rc:failures[k]=failures.get(k,0)+1
            del active[k]
        live={v[1] for v in active.values()}
        free=[u for u in free_gpus() if u not in live]
        for key,seed in pairs:
            name=f'{key}{seed}';out=ROOT/name
            if not free or name in active or (out/'complete').exists():continue
            if failures.get(name,0)>=2:continue
            out.mkdir(exist_ok=True)
            try:
                with lockfile(out/'worker.lock'):pass
            except BlockingIOError:continue
            gpu=free.pop(0)
            with (out/'worker.log').open('a') as f:
                proc=subprocess.Popen([sys.executable,'-u',str(HERE),'worker',key,str(seed),gpu],stdout=f,stderr=subprocess.STDOUT)
            active[name]=(proc,gpu)
        save(ROOT/'dispatch.json',dict(jobs=[f'{k}{s}' for k,s in pairs],active={k:v[1] for k,v in active.items()},failures=failures))
        if not active and any(n>=2 for n in failures.values()):raise RuntimeError(f'Worker failures: {failures}')
        time.sleep(10)


def next_gpu():
    while not (free:=free_gpus()):time.sleep(10)
    return free[0]


def manage():
    with lockfile(ROOT/'dispatch.lock'):
        if not (ROOT/'protocol.json').is_file():
            save(ROOT/'protocol.json',dict(configs={k:asdict(v) for k,v in CONFIGS.items()},steps=STEPS,
                 train_seeds=[42,73],noise_seeds=NOISE,validation_windows=3266,bootstrap_blocks=13,
                 left_limits=LEFT_LIMITS,right_limits=RIGHT_LIMITS,contact_limit_N=CONTACT_LIMIT_N,
                 ranking='minimum first4 score, earlier step on ties, duplicate checkpoint aliases counted once',
                 confirmation='mean of two training seeds x three noise seeds at locked step; guard mean physical MAE against incumbent; actual test once if a qualifying configuration beats incumbent'))
        if not (ROOT/'preflight/passed.json').exists():
            save(ROOT/'state.json',dict(stage='preflight'))
            gpu=next_gpu();preflight(gpu)
        save(ROOT/'state.json',dict(stage='screen'))
        schedule([(k,42) for k in 'EFHGDBCA'])
        if not (ROOT/'finalists.json').exists():
            execute([script('sweep40_select.py'),'freeze',inside(ROOT)],None,ROOT/'selection.log')
        finalists=load(ROOT/'finalists.json')['finalists']
        save(ROOT/'state.json',dict(stage='repeat',finalists=finalists))
        schedule([(r['config'],73) for r in finalists])
        save(ROOT/'state.json',dict(stage='confirmation',finalists=finalists))
        subprocess.run([sys.executable,str(HERE.with_name('sweep40_finish.py'))],check=True)
        save(ROOT/'state.json',dict(stage='complete',decision=load(ROOT/'decision.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['manage','worker'])
    p.add_argument('args',nargs='*')
    a=p.parse_args()
    if a.mode=='worker':
        key,seed,gpu=a.args
        job(key,int(seed),gpu)
    else:
        try:manage()
        except Exception as exc:
            save(ROOT/'state.json',dict(stage='error',error=str(exc),trace=traceback.format_exc()))
            raise
