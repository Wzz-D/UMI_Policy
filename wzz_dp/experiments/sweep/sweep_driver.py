"""Resumable host-side single-GPU-per-trial scheduler, status and frozen finalist selection."""
import fcntl
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
import time

from wzz_dp.experiments.sweep.sweep_score import FINAL_SEEDS, LONG, ROOT, SCREEN, checked_score, grid, lowest_checkpoint, metric_path, old_scores, read, run_dir, write

from wzz_dp.paths import REPO


def lock(path):
    f=path.open('a+')
    try:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return f
    except BlockingIOError:
        f.close()


def free_gpus():
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'],text=True)
    users=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid',
                                   '--format=csv,noheader'],text=True).splitlines()
    available=[]
    for line in output.splitlines():
        idx,uuid,used,util=(s.strip() for s in line.split(','))
        if uuid not in users and int(used)<=64 and int(util)<=2:
            available.append((int(idx),uuid))
    return available


def launch(spec,gpu,attempt):
    name=spec['job']
    gpu_lock=lock(ROOT/'locks'/f'gpu-{gpu[0]}')
    if not gpu_lock:
        return False
    with gpu_lock:
        job_lock=lock(ROOT/'locks'/name)
        if not job_lock:
            return False
        with job_lock:
            state_path=ROOT/'jobs'/(name+'.json')
            if state_path.exists() and read(state_path)['status']=='done':
                return False
            spec_path=ROOT/'specs'/(name+'.json')
            write(spec_path,spec)
            cmd=[sys.executable,'-Bu','-m','wzz_dp.experiments.sweep.sweep_worker',str(spec_path),str(gpu[0]),gpu[1]]
            with (ROOT/'logs'/(name+'.log')).open('ab') as out:
                proc=subprocess.Popen(cmd,cwd=REPO,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                                      start_new_session=True,pass_fds=(gpu_lock.fileno(),job_lock.fileno()))
            attempt[name]=attempt.get(name,0)+1
            write(ROOT/'attempts.json',attempt)
            print(f"GPU {gpu[0]}  {name}  pid {proc.pid}  attempt {attempt[name]}",flush=True)
            return True


def stage(label,tasks):
    print(f'Entering {label}: {len(tasks)} jobs',flush=True)
    write(ROOT/'stage.json',dict(stage=label,jobs=[s['job'] for s in tasks],start=time.time()))
    while True:
        attempt=read(ROOT/'attempts.json') if (ROOT/'attempts.json').is_file() else {}
        pending=[]
        failed=[]
        for spec in tasks:
            name=spec['job']
            path=ROOT/'jobs'/(name+'.json')
            state=read(path) if path.is_file() else {}
            if state.get('status')=='done':
                continue
            if state.get('status')=='failed' and attempt.get(name,0)>=2:
                failed.append(name)
            else:
                pending.append(spec)
        if not pending:
            if failed:
                raise RuntimeError(f'Failed {label}: {failed}. See jobs and logs for recovery.')
            return
        available=free_gpus()
        for slot in available:
            for spec in list(pending):
                if launch(spec,slot,attempt):
                    pending.remove(spec)
                    break
        time.sleep(8)


def spec(kind,cfg,seed=42,**extra):
    return dict(kind=kind,job=f"{kind}-{cfg['id']}-{seed}",config=cfg,seed=seed,**extra)


def freeze(path,value):
    if path.exists() and read(path)!=value:
        raise RuntimeError(f'Existing decision differs: {path}')
    write(path,value)


def schedule():
    for name in ['locks','jobs','specs','logs']:
        (ROOT/name).mkdir(parents=True,exist_ok=True)
    guard=lock(ROOT/'locks'/'scheduler')
    if not guard:
        raise RuntimeError('Scheduler already active')
    with guard:
        configs=grid()
        freeze(ROOT/'grid.json',configs)
        write(ROOT/'legacy_scores.json',old_scores())
        probes=[spec('probe',next(c for c in configs if c['batch']==b and c['joint_loss_weight']==q
                                  and c['policy_lr']==.0002)) for b,q in [(8,2),(12,1),(24,8)]]
        stage('preflight',probes)
        jobs=[spec('screen',c) for c in sorted(configs,key=lambda c:(c['joint_loss_weight'],c['policy_lr'],-c['batch']))]
        stage('screen',[dict(job='initial',kind='initial'),dict(job='legacy',kind='legacy'),*jobs])
        screen_scores={c['id']:checked_score(metric_path(run_dir(c,42),12000),12000) for c in configs}
        promoted=sorted(configs,key=lambda c:(screen_scores[c['id']]['total'],c['id']))[:8]
        freeze(ROOT/'promoted.json',[c['id'] for c in promoted])
        stage('long',[spec('long',c) for c in promoted])
        ranked=sorted(((*lowest_checkpoint(run_dir(c,42)),c['id']) for c in promoted))
        finalists={name:step for _,step,name in ranked[:2]}
        freeze(ROOT/'finalists.json',finalists)
        jobs=[]
        for c in promoted:
            if c['id'] in finalists:
                jobs.extend(spec('confirm' if seed==42 else 'repeat',c,seed,frozen=finalists[c['id']])
                            for seed in (42,73,101))
        stage('confirmation',jobs)
        final=[]
        for c in promoted:
            if c['id'] not in finalists:
                continue
            step=finalists[c['id']]
            scores={str(seed):checked_score(run_dir(c,seed)/f'final-{step}'/'metrics.json',step,FINAL_SEEDS)
                    for seed in (42,73,101)}
            totals=[s['total'] for s in scores.values()]
            final.append(dict(id=c['id'],step=step,mean=mean(totals),sd=stdev(totals),seeds=scores))
        final.sort(key=lambda x:(x['mean'],x['step'],x['id']))
        win=final[0]
        best=ROOT/'runs'/win['id']/'seed-42'/f"step-{win['step']}.pt"
        if not best.exists():
            raise FileNotFoundError(best)
        temp=ROOT/'best.pending'
        if temp.is_symlink():
            temp.unlink()
        temp.symlink_to(best.relative_to(ROOT))
        temp.replace(ROOT/'best.pt')
        write(ROOT/'selection.json',dict(finalists=final,winner=win['id'],step=win['step'],
                                        legacy=checked_score(ROOT/'legacy-three-seeds/metrics.json',20000,FINAL_SEEDS)))
        write(ROOT/'stage.json',dict(stage='selected',winner=win['id'],step=win['step'],score=win['mean']))
        print('Selected',win['id'],win['step'],win['mean'],flush=True)


def last_update(folder):
    path=Path(folder)/'train.log'
    if not path.is_file():
        return '-'
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-8192))
        lines=f.read().decode(errors='replace').splitlines()
    import json
    for line in reversed(lines):
        if line.startswith('{"step"'):
            try:
                return json.loads(line)['step']
            except ValueError:
                pass
    return '-'


def status():
    state=read(ROOT/'stage.json') if (ROOT/'stage.json').is_file() else {}
    print(time.strftime('%F %T'),state.get('stage','starting'))
    states=[read(p) for p in sorted((ROOT/'jobs').glob('*.json'))]
    counts={kind:sum(s['kind']==kind and s['status']=='done' for s in states)
            for kind in ('screen','long','repeat','confirm')}
    print(f"Screen {counts['screen']}/36  Long {counts['long']}/8  New seeds {counts['repeat']}/4  "
          f"Seed-42 confirmations {counts['confirm']}/2")
    print('GPU  Config          Seed   Operation      Update   Target  Last val   Score')
    for s in sorted(states,key=lambda v:(v['gpu'],v['job'])):
        if s['status'] in ('running','failed'):
            latest,score=s.get('last_validated','-'),s.get('last_score')
            if score is None and s.get('folder'):
                for k in reversed((*SCREEN,*LONG)):
                    previous=Path(s['folder'])/f'eval-{k}/score.json'
                    if previous.is_file():
                        latest,score=k,read(previous)['total']
                        break
            shown=f'{score:.4f}' if score is not None else '-'
            label=s.get('config') or s['job']
            print(f"{s['gpu']:>3}  {label:<14} {s['seed']:>4}   {s.get('operation','starting'):<11} "
                  f"{last_update(s.get('folder','/nonexistent')):>8} {s.get('target','-'):>8} "
                  f"{latest:>8} {shown:>7}")
            if s['status']=='failed':
                print('Failure:',s.get('error','')[-260:])
    if 'winner' in state:
        print(state)


if __name__=='__main__':
    if sys.argv[1:]==['status']:
        status()
    else:
        schedule()

