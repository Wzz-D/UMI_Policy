"""Resume the exposure-matched cap-opening experiments from a dedicated host tmux session."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from sweep40_job import CACHE, ROOT, execute, free_gpus, inside, lockfile, script
from sweep40_spec import load, save


SAMPLES = 240000
CHECKS = (48000, 96000, 192000, SAMPLES)
BATCHES = (12, 64, 128, 192)
HISTORIES = ((1, 0), (2, 1, 0), (6, 0), (6, 3, 0), (6, 1, 0))
PRIOR = CACHE / 'right_first_v1'
INDEX = ROOT / 'history_sweep.npz'


@dataclass(frozen=True)
class Trial:
    batch: int
    rate: int
    lags: tuple = (1, 0)
    exclude_static: bool = False

    @property
    def name(self):
        history = '_'.join(map(str, self.lags))
        return f'b{self.batch}-lr{self.rate}-h{history}' + ('-nostatic' if self.exclude_static else '')

    def path(self, seed):
        return ROOT / 'jobs' / self.name / f's{seed}'

    @property
    def draws(self):
        return sorted({*CHECKS, self.batch * 1000})


def wait_for(path):
    while not path.is_file():
        time.sleep(10)
    return load(path)


def select_architecture():
    out = ROOT / 'architecture.json'
    if out.exists():
        return load(out)
    gate = wait_for(PRIOR / 'frozen.json')
    chosen = gate['candidate']
    verified = chosen and wait_for(PRIOR / 'confirmed.json')['replicated']
    # The previous supervisor can reserve two GPUs for its final paired test.
    # Let it finish dispatching before this supervisor claims idle devices.
    while True:
        status=wait_for(PRIOR/'training_status.json')
        if status['stage']=='complete':break
        if status['stage']=='error':raise RuntimeError('Previous experiment failed: '+status['error'])
        time.sleep(10)
    arch = dict(backbone=chosen if verified else 'H', seed42_gate=gate,
                prior_confirm=load(PRIOR / 'confirmed.json') if chosen else None)
    if arch['backbone'] == 'B':
        arch['coefficient'] = load(PRIOR / 'coefficient.json')['value']
    save(out, arch)
    return arch


def available_cards():
    free = free_gpus()
    marker = os.environ.get('SIM_BASELINES_COMPLETE')
    if marker and not Path(marker).is_file():
        reserved = {int(s) for s in os.environ.get('SIM_RESERVED_GPUS', '6,7').split(',')}
        lines = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
        held = {uuid.strip() for i, uuid in (line.split(',') for line in lines.splitlines()) if int(i) in reserved}
        free = [gpu for gpu in free if gpu not in held]
    return free


def train(cfg, seed, arch, gpu, output, micro, stop, extra=(), resume=True, log=None):
    argv = ['-m','wzz_dp.run','train','--task','cap_open_newton','--variant','core','--cache','/runs',
            '--output',inside(output),'--action-target','joint_force_delta','--prediction-type','sample',
            '--first4-loss-weight',3,'--vision-lr',1e-5,'--policy-lr',cfg.rate*1e-4,
            '--batch',cfg.batch,'--micro-batch',micro,'--workers',2,'--steps',480000//cfg.batch,
            '--stop-after',stop,'--seed',seed,'--rolling','--exposure-sweep','--obs-lags',','.join(map(str,cfg.lags)),
            '--sweep-index',inside(INDEX)]
    if cfg.exclude_static:
        argv.append('--exclude-static')
    if arch['backbone'] in ('A','B'):
        argv += ['--right-first', {'A':'motion','B':'pose'}[arch['backbone']]]
    if arch['backbone'] == 'B':
        argv += ['--right-pose-coefficient',arch['coefficient']]
    if resume and (output/'resume.pt').is_file():
        argv += ['--checkpoint',inside(output/'resume.pt')]
    execute(argv+list(extra), gpu, log or output/'train.log')


def check_batch(cfg, seed, arch, gpu):
    # Serialised per input length and effective batch; LR does not affect tensor sizes.
    import fcntl
    sha = load(ROOT/'history_sweep_coverage.json')['sha256']
    code=ROOT/'code/wzz_dp'
    source=hashlib.sha256(b''.join((code/n).read_bytes() for n in
                                  ('run.py','history_sweep.py','newton.py','policy.py'))).hexdigest()
    path=ROOT/'preflight'/sha[:12]/source[:12]/arch['backbone']/f'b{cfg.batch}-t{len(cfg.lags)}'
    path.mkdir(parents=True,exist_ok=True)
    with (path/'check.lock').open('a') as handle:
        fcntl.flock(handle.fileno(),fcntl.LOCK_EX)
        if (path/'passed.json').exists():
            return load(path/'passed.json')['micro_batch']
        for micro in dict.fromkeys(max(1,cfg.batch//(2**i)) for i in range(6)):
            out = path/f'micro-{micro}'
            log = out/'step1.log'
            try:
                if not (out/'resume.pt').is_file():
                    train(cfg,seed,arch,gpu,out,micro,1,log=log)
            except subprocess.CalledProcessError:
                tail = log.read_text(errors='replace')[-5000:].lower()
                if not any(s in tail for s in ('cuda out of memory', 'cuda error: out of memory',
                                                'outofmemoryerror', 'cudnn_status_alloc_failed')):
                    raise
                continue
            # Step 1 is saved to disk. Verify the independent uninterrupted step 2 against the resumed result.
            fresh = out/'uninterrupted'
            train(cfg,seed,arch,gpu,fresh,micro,2,['--probe','--fingerprint-step',2],resume=False)
            train(cfg,seed,arch,gpu,out,micro,2,['--probe','--fingerprint-step',2,'--compare',inside(fresh/'update-2.json')])
            obs = out/'observation.npz'
            execute([script('history_sweep_smoke.py'),inside(INDEX),inside(out/'step-1.pt'),inside(obs)],gpu,out/'predict.log')
            execute(['-m','wzz_dp.run','predict','--task','cap_open_newton','--checkpoint',inside(out/'step-1.pt'),
                     '--observation',inside(obs),'--output',inside(out/'prediction'),'--seed',42],gpu,out/'predict.log')
            pred = load(out/'prediction/predict.json')['prediction']
            import math
            assert len(pred)==16 and all(len(row)==26 and all(math.isfinite(x) for x in row) for row in pred)
            save(path/'passed.json',dict(index_sha256=sha,training_code_sha256=source,effective_batch=cfg.batch,micro_batch=micro,lags=cfg.lags,
                 run=cfg.name,seed=seed,output_shape=[16,26],resume=load(out/'update-2.json')))
            return micro
    raise RuntimeError(f'No tested microbatch fit {cfg}')


def eval_point(cfg, seed, gpu, draws, split='validation'):
    out=cfg.path(seed)
    metric=ROOT/'metrics'/cfg.name/f's{seed}-{split}-{draws}.json'
    if metric.is_file():
        return load(metric)
    step=draws//cfg.batch
    replay=out/f'{split}-{draws}.npz'
    if not replay.is_file():
        execute([script('physical_replay.py'),inside(out/f'step-{step}.pt'),inside(replay),'--split',split,
                 '--sweep-index',inside(INDEX),'--inference-seed',42],gpu,out/'replay.log')
    execute([script('history_sweep_eval.py'),'score',inside(ROOT),cfg.name,seed,step,draws,inside(replay),
             '--split',split],gpu,out/'score.log')
    return load(metric)


def run_trial(cfg, seed, gpu, arch):
    out=cfg.path(seed)
    out.mkdir(parents=True,exist_ok=True)
    def status(stage, **fields):
        save(out/'status.json',dict(stage=stage,config=cfg.name,seed=seed,gpu=gpu,**fields))
    try:
        status('preflight')
        micro=check_batch(cfg,seed,arch,gpu)
        save(out/'parameters.json',dict(**asdict(cfg),name=cfg.name,seed=seed,micro_batch=micro,architecture=arch))
        for draws in cfg.draws:
            step=draws//cfg.batch
            assert draws%cfg.batch==0
            if not (out/f'step-{step}.pt').is_file():
                status('training',target_draws=draws,target_step=step,micro_batch=micro)
                train(cfg,seed,arch,gpu,out,micro,step)
            status('validation',draws=draws,step=step)
            result=eval_point(cfg,seed,gpu,draws)
            status('scored',draws=draws,step=step,score=result['score'])
        status('complete',draws=SAMPLES,score=result['score'],qualifies=result['qualifies'])
        return result
    except Exception as e:
        status('error',error=str(e),trace=traceback.format_exc())
        raise


def wave(configs, seed, arch, label):
    save(ROOT/'status.json',dict(stage=label,seed=seed,configs=[c.name for c in configs]))
    results={}
    todo=[]
    for cfg in configs:
        done=ROOT/'metrics'/cfg.name/f's{seed}-validation-{SAMPLES}.json'
        if done.exists():results[cfg]=load(done)
        else:todo.append(cfg)
    with ThreadPoolExecutor(max_workers=8) as pool:
        running={}
        failures=[]
        while todo or running:
            cards = [g for g in available_cards() if all(g!=busy for _,busy in running.values())] if todo else []
            for gpu in cards:
                if not todo:break
                cfg=todo.pop(0)
                running[pool.submit(run_trial,cfg,seed,gpu,arch)]=(cfg,gpu)
            if not running:time.sleep(12);continue
            finished,_=wait(running,timeout=12,return_when=FIRST_COMPLETED)
            for f in finished:
                cfg,_=running.pop(f)
                try:results[cfg]=f.result()
                except Exception as e:failures.append((cfg.name,str(e)))
        if failures:raise RuntimeError(str(failures))
    identities={(v['identity'],v['mask_sha256']) for v in results.values()}
    if len(identities)!=1:raise ValueError(f'Different evaluation windows in {label}')
    return results


def one_card():
    while True:
        cards=available_cards()
        if cards:return cards[0]
        time.sleep(10)


def main():
    with lockfile(ROOT/'dispatch.lock'):
        save(ROOT/'status.json',dict(stage='waiting_for_verified_code'))
        wait_for(ROOT/'code-ready.json')
        acceptance=wait_for(ROOT/'validated-episode-input.json')
        save(ROOT/'status.json',dict(stage='index'))
        coverage=ROOT/'history_sweep_coverage.json'
        if not coverage.is_file() or not INDEX.is_file():
            execute([script('history_sweep_index.py'),inside(ROOT),'--cache','/runs','--audit','/audit'],None,ROOT/'index.log')
        if not load(coverage)['sha256']==hashlib.sha256(INDEX.read_bytes()).hexdigest()==acceptance['index_sha256']:
            raise RuntimeError('Unverified history index content')
        execute([script('history_sweep_smoke.py'),'--check-stream',inside(INDEX)],None,ROOT/'stream.log')
        save(ROOT/'status.json',dict(stage='waiting_for_previous_replication'))
        arch=select_architecture()
        # Schedule one instance of every batch before its second LR to spread preflight work.
        grid=[Trial(b,r) for r in (2,4) for b in BATCHES]
        screen=wave(grid,42,arch,'batch_lr')
        def rank(mapping):
            return sorted(mapping,key=lambda c:(mapping[c]['score'],c.name))
        best_two=rank(screen)[:2]
        save(ROOT/'batch-finalists.json',dict(configs=[c.name for c in best_two]))
        history=wave([replace(c,lags=h) for h in HISTORIES[1:] for c in best_two],42,arch,'observation_history')
        all_scores={**screen,**history}
        if len({(v['identity'],v['mask_sha256']) for v in all_scores.values()})!=1:
            raise ValueError('History variants changed evaluation windows')
        best=rank(all_scores)[0]
        paired=replace(best,exclude_static=True)
        all_scores.update(wave([paired],42,arch,'remove_static'))
        evidence={c.name:load(c.path(42)/'sampling.json') for c in all_scores}
        for name in ('control_draws_sha256','shared_nonstatic_draws_sha256','draws'):
            if len({e[name] for e in evidence.values()})!=1:raise ValueError('Sampling pair differs: '+name)
        original,filtered=evidence[best.name],evidence[paired.name]
        if not (original['draws']==SAMPLES and original['replaced_draws']==0 and
                filtered['replaced_draws']==original['stationary_draws_in_control']):
            raise ValueError('Unexpected stationary replacement evidence')
        save(ROOT/'sampling_comparison.json',dict(parent=best.name,filtered=paired.name,evidence=evidence))
        eligible={c:r for c,r in all_scores.items() if r['qualifies']}
        chosen=rank(eligible)[0] if eligible else None
        save(ROOT/'frozen.json',dict(candidate=chosen.name if chosen else None,best=rank(all_scores)[0].name,
                                    draws=SAMPLES,eligible=len(eligible),static_parent=best.name))
        confirmed=dict(candidate=None,replicated=False,sim_candidate=False)
        if chosen:
            r=wave([chosen],73,arch,'frozen_seed73')[chosen]
            confirmed.update(candidate=chosen.name,replicated=r['qualifies'],draws=SAMPLES)
            if r['qualifies']:
                gpu=one_card()
                dest=ROOT/'test/H42-20000.npz'
                old=PRIOR/'test/H42-20000.npz'
                if not dest.exists():
                    dest.parent.mkdir(exist_ok=True)
                    if old.exists():os.link(old,dest)
                    else:execute([script('physical_replay.py'),inside(CACHE/'open_sweep40_v1/H42/step-20000.pt'),
                                  inside(dest),'--split','test'],gpu,ROOT/'test/baseline.log')
                res=eval_point(chosen,42,gpu,SAMPLES,'test')
                confirmed.update(sim_candidate=True,test_qualifies=res['qualifies'],seed=42,
                                 step=SAMPLES//chosen.batch,checkpoint=inside(chosen.path(42)/f'step-{SAMPLES//chosen.batch}.pt'))
        save(ROOT/'confirmed.json',confirmed)
        execute([script('history_sweep_report.py'),inside(ROOT)],None,ROOT/'report.log')
        save(ROOT/'status.json',dict(stage='complete',**confirmed))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preflight',choices=('A','H'));p.add_argument('--gpu')
    p.add_argument('--batch',type=int,choices=BATCHES);p.add_argument('--three-frames',action='store_true')
    a=p.parse_args()
    if a.preflight:
        if not a.batch or not a.gpu:p.error('Preflight requires --batch and --gpu')
        cfg=Trial(a.batch,2,(6,1,0) if a.three_frames else (1,0))
        print(check_batch(cfg,42,dict(backbone=a.preflight),a.gpu))
        raise SystemExit
    try:main()
    except Exception as e:
        save(ROOT/'status.json',dict(stage='error',error=str(e),trace=traceback.format_exc()))
        raise
