"""Host-side tmux supervisor for the eight true-epoch open-cap runs."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import time
import traceback

from sweep40_job import ROOT, execute, free_gpus, inside, lockfile, script
from sweep40_spec import load, save

SESSION = 'wzz-cap-b128-e300'
N, BATCH, EPOCHS = 26997, 128, 300
STEPS = math.ceil(N / BATCH)
CHECKS = (1,5,9,25,50,100,150,200,250,300)
PEAK = 2e-4 * math.sqrt(10)
GRID = dict(A=(2e-4,(1,0)), B=(4e-4,(1,0)), C=(PEAK,(1,0)), D=(1e-3,(1,0)),
            E=(PEAK,(6,0)), F=(PEAK,(2,1,0)), G=(PEAK,(6,3,0)), H=(PEAK,(6,1,0)))
INDEX = ROOT/'history_sweep.npz'

def train(name,seed,gpu,out,stop,extra=(),resume=None):
    rate,lags=GRID[name]
    args=['-m','wzz_dp.run','train','--task','cap_open_newton','--variant','core','--cache','/runs',
          '--epochs',EPOCHS,'--stop-after',stop,'--output',inside(out),'--rolling',
          '--action-target','joint_force_delta','--prediction-type','sample','--first4-loss-weight',3,
          '--vision-lr',1e-5,'--policy-lr',rate,'--batch',BATCH,'--micro-batch',BATCH,
          '--workers',2,'--seed',seed,'--right-first','motion','--exposure-sweep',
          '--sweep-index',inside(INDEX),'--obs-lags',','.join(map(str,lags))]
    if resume:args+=['--checkpoint',inside(resume)]
    execute(args+list(extra),gpu,out/'train.log')

def predict(out,ck,gpu):
    obs=out/'observation.npz'
    execute([script('history_sweep_smoke.py'),inside(INDEX),inside(ck),inside(obs)],gpu,out/'predict.log')
    execute(['-m','wzz_dp.run','predict','--task','cap_open_newton','--checkpoint',inside(ck),
             '--observation',inside(obs),'--output',inside(out),'--seed',42],gpu,out/'predict.log')
    v=load(out/'predict.json')['prediction']
    assert len(v)==16 and all(len(r)==26 and all(math.isfinite(x) for x in r) for r in v)

def preflight(name,seed,gpu):
    out=ROOT/'preflight'/name
    if (out/'passed.json').is_file():return
    parent=out/'uninterrupted'
    train(name,seed,gpu,parent,STEPS+1,['--keep-resume-steps',STEPS-1,'--fingerprint-step',STEPS+1])
    train(name,seed,gpu,out/'restored',STEPS+1,['--probe','--fingerprint-step',STEPS+1,'--compare',
          inside(parent/f'update-{STEPS+1}.json')],parent/f'resume-{STEPS-1}.pt')
    audit=load(parent/'sampling.json')
    assert audit['draws']==N+BATCH and audit['epochs_completed']==1
    predict(out,parent/f'step-{STEPS+1}.pt',gpu)
    save(out/'passed.json',dict(config=name,seed=seed,draws=audit['draws'],shape=[16,26],
         resume=load(parent/f'update-{STEPS+1}.json')['model_ema_sha256']))

def evaluate(name,seed,gpu,epoch,split):
    out=ROOT/'jobs'/name/f's{seed}'
    draws=epoch*N
    dest=ROOT/'metrics'/name/f's{seed}-{split}-{draws}.json'
    if not dest.is_file():
        replay=out/f'{split}-e{epoch}.npz'
        if not replay.is_file():
            execute([script('physical_replay.py'),inside(out/f'step-{epoch*STEPS}.pt'),inside(replay),
                     '--split',split,'--sweep-index',inside(INDEX),'--inference-seed',42],gpu,out/'replay.log')
        execute([script('history_sweep_eval.py'),'score',inside(ROOT),name,seed,epoch*STEPS,draws,
                 inside(replay),'--split',split],gpu,out/'score.log')
    return load(dest)

def run(name,seed,gpu):
    out=ROOT/'jobs'/name/f's{seed}'
    out.mkdir(parents=True,exist_ok=True)
    base=dict(config=name,seed=seed,gpu=gpu,lr=GRID[name][0],lags=GRID[name][1])
    try:
        for e in CHECKS:
            step=e*STEPS
            if not (out/f'step-{step}.pt').exists():
                save(out/'status.json',dict(**base,stage='training',target_epoch=e))
                resume=out/'resume.pt'
                periodic=[i*STEPS for i in range(5,e+1,5)]
                extra=['--save-steps',*periodic] if periodic else []
                train(name,seed,gpu,out,step,extra,resume if resume.exists() else None)
            save(out/'status.json',dict(**base,stage='validation',epoch=e))
            result=evaluate(name,seed,gpu,e,'validation')
        save(out/'status.json',dict(**base,stage='complete',epoch=e,score=result['score']))
        return result
    except Exception:
        save(out/'status.json',dict(**base,stage='error',error=traceback.format_exc()))
        raise

def wave(names,seed,label,worker):
    save(ROOT/'status.json',dict(stage=label,seed=seed,configs=list(names)))
    pending=list(names)
    live={}
    results={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        while pending or live:
            if pending:
                for gpu in free_gpus():
                    if gpu in [v[1] for v in live.values()]:continue
                    name=pending.pop(0)
                    live[pool.submit(worker,name,seed,gpu)]=(name,gpu)
                    if not pending:break
            if not live:
                time.sleep(10)
                continue
            done,_=wait(live,timeout=10,return_when=FIRST_COMPLETED)
            for task in done:
                name,_=live.pop(task)
                results[name]=task.result()
    return results

def main():
    with lockfile(ROOT/'dispatch.lock'):
        assert hashlib.sha256(INDEX.read_bytes()).hexdigest()=='c13cf23dad83d33119ff72090ac071d2c040a3fd891a0d0a7f69f48c5cb183de'
        execute([script('epoch_check.py'),inside(ROOT)],None,ROOT/'sampler.log')
        wave(['C','H'],42,'preflight',preflight)
        first=wave(GRID,42,'screen',run)
        assert len({(v['identity'],v['mask_sha256']) for v in first.values()})==1
        winner=min(first,key=lambda k:(first[k]['score'],k))
        save(ROOT/'frozen.json',dict(config=winner,epoch=300,score=first[winner]['score']))
        second=wave([winner],73,'replication',run)[winner]
        assert second['identity']==first[winner]['identity']
        while not (cards:=free_gpus()):time.sleep(10)
        gpu=cards[0]
        heldout=first[winner]['qualifies'] and second['qualifies']
        if heldout:evaluate(winner,42,gpu,300,'test')
        out=ROOT/'jobs'/winner/'s42'
        ck=out/f'step-{300*STEPS}.pt'
        predict(ROOT/'winner',ck,gpu)
        with ck.open('rb') as f:
            digest=hashlib.sha256()
            for chunk in iter(lambda:f.read(8<<20),b''):digest.update(chunk)
        save(ROOT/'decision.json',dict(config=winner,validation_seeds=[42,73],test=heldout,
             checkpoint=str(ck),sha256=digest.hexdigest(),shape=[16,26]))
        execute([script('epoch_report.py'),inside(ROOT)],None,ROOT/'report.log')
        save(ROOT/'status.json',dict(stage='complete',config=winner,test=heldout))

def status():
    print(load(ROOT/'status.json') if (ROOT/'status.json').exists() else 'starting')
    for f in sorted((ROOT/'jobs').glob('*/s*/status.json')):
        d=load(f)
        log=f.parent/'train.log'
        lines=subprocess.check_output(['tail','-n','80',str(log)],text=True).splitlines() if log.exists() else []
        v=next((json.loads(x) for x in reversed(lines) if x.startswith('{"step"')),{})
        metrics=sorted((ROOT/'metrics'/d['config']).glob(f"s{d['seed']}-validation-*.json"),
                       key=lambda p:int(p.stem.split('-')[-1]))
        rate=v.get('draws_per_second',0)
        remain=(EPOCHS*N-v.get('draws',0))/rate/3600 if rate else 0
        print(d['config'],d['seed'],d['gpu'][:12],d['stage'],'epoch',round(v.get('draws',0)/N,2),
              'lr',v.get('lr_used'),'score',round(load(metrics[-1])['score'],4) if metrics else None,
              'train hours left',round(remain,2),d.get('error',''))

def launch():
    tm=['tmux'];cmd=shlex.join([sys.executable,'-u',str(Path(__file__).resolve())])
    runner=cmd+' >> '+shlex.quote(str(ROOT/'dispatch.log'))+' 2>&1'
    if subprocess.run(tm+['has-session','-t','='+SESSION],capture_output=True).returncode:
        subprocess.run(tm+['new-session','-d','-s',SESSION,'-n','train',runner],check=True)
    elif 'train' not in subprocess.check_output(tm+['list-windows','-t',SESSION,'-F','#{window_name}'],text=True).splitlines():
        subprocess.run(tm+['new-window','-d','-t',SESSION,'-n','train',runner],check=True)
    if 'progress' not in subprocess.check_output(tm+['list-windows','-t',SESSION,'-F','#{window_name}'],text=True).splitlines():
        subprocess.run(tm+['new-window','-d','-t',SESSION,'-n','progress','watch -n 15 '+shlex.quote(cmd+' status')],check=True)

if __name__=='__main__':
    if sys.argv[1:]==['launch']:launch()
    elif sys.argv[1:]==['status']:status()
    else:
        try:main()
        except Exception:
            save(ROOT/'status.json',dict(stage='error',error=traceback.format_exc()))
            raise
