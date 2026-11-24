"""Write complete-epoch validation curves, physical errors and paired training-length effects."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from history_sweep_eval import CHANNELS,CUTOFF,read_replay,table

N=26997
CHECKS=(1,5,9,25,50,100,150,200,250,300)

def load(path):
    return json.loads(path.read_bytes())

def training(root,config,seed):
    by_step={}
    with (root/'jobs'/config/f's{seed}/train.log').open() as f:
        for line in f:
            if line.startswith('{"step"'):
                v=json.loads(line)
                if 'draws' in v:
                    by_step[v['step']]=dict(config=config,seed=seed,epoch=v['draws']/N,
                        step=v['step'],windows=v['draws'],weighted_mse=v['weighted_mse'],
                        unweighted_mse=v['action_mse'],policy_lr=v['lr_used'][1],vision_lr=v['lr_used'][0],
                        windows_per_s=v['draws_per_second'],peak_reserved_bytes=v['peak_reserved_bytes'])
    return [by_step[k] for k in sorted(by_step)]

def paired(root,name,seed):
    directory=root/'jobs'/name/f's{seed}'
    a,b=[read_replay(directory/f'validation-e{e}.npz') for e in (9,300)]
    assert a['identity']==b['identity']
    active=(np.abs(a['hold'][:,11:]).max(1)>=1)&(a['hold_errors'][:,1]>=CUTOFF)
    assert active.sum()==391
    result=[]
    for mask,label in ((np.ones(len(active),bool),'all'),(active,'active')):
        for j,ch in enumerate(CHANNELS):
            x=a['errors'][mask,j]; y=b['errors'][mask,j]
            result.append(dict(config=name,seed=seed,subset=label,channel=ch,windows=len(x),
                               epoch9=x.mean(),epoch300=y.mean(),delta=(y-x).mean()))
    return result

def report(root):
    out=root/'report'
    out.mkdir(exist_ok=True)
    dec=load(root/'decision.json')
    winner=dec['config']
    curves=defaultdict(list)
    allrows=[];physical=[];movement=[];train=[];changes=[]
    for path in sorted((root/'metrics').glob('*/*.json')):
        v=load(path)
        assert v['draws']%N==0
        name,seed,e=v['config'],v['seed'],v['draws']//N
        meta=dict(config=name,seed=seed,split=v['split'],epoch=e)
        row=dict(**meta,step=v['step'],windows=v['draws'],lags=','.join(map(str,v['obs_lags'])),
                 score=v['score'],qualified=v['qualifies'],goal=v['reaches_goal'],
                 **dict(zip(('all_mm','all_deg','loaded_mm','loaded_deg'),v['means'])))
        allrows.append(row)
        if v['split']=='validation':curves[name,seed].append(row)
        physical.extend({**meta,**r} for r in v['rows'])
        movement.extend({**meta,**r} for r in v['rates'])
    assert len(curves)==9 and len(allrows)==90+int(dec['test'])
    ranking=[]
    for (name,seed),series in sorted(curves.items()):
        series.sort(key=lambda x:x['epoch'])
        assert [v['epoch'] for v in series]==list(CHECKS)
        train+=training(root,name,seed)
        changes+=paired(root,name,seed)
        if seed==42:
            best=min(series,key=lambda x:x['score'])
            ranking.append(dict(**series[-1],peak_lr=load(root/'jobs'/name/'s42/status.json')['lr'],
                                best_epoch=best['epoch'],best_score=best['score']))
    ranking.sort(key=lambda x:(x['score'],x['config']))
    assert ranking[0]['config']==winner
    for name,rows in [('ranking',ranking),('validation_and_test',allrows),('physical_errors',physical),
                      ('movement',movement),('epoch9_to_300',changes),('training',train)]:
        table(out/(name+'.csv'),rows)
    measures=('all_mm','all_deg','loaded_mm','loaded_deg')
    names=('All windows | mm','All windows | degrees','Loaded turns | mm','Loaded turns | degrees')
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,ch,label in zip(axes.flat,measures,names):
        for (name,seed),s in sorted(curves.items()):
            ax.plot([v['epoch'] for v in s],[v[ch] for v in s],marker='.',ls='--' if seed==73 else '-',
                    label=name if seed==42 else name+' seed 73')
        ax.axhline(2 if ch.endswith('mm') else .5,color='gray',lw=.8,ls=':')
        ax.set(title=label,xlabel='Completed epochs',ylabel='Right wrist mean error at +0.1 s')
        ax.grid(alpha=.2)
    axes[0,0].legend(ncol=3,fontsize=8)
    fig.savefig(out/'right_wrist.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for key,ax in zip(('weighted_mse','unweighted_mse'),axes):
        for (name,seed) in sorted(curves):
            buckets=defaultdict(list)
            for row in train:
                if (row['config'],row['seed'])==(name,seed):buckets[int(np.ceil(row['epoch']))].append(row[key])
            ax.plot(sorted(buckets),[np.mean(buckets[k]) for k in sorted(buckets)],ls='--' if seed==73 else '-',label=f'{name}/{seed}')
        ax.set(xlabel='Epoch',ylabel=key.replace('_',' '),yscale='log');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8,ncol=3);fig.savefig(out/'training_loss.png',dpi=150);plt.close(fig)
    old=load(root.parent/'history_sweep_v1/reference/A42.json')
    s=['# Cap opening | 300 full epochs', '',
       f"Best at epoch 300: **{winner}**. All eight seed-42 trials and the independent seed-73 training run completed 63,300 updates. Each saw 8,099,100 windows.",
       '', '| Configuration | Peak LR | History lags (ticks) | E300 score | Best validation epoch | Best score |',
       '|---|---:|---|---:|---:|---:|']
    for v in ranking:s.append(f"| {v['config']} | {v['peak_lr']:.6g} | {v['lags']} | {v['score']:.4f} | {v['best_epoch']} | {v['best_score']:.4f} |")
    s+=['','## Frozen winner against demonstration at +0.1 s','',
        '| Seed | Epoch | All mm / deg | Loaded mm / deg | Score |','|---:|---:|---:|---:|---:|']
    for seed in (42,73):
        for v in curves[winner,seed]:
            if v['epoch'] in (9,300):
                s.append(f"| {seed} | {v['epoch']} | {v['all_mm']:.3f} / {v['all_deg']:.3f} | {v['loaded_mm']:.3f} / {v['loaded_deg']:.3f} | {v['score']:.4f} |")
    s+=['',f"Previous A20k validation (all / loaded): {old['means'][0]:.3f} mm / {old['means'][1]:.3f} deg and {old['means'][2]:.3f} mm / {old['means'][3]:.3f} deg. The short sweep used replacement sampling and a different LR schedule.",
        '',f"Both-seed H20k and constant-velocity gate: {dec['test']}.",
        '',f"Seed-42 EMA: `{dec['checkpoint']}`  ",f"SHA-256: `{dec['sha256']}`"]
    if dec['test']:
        h=read_replay(root.parent/'right_first_v1/test/A42-20000.npz')
        d=read_replay(root/'jobs'/winner/'s42/test-e300.npz')
        assert h['identity']==d['identity']
        active=(np.abs(h['hold'][:,11:]).max(1)>=1)&(h['hold_errors'][:,1]>=CUTOFF)
        comp=[]
        for model,r in [('previous_A20k',h),(winner,d)]:
            for label,mask in [('all',np.ones(len(active),bool)),('loaded',active)]:
                vals=r['errors'][mask]
                comp.append(dict(model=model,subset=label,n=len(vals),**dict(zip(CHANNELS,vals.mean(0)))))
        table(out/'heldout_comparison.csv',comp)
        s+=['','[Frozen historical test versus A20k](heldout_comparison.csv)']
    s+=['','[Paired epoch 9 to 300 changes](epoch9_to_300.csv) · [Physical mean and P90](physical_errors.csv) · [Stall and false-move rates](movement.csv)',
        '','![Validation](right_wrist.png)','','![Training](training_loss.png)']
    (out/'REPORT.md').write_text('\n'.join(s)+'\n',encoding='utf8')
    for name in ('decision.json','epoch_acceptance.json','frozen.json'):
        (out/name).write_bytes((root/name).read_bytes())
    bundle=root/'results.tgz'
    with tarfile.open(bundle.with_suffix('.partial'),'w:gz') as z:
        for p in sorted(out.iterdir()): z.add(p,arcname=p.name)
    bundle.with_suffix('.partial').replace(bundle)
    (root/'results.sha256').write_text(hashlib.sha256(bundle.read_bytes()).hexdigest())

if __name__=='__main__':report(Path(sys.argv[1]))
