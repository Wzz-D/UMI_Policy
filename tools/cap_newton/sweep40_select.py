"""Freeze configuration/step pairs on validation and decide whether to compare on historical test."""
import argparse
from pathlib import Path

import numpy as np

from sweep40_metrics import score
from sweep40_spec import CONFIGS, STEPS, NOISE, LEFT_LIMITS, RIGHT_LIMITS, CONTACT_LIMIT_N, load, save


def snapshot(root,key,seed,step):
    return root/f'{key}{seed}'/f'step-{step}.pt'


def validate_pair(a,b):
    assert a['identity']==b['identity'] and a['windows']==b['windows']
    np.testing.assert_array_equal(a['hold_mean']['first4'],b['hold_mean']['first4'])
    assert a['blocks'].keys()==b['blocks'].keys()


def freeze(root):
    result=[];ref=load(root/'A42/eval-5000.json')
    assert ref['windows']==3266 and abs(ref['score']-.9087555)<.00015
    for key,cfg in CONFIGS.items():
        best=None
        for step in STEPS:
            v=load(root/f'{key}42'/f'eval-{step}.json')
            assert (v['step'],v['train_seed'],v['noise'])==(step,42,42)
            validate_pair(v,ref)
            if best is None or v['score']<best['score']:
                best=dict(config=key,step=step,score=v['score'],core_draws=step*cfg.batch)
        result.append(best)
    result.sort(key=lambda r:(r['score'],r['step'],r['core_draws'],r['config']))
    finalists=[];seen=set()
    for r in result:
        p=snapshot(root,r['config'],42,r['step']).stat()
        identity=(p.st_dev,p.st_ino)
        if identity not in seen:
            finalists.append(r);seen.add(identity)
        if len(finalists)==2:break
    assert len(finalists)==2
    save(root/'finalists.json',dict(ranking=result,finalists=finalists,locked_by='seed42_validation_only'))
    print(finalists)


def confirm_dir(root,name,seed,step):
    return root/'confirmation'/f'{name}{seed}-{step}'


def block_scores(metric,draws):
    ordered=[metric['blocks'][g] for g in sorted(metric['blocks'])]
    p=np.array([x['p'] for x in ordered]);h=np.array([x['h'] for x in ordered])
    return score(p[draws].sum(axis=1),h[draws].sum(axis=1))


def contact(metric,stage):
    return np.asarray(metric['phase'][stage]['mean'])[1,4:].mean()


def confirm(root):
    frozen=load(root/'finalists.json')['finalists']
    olds=[load(confirm_dir(root,'old',42,5000)/f'n{n}.json') for n in NOISE]
    ref=olds[0]
    assert len(ref['blocks'])==13
    rng=np.random.default_rng(376)
    draws=rng.integers(13,size=(2000,13))
    for n,v in zip(NOISE,olds):
        validate_pair(ref,v);assert (v['train_seed'],v['noise'],v['step'])==(42,n,5000)
    base=np.mean([v['score'] for v in olds])
    old_boot=np.mean([block_scores(v,draws) for v in olds],0)
    old_mean=np.mean([v['mean']['first4'] for v in olds],0)
    candidates=[];bootstrap={}
    for pair in frozen:
        k=pair['config'];step=pair['step'];rows=[]
        for seed in (42,73):
            for n in NOISE:
                v=load(confirm_dir(root,k,seed,step)/f'n{n}.json')
                assert (v['train_seed'],v['noise'],v['step'])==(seed,n,step)
                validate_pair(ref,v);rows.append(v)
        scores=np.array([v['score'] for v in rows]).reshape(2,3).mean(1)
        dif=np.mean([v['mean']['first4'] for v in rows],0)-old_mean
        phase={s:float(np.mean([contact(v,s) for v in rows])-np.mean([contact(v,s) for v in olds]))
               for s in ('loaded','rise')}
        boot=np.mean([block_scores(v,draws) for v in rows],0)
        bootstrap[k]=boot
        guard=bool(np.all(dif[0]<=LEFT_LIMITS) and np.all(dif[1,:4]<=RIGHT_LIMITS)
                   and max(phase.values())<=CONTACT_LIMIT_N)
        candidates.append(dict(config=k,step=step,score=float(scores.mean()),train_seed_means=scores.tolist(),
                     train_seed_sample_sd=float(scores.std(ddof=1)),delta_vs_old=float(scores.mean()-base),
                     delta_ci95=np.quantile(boot-old_boot,[.025,.975]).tolist(),physical_delta=dif.tolist(),
                     contact_delta_N=phase,guard_pass=guard,eligible=bool(guard and scores.mean()<base)))
    candidates.sort(key=lambda v:(v['score'],v['step'],v['config']))
    winner=next((v for v in candidates if v['eligible']),candidates[0])
    fixed=min((dict(config=k,step=40000,score=load(root/f'{k}42/eval-40000.json')['score']) for k in CONFIGS),
              key=lambda v:(v['score'],v['config']))
    diff=bootstrap[candidates[0]['config']]-bootstrap[candidates[1]['config']]
    decision=dict(incumbent_score=float(base),candidates=candidates,winner=winner,fixed40k=fixed,
                  test_eligible=winner['eligible'],paired_finalist_difference_ci95=np.quantile(diff,[.025,.975]).tolist())
    save(root/'decision.json',decision)
    print(decision)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['freeze','confirm']);p.add_argument('root',type=Path)
    a=p.parse_args()
    if a.mode=='freeze':freeze(a.root)
    else:confirm(a.root)
