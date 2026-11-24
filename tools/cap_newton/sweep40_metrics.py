"""Reduce paired physical replays; preserve block sums for correlated-window uncertainty."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from targeted_metrics import phases
from sweep40_spec import WEIGHTS, load, save


HORIZONS={'first':slice(0,1),'first4':slice(0,4),'fourth':slice(3,4),'last':slice(15,16),'all16':slice(0,16)}


def score(pred,hold):
    return ((pred/hold)*WEIGHTS).sum(axis=-1).mean(axis=-1)


def analyze(path,split):
    groups=load(split)['groups']
    with np.load(path,allow_pickle=False) as z:
        pred,hold=(z[k+'_error'].astype('d') for k in ('pred','hold'))
        gt,base,record,anchor=(z[k] for k in ('gt','hold','record','anchor_ns'))
        assert pred.shape==hold.shape==(len(anchor),16,2,6)
        assert np.isfinite(pred).all() and np.isfinite(hold).all()
        digest=hashlib.sha256()
        for x in [record,anchor,gt,base]:
            digest.update(x.tobytes())
        stage=phases(gt,base)
        block=np.array([groups[s.replace('_','/',1)] for s in record])
        data=dict(windows=len(record),sessions=len(set(record)),identity=digest.hexdigest(),
                  step=int(z['step']),train_seed=int(z['train_seed']),noise=int(z['inference_seed']))
    means={};p90={};hold_means={};hold_p90={}
    for name,sl in HORIZONS.items():
        p,h=pred[:,sl].mean(1),hold[:,sl].mean(1)
        means[name]=p.mean(0).tolist();hold_means[name]=h.mean(0).tolist()
        p90[name]=np.percentile(p,90,axis=0).tolist();hold_p90[name]=np.percentile(h,90,axis=0).tolist()
    p,h=pred[:,:4].mean(1),hold[:,:4].mean(1)
    ratio=p.mean(0)/h.mean(0)
    data.update(score=float(score(p.mean(0),h.mean(0))),component_scores={k:float(ratio[:,s].mean()) for k,s in
                [('pose',slice(0,2)),('joints',slice(2,4)),('force',slice(4,6))]},
                mean=means,p90=p90,hold_mean=hold_means,hold_p90=hold_p90)
    data['phase']={s:dict(n=int((stage==s).sum()),mean=p[stage==s].mean(0).tolist(),
                          hold=h[stage==s].mean(0).tolist()) for s in np.unique(stage)}
    data['blocks']={g:dict(n=int((block==g).sum()),p=p[block==g].sum(0).tolist(),
                           h=h[block==g].sum(0).tolist()) for g in sorted(set(block))}
    save(path.with_suffix('.json'),data)
    return data


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('replay',type=Path);ap.add_argument('split',type=Path)
    a=ap.parse_args();m=analyze(a.replay,a.split)
    print(a.replay.name,m['windows'],m['score'])
