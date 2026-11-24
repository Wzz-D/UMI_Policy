"""Paired right-hand first-action metrics and frozen A/B selection."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from right_first_eval_data import load, save


CHANNELS=('position_mm','rotation_deg','q0_deg','q1_deg','F0_N','F1_N')
CUTOFF=4.258357524871826
MILES=(5000,10000,20000)


def table(file,rows):
    tmp=file.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(file)


def stages(gt,hold,err,meta):
    start=np.abs(hold[:,0,1,11:13]).max(1)
    force=np.abs(gt[:,:4,1,11:13]).max(-1)
    high=force>=1
    active=(start>=1)&(err[:,1]>=CUTOFF)
    return {'all':np.ones(len(start),bool),'active':active,
            'loaded':(start>=1)&high.all(1),'rise':(start<.5)&(high[:,1:]&high[:,:-1]).any(1),
            'unloaded':(start<.5)&(force.max(1)<.5),'stop':meta['stop'],'reverse':meta['reverse'],
            'image_age_lt16ms':meta['age_ms']<16.7,'image_age_16_33ms':(meta['age_ms']>=16.7)&(meta['age_ms']<33.4),
            'image_age_ge33ms':meta['age_ms']>=33.4,'missing_history':~meta['history_complete']}


def load_replay(path,meta,reference):
    with np.load(path,allow_pickle=False) as z:
        for field in ('anchor_ns','grid_index','record'):
            np.testing.assert_array_equal(meta[field],z[field])
        if 'history_complete' in z:
            np.testing.assert_array_equal(meta['history_complete'],z['history_complete'])
        if reference:
            for k in ('gt','hold'):
                np.testing.assert_array_equal(reference[k],z[k])
        return {k:z[k] for k in ('record','anchor_ns','gt','hold','hold_error','pred_error','step','train_seed','inference_seed')}


def compare_pair(pred,base,cv,hot):
    def four(x):
        return np.r_[x.mean(0)[:2],x[hot].mean(0)[:2]]
    limits=np.array([2.,.5,2.,.5])
    means=four(pred);ref=four(base);vel=four(cv)
    sc=float((means/limits).max());old=float((ref/limits).max())
    return dict(score=sc,H20_score=old,improves_H20=bool(sc<old),
                beats_CV_active_both=bool((means[2:]<vel[2:]).all()),
                qualifies=bool(sc<old and (means[2:]<vel[2:]).all()),
                reaches_physical_goal=bool((means<=limits).all()),means=means.tolist(),
                H20=ref.tolist(),CV=vel.tolist())


def evaluate(root,mode):
    split='test' if mode=='test' else 'validation'
    old=root.parent/'open_sweep40_v1'
    with np.load(root/f'{split}-metadata.npz') as z:meta={k:z[k] for k in z.files}
    seeds=(42,73) if mode=='confirm' else (42,)
    candidates=[];results=[];pairs=[]
    eligible=[];shared=None;gt=None
    for seed in seeds:
        test=mode=='test'
        def path(k,t):
            if test:return root/'test'/f'{k}{seed}-{t}.npz'
            return (old if k=='H' else root)/f'{k}{seed}'/f'eval-{t}.npz'
        ref=load_replay(path('H',20000),meta,shared)
        if shared is None:shared=ref
        gt=ref['gt'];hold=ref['hold_error'][:,0,1].astype('d');cv=meta['cv']
        group=stages(gt,ref['hold'],hold,meta);hot=group['active']
        for d in ('UMI005','UMI006','UMI007','UMI008'):
            group[d]=np.char.startswith(meta['record'],d+'_')
        if not test:
            assert len(hold)==3266 and hot.sum()==391 and len(set(meta['record'][hot]))==34
            np.testing.assert_allclose([*hold.mean(0)[:2],*cv.mean(0)[:2],*hold[hot].mean(0)[:2],*cv[hot].mean(0)[:2]],
                 [7.6441,3.1824,6.6612,3.3631,14.3256,6.3195,9.7044,4.4051],atol=.0001)
        else:assert len(hold)==3430
        if seed==42:
            ids=[dict(record=r,anchor_ns=int(t),grid_index=int(i)) for r,t,i in
                zip(meta['record'][hot],meta['anchor_ns'][hot],meta['grid_index'][hot])]
            mask_path=root/f'{split}-active.csv'
            if mask_path.is_file():
                with mask_path.open() as file:
                    previous=[dict(record=v['record'],anchor_ns=int(v['anchor_ns']),grid_index=int(v['grid_index']))
                              for v in csv.DictReader(file)]
                assert ids==previous,'Frozen anchor list changed'
            else:table(mask_path,ids)
            manifest=dict(rotation_deg_min=CUTOFF,load_N_min=1.,windows=len(hold),active=int(hot.sum()),
                          valid4=int(meta['history_complete'].sum()),sha256=hashlib.sha256(mask_path.read_bytes()).hexdigest())
            manifest_path=root/f'{split}-mask.json'
            if manifest_path.exists():assert load(manifest_path)==manifest
            else:save(manifest_path,manifest)
        h20=ref['pred_error'][:,0,1].astype('d')
        metrics={('H',20000):h20}
        if seed==42:metrics.update({('hold',0):hold,('CV',0):cv})
        steps=[] if test else [('H',30000)]
        if mode in ('freeze','confirm') and seed==42:
            steps += [(k,t) for k in ('A','B') for t in MILES]
        if (mode=='confirm' and seed==73) or test:
            frozen=load(root/'frozen.json')
            steps+=[(frozen['candidate'],frozen['step'])]
        for k,t in steps:
            z=load_replay(path(k,t),meta,ref)
            assert (int(z['train_seed']),int(z['step']),int(z['inference_seed']))==(seed,t,42)
            metrics[k,t]=z['pred_error'][:,0,1].astype('d')
        for (k,t),values in metrics.items():
            assert values.shape==(len(cv),6) and np.isfinite(values).all()
            decision=compare_pair(values,h20,cv,hot)
            row=dict(candidate=k,step=t,seed=seed,**decision)
            pairs.append(row)
            if k in ('A','B'):
                candidates.append(row)
                if decision['qualifies']:eligible.append(row)
            for pool,inc in [('full',np.ones(len(cv),bool)),('valid4',meta['history_complete'])]:
                for section,sel in group.items():
                    mask=sel&inc
                    if not mask.any():continue
                    for stat,nums in [('mean',values[mask].mean(0)),('p90',np.percentile(values[mask],90,axis=0))]:
                        results.append(dict(split=split,config=k,seed=seed,step=t,pool=pool,stratum=section,
                                            windows=int(mask.sum()),sessions=len(set(meta['record'][mask])),
                                            stat=stat,**dict(zip(CHANNELS,nums))))
    table(root/f'{mode}-errors.csv',results)
    save(root/f'{mode}-ranking.json',pairs)
    if mode=='freeze':
        assert len(candidates)==6
        best=min(eligible,key=lambda x:(x['score'],x['step'],x['candidate'])) if eligible else None
        save(root/'frozen.json',dict(candidate=best['candidate'] if best else None,step=best['step'] if best else None,
             eligible=len(eligible),criterion='lower worst all/active MAE relative to 2mm,0.5deg than H20 and lower active mm & deg than CV'))
    if mode=='confirm':
        chosen=next(r for r in candidates if r['seed']==73)
        save(root/'confirmed.json',dict(test=True,replicated=chosen['qualifies'],candidate=chosen['candidate'],
                         step=chosen['step'],seed73=chosen))
    print(mode,'paired',len(results),'rows',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('baseline','freeze','confirm','test'))
    p.add_argument('root',type=Path);a=p.parse_args();evaluate(a.root.resolve(),a.mode)
