"""Summaries of the frozen replay and the two paired hand-loss runs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


METRICS = ('position_mm','rotation_deg','q0_deg','q1_deg','F0_N','F1_N')
TIMES = {'first':slice(0,1),'first4':slice(0,4),'fourth':slice(3,4)}


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def phases(gt, hold):
    # Absolute magnitude accommodates signed force. Two consecutive loaded samples reject isolated spikes.
    force = np.abs(gt[:,:,1,11:13]).max(-1)
    start = np.abs(hold[:,0,1,11:13]).max(-1)
    high = force >= 1.
    sustained = high[:,:-1] & high[:,1:]
    hit = sustained[:,:3].any(1)
    names = np.full(len(gt),'other',dtype='U12')
    names[(start < .5) & (force[:,:4].max(1)<.5)] = 'unloaded'
    names[(start < .5) & hit] = 'rise'
    names[(start >= 1.) & high[:,:4].all(1)] = 'loaded'
    return names


def diagnosis(folder):
    with np.load(folder/'diagnostic.npz') as data:
        gt,hold = data['gt'],data['hold']
        actual = data['pred_error'][:,:4,1].mean(1)
        cats = phases(gt, hold)
        age = data['age_ms'][:,1]
        motion = np.linalg.norm(gt[:,:4,1,:3],axis=-1).mean(1)*1000
        records = data['record']
        err = {k:data[k+'_error'][:,:4,1].mean(1) for k in ['pred','rgb_swap','force_swap','clip','hold']}
        rows, clip_ratios = [], []
        for phase in ['all','unloaded','rise','loaded','other']:
            use = np.ones(len(cats),bool) if phase=='all' else cats==phase
            if not use.any():
                continue
            for key,values in err.items():
                avg = values[use].mean(0)
                rows.append(dict(phase=phase,method=key,windows=int(use.sum()),sessions=len(set(records[use])),
                                 **dict(zip(METRICS,avg))))
            if phase in ('rise','loaded'):
                clip_ratios.extend((err['clip'][use].mean(0)[2:]/np.maximum(actual[use].mean(0)[2:],1e-12)).tolist())
        write_csv(folder/'phase_errors.csv',rows)
        bounds = [float(np.quantile(motion, q)) for q in (1/3,2/3)]
        bins = np.digitize(motion,bounds)
        age_bins = np.digitize(age,[16.7,33.4])
        rows = []
        for s in sorted(set(cats)):
            for m in range(3):
                for a,name in enumerate(('<16.7','16.7-33.4','>=33.4')):
                    use = (cats==s)&(bins==m)&(age_bins==a)
                    if use.any():
                        rows.append(dict(phase=s,motion_tertile=m+1,right_frame_age_ms=name,n=int(use.sum()),
                                         sessions=len(set(records[use])),mean_motion_mm=motion[use].mean(),
                                         **dict(zip(METRICS,actual[use].mean(0)))))
        write_csv(folder/'frame_age.csv',rows)
        rise = cats=='rise'
        def event(x):
            high = np.abs(x[:,:,1,11:13]).max(-1)>=1
            hit = high[:,1:] & high[:,:-1]
            return np.where(hit.any(1),1+hit.argmax(1),-1)
        gt_hit, pred_hit = event(gt), event(data['pred'])
        found = rise & (pred_hit>0)
        lag = (pred_hit[found]-gt_hit[found])*100
        meta = dict(windows=len(gt), sessions=len(set(records)), right_age_percentiles_ms=np.percentile(age,[50,90,99,100]).tolist(),
                    motion_cutoffs_mm=bounds,max_contact_floor_fraction=max(clip_ratios,default=0),
                    rise_n=int(rise.sum()), detected_by_1p6s=int(found.sum()),
                    onset_early_equal_late=[int((lag<0).sum()),int((lag==0).sum()),int((lag>0).sum())],
                    median_onset_lag_ms=float(np.median(lag)) if len(lag) else None)
        (folder/'diagnosis.json').write_text(json.dumps(meta,indent=2))
        # Select six per group, alternating typical and high force error. One session per panel.
        selected, seen = [], set()
        for n in range(6):
            for cat in ['rise','unloaded','loaded','other']:
                indices = np.flatnonzero(cats==cat)
                if not len(indices):
                    continue
                q = (.5,.9)[n%2]
                magnitude = actual[indices,4:].mean(1)
                order = indices[np.argsort(abs(magnitude-np.quantile(magnitude,q)),kind='stable')]
                i = next((i for i in order if records[i] not in seen),None)
                if i is not None:
                    seen.add(records[i])
                    selected.append((i,cat,q))
        while len(selected)<24:
            i = next(i for i in np.argsort(-actual[:,4:].mean(1),kind='stable') if records[i] not in seen)
            seen.add(records[i])
            selected.append((i,cats[i],1.))
        write_csv(folder/'clips.csv',[dict(clip=n,index=i,session=records[i],anchor_ns=data['anchor_ns'][i],
                    phase=cat,force_error_quantile_target=q) for n,(i,cat,q) in enumerate(selected,1)])
    return meta


def summarize(folder, names, filename='physical_errors.csv'):
    rows, values = [], {}
    ids = None
    for name in names:
        with np.load(folder/(name+'.npz')) as d:
            identity = (d['record'],d['anchor_ns'],d['gt'])
            if ids is not None:
                for x,y in zip(ids, identity):
                    np.testing.assert_array_equal(x,y)
            else:
                ids = identity
            for method in (['pred','hold'] if name==names[0] else ['pred']):
                e = d[method+'_error']
                for t,sl in TIMES.items():
                    per_win = e[:,sl].mean(1,dtype=np.float64)
                    for hand,side in enumerate(('left','right')):
                        for stat,agg in [('mean',per_win.mean(0)),('p90',np.percentile(per_win,90,axis=0))]:
                            rows.append(dict(model=name if method=='pred' else 'hold',time=t,hand=side,stat=stat,
                                             **dict(zip(METRICS,agg[hand]))))
                    if t=='first4' and method=='pred':
                        values[name] = per_win.mean(0)
    write_csv(folder/filename,rows)
    return values


def decide(folder):
    values = summarize(folder,['diagnostic','control42','weighted42','control73','weighted73'])
    changes, penalties = [], []
    for seed in [42,73]:
        c,w = (values[n+str(seed)] for n in ('control','weighted'))
        base = np.array([c[1,2:4].mean(),c[1,4:6].mean()])
        new = np.array([w[1,2:4].mean(),w[1,4:6].mean()])
        changes.append(1-new/base)
        penalties.append(dict(left=(w-c)[0].tolist(),right_wrist=(w-c)[1,:2].tolist()))
    changes = np.array(changes)
    # Materiality limits for the first-four means, fixed before the weighted runs.
    guards = all(np.all(np.array(v['left']) <= [.5,.3,.15,.15,.05,.05]) and
                 np.all(np.array(v['right_wrist']) <= [1.,.3]) for v in penalties)
    positive = bool((changes>0).all() and (changes.mean(0)>=.05).any())
    decision = dict(seeds=[42,73],right_joint_force_fraction_improved=changes.tolist(),
                    mean_fraction=changes.mean(0).tolist(),costs=penalties,primary_pass=positive,
                    guard_pass=bool(guards),promote_to_test=bool(positive and guards))
    (folder/'decision.json').write_text(json.dumps(decision,indent=2))
    return decision


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('diagnose','decide','test'))
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    if args.mode=='diagnose':
        print(diagnosis(args.folder))
    elif args.mode=='decide':
        print(decide(args.folder))
    else:
        summarize(args.folder,['old_test','weighted42_test'],'test_physical_errors.csv')
