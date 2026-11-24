"""Compare paired simulation resets to real training anchors in relative wrist coordinates."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def rotation(state):
    a=state[...,3:9].reshape(*state.shape[:-1],2,3)
    return Rotation.from_matrix(np.stack([a[...,0,:],a[...,1,:],np.cross(a[...,0,:],a[...,1,:])],axis=-1)).as_quat()

def refs(cache):
    table=json.loads((cache/'index.json').read_bytes())['tables']['open-core/train']
    rows=[];sessions=[];anchors=[]
    for session,ids in sorted(table.items()):
        with np.load(cache/'numeric'/(session.replace('/','_')+'.npz')) as z:
            idx=np.array(ids);stored=z['anchor'];loc=np.searchsorted(stored,idx)
            assert np.array_equal(stored[loc],idx)
            hist=z['hist'][loc,:,-1].reshape(-1,2,2)
            pos=z['state'][idx,22:25];quat=rotation(z['state'][idx,22:])
            rows.append(np.c_[pos,quat,np.max(np.abs(hist),axis=2)])
            sessions.extend([session]*len(idx));anchors.extend(idx)
    return np.vstack(rows),np.asarray(sessions),np.array(anchors)

def distance(q,train):
    mm=np.linalg.norm(train[:,:3]-q[:3],axis=1)*1000
    deg=np.rad2deg(2*np.arccos(np.clip(np.abs(train[:,3:7]@q[3:7]),0,1)))
    unitless=np.hypot(mm/30,deg/15)
    return mm,deg,unitless

def metrics(q,rows,session,anchor):
    mm,deg,d=distance(q,rows)
    i=int(np.argmin(d)); close=mm<=50;similar=deg<=30
    return dict(joint_nearest_score=float(d[i]),joint_nearest_mm=float(mm[i]),joint_nearest_deg=float(deg[i]),
            nearest_session=str(session[i]),nearest_anchor=int(anchor[i]),min_position_mm=float(min(mm)),
            min_orientation_deg=float(min(deg)),min_deg_within_50mm=float(min(deg[close])) if close.any() else None,
            min_mm_within_30deg=float(min(mm[similar])) if similar.any() else None,
            count_within_50mm_and_30deg=int((close&similar).sum()))

def main(a):
    train,sessions,anchors=refs(a.cache)
    rng=np.random.default_rng(42);tables=[];refscores=[];summary={}
    for tier in ('contact','approach'):
        # Load cell zeros can be slightly negative; use the same 1 N loaded
        # threshold as offline evaluation, and a tighter 0.5 N empty band.
        valid=(train[:,7]>=1)&((train[:,8]>=1) if tier=='contact' else (train[:,8]<=.5))
        rows=train[valid];sess=sessions[valid];aid=anchors[valid]
        support=[]
        for skey in np.unique(sess):
            candidates=np.flatnonzero(sess==skey)
            # Equal representation per session; compare each real anchor with
            # the pool from other sessions of the same contact tier.
            for i in rng.choice(candidates,min(len(candidates),4),replace=False):
                other=sess!=skey
                v=metrics(rows[i],rows[other],sess[other],aid[other])
                support.append(v['joint_nearest_score'])
                refscores.append(dict(tier=tier,query_session=skey,query_anchor=int(aid[i]),**v))
        scores=np.asarray(support)
        source=getattr(a,'observations',None)
        files=sorted((source or a.root/'results'/a.policy).glob(f'{tier}-*.npz'))
        files=[f for f in files if not f.name.endswith('.observation.npz')]
        if not files:
            if a.policy!='H20':raise ValueError(f'No completed {a.policy} {tier} case')
            files=[a.root/'results'/'smoke-H20'/f'{tier}-1100.npz']
        for f in files:
            with np.load(f) as z:s=z['state'][-1,22:] if source else z['observed_state'][0,22:]
            q=np.r_[s[:3],rotation(s)]
            v=metrics(q,rows,sess,aid)
            tables.append(dict(tier=tier,reset=f.stem,support_anchors=len(rows),support_sessions=len(set(sess)),
                cross_session_score_percentile=float(100*np.mean(scores<=v['joint_nearest_score'])),**v))
        selected=[r for r in tables if r['tier']==tier]
        summary[tier]=dict(anchors=len(rows),sessions=len(set(sess)),real_queries=len(scores),
            real_cross_session_score_median=float(np.median(scores)),real_cross_session_score_p90=float(np.quantile(scores,.9)),
            resets=len(selected),sim_nearest_score_median=float(np.median([r['joint_nearest_score'] for r in selected])),
            sim_nearest_mm_median=float(np.median([r['joint_nearest_mm'] for r in selected])),
            sim_nearest_deg_median=float(np.median([r['joint_nearest_deg'] for r in selected])),
            sim_cross_session_percentile_median=float(np.median([r['cross_session_score_percentile'] for r in selected])))
    a.out.mkdir(exist_ok=True,parents=True)
    for label,records in [('reset_neighbors',tables),('real_cross_session_neighbors',refscores)]:
        with (a.out/(label+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    (a.out/'reset_support.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','cache','out'):p.add_argument(k,type=Path)
    p.add_argument('--policy',default='H20')
    p.add_argument('--observations',type=Path)
    main(p.parse_args())
