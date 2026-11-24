"""Score one exposure-matched open-cap checkpoint on the measured right-hand first step."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np


CHANNELS=('position_mm','rotation_deg','q0_deg','q1_deg','F0_N','F1_N')
CUTOFF=4.258357524871826
LIMITS=np.array([2.,.5,2.,.5])


def emit(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,allow_nan=False,indent=2),encoding='utf8')
    tmp.replace(path)


def table(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f'{path.name}.{os.getpid()}.tmp')
    with tmp.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(path)


def rotation(v):
    a,b=np.moveaxis(v.reshape(*v.shape[:-1],2,3),-2,0)
    a=a/np.linalg.norm(a,axis=-1,keepdims=True)
    b=b-(a*b).sum(-1,keepdims=True)*a
    b=b/np.linalg.norm(b,axis=-1,keepdims=True)
    return np.stack((a,b,np.cross(a,b)),axis=-1)


def angle(r):
    return np.degrees(np.arccos(np.clip((np.trace(r,axis1=-2,axis2=-1)-1)/2,-1,1)))


def commanded(pred):
    return np.c_[np.linalg.norm(pred[:,:3],axis=-1)*1000,angle(rotation(pred[:,3:9]))]


def read_replay(path):
    with np.load(path,allow_pickle=False) as z:
        dig=hashlib.sha256()
        for k in ('record','anchor_ns','grid_index','gt','hold'):
            dig.update(np.ascontiguousarray(z[k]).tobytes())
        data={k:z[k] for k in ('record','anchor_ns','grid_index','train_seed','inference_seed','step')}
        data.update(identity=dig.hexdigest(),pred=z['pred'][:,0,1].astype('d'),
                    errors=z['pred_error'][:,0,1].astype('d'),gt=z['gt'][:,0,1].astype('d'),
                    hold=z['hold'][:,0,1].astype('d'),hold_errors=z['hold_error'][:,0,1].astype('d'))
        for k in ('history_complete','training_batch','obs_lags','sweep_index_sha256','cold_force_anchor','training_draws','train_windows'):
            if k in z:data[k]=z[k]
    assert all(np.isfinite(data[k]).all() for k in ('errors','pred','hold_errors','gt','hold'))
    assert int(data['inference_seed'])==42
    return data


def constant_velocity(root,split,d):
    """Extrapolate the last measured step in world coordinates and express it in the current wrist."""
    cache=root/f'{split}-velocity.npz'
    if cache.exists():
        with np.load(cache) as z:
            assert str(z['identity'])==d['identity']
            return z['error'],z['magnitude']
    error=np.empty_like(d['errors']);mag=np.empty((len(error),2))
    for name in np.unique(d['record']):
        m=d['record']==name;i=d['grid_index'][m]
        with np.load(root.parent/'numeric'/(name+'.npz')) as f:
            state=f['state'][:,11:22].astype('d')
            assert np.array_equal(f['grid'][i],d['anchor_ns'][m])
        current,prev=state[i],state[i-1]
        R,Rp=rotation(current[:,3:9]),rotation(prev[:,3:9])
        p=(R.transpose(0,2,1)@(current[:,:3]-prev[:,:3])[:,:,None])[:,:,0]
        dq=current[:,9:11]-prev[:,9:11]
        rel=Rp.transpose(0,2,1)@R;gt=d['gt'][m];h=d['hold'][m]
        records=json.loads(gzip.decompress((Path('/audit/sessions')/name.replace('_','/',1)/'grid.json.gz').read_bytes()))
        prev_f=np.array([records[j-1]['hands'][1]['f'] for j in i])
        mag[m]=np.c_[np.linalg.norm(p,axis=1)*1000,angle(rel)]
        error[m]=np.c_[np.linalg.norm(p-gt[:,:3],axis=1)*1000,angle(rel.transpose(0,2,1)@rotation(gt[:,3:9])),
                       np.abs(current[:,9:11]+dq-gt[:,9:11]),np.abs(2*h[:,11:]-prev_f-gt[:,11:])]
    tmp=cache.with_name(f'{cache.name}.{os.getpid()}.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,error=error,magnitude=mag,identity=d['identity'])
    tmp.replace(cache)
    return error,mag


def baseline_path(root,seed,split):
    if split=='validation':
        return root.parent/'open_sweep40_v1'/f'H{seed}'/'eval-20000.npz'
    for path in (root/'test/H42-20000.npz',root.parent/'right_first_v1/test/H42-20000.npz'):
        if path.is_file():return path
    raise FileNotFoundError('Test comparison requires test/H42-20000.npz')


def result_rows(method,pred,magnitude,masks,scopes):
    out=[]
    for pool,scope in scopes.items():
        for label,part in masks.items():
            use=scope&part
            if not use.any():continue
            vals=pred[use]
            for stat,v in [('mean',vals.mean(0)),('p90',np.percentile(vals,90,axis=0))]:
                out.append(dict(method=method,pool=pool,stratum=label,n=int(use.sum()),stat=stat,**dict(zip(CHANNELS,v))))
    rates=[]
    for pool,scope in scopes.items():
        for label,origin,yes in [('stall','active',magnitude[:,1]<=.5),
                                   ('false_move','quiet',(magnitude[:,0]>2)|(magnitude[:,1]>.5))]:
            den=scope&masks[origin];n=int(den.sum());count=int((den&yes).sum())
            rates.append(dict(method=method,pool=pool,metric=label,count=count,denominator=n,rate=count/n if n else None))
    return out,rates


def score(root,config,seed,step,draws,path,split,output=None):
    d=read_replay(path)
    h=read_replay(baseline_path(root,seed,split))
    assert int(h['train_seed'])==(seed if split=='validation' else 42) and int(h['step'])==20000
    assert d['identity']==h['identity'] and int(d['train_seed'])==seed and int(d['step'])==step
    batch=int(d['training_batch'])
    if 'training_draws' in d:
        size=int(d['train_windows'])
        epochs,offset=divmod(step,(size+batch-1)//batch)
        assert draws==int(d['training_draws'])==epochs*size+offset*batch
    else:
        assert batch*step==draws
    assert seed in (42,73)
    assert len(d['gt'])=={'validation':3266,'test':3430}[split]
    gt=d['hold_errors']
    active=(np.abs(d['hold'][:,11:]).max(1)>=1)&(gt[:,1]>=CUTOFF)
    quiet=(gt[:,0]<=2.)&(gt[:,1]<=.5)
    complete=np.asarray(d['history_complete'],bool)
    assert complete.shape==(len(gt),)
    index=root/'history_sweep.npz'
    index_sha256=hashlib.sha256(index.read_bytes()).hexdigest()
    assert str(d['sweep_index_sha256'])==index_sha256
    with np.load(index,allow_pickle=False) as z:
        for record in np.unique(d['record']):
            use=d['record']==record
            np.testing.assert_array_equal(complete[use],z[f'open-core/{record}/complete'][d['grid_index'][use]])
    frozen=root.parent/'right_first_v1/validation-active.csv'
    if split=='validation':
        assert active.sum()==391
        with frozen.open(encoding='utf8',newline='') as f:locked=list(csv.DictReader(f))
        assert [(str(n),int(t),int(i)) for n,t,i in zip(d['record'][active],d['anchor_ns'][active],d['grid_index'][active])]==[
               (v['record'],int(v['anchor_ns']),int(v['grid_index'])) for v in locked]
    cv,cv_mag=constant_velocity(root,split,d)
    if split=='validation':
        np.testing.assert_allclose(cv[active].mean(0)[:2],[9.70437926,4.40508192],atol=1e-6)
    masks=dict(all=np.ones(len(active),bool),active=active,quiet=quiet)
    counts={k:int(v.sum()) for k,v in masks.items()}
    cold=np.asarray(d['cold_force_anchor'],bool)
    assert cold.shape==complete.shape and not (cold&complete).any()
    scopes=dict(full=np.ones(len(active),bool),common=complete,padded=~complete,cold_force=cold)
    rr=[];rates=[]
    candidates=[('candidate',d['errors'],commanded(d['pred'])),('H20',h['errors'],commanded(h['pred'])),
                ('hold',gt,np.zeros_like(cv_mag)),('CV',cv,cv_mag)]
    for method,err,magnitude in candidates:
        ro,ra=result_rows(method,err,magnitude,masks,scopes);rr.extend(ro);rates.extend(ra)
    def four(err):
        return np.r_[err.mean(0)[:2],err[active].mean(0)[:2]]
    v=four(d['errors']);base=four(h['errors']);speed=four(cv)
    total=float((v/LIMITS).max());h20=float((base/LIMITS).max())
    dest=output if output is not None else root/'metrics'/config/f's{seed}-{split}-{draws}.json'
    out=dict(config=config,seed=seed,step=step,draws=draws,batch=int(d['training_batch']),split=split,
             obs_lags=d['obs_lags'].tolist(),inference_seed=42,score=total,h20_score=h20,
             qualifies=bool(total<h20 and (v[2:]<speed[2:]).all()),reaches_goal=bool((v<=LIMITS).all()),
             means=v.tolist(),h20_means=base.tolist(),cv_means=speed.tolist(),counts=counts,
             common=int(complete.sum()),cold_force=int(cold.sum()),identity=d['identity'],index_sha256=index_sha256,mask_sha256=hashlib.sha256(complete.tobytes()).hexdigest(),
             cv_active_both=bool((v[2:]<speed[2:]).all()),beats_H20=bool(total<h20),rates=rates,rows=rr)
    emit(dest,out)
    print(config,seed,draws,split,round(total,6),out['qualifies'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('score',));p.add_argument('root',type=Path)
    p.add_argument('config');p.add_argument('seed',type=int);p.add_argument('step',type=int);p.add_argument('draws',type=int)
    p.add_argument('replay',type=Path);p.add_argument('--split',choices=('validation','test'),default='validation')
    p.add_argument('--output',type=Path,help='Store a reference score outside the checkpoint leaderboard')
    a=p.parse_args();score(a.root.resolve(),a.config,a.seed,a.step,a.draws,a.replay,a.split,a.output)
