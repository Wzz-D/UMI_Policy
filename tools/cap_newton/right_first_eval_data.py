"""Recover causal audit metadata, constant-velocity predictions, and pose encoding checks."""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,allow_nan=False,indent=2),encoding='utf8')
    tmp.replace(path)


def mat(v):
    a,b=np.moveaxis(v.reshape(*v.shape[:-1],2,3),-2,0)
    a=a/np.linalg.norm(a,axis=-1,keepdims=True)
    b=b-(a*b).sum(-1,keepdims=True)*a
    b=b/np.linalg.norm(b,axis=-1,keepdims=True)
    return np.stack([a,b,np.cross(a,b)],-1)


def geodesic(a,b):
    d=a.swapaxes(-2,-1)@b
    return np.degrees(np.arccos(np.clip((np.trace(d,axis1=-2,axis2=-1)-1)/2,-1.,1.)))


def summary(v):
    x=np.asarray(v)
    return dict(n=int(x.size),p50=float(np.median(x)),p90=float(np.percentile(x,90)),maximum=float(x.max())) if x.size else dict(n=0)


def prepare(root,split):
    import torch
    cache=root.parent
    spec=load(cache/'index.json')['tables']['open-core/'+split]
    ck=torch.load(cache/'open_sweep40_v1/H42/step-20000.pt',weights_only=False,map_location='cpu',mmap=True)
    center=np.array(ck['stats']['action']['center']).reshape(2,13)
    scale=np.array(ck['stats']['action']['scale']).reshape(2,13)
    day=Path('/audit/sessions')
    out=defaultdict(list)
    native_stats=defaultdict(lambda:defaultdict(list))
    stats=defaultdict(list)
    for key,ids in sorted(spec.items()):
        if not ids: continue
        name=key.replace('/','_');device=key.split('/')[0]
        idx=np.array(sorted(ids))
        with np.load(cache/'numeric'/(name+'.npz')) as z:
            r=z['state'].astype('d');grid=z['grid'];vid=z['refs']
            where=np.searchsorted(z['anchor'],idx)
            assert np.array_equal(z['anchor'][where],idx)
            gt=z['action'][where].reshape(-1,16,2,13).astype('d');hist=z['hist'][where].astype('d')
        raw=json.loads(gzip.decompress((day/key/'grid.json.gz').read_bytes()))
        native=json.loads(gzip.decompress((root/'native'/(name+'.json.gz')).read_bytes()))
        nt=np.array([v[0] for v in native]);locked=np.array([v[1] for v in native],dtype=bool)
        ntidx=np.searchsorted(nt,grid[idx],side='right')-1
        assert np.all(ntidx>=0) and locked[ntidx].all()
        nextindex=np.searchsorted(nt,grid[idx+1],side='right')-1
        assert locked[nextindex].all()
        for t,k in zip(np.r_[idx,idx+1],np.r_[ntidx,nextindex]):
            hand=raw[t]['hands'][1];n=native[k]
            np.testing.assert_allclose(hand['p'],n[2:5],rtol=0,atol=1e-7)
            np.testing.assert_allclose(hand['r'],n[5],rtol=0,atol=1e-7)
        ns=native_stats[device]
        ns['native_interval_ms'].extend(np.diff(nt)[locked[1:]&locked[:-1]]/1e6)
        fwd=idx[:,None]+np.arange(1,17)
        assert ((grid[fwd]-grid[idx,None])==np.arange(1,17)*100000000).all()
        state=r[:,:22].reshape(-1,2,11);pos=state[...,:3];rot=mat(state[...,3:9])
        fut_pos=pos[idx,None]+(rot[idx,None]@gt[...,:3,None])[...,0]
        fut_rot=rot[idx,None]@mat(gt[...,3:9])
        stats['roundtrip_mm'].extend(np.linalg.norm(fut_pos-pos[fwd],axis=-1).ravel()*1000)
        stats['roundtrip_deg'].extend(geodesic(fut_rot,rot[fwd]).ravel())
        # Reproduce the H normalizer, including per-anchor angular and force deltas.
        phys=gt.copy()
        phys[...,9:11]-=state[idx,None,:,9:11]
        phys[...,11:]-=hist[:,:,-1].reshape(-1,1,2,2)
        norm=(phys-center)/scale
        decoded=np.clip(norm,-1,1)*scale+center
        stats['first_right_clip_mm'].extend(np.linalg.norm(decoded[:,0,1,:3]-gt[:,0,1,:3],axis=1)*1000)
        stats['first_right_clip_deg'].extend(geodesic(mat(decoded[:,0,1,3:9]),mat(gt[:,0,1,3:9])))
        prior_t=(rot[idx,1].swapaxes(1,2)@(pos[idx,1]-pos[idx-1,1])[...,None])[...,0]
        prior_rot=rot[idx-1,1].swapaxes(1,2)@rot[idx,1]
        prior_q=state[idx,1,9:11]-state[idx-1,1,9:11]
        prior_force=hist[:,2:,-1]-np.array([raw[t-1]['hands'][1]['f'] for t in idx])
        cv=np.c_[np.linalg.norm(prior_t-gt[:,0,1,:3],axis=-1)*1000,
                 geodesic(prior_rot,mat(gt[:,0,1,3:9])),
                 np.abs(state[idx,1,9:11]+prior_q-gt[:,0,1,9:11]),
                 np.abs(hist[:,2:,-1]+prior_force-gt[:,0,1,11:])]
        theta=Rotation.from_matrix(prior_rot).as_rotvec()
        next_theta=Rotation.from_matrix(mat(gt[:,0,1,3:9])).as_rotvec()
        prevmm=np.linalg.norm(prior_t,axis=1)*1000;nextmm=np.linalg.norm(gt[:,0,1,:3],axis=1)*1000
        prevdeg=np.degrees(np.linalg.norm(theta,axis=1));nextdeg=np.degrees(np.linalg.norm(next_theta,axis=1))
        valid=np.array([t>=3 and all(raw[j]['ok'] and raw[j]['segment']==raw[t]['segment'] and
                         grid[t]-grid[j]==(t-j)*100000000 for j in range(t-3,t+1)) for t in idx])
        stop=((prevmm>=2)|(prevdeg>=.5))&(nextmm<=1)&(nextdeg<=.25)
        reverse=((prevmm>=2)&(nextmm>=2)&((prior_t*gt[:,0,1,:3]).sum(1)<0))|((prevdeg>=.5)&(nextdeg>=.5)&((theta*next_theta).sum(1)<0))
        skew=(grid[idx]-nt[ntidx])/1e6
        gap=(nt[nextindex]-nt[ntidx])/1e6
        rage=(grid[idx]-vid[idx,1])/1e6
        assert (skew>=0).all() and (rage>=0).all()
        ns['anchor_pose_age_ms'].extend(skew);ns['actual_target_interval_ms'].extend(gap)
        ns['right_image_age_ms'].extend(rage)
        core=set(idx)
        for t in range(2,len(grid)-3):
            # Near-static proxy from endpoint displacement over 0.5s and measured joint excursion.
            # Evaluate the interior 0.1 s increment; it is not used to define the selection.
            if t<2 or not all(raw[j]['ok'] and raw[j]['segment']==raw[t]['segment'] for j in range(t-2,t+4)): continue
            a,b=t-2,t+3
            if (np.linalg.norm(pos[a,1]-pos[b,1])>.002 or geodesic(rot[a,1],rot[b,1])>.5
                    or np.ptp(state[a:b+1,1,9:11],axis=0).max()>1): continue
            dm=np.linalg.norm(pos[t+1,1]-pos[t,1])*1000
            da=geodesic(rot[t+1,1],rot[t,1])
            ns['near_static_session_mm'].append(dm);ns['near_static_session_deg'].append(da)
            if t in core:
                ns['near_static_interior_mm'].append(dm);ns['near_static_interior_deg'].append(da)
        for field,value in dict(record=np.repeat(name,len(idx)),anchor_ns=grid[idx],grid_index=idx,history_complete=valid,
                  cv=cv,stop=stop,reverse=reverse,age_ms=rage,pose_age_ms=skew,target_interval_ms=gap).items():
            out[field].append(value)
    with (root/f'{split}-metadata.npz').open('wb') as f:
        np.savez_compressed(f,**{k:np.concatenate(v) for k,v in out.items()})
    save(root/f'{split}-audit.json',dict(stats={k:summary(v) for k,v in stats.items()},
              by_device={d:{k:summary(v) for k,v in ns.items()} for d,ns in native_stats.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('split')
    args=p.parse_args();prepare(args.root.resolve(),args.split)
