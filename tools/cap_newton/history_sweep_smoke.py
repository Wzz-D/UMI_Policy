"""Build a real observation and verify the normal predict input against the training adapter."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from wzz_dp.history_sweep import PairedDraws, attach, batches, ema_weight, lr_factor
from wzz_dp.newton import NewtonDataset


def check_stream(index):
    cover=json.loads(index.with_name('history_sweep_coverage.json').read_bytes())
    n=cover['splits']['open-core/train']['complete']
    digests={}
    for b in (12,64,128,192):
        dist=np.concatenate(list(batches(n,b,42,0,240000//b))).astype('<i8')
        sha=hashlib.sha256(dist.tobytes()).hexdigest()
        cut=1000
        np.testing.assert_array_equal(dist[cut*b:],np.concatenate(list(batches(n,b,42,cut,240000//b))))
        retained=sum(math.log1p(-ema_weight(k,b)) for k in range(1,48000//b+1))
        digests[b]=dict(sha=sha,log_retention_48k=retained,lr_48k=lr_factor(48000//b,b))
    assert len({v['sha'] for v in digests.values()})==1
    np.testing.assert_allclose([v['log_retention_48k'] for v in digests.values()],digests[12]['log_retention_48k'])
    assert len({v['lr_48k'] for v in digests.values()})==1
    index.with_name('stream_acceptance.json').write_text(json.dumps(digests,indent=2))
    ds=NewtonDataset('cap_open_newton','core','train',Path('/runs'))
    indices=attach(ds,index,(1,0))
    stationary=np.concatenate([r['stationary'] for r in ds.records])[indices]
    paired={}
    for seed in (42,73):
        parent=PairedDraws(indices,stationary,seed,240000,False)
        filtered=PairedDraws(indices,stationary,seed,240000,True)
        change=parent.selected!=filtered.selected
        np.testing.assert_array_equal(change,stationary[parent.selected])
        assert not stationary[filtered.selected].any()
        for batch in (12,64,128,192):
            resumed=np.concatenate(list(filtered.batches(batch,1000,240000//batch)))
            np.testing.assert_array_equal(resumed,filtered.selected[1000*batch:])
        paired[seed]={'original':parent.audit(240000),'filtered':filtered.audit(240000)}
        assert paired[seed]['original']['shared_nonstatic_draws_sha256']==paired[seed]['filtered']['shared_nonstatic_draws_sha256']
    assert paired[42]['original']['control_draws_sha256']==digests[12]['sha']
    assert paired[42]['original']['control_draws_sha256']!=paired[73]['original']['control_draws_sha256']
    index.with_name('paired_stream_acceptance.json').write_text(json.dumps(paired,indent=2))
    print(digests)


def check(index, ckpt, output):
    cfg=torch.load(ckpt,map_location='cpu',weights_only=False,mmap=True)['config']
    ds=NewtonDataset('cap_open_newton','core','validation',Path('/runs'))
    lags=tuple(cfg['obs_lags'])
    attach(ds,index,lags,right_first=cfg.get('right_first'))
    pos=next(i for i,ok in enumerate(ds.records[0]['history_complete']) if ok)
    rec=ds.records[0];anchor=int(rec['anchor'][pos])
    s=ds[pos]
    valid=rec['grid'][anchor]-rec['grid'][anchor-np.array(lags)]
    np.testing.assert_array_equal(valid,np.array(lags)*100_000_000)
    np.testing.assert_array_equal(s['state'],rec['state'][anchor-np.array(lags)])
    obs=dict(rgb=s['rgb'].reshape(len(lags),2,*s['rgb'].shape[1:]),state=s['state'],
             tactile_N=s['hist'],obs_lags=np.array(lags,dtype='i8'))
    if cfg.get('right_first')=='motion':
        obs['right_pose_history']=rec['state'][anchor-3:anchor+1,11:20]
    assert obs['tactile_N'].shape==(4,32) and np.isfinite(obs['tactile_N']).all()
    np.savez_compressed(output,**obs)
    print('Window',ds.names[0],int(rec['grid'][anchor]),'lags',lags,'RGB',obs['rgb'].shape)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-stream',action='store_true');p.add_argument('index',type=Path)
    for name in ('checkpoint','output'):p.add_argument(name,type=Path,nargs='?')
    a=p.parse_args()
    if a.check_stream:check_stream(a.index)
    else:check(a.index,a.checkpoint,a.output)
