"""Check physical labels, training-only bounds and paired historical control."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.utils.data import default_collate
from wzz_dp.data import Dataset
from wzz_dp.action_targets import CHANNELS, COMBINED, MODES, components, fit_targets, transform
from wzz_dp.policy import Normalizer
from wzz_dp.experiments.sweep.sweep_score import ROOT, FINAL_SEEDS, checked_score, write


def verify(mode,out):
    train=Dataset('pick_and_place','train')
    val=Dataset('pick_and_place','validation')
    assert len(train)==14045 and len(val)==2749
    cfg=torch.load(ROOT/'best.pt',map_location='cpu',mmap=True,weights_only=False)
    old=cfg['stats']
    assert cfg['config']['data_version']==train.version and cfg['step']==30000
    stats=fit_targets(train,mode)
    parts=components(mode)
    cols=[i for part in parts for i in CHANNELS[part]]
    for field in old:
        for key in ('center','scale'):
            mask=[i for i in range(len(old[field][key])) if field!='action' or i not in cols]
            np.testing.assert_array_equal(np.array(old[field][key])[mask],np.array(stats[field][key])[mask])
    if mode==COMBINED:
        for part in parts:
            reference=fit_targets(train,part)
            for key in ('center','scale'):
                idx=CHANNELS[part]
                np.testing.assert_array_equal(np.array(stats['action'][key])[idx],np.array(reference['action'][key])[idx])
    norm=Normalizer(stats)
    for ds in (train,val):
        samples=[ds[i] for i in np.linspace(0,len(ds)-1,16,dtype=int)]
        b=default_collate(samples)
        y=b['action']
        target=transform(y,b,mode)
        zero=transform(torch.zeros_like(y),b,mode,decode=True)
        for part in parts:
            idx=CHANNELS[part]
            anchors=(b['state'][:,-1,:22].reshape(-1,2,11)[:,:,9:11] if part=='joint_delta' else
                     b['hist'][:,:,-1].reshape(-1,2,2)).reshape(-1,1,4)
            torch.testing.assert_close(target[...,idx],y[...,idx]-anchors)
            torch.testing.assert_close(zero[...,idx],anchors.expand(-1,16,-1))
        untouched=[i for i in range(y.shape[-1]) if i not in cols]
        torch.testing.assert_close(target[...,untouched],y[...,untouched],atol=0,rtol=0)
        restored=transform(norm.decode(norm.encode('action',target)),b,mode,decode=True)
        torch.testing.assert_close(restored,y,atol=3e-4,rtol=1e-5)
    s=samples[0]
    np.savez(out/'obs.npz',rgb=s['rgb'].reshape(2,2,*s['rgb'].shape[1:]),state=s['state'],hist=s['hist'])
    scores=[checked_score(ROOT/'runs/b12-lr4-q1'/f'seed-{seed}/final-30000/metrics.json',
                          30000,FINAL_SEEDS)['total'] for seed in (42,73,101)]
    assert round(scores[0],4)==1.1204 and round(mean(scores),4)==1.1291
    write(out/'verified.json',dict(mode=mode,training=len(train),validation=len(val),champion=scores,stats=stats))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--mode',required=True,choices=MODES)
    args.add_argument('--output',type=Path,required=True)
    a=args.parse_args()
    verify(a.mode,a.output)

