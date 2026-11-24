"""Check horizon weighting, inherited training state, and actual post-phase minibatch anchors."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from stability_eval import window
from sweep40_spec import CONFIGS, save
from wzz_dp.newton import NewtonDataset, SCHEMA_N
from wzz_dp.policy import action_mse
from wzz_dp.run import select_batches


def validate(root):
    x=torch.linspace(-2,3,3*16*26).reshape(3,16,26).requires_grad_()
    target=torch.zeros_like(x)
    orig,raw=action_mse(x,target,1.,'equal',1.)
    torch.testing.assert_close(orig,F.mse_loss(x,target),rtol=0,atol=0)
    h,r=action_mse(x,target,1.,'equal',3.)
    weights=x.new_tensor([3]*4+[1]*12)[None,:,None]
    expected=(x.square()*weights).sum()/(3*24*26)
    torch.testing.assert_close(h,expected)
    torch.testing.assert_close(r,raw,rtol=0,atol=0)
    torch.testing.assert_close(torch.autograd.grad(h,x)[0],2*x*weights/(3*24*26))
    base=Path('/runs/open_stability_v1')
    parents={'A':(Path('/runs/open-core'),30000),'B':(base/'medium-42',12000),
             'C':(base/'low-42',12000),'D':(base/'phases/approach_or_grasp',5200)}
    records={}
    for key,(p,step) in parents.items():
        ck=torch.load(p/'resume.pt',map_location='cpu',mmap=True,weights_only=False)
        c=ck['config']
        assert {'rng','model','ema','scheduler','optimizer'}<=ck.keys()
        assert (ck['step'],c['steps'],c['seed'],c['batch'],c['policy_lr'],c['vision_lr'])==(
            step,40000,42,12,CONFIGS[key].lr,1e-5)
        assert c['schema']==SCHEMA_N and c['task']=='cap_open_newton' and c['variant']=='core'
        assert c['prediction_type']=='sample' and c['action_target']=='joint_force_delta'
        assert c['joint_loss_weight']==1 and not c.get('current_force') and c.get('hand_loss','equal')=='equal'
        records[key]=dict(path=str(p/'resume.pt'),step=step,data_version=c['data_version'])
        if key=='D':
            manifest=base/'phases/phase_windows.csv.gz'
            assert c['phase_probe']['manifest_sha256']==hashlib.sha256(manifest.read_bytes()).hexdigest()
    save(root/'parents.json',records)


def batch_check(root,seed):
    ds=NewtonDataset('cap_open_newton','core','train',Path('/runs'))
    assert len(ds)==27426
    indices=next(select_batches(len(ds),12,seed,5200,5201))
    expected=[window(ds,i)[2] for i in indices]
    fp=json.loads((root/f'D{seed}'/'update-5201.json').read_text())
    assert expected==fp['anchors']
    ck=torch.load(root/f'D{seed}'/'resume.pt',map_location='cpu',weights_only=False,mmap=True)
    assert ck['step']==5201 and ck['config']['completed_phase_probe']['phase']=='approach_or_grasp'
    save(root/f'D{seed}'/'core_batch_check.json',dict(step=5201,seed=seed,indices=indices,anchors=expected))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('--core-batch',type=int)
    a=p.parse_args()
    if a.core_batch:batch_check(a.root,a.core_batch)
    else:validate(a.root)
