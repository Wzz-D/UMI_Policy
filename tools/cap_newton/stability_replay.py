"""Replay the 5k checkpoint and attribute the observed spike without updating source runs."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from wzz_dp import run
from wzz_dp.action_targets import transform
from wzz_dp.policy import Policy


def replay(folder, out):
    start=5000
    wanted={5130,5150,5158,5159,5160,5161}
    out.mkdir(parents=True,exist_ok=True)
    entries=[]
    objective=Policy.objective
    clip=torch.nn.utils.clip_grad_norm_
    step=start
    current=None

    def record_objective(model,batch,*args,**kwargs):
        nonlocal step,current
        assert len(batch['rgb'])==12
        step+=1
        if step not in wanted:
            current=None
            return objective(model,batch,*args,**kwargs)
        capture={}
        def forward(module,inputs,output):
            capture['time']=inputs[1].detach().cpu().tolist()
            capture['estimate']=output.detach().float()
        hook=model.unet.register_forward_hook(forward)
        try:
            result=objective(model,batch,*args,**kwargs)
        finally:
            hook.remove()
        with torch.no_grad():
            target=model.norm.encode('action',transform(batch['action'],batch,model.action_target))
            err=(capture['estimate']-target).square()
            row=dict(step=step, record=batch['record'], anchor_ns=batch['anchor_ns'].tolist(),
                     diffusion_time=capture['time'], sample_mse=err.mean((1,2)).tolist(),
                     loss=result[0].item())
        current=(model,row)
        return result

    def record_clip(parameters,*args,**kwargs):
        if current:
            model,row=current
            groups={}
            for name,p in model.named_parameters():
                if p.grad is None:continue
                key=name.split('.')[0]
                groups.setdefault(key,[]).append(p.grad.detach().norm())
            row['gradient_by_module']={k:torch.stack(v).norm().item() for k,v in groups.items()}
        norm=clip(parameters,*args,**kwargs)
        if current:
            row['gradient_before_clip']=norm.item()
            entries.append(row)
        return norm

    argv=['run','train','--cache','/runs','--task','cap_open_newton','--variant','core',
          '--output',str(out),'--checkpoint',str(folder/'resume-5000.pt'),
          '--stop-after','5161','--probe','--stability-log']
    with patch.object(sys,'argv',argv),patch.object(Policy,'objective',record_objective),patch.object(torch.nn.utils,'clip_grad_norm_',record_clip):
        run.main()
    originals={r['step']:r for line in (folder/'train.log').read_text().splitlines()
               if line.startswith('{"step"') for r in [json.loads(line)]}
    assert {r['step'] for r in entries}==wanted
    for row in entries:
        ref=originals[row['step']]
        assert abs(ref['weighted_mse']-row['loss'])<1e-7
        assert abs(ref['grad_norm_preclip']-row['gradient_before_clip'])<1e-5
    temp=out/'trace.tmp'
    temp.write_text(json.dumps(entries,allow_nan=False))
    temp.replace(out/'trace.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args()
    replay(args.folder,args.out)

