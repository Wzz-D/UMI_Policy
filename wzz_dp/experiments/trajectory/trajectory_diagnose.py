"""Probe DDIM reconstruction, physical decoding and conditioning on the fixed 64 anchors."""
import argparse
import json
from pathlib import Path

from wzz_dp.experiments.trajectory.trajectory_eval import Dataset, Policy, errors, to_device
import numpy as np
import torch
from torch.utils.data import default_collate


@torch.inference_mode()
def probe(root):
    ck = torch.load(root/'overfit/step-2000.pt',map_location='cpu',weights_only=False,mmap=True)
    ds = Dataset('pick_and_place','train')
    rows = json.loads((root/'windows.json').read_text())['windows']
    model = Policy(ck['stats']).cuda().eval()
    model.load_state_dict(ck['ema'])
    model.scheduler.set_timesteps(16,device='cuda')
    times = model.scheduler.timesteps
    gen = torch.Generator(device='cuda').manual_seed(17)
    results = []
    for chunk in np.array_split(np.arange(len(rows)),4):
        b = to_device(default_collate([ds[rows[i]['index']] for i in chunk]),torch.device('cuda'))
        action = model.norm.encode('action',b['action'])
        noise = torch.randn(action.shape,device='cuda',generator=gen)
        cond = model.condition(b)
        m = dict(roundtrip_max=(model.norm.decode(action)-b['action']).abs().max().item())
        for t in (0,24,45,49):
            alpha = model.scheduler.alphas_cumprod[t].to('cuda')
            x = alpha.sqrt()*action + (1-alpha).sqrt()*noise
            predicted = model.unet(x,t,global_cond=cond)
            clean = ((x-(1-alpha).sqrt()*predicted)/alpha.sqrt()).clamp(-1,1)
            e = errors(model.norm.decode(clean).reshape(-1,16,2,13).double(),
                       b['action'].reshape(-1,16,2,13).double())
            m[f't{t}_epsilon_mse'] = (predicted-noise).square().mean().item()
            m[f't{t}_clean_position_mm'] = e[...,0].mean().item()
            m[f't{t}_clean_rotation_deg'] = e[...,1].mean().item()
        x = noise.clone()
        for t in times:
            alpha = model.scheduler.alphas_cumprod[t].to('cuda')
            oracle = (x-alpha.sqrt()*action)/(1-alpha).sqrt()
            x = model.scheduler.step(oracle,t,x).prev_sample
        m['oracle_decode_max'] = (model.norm.decode(x)-b['action']).abs().max().item()
        results.append(m)
    out = {k:float((np.max if k.endswith('_max') else np.mean)([m[k] for m in results]))
           for k in results[0]}
    (root/'diagnosis.json').write_text(json.dumps(out,indent=2))
    print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    torch.backends.mha.set_fastpath_enabled(False)
    probe(p.parse_args().root)
