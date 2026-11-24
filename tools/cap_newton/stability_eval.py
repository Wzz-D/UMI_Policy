"""Paired Newton validation with fixed noise, decoding anchors and collection blocks."""
import argparse
import bisect
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from score import WEIGHTS
from stability_spec import FULL
from wzz_dp.newton import NewtonDataset, SCHEMA_N
from wzz_dp.policy import Policy
from wzz_dp.run import context, errors, hold, to_device

WEIGHT = np.array(list(WEIGHTS.values()))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def score(values, horizon='first4'):
    """Input [..., method, time, hand, metric] with hold last; rows are sums or means."""
    hold_values = values[..., -1:, :, :, :]
    def ratio(sl):
        return (values[..., sl, :, :].mean(-3) / hold_values[..., sl, :, :].mean(-3)
                * WEIGHT).sum(-1).mean(-1)
    if horizon == 'original':
        return .25*ratio(slice(1)) + .75*ratio(slice(None))
    return ratio(slice(4))


def window(ds, index):
    record = bisect.bisect_right(ds.ends, index)
    local = index - (ds.ends[record-1] if record else 0)
    data = ds.records[record]
    return [int(index), ds.names[record], int(data['grid'][data['anchor'][local]])]


def make_manifest(ds):
    rng = np.random.default_rng(183)
    ids = rng.choice(len(ds), 480, replace=False)
    rows = [window(ds, i) for i in ids]
    names = np.array([r[1] for r in rows])
    perm = np.arange(len(rows)).reshape(-1,12)
    for batch in perm:
        s = min(range(1,12), key=lambda n: sum(names[batch] == names[np.roll(batch,n)]))
        batch[:] = np.roll(batch,s)
    perm = perm.flatten()
    for i in np.where(names == names[perm])[0]:
        other = next(j for j in range(len(rows)) if names[i]!=names[perm[j]] and names[j]!=names[perm[i]])
        perm[i],perm[other] = perm[other],perm[i]
    assert all(names != names[perm]) and len(set(perm)) == len(rows)
    return dict(version=ds.version, rows=rows, permutation=perm.tolist(), noise_seed=42)


def validate(model, ds, groups, device, manifest=None, modalities=False):
    names = ['correct','shuffled'] if manifest else ['correct']
    if modalities:
        names.extend(['fusion_swapped','proprio_swapped'])
    names.append('hold')
    if manifest:
        ids = [r[0] for r in manifest['rows']]
        assert [window(ds,i) for i in ids] == manifest['rows'] and manifest['version']==ds.version
        data = Subset(ds, ids)
        donors = Subset(ds, [ids[i] for i in manifest['permutation']])
        other = iter(DataLoader(donors,batch_size=12,num_workers=2))
    else:
        data = ds
    blocks, counts = {}, {}
    gen = torch.Generator(device=device).manual_seed(42)
    for batch in DataLoader(data,batch_size=12,num_workers=2):
        b = to_device(batch,device)
        with torch.inference_mode(), context(device):
            cond = model.condition(b)
            contexts = [cond]
            if manifest:
                wrong = to_device(next(other),device)
                assert all(a!=z for a,z in zip(b['record'],wrong['record']))
                donor = model.condition(wrong)
                contexts.append(donor)
                if modalities:
                    width = cond.shape[-1]-b['state'].shape[1]*b['state'].shape[2]
                    contexts.extend([torch.cat((donor[:,:width],cond[:,width:]),1),
                                     torch.cat((cond[:,:width],donor[:,width:]),1)])
            state = gen.get_state()
            preds = [model.sample_condition(b,c,gen if i==0 else
                     torch.Generator(device=device).set_state(state)) for i,c in enumerate(contexts)]
        gt = b['action'].double().reshape(-1,16,2,13)
        err = torch.stack([errors(p.double().reshape_as(gt),gt) for p in [*preds,hold(b)]]).cpu().numpy()
        for i, record in enumerate(b['record']):
            key = groups[record.replace('_','/',1)]
            blocks[key] = blocks.get(key,0)+err[:,i]
            counts[key] = counts.get(key,0)+1
    assert sum(counts.values()) == len(data)
    totals = np.stack(list(blocks.values())).sum(0)
    return dict(methods=names, windows=len(data), counts=counts,
                blocks={k:v.tolist() for k,v in blocks.items()},
                first4=score(totals).tolist(), original=score(totals,'original').tolist())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path); p.add_argument('--cache',type=Path,default=Path('/runs'))
    p.add_argument('--out',type=Path,required=True); p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--steps',type=int,nargs='+',required=True); p.add_argument('--reference',action='store_true')
    p.add_argument('--full',action='store_true',help='Run full validation even outside selection milestones')
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    device=torch.device('cuda')
    ds=NewtonDataset('cap_open_newton','core','validation',a.cache)
    assert len(ds)==3266
    groups=json.loads((a.cache/'split.json').read_text())['groups']
    if not a.manifest.exists():
        save(a.manifest,make_manifest(ds))
    manifest=json.loads(a.manifest.read_text())
    for step in a.steps:
        modes = ['probe'] + (['full'] if a.full or step in FULL else [])
        if all((a.out/f'{m}-{step}.json').exists() for m in modes):
            continue
        ck=torch.load(a.folder/f'step-{step}.pt',map_location='cpu',weights_only=False,mmap=True)
        cfg=ck['config']
        assert cfg['data_version']==ds.version and cfg['schema']==SCHEMA_N and ck['step']==step
        model=Policy(ck['stats'],prediction_type=cfg.get('prediction_type','epsilon'),
                     action_target=cfg['action_target'],current_force=cfg.get('current_force',False)).to(device).eval()
        model.load_state_dict(ck['ema'])
        del ck
        for mode in modes:
            path=a.out/f'{mode}-{step}.json'
            if path.exists():
                continue
            result=validate(model,ds,groups,device,manifest if mode=='probe' else None,
                            modalities=mode=='probe' and step in (5000,5160,10000))
            if a.reference and mode=='full':
                expected={5000:(.9088,.9500),10000:(1.0176,1.0215)}[step]
                np.testing.assert_allclose([result['first4'][0],result['original'][0]],expected,rtol=0,atol=.00015)
            result.update(step=step, seed=cfg['seed'], policy_lr=cfg['policy_lr'], prediction_type=cfg.get('prediction_type','epsilon'))
            save(path,result)
            print(mode,step,result['first4'],result['original'],flush=True)
        del model


if __name__=='__main__':
    main()

