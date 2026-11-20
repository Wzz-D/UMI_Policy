"""Real-data alignment and fixed-noise overfit acceptance checks."""
import argparse
import bisect
import functools
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import zipfile
from torch.utils.data import default_collate

from wzz_dp.data import AUDIT, CACHE, RELEASE, SIDES, TASKS, Dataset, fit, read
from wzz_dp.policy import Policy, WEIGHTS
from wzz_dp.run import ROOT, context, optimizer, to_device


@functools.lru_cache(2)
def raw_values(cid):
    with gzip.open(AUDIT/cid/'signals.json.gz', 'rt') as f:
        raw = json.load(f)
    return {s:{r['log_time_ns']:r['data'] for r in raw['/'+s+'/sensors']} for s in SIDES}


def check_history(doc, d, sample, anchor):
    ids = sorted(doc['hashes'])
    for k, side in enumerate(SIDES):
        f = anchor['sides'][k]
        # Source camera and sensor can straddle a chunk seam in either direction.
        n = ids.index(f['image'][0])
        rows = {}
        for cid in ids[max(0,n-1):n+2]:
            rows.update(raw_values(cid)[side])
        times = sorted(rows)
        end = bisect.bisect_right(times, anchor['t'])
        past = times[end-32:end]
        assert len(past)==32 and past[-1]==f['times'][1]
        expected = np.array([rows[t]['loads'] for t in past]).T
        np.testing.assert_array_equal(d['hist'][sample,2*k:2*k+2],expected)


def check_image_index(d):
    frames = d['refs'][np.unique(np.r_[d['anchor']-1,d['anchor']])]
    for cid,digest in enumerate(d['hashes']):
        required = {f'{side}/{v}' for k,side in enumerate(SIDES)
                    for v in np.unique(frames[:,k,1][frames[:,k,0]==cid])}
        if required:
            with zipfile.ZipFile(CACHE/'rgb-v1'/(digest+'.zip')) as z:
                if not required.issubset(z.NameToInfo):
                    raise ValueError(f'Missing RGB entries in {digest}')


def alignment():
    result = {}
    rows = read(RELEASE/'data/index.json')
    for task in TASKS:
        result[task] = {}
        for split in ('train','validation'):
            ds = Dataset(task,split)
            sample = ds[0]
            assert sample['rgb'].shape[0] == 4 and sample['rgb'].dtype == np.uint8
            assert sample['state'].shape == (2,31) and sample['hist'].shape == (4,32)
            for record,d in zip(ds.names,ds.records):
                if not len(d['anchor']):
                    continue
                j = len(d['anchor'])//2
                i = d['anchor'][j]
                doc = read(RELEASE/'data'/(record+'.json'))
                base = doc['frames'][i]
                check_history(doc,d,j,base)
                check_image_index(d)
                for k,side in enumerate(SIDES):
                    origin = base['sides'][k]
                    inverse = Rotation.from_quat(origin['r']).inv()
                    np.testing.assert_array_equal(d['hist'][j,2*k:2*k+2,-1],origin['adc'])
                    for offset in range(1,17):
                        f = doc['frames'][i+offset]['sides'][k]
                        xyz = inverse.apply(np.array(f['p'])-origin['p'])
                        mat = (inverse*Rotation.from_quat(f['r'])).as_matrix()
                        expect = [*xyz,*mat[:,:2].T.flatten(),*f['q'],*f['adc']]
                        np.testing.assert_allclose(d['action'][j,offset-1,k*13:k*13+13],
                                                   expect,rtol=1e-6,atol=1e-6)
                        # At chunk seams the most recent sensor and camera may be in different files.
                        t = f['times'][1]
                        if offset in (1,16):
                            cid = f['image'][0]
                            raw = raw_values(cid)[side].get(t)
                            if raw is None:
                                raw = next(v for other in doc['hashes'] if other != cid
                                           for v in [raw_values(other)[side].get(t)] if v is not None)
                            np.testing.assert_allclose(expect[-4:],raw['encodersDeg']+raw['loads'])
            before = sum(r['approved_windows'] for r in rows if r['task']==task and r['split']==split)
            result[task][split] = dict(release=before,retained=len(ds),records=len(ds.names))
    return result


def overfit():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    device = torch.device('cuda')
    ds = Dataset('pick_and_place','train')
    b = to_device(default_collate([ds[i] for i in (0,len(ds)//2)]),device)
    model = Policy(fit(ds),WEIGHTS).to(device).eval()
    opt = optimizer(model)
    noise = torch.randn_like(b['action'])
    time = torch.tensor([15,35],device=device)
    losses = []
    with torch.no_grad():
        base = model.tactile(b['hist'])
        effects = []
        for index in [0,-1]:
            perturbed = b['hist'].clone()
            perturbed[:,:,index] += model.norm.hist_scale
            effects.append((model.tactile(perturbed)-base).abs().amax(dim=(0,2)).tolist())
        assert np.min(effects)>0
        torch.testing.assert_close(model.norm.decode(model.norm.encode('action',b['action'])),
                                   b['action'],atol=5e-4,rtol=1e-5)
    for n in range(21):
        opt.zero_grad(set_to_none=True)
        with context(device):
            loss = model.objective(b,noise,time)
        losses.append(loss.item())
        if n == 20:
            break
        loss.backward()
        if n == 0:
            grads = {k:sum(p.grad.detach().float().norm().item() for p in module.parameters()
                           if p.grad is not None) for k,module in (
                               ('vision',model.vision),('force',model.force),('fusion',model.fusion),
                               ('unet',model.unet))}
            assert all(np.isfinite(v) and v>0 for v in grads.values())
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    if losses[-1] >= losses[0]*.8:
        raise AssertionError(losses)
    return dict(epsilon_mse=losses,branch_gradient_norms=grads,adc_first_last_sensitivity=effects)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('check',choices=('alignment','overfit'))
    p.add_argument('--output',type=Path,default=ROOT/'pick_and_place_200')
    a = p.parse_args()
    report = alignment() if a.check=='alignment' else overfit()
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/(a.check+'.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
