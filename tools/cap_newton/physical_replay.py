"""Paired physical predictions with original decoding anchors for the Newton open task."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from wzz_dp.action_targets import transform
from wzz_dp.newton import NewtonDataset, SCHEMA_N
from wzz_dp.policy import Policy
from wzz_dp.run import context, errors, hold, to_device


def replay(checkpoint, output, split, diagnostics, disable_current_force=False, inference_seed=42,
           history_index=None,sweep_index=None):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    device = torch.device('cuda')
    ds = NewtonDataset('cap_open_newton', 'core', split, Path('/runs'))
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    cfg = ck['config']
    sweep_digest = None
    if sweep_index:
        if history_index:raise ValueError('Choose a single history index')
        from wzz_dp.history_sweep import attach
        sweep_digest = hashlib.sha256(sweep_index.read_bytes()).hexdigest()
        if cfg.get('exposure_sweep') and cfg.get('sweep_index_sha256') != sweep_digest:
            raise ValueError('The checkpoint and replay use different observation-history indices')
        attach(ds,sweep_index,cfg.get('obs_lags',(1,0)),right_first=cfg.get('right_first'))
    elif cfg.get('exposure_sweep'):
        raise ValueError('Exposure sweep requires --sweep-index')
    elif history_index:
        from wzz_dp.right_first import attach_history
        attach_history(ds,history_index)
    elif cfg.get('right_first'):
        raise ValueError('Right-first experiment requires reviewed history index')
    schema = SCHEMA_N
    if cfg.get('exposure_sweep'):
        schema = {**SCHEMA_N, 'obs_times_s': [-lag / 10 for lag in cfg['obs_lags']]}
    assert cfg['data_version'] == ds.version and cfg['schema'] == schema
    assert cfg['task'] == 'cap_open_newton' and cfg['action_target'] == 'joint_force_delta'
    timing={'obs_lags':cfg.get('obs_lags',(1,0))} if sweep_index or 'obs_lags' in cfg else {}
    p = Policy(ck['stats'], prediction_type=cfg['prediction_type'], action_target=cfg['action_target'],**timing,
               current_force=cfg.get('current_force',False)).to(device).eval()
    p.load_state_dict(ck['ema'])
    if disable_current_force:
        if p.current_force_proj is None:
            raise ValueError('The checkpoint does not have a direct force path')
        p.current_force_proj = None
    step = ck['step']
    epoch_draws = ck['sampling']['draws'] if cfg.get('epochs') else None
    del ck
    records = np.concatenate([np.repeat(s, len(r['anchor'])) for s, r in zip(ds.names, ds.records)])
    donors = np.roll(np.arange(len(ds)), len(ds)//2)
    assert np.all(records != records[donors])
    other = iter(DataLoader(Subset(ds, donors), batch_size=12, num_workers=2)) if diagnostics else None
    ages, grids = [], []
    for r in ds.records:
        i = r['anchor']
        times = r['grid'][i]
        assert np.all(r['grid'][i+16]-times == 1_600_000_000)
        age = (times[:, None] - r['refs'][i])/1e6
        assert np.all((age >= 0) & (age <= 100))
        ages.append(age)
        grids.append(i)
    result = {}
    def append(key, arr):
        result.setdefault(key, []).append(arr.detach().cpu().numpy())
    gen = torch.Generator(device=device).manual_seed(inference_seed)
    with torch.inference_mode():
        for batch in DataLoader(ds, batch_size=12, num_workers=2):
            b = to_device(batch, device)
            gt = b['action'].reshape(-1,16,2,13)
            with context(device):
                state = gen.get_state()
                pred = p.predict(b, gen)
                curves = {'pred':pred, 'hold':hold(b)}
                if other:
                    donor = to_device(next(other), device)
                    for name,field in [('rgb_swap','rgb'),('force_swap','hist')]:
                        cond = p.condition({**b,field:donor[field]})
                        noise = torch.Generator(device=device).set_state(state)
                        curves[name] = p.sample_condition(b, cond, noise)
            if diagnostics:
                raw = transform(b['action'], b, p.action_target)
                encoded = p.norm.encode('action', raw)
                restored = transform(p.norm.decode(encoded), b, p.action_target, decode=True)
                torch.testing.assert_close(restored, b['action'], rtol=1e-5, atol=2e-5)
                curves['clip'] = transform(p.norm.decode(encoded.clamp(-1,1)), b, p.action_target, decode=True)
            append('gt',gt)
            append('anchor_ns',b['anchor_ns'])
            for key, val in curves.items():
                val = val.reshape_as(gt)
                assert torch.isfinite(val).all()
                append(key,val)
                append(key+'_error',errors(val.double(),gt.double()).float())
    arrays = {k:np.concatenate(v) for k,v in result.items()}
    assert len(arrays['gt']) == {'validation':3266, 'test':3430}[split]
    assert len(set(zip(records,arrays['anchor_ns']))) == len(ds)
    arrays.update(record=records,grid_index=np.concatenate(grids),age_ms=np.concatenate(ages),
                  inference_seed=inference_seed,step=step,train_seed=cfg['seed'])
    if history_index or sweep_index:
        arrays['history_complete']=np.concatenate([r['history_complete'] for r in ds.records])
        assert arrays['history_complete'].shape==(len(ds),)
    if sweep_index:
        # The historical hold comparator is fixed to the original measured anchor,
        # including one validation cold start with no in-episode force packet.
        # Only scoring uses these references. The model saw the padded batch above.
        baseline=arrays['hold'].copy()
        angle_ref=np.concatenate([r['state'][r['anchor'],:22].reshape(-1,2,11)[:,:,9:11] for r in ds.records])
        force_ref=np.concatenate([r['hist'][:,:,-1].reshape(-1,2,2) for r in ds.records])
        baseline[:,:,:,9:11]=angle_ref[:,None]
        baseline[:,:,:,11:13]=force_ref[:,None]
        arrays['cold_force_anchor']=np.concatenate([(r['force_lengths']==0).any(axis=1) for r in ds.records])
        arrays['hold']=baseline
        arrays['hold_error'][...,2:]=np.abs(baseline[...,9:]-arrays['gt'][...,9:])
        arrays.update(obs_lags=np.asarray(cfg.get('obs_lags',(1,0)),dtype=np.int32),
                      training_batch=int(cfg['batch']),right_first=cfg.get('right_first') or 'none',
                      sweep_index_sha256=sweep_digest)
        if epoch_draws is not None:
            arrays.update(training_draws=epoch_draws,train_windows=cfg['train_windows'])
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,**arrays)
    output.with_suffix('.tmp').replace(output)
    print(output, len(ds), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--split',default='validation',choices=['validation','test'])
    parser.add_argument('--diagnostics',action='store_true')
    parser.add_argument('--disable-current-force',action='store_true')
    parser.add_argument('--inference-seed',type=int,default=42)
    parser.add_argument('--history-index',type=Path)
    parser.add_argument('--sweep-index',type=Path,help='Common segment-valid 0.6-second exposure-sweep history index')
    args = parser.parse_args()
    replay(args.checkpoint,args.output,args.split,args.diagnostics,args.disable_current_force,args.inference_seed,
           args.history_index,args.sweep_index)
