"""Paired DDIM sampling, per-session physical errors, and replay data."""
import argparse
import json
from pathlib import Path

from wzz_dp.run import SCHEMA, Dataset, Policy, context, errors, hold, to_device
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

METRICS = ['position_mm','rotation_deg','joint0_deg','joint1_deg','finger0_counts','finger1_counts']
HORIZONS = {'mean_16':None,'0.1s':0,'0.8s':7,'1.6s':15}


def sample(model, dataset, indices, seeds, shuffle=None):
    device = torch.device('cuda')
    loader = DataLoader(Subset(dataset,indices),batch_size=32,num_workers=2)
    other = None
    if shuffle is not None:
        other = iter(DataLoader(Subset(dataset,indices[shuffle]),batch_size=32,num_workers=2))
    output = {k:[] for k in ('target','hold','prediction','record','anchor_ns')}
    if other is not None:
        output['shuffled'] = []
    generators = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    for batch in loader:
        b = to_device(batch,device)
        wrong = None if other is None else to_device(next(other),device)
        pred, shuffled = [], []
        with torch.inference_mode(), context(device):
            for gen in generators:
                state = gen.get_state()
                pred.append(model.predict(b,gen).cpu().numpy())
                if wrong is not None:
                    copy_gen = torch.Generator(device=device).set_state(state)
                    shuffled.append(model.predict(wrong,copy_gen).cpu().numpy())
        output['prediction'].append(np.stack(pred,axis=1))
        if wrong is not None:
            output['shuffled'].append(np.stack(shuffled,axis=1))
        output['target'].append(batch['action'].numpy())
        output['hold'].append(hold(b).reshape(-1,16,26).cpu().numpy())
        output['record'].append(np.array(batch['record']))
        output['anchor_ns'].append(batch['anchor_ns'].numpy())
    return {k:np.concatenate(v) for k,v in output.items()}


def error_arrays(arrays):
    gt = torch.from_numpy(arrays['target']).double().reshape(-1,1,16,2,13)
    result = {}
    for name in ('hold','prediction','shuffled'):
        if name in arrays:
            p = torch.from_numpy(arrays[name]).double().reshape(len(gt),-1,16,2,13)
            e = errors(p,gt.expand_as(p)).numpy()
            if not np.isfinite(e).all():
                raise ValueError(f'Non-finite {name} errors')
            result[name] = e
    return result


def summarize(err, indices):
    summary = {}
    for name,e in err.items():
        # window, sampling seed, future step, hand, metric
        time = e[indices].mean(axis=(0,1))
        summary[name] = {label:{side:dict(zip(METRICS,values.tolist()))
                                 for side,values in zip(('left','right'),time.mean(0) if h is None else time[h])}
                         for label,h in HORIZONS.items()}
    return summary


def pose_means(err, idx, name):
    return err[name][idx,...,:2].mean(axis=(0,1,2,3))


def evaluate(a):
    ck = torch.load(a.checkpoint,weights_only=False,map_location='cpu',mmap=True)
    cfg = ck['config']
    dataset = Dataset(cfg['task'],'train' if a.windows else 'validation')
    if cfg['schema']!=SCHEMA or cfg['data_version']!=dataset.version or cfg['task']!=dataset.task:
        raise ValueError('Incompatible checkpoint')
    model = Policy(ck['stats'],prediction_type=cfg.get('prediction_type','epsilon'),
                   action_target=cfg.get('action_target','absolute')).cuda().eval()
    model.load_state_dict(ck[a.weights])
    step = ck['step']
    del ck
    idx = np.arange(len(dataset))
    shuffle = None
    if a.windows:
        manifest = json.loads(a.windows.read_text())
        if dataset.version != manifest['data_version'] or manifest.get('task',dataset.task)!=dataset.task:
            raise ValueError('Stale manifest')
        idx = np.array([w['index'] for w in manifest['windows']])
        order = np.random.default_rng(73).permutation(len(idx))
        shuffle = np.empty_like(order)
        shuffle[order] = np.roll(order,1)
    seeds = a.seeds if a.seeds is not None else ([17,43,97] if a.windows else [42])
    data = sample(model,dataset,idx,seeds,shuffle)
    if a.windows and data['anchor_ns'].tolist()!=[w['anchor_ns'] for w in manifest['windows']]:
        raise ValueError('Sample identity mismatch')
    err = error_arrays(data)
    allrows = np.arange(len(idx))
    report = dict(task=dataset.task,step=step, weights=a.weights,prediction_type=cfg.get('prediction_type','epsilon'),
                  seeds=seeds,n=len(idx),all=summarize(err,allrows),
                  sessions={})
    scores = []
    for record in np.unique(data['record']):
        rows = data['record']==record
        report['sessions'][str(record)] = dict(n=int(rows.sum()),errors=summarize(err,rows))
        scores.append((pose_means(err,rows,'prediction')/pose_means(err,rows,'hold')).tolist())
    report['session_equal_score'] = float(np.mean(scores))
    if shuffle is not None:
        h = pose_means(err,allrows,'hold')
        p = pose_means(err,allrows,'prediction')
        s = pose_means(err,allrows,'shuffled')
        report['gate'] = dict(passed=bool(np.all(p<=0.5*h) and np.all(p<s)),
                              prediction=p.tolist(),hold=h.tolist(),shuffled=s.tolist(),
                              ratio=(p/h).tolist())
        report['per_seed_pose'] = {k:v[...,:2].mean(axis=(0,2,3)).tolist() for k,v in err.items()}
    a.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output/'samples.npz',index=idx,**data)
    pending = a.output/'metrics.json.pending'
    pending.write_text(json.dumps(report,indent=2))
    pending.replace(a.output/'metrics.json')
    print(step,a.weights,report.get('gate'),report['session_equal_score'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--windows',type=Path)
    p.add_argument('--weights',choices=('ema','model'),default='ema')
    p.add_argument('--seeds',type=int,nargs='+',help='Paired DDIM noise seeds')
    args=p.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    evaluate(args)
