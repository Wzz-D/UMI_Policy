"""Train, validate or sample a task-specific R55 Diffusion Policy."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

# Preserve the direct CLI used by the published model cards.
if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

from wzz_dp.data import CACHE, RELEASE, SCHEMA, TASKS, Dataset
from wzz_dp.action_targets import MODES, fit_targets
from wzz_dp.policy import UPSTREAM, WEIGHTS, WEIGHT_SHA, Policy

from wzz_dp.paths import RUNS as ROOT


def atomic_save(value, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        name = f.name
    try:
        torch.save(value, name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def to_device(batch, device):
    return {k:v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k,v in batch.items()}


def rng_state():
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
                python=random.getstate(), numpy=np.random.get_state())


def restore(state):
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state_all(state['cuda'])
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])


def optimizer(policy, vision_lr=1e-5, policy_lr=2e-4):
    vision = list(policy.vision.parameters())
    ids = {id(p) for p in vision}
    rest = [p for p in policy.parameters() if p.requires_grad and id(p) not in ids]
    opt = torch.optim.AdamW([dict(params=vision,lr=vision_lr),dict(params=rest,lr=policy_lr)],
                            betas=(.95,.999), weight_decay=1e-6, foreach=True)
    params = [id(p) for group in opt.param_groups for p in group['params']]
    assert len(params) == len(set(params)) == sum(p.requires_grad for p in policy.parameters())
    return opt


def fp(batch, policy, ema, loss, opt):
    # Independent processes compare every learned parameter, including the moving averages.
    digests = []
    for model in (policy, ema):
        h = hashlib.sha256()
        for p in model.parameters():
            h.update(p.detach().cpu().contiguous().numpy().view('uint8'))
        digests.append(h.hexdigest())
    return dict(anchors=batch['anchor_ns'].tolist(), loss=loss,
                lr=[g['lr'] for g in opt.param_groups], model_ema_sha256=digests)


def select_batches(length, batch_size, seed, start, stop):
    # Index generation depends only on the update number, even with worker prefetch.
    for n in range(start, stop):
        yield torch.randint(length, (batch_size,), generator=torch.Generator().manual_seed(seed+n)).tolist()


def context(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type=='cuda')


def run_train(a):
    ds = Dataset(a.task, 'train', a.cache, a.release)
    config = dict(task=a.task, steps=a.steps, batch=a.batch, seed=a.seed, data_version=ds.version,
                  schema=SCHEMA, clip_sha256=WEIGHT_SHA, upstream_commit=os.environ.get('UMIFT_COMMIT') or subprocess.check_output(
                      ['git','-c',f'safe.directory={UPSTREAM}','-C',str(UPSTREAM),'rev-parse','HEAD'],
                      text=True).strip())
    if a.windows:
        manifest = json.loads(a.windows.read_text())
        if manifest['data_version'] != ds.version or manifest['task'] != a.task:
            raise ValueError('Window manifest dataset mismatch')
        config['windows_sha256'] = hashlib.sha256(a.windows.read_bytes()).hexdigest()
    if a.prediction_type != 'epsilon':
        config['prediction_type'] = a.prediction_type
    config.update(vision_lr=a.vision_lr,policy_lr=a.policy_lr,joint_loss_weight=a.joint_loss_weight,
                  micro_batch=a.micro_batch)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False,mmap=True) if a.checkpoint else None
    config['action_target'] = a.action_target
    legacy_defaults = dict(vision_lr=1e-5,policy_lr=2e-4,joint_loss_weight=1.,micro_batch=a.batch,action_target='absolute')
    if ck and {**legacy_defaults, **ck['config']} != config:
        raise ValueError('Checkpoint schema, task, data, upstream or schedule differs')
    stats = ck['stats'] if ck else fit_targets(ds,a.action_target)
    if a.windows:
        selected = [ds[row['index']] for row in manifest['windows']]
        for row, sample in zip(manifest['windows'],selected):
            if (sample['record'],int(sample['anchor_ns'])) != (row['record'],row['anchor_ns']):
                raise ValueError('Window manifest anchor mismatch')
        ds = selected
    device = torch.device(a.device)
    policy = Policy(stats, None if ck else a.weights,a.prediction_type,a.action_target).to(device)
    policy.random_crop = not bool(a.windows)
    ema = copy.deepcopy(policy).requires_grad_(False).eval()
    opt = optimizer(policy,a.vision_lr,a.policy_lr)
    warmup = min(1000, max(1, a.steps//10))
    def factor(n):
        if n < warmup:
            return (n+1)/warmup
        progress = (n-warmup)/max(1,a.steps-warmup)
        return .05+.95*(1+math.cos(math.pi*progress))/2
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    start = 0
    if ck:
        policy.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        start = ck['step']
        restore(ck['rng'])
        del ck
    stop = a.stop_after or a.steps
    if a.rolling and a.checkpoint and start >= stop and (a.output/f'step-{stop}.pt').is_file():
        return
    if not start < stop <= a.steps:
        raise ValueError('Require checkpoint step < stop-after <= steps')
    a.output.mkdir(parents=True, exist_ok=True)
    if a.save_initial and start==0:
        atomic_save(dict(ema=ema.state_dict(),stats=stats,config=config,step=0),a.output/'step-0.pt')
    loader = DataLoader(ds, batch_sampler=select_batches(len(ds),a.batch,a.seed,start,stop),
                        num_workers=a.workers, pin_memory=device.type=='cuda',
                        generator=torch.Generator().manual_seed(a.seed))
    ema_params, params = list(ema.parameters()), list(policy.parameters())
    for step, batch in enumerate(loader, start+1):
        opt.zero_grad(set_to_none=True)
        n = len(batch['rgb'])
        loss = raw = 0.
        for i in range(0,n,a.micro_batch):
            part = {k:v[i:i+a.micro_batch] for k,v in batch.items()}
            part = to_device(part,device)
            fraction = len(part['rgb'])/n
            with context(device):
                objective, unweighted = policy.objective(part,joint_weight=a.joint_loss_weight,return_unweighted=True)
            (objective*fraction).backward()
            loss = loss + objective.detach()*fraction
            raw = raw + unweighted*fraction
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, params, max(1e-4, (1+step)**-.75))
        if step == a.fingerprint_step:
            result = fp(batch,policy,ema,loss.item(),opt)
            if a.compare and result != json.loads(a.compare.read_text()):
                raise RuntimeError('Resume fingerprint mismatch')
            (a.output/f'update-{step}.json').write_text(json.dumps(result,indent=2))
        if step == 1 or step % 10 == 0 or step == stop:
            loss_key = 'action_mse' if a.prediction_type=='sample' else 'epsilon_mse'
            print(json.dumps(dict(step=step,**{loss_key:raw.item()},weighted_mse=loss.item(),
                                  lr=sched.get_last_lr())),flush=True)
        if step in a.save_steps or step == a.save_at or step == a.steps or (step == stop and not a.probe):
            inference = dict(ema=ema.state_dict(),stats=stats,config=config,step=step)
            checkpoint = a.output/f'step-{step}.pt'
            if a.rolling:
                atomic_save(inference,checkpoint)
                checkpoint = a.output/'resume.pt'
            atomic_save(dict(**inference,model=policy.state_dict(),optimizer=opt.state_dict(),
                             scheduler=sched.state_dict(),rng=rng_state()),checkpoint)


def rotation(x):
    # Two consecutive columns to an orthonormal matrix for geodesic scoring.
    a, b = x[...,3:6], x[...,6:9]
    a = torch.nn.functional.normalize(a,dim=-1)
    b = torch.nn.functional.normalize(b-(b*a).sum(-1,keepdim=True)*a,dim=-1)
    return torch.stack((a,b,torch.linalg.cross(a,b)),dim=-1)


def errors(pred, target):
    delta = pred-target
    diff = rotation(pred).transpose(-1,-2) @ rotation(target)
    angle = (((diff.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1)).acos().rad2deg()
    return torch.cat([delta[...,:3].norm(dim=-1,keepdim=True)*1000,
                      angle.unsqueeze(-1),delta[...,9:13].abs()],dim=-1)


def hold(batch):
    n = len(batch['rgb'])
    baseline = batch['action'].new_zeros((n,2,13))
    baseline[:,:,3] = baseline[:,:,7] = 1
    baseline[:,:,9:11] = batch['state'][:,-1,:22].reshape(n,2,11)[:,:,9:11]
    baseline[:,:,11:13] = batch['hist'][:,:,-1].reshape(n,2,2)
    return baseline[:,None].expand(-1,16,-1,-1)


def load_observation(path):
    with np.load(path, allow_pickle=False) as z:
        rgb, state, hist = (z[k] for k in ('rgb','state','hist'))
    if rgb.ndim!=5 or rgb.shape[:2]!=(2,2) or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8:
        raise ValueError('rgb must be uint8 [2 times,2 sides,H,W,3]')
    if state.shape!=(2,31) or hist.shape!=(4,32) or not all(np.isfinite(v).all() for v in (state,hist)):
        raise ValueError('Expected finite state[2,31] and hist[4,32]')
    return dict(rgb=rgb.reshape(4,*rgb.shape[2:]),state=state.astype('f'),hist=hist.astype('f'))


def run_eval(a):
    if not a.checkpoint:
        raise ValueError('--checkpoint is required')
    device = torch.device(a.device)
    ck = torch.load(a.checkpoint, map_location='cpu',weights_only=False,mmap=True)
    external = a.mode=='predict' and a.observation is not None
    ds = None if external else Dataset(a.task,'validation',a.cache,a.release)
    if (ck['config']['task'] != a.task or ck['config']['schema'] != SCHEMA or
            (ds is not None and ck['config']['data_version'] != ds.version)):
        raise ValueError('Task or dataset mismatch')
    model = Policy(ck['stats'],prediction_type=ck['config'].get('prediction_type','epsilon'),
                   action_target=ck['config'].get('action_target','absolute')).to(device).eval()
    model.load_state_dict(ck['ema'])
    step = ck['step']
    del ck
    gen = torch.Generator(device=device).manual_seed(a.seed)
    a.output.mkdir(parents=True,exist_ok=True)
    if a.mode == 'predict':
        obs = load_observation(a.observation) if external else ds[a.index]
        sample = to_device(default_collate([obs]),device)
        with context(device):
            pred = model.predict(sample,gen)[0].float().cpu().numpy().reshape(16,2,13)
        report = dict(task=a.task,step=step,schema=SCHEMA,prediction=pred.reshape(16,26).tolist())
        if not external:
            report.update(record=sample['record'][0],anchor_ns=sample['anchor_ns'].item())
        for k,side in enumerate(('left','right')):
            report[side] = {key:pred[:,k,sl].tolist() for key,sl in (
                ('anchor_xyz_m',slice(0,3)),('anchor_rot6_columns',slice(3,9)),
                ('joint_deg',slice(9,11)),('fingertip_adc_counts',slice(11,13)))}
    else:
        totals = torch.zeros((2,2,6),dtype=torch.float64,device=device)
        count = 0
        loader = DataLoader(ds,batch_size=a.batch,num_workers=a.workers,shuffle=False)
        for batch in loader:
            batch = to_device(batch,device)
            with context(device):
                pred = model.predict(batch,gen)
            gt = batch['action'].view(-1,16,2,13).double()
            for idx, value in enumerate((pred.view_as(gt),hold(batch))):
                totals[idx] += errors(value.double(),gt).sum((0,1))
            count += len(gt)
        if count != len(ds) or not torch.isfinite(totals).all():
            raise RuntimeError('Incomplete or non-finite evaluation')
        names = ('position_mm','rotation_deg','q0_mae_deg','q1_mae_deg','adc0_mae_counts','adc1_mae_counts')
        values = (totals/(count*16)).tolist()
        report = dict(task=a.task,step=step,windows=count,horizon=16,seed=a.seed)
        for model_name,scores in zip(('ema','hold'),values):
            report[model_name] = {side:dict(zip(names,v)) for side,v in zip(('left','right'),scores)}
    (a.output/(a.mode+'.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('train','evaluate','predict'))
    p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--release',type=Path,default=RELEASE)
    p.add_argument('--cache',type=Path,default=CACHE)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--weights',type=Path,default=WEIGHTS)
    p.add_argument('--steps',type=int)
    p.add_argument('--batch',type=int)
    p.add_argument('--micro-batch',type=int,help='Training examples per backward pass')
    p.add_argument('--vision-lr',type=float)
    p.add_argument('--policy-lr',type=float)
    p.add_argument('--joint-loss-weight',type=float)
    p.add_argument('--save-initial',action='store_true',help='Also export the initial EMA for validation')
    p.add_argument('--rolling',action='store_true',help='Keep one full resume.pt plus milestone EMA snapshots')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int)
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--observation',type=Path,help='Predict from a raw rgb/state/hist NPZ')
    p.add_argument('--save-at',type=int)
    p.add_argument('--save-steps',type=int,nargs='+',default=[])
    p.add_argument('--windows',type=Path,help='Fixed training-window manifest; use center crops')
    p.add_argument('--prediction-type',choices=('epsilon','sample'))
    p.add_argument('--action-target',choices=MODES)
    p.add_argument('--stop-after',type=int)
    p.add_argument('--fingerprint-step',type=int)
    p.add_argument('--compare',type=Path)
    p.add_argument('--probe',action='store_true',help='Skip the terminal save for a resume comparison probe')
    a = p.parse_args()
    preset_path = Path(__file__).resolve().with_name('tasks.json')
    preset = json.loads(preset_path.read_text())[a.task]
    default_checkpoint = preset.pop('default_checkpoint', None)
    if a.mode in ('predict','evaluate') and a.checkpoint is None and default_checkpoint:
        a.checkpoint = (preset_path.parent / default_checkpoint).resolve()
    defaults = dict(vision_lr=1e-5, policy_lr=2e-4, joint_loss_weight=1., prediction_type='epsilon', action_target='absolute')
    if a.mode == 'train' and a.checkpoint:
        saved = torch.load(a.checkpoint, map_location='cpu', weights_only=False, mmap=True)['config']
        defaults.update(batch=saved['batch'], steps=saved['steps'])
        defaults.update({k:saved[k] for k in (*defaults,'micro_batch') if k in saved})
        if a.seed is None:
            a.seed = saved['seed']
    else:
        if a.steps is None and a.stop_after is None:
            a.stop_after = preset.get('stop_after')
        defaults.update({k:v for k,v in preset.items() if k!='stop_after'})
    for key,value in defaults.items():
        if getattr(a,key) is None:
            setattr(a,key,value)
    if a.seed is None:
        a.seed = 42
    a.micro_batch = a.batch if a.micro_batch is None else a.micro_batch
    if not 0 < a.micro_batch <= a.batch or not all(math.isfinite(v) and v>0 for v in
                                                  (a.vision_lr,a.policy_lr,a.joint_loss_weight)):
        p.error('Require 0 < micro-batch <= batch, and finite positive learning rates and joint weight')
    if a.observation is not None and a.mode != 'predict':
        p.error('--observation is only valid for predict')
    if min(a.steps,a.batch)<=0 or a.workers<0:
        p.error('steps/batch must be positive and workers must be nonnegative')
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(2)
    if a.mode == 'train':
        run_train(a)
    else:
        run_eval(a)


if __name__ == '__main__':
    main()
