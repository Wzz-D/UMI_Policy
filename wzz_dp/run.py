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
import time

# Preserve the direct CLI used by the published model cards.
if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

from wzz_dp.data import CACHE, RELEASE, SCHEMA, TASKS, Dataset
from wzz_dp.newton import TASKS as NEWTON_TASKS, SCHEMA_N, NewtonDataset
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


def run_train(a, auxiliary=None):
    newton = a.task in NEWTON_TASKS
    ds = NewtonDataset(a.task,a.variant,'train',a.cache) if newton else Dataset(a.task,'train',a.cache,a.release)
    config = dict(task=a.task, steps=a.steps, batch=a.batch, seed=a.seed, data_version=ds.version,
                  schema=SCHEMA_N if newton else SCHEMA, clip_sha256=WEIGHT_SHA, upstream_commit=os.environ.get('UMIFT_COMMIT') or subprocess.check_output(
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
    valid_indices = None
    epochs = getattr(a,'epochs',None)
    epoch_stream = None
    def draws_at(step):
        return epoch_stream.draws_at(step) if epoch_stream else step*a.batch
    if a.exposure_sweep:
        from wzz_dp import history_sweep
        valid_indices=history_sweep.attach(ds,a.sweep_index,a.obs_lags,a.right_first)
        stationary=np.concatenate([r['stationary'] for r in ds.records])[valid_indices]
        if a.exclude_static:
            config['static_sampling']='replace_static_draws_philox_v1'
        config.update(exposure_sweep=True,obs_lags=list(a.obs_lags),exclude_static=a.exclude_static,
                      sweep_index_sha256=hashlib.sha256(a.sweep_index.read_bytes()).hexdigest(),
                      window_stream=history_sweep.stream_mapping(a.seed),
                      train_windows=int((~stationary).sum()) if a.exclude_static else len(valid_indices),
                      schedule_draws=history_sweep.SCHEDULE_DRAWS,
                      warmup_draws=history_sweep.WARMUP_DRAWS,reference_batch=history_sweep.REFERENCE_BATCH)
        config['schema']={**config['schema'],'obs_times_s':[-lag/10 for lag in a.obs_lags]}
        if epochs:
            epoch_stream = history_sweep.EpochWindows(valid_indices,a.batch,a.seed,epochs)
            a.steps = epoch_stream.steps
            config.update(epochs=epochs,steps=a.steps,window_stream=epoch_stream.mapping,
                          schedule_draws=epochs*len(valid_indices),warmup_draws=5*len(valid_indices))
        if a.right_first:
            config['right_first']=a.right_first
        if a.right_first=='pose':
            config['right_pose_coefficient']=a.right_pose_coefficient
    elif a.right_first:
        from wzz_dp.right_first import attach_history
        valid_indices=attach_history(ds,a.history_index)
        config.update(right_first=a.right_first,history_index_sha256=hashlib.sha256(a.history_index.read_bytes()).hexdigest(),
                      train_windows=len(valid_indices))
        if a.right_first=='pose' and ck:
            saved_coefficient=ck['config']['right_pose_coefficient']
            if a.right_pose_coefficient not in (None,saved_coefficient):
                raise ValueError('Resume coefficient differs')
            config['right_pose_coefficient']=a.right_pose_coefficient=saved_coefficient
    config['action_target'] = a.action_target
    if newton:
        config.update(variant=a.variant,force_unit='N')
    legacy_defaults = dict(vision_lr=1e-5,policy_lr=2e-4,joint_loss_weight=1.,micro_batch=a.batch,action_target='absolute')
    if a.hand_loss != 'equal':
        config['hand_loss'] = a.hand_loss
    if a.current_force:
        config['current_force'] = True
    if a.first4_loss_weight != 1.:
        config['first4_loss_weight'] = a.first4_loss_weight
    parent_config = {**legacy_defaults, **ck['config']} if ck else {}
    if a.exposure_sweep and parent_config.get('exposure_sweep') and parent_config['seed']==42:
        parent_config.setdefault('window_stream',history_sweep.stream_mapping(42))
    if a.continue_after_approach:
        phase = parent_config.pop('phase_probe', {})
        if (not ck or ck['step'] != 5200 or phase.get('phase') != 'approach_or_grasp'
                or phase.get('parent_step') != 5000 or phase.get('extra_draws') != 400
                or 'optimizer' not in ck or a.variant != 'core' or a.task != 'cap_open_newton'
                or auxiliary is not None or a.output.resolve() == a.checkpoint.parent.resolve()):
            raise ValueError('Expected a completed 200-update approach probe and a separate core training run')
        parent_config['completed_phase_probe'] = phase
    if 'completed_phase_probe' in parent_config:
        config['completed_phase_probe'] = parent_config['completed_phase_probe']
    if a.fork_current_force:
        if (not ck or ck['step'] != 5000 or 'model' not in ck or 'current_force' in parent_config
                or a.fork_hand_loss or a.hand_loss != 'equal' or a.task != 'cap_open_newton'
                or a.output.resolve() == a.checkpoint.parent.resolve()):
            raise ValueError('Current-force fork requires an original 5k open-task parent and distinct output')
        parent_config['current_force'] = True
    if a.fork_hand_loss:
        if (not ck or ck['step'] != 5000 or 'model' not in ck or 'hand_loss' in parent_config
                or a.hand_loss != 'left04_right16' or a.task != 'cap_open_newton'
                or a.output.resolve() == a.checkpoint.parent.resolve()):
            raise ValueError('A hand-loss fork requires a distinct output and the original open-task 5k resume point')
        parent_config['hand_loss'] = a.hand_loss
    if ck and parent_config != config:
        raise ValueError('Checkpoint schema, task, data, upstream or schedule differs')
    if auxiliary is not None:
        if not ck or ck['step']!=5000 or a.batch!=a.micro_batch:
            raise ValueError('Phase probe requires a full 5k parent and an unsplit batch')
        config['phase_probe']=auxiliary.config
    stats = ck['stats'] if ck else fit_targets(ds,a.action_target)
    if a.right_first=='motion' and not ck:
        from wzz_dp.right_first import motion_stats
        stats['motion']=motion_stats(ds)
    if valid_indices is not None:
        print('Causal history windows',len(valid_indices),'of',len(ds),flush=True)
        ds=torch.utils.data.Subset(ds,valid_indices.tolist())
    if a.windows:
        selected = [ds[row['index']] for row in manifest['windows']]
        for row, sample in zip(manifest['windows'],selected):
            if (sample['record'],int(sample['anchor_ns'])) != (row['record'],row['anchor_ns']):
                raise ValueError('Window manifest anchor mismatch')
        ds = selected
    device = torch.device(a.device)
    policy = Policy(stats, None if ck else a.weights,a.prediction_type,a.action_target,
                    current_force=a.current_force and not a.fork_current_force,
                    obs_lags=config.get('obs_lags',(1,0))).to(device)
    policy.random_crop = not bool(a.windows)
    if a.right_first=='pose':
        policy.balance_right_pose=True
        policy.right_pose_coefficient=a.right_pose_coefficient
    ema = copy.deepcopy(policy).requires_grad_(False).eval()
    opt = optimizer(policy,a.vision_lr,a.policy_lr)
    warmup = min(1000, max(1, a.steps//10))
    def factor(n):
        if epoch_stream:
            return epoch_stream.lr_factor(n)
        if a.exposure_sweep:
            return history_sweep.lr_factor(n,a.batch)
        if n < warmup:
            return (n+1)/warmup
        progress = (n-warmup)/max(1,a.steps-warmup)
        return .05+.95*(1+math.cos(math.pi*progress))/2
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    start = 0
    saved_sampling=None
    if ck:
        policy.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        if a.fork_current_force:
            # Load the existing Adam moments against their original parameter ordering first.
            policy.enable_current_force()
            ema.enable_current_force()
            ema.current_force_proj.requires_grad_(False)
            opt.param_groups[1]['params'].append(policy.current_force_proj.weight)
            assert list(policy.parameters())[-1] is policy.current_force_proj.weight
        start = ck['step']
        saved_sampling=ck.get('sampling')
        if saved_sampling and a.exposure_sweep and a.seed==42:
            saved_sampling.setdefault('window_stream',history_sweep.stream_mapping(42))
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
    if a.exposure_sweep:
        stream=epoch_stream or history_sweep.PairedDraws(valid_indices,stationary,a.seed,stop*a.batch,a.exclude_static)
        if saved_sampling is not None and stream.audit(draws_at(start))!=saved_sampling:
            raise ValueError('Resume sampling prefix does not match the checkpoint')
        sampler=stream.batches(a.batch,start,stop)
    else:
        sampler=select_batches(len(ds),a.batch,a.seed,start,stop)
    loader = DataLoader(ds, batch_sampler=sampler,
                        num_workers=a.workers, pin_memory=device.type=='cuda',
                        generator=torch.Generator().manual_seed(a.seed),
                        **({'prefetch_factor':1} if a.exposure_sweep and a.workers else {}))
    ema_params, params = list(ema.parameters()), list(policy.parameters())
    stability_log = getattr(a,'stability_log',False)
    keep_resume = set(getattr(a,'keep_resume_steps',()))
    if a.exposure_sweep:
        if device.type=='cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        clock_start=time.perf_counter()
        save_seconds=0.
    for step, batch in enumerate(loader, start+1):
        opt.zero_grad(set_to_none=True)
        n = len(batch['rgb'])
        loss = raw = 0.
        detail = stability_log and (step == 1 or step % 10 == 0 or 5000 <= step <= 5500)
        channel_losses = []
        lr_used = sched.get_last_lr()
        for i in range(0,n,a.micro_batch):
            part = {k:v[i:i+a.micro_batch] for k,v in batch.items()}
            part = to_device(part,device)
            fraction = len(part['rgb'])/n
            with context(device):
                objective, unweighted = policy.objective(part,joint_weight=a.joint_loss_weight,return_unweighted=True,
                                                          channel_metrics=channel_losses if detail else None,
                                                          hand_loss=a.hand_loss, first4_weight=a.first4_loss_weight)
                if auxiliary is not None:
                    objective=auxiliary.combine(policy,step,objective,device)
            if detail:
                channel_losses[-1] *= fraction
            if a.right_first=='pose' and 'right_pose_coefficient' not in config:
                config['right_pose_coefficient']=policy.right_pose_coefficient
                print('Fixed right first pose gradient coefficient',policy.right_pose_coefficient,flush=True)
            (objective*fraction).backward()
            loss = loss + objective.detach()*fraction
            raw = raw + unweighted*fraction
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            if epoch_stream:
                alpha=history_sweep.exposure_ema(draws_at(step-1),draws_at(step))
            else:
                alpha=history_sweep.ema_weight(step,a.batch) if a.exposure_sweep else max(1e-4,(1+step)**-.75)
            torch._foreach_lerp_(ema_params, params, alpha)
        if step == a.fingerprint_step:
            result = fp(batch,policy,ema,loss.item(),opt)
            if a.compare and result != json.loads(a.compare.read_text()):
                raise RuntimeError('Resume fingerprint mismatch')
            (a.output/f'update-{step}.json').write_text(json.dumps(result,indent=2))
        if step == 1 or step % 10 == 0 or step == stop or detail:
            loss_key = 'action_mse' if a.prediction_type=='sample' else 'epsilon_mse'
            row = dict(step=step, **{loss_key:raw.item()}, weighted_mse=loss.item(), lr=sched.get_last_lr())
            if a.exposure_sweep:
                seconds=time.perf_counter()-clock_start-save_seconds
                row.update(draws=draws_at(step),draws_per_second=(draws_at(step)-draws_at(start))/seconds,
                           elapsed_training_seconds=seconds,lr_used=lr_used,ema_alpha=alpha,
                           replaced_draws=stream.hit_count(step*a.batch) if a.exclude_static else 0,
                           micro_batch=a.micro_batch,micro_batches=math.ceil(n/a.micro_batch),
                           peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else 0)
            if detail:
                row.update(grad_norm_preclip=grad_norm.item(), lr_used=lr_used,
                           channel_mse=torch.stack(channel_losses).sum(0).tolist())
            print(json.dumps(row),flush=True)
        if step in a.save_steps or step in keep_resume or step == a.save_at or step == a.steps or (step == stop and not a.probe):
            saving=time.perf_counter()
            inference = dict(ema=ema.state_dict(),stats=stats,config=config,step=step)
            if a.exposure_sweep:
                inference['sampling']=stream.audit(draws_at(step))
            checkpoint = a.output/f'step-{step}.pt'
            if a.rolling:
                atomic_save(inference,checkpoint)
                checkpoint = a.output/'resume.pt'
            atomic_save(dict(**inference,model=policy.state_dict(),optimizer=opt.state_dict(),
                             scheduler=sched.state_dict(),rng=rng_state()),checkpoint)
            if a.rolling and step in keep_resume:
                retained = a.output / f'resume-{step}.pt'
                if not retained.exists():
                    os.link(checkpoint, retained)
            if a.exposure_sweep:
                path=a.output/'sampling.json'
                tmp=path.with_suffix('.json.tmp')
                tmp.write_text(json.dumps(inference['sampling'],indent=2))
                tmp.replace(path)
                print('Paired window sampling',json.dumps(inference['sampling']),flush=True)
                save_seconds+=time.perf_counter()-saving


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


def load_observation(path,newton=False,*,obs_lags=(1,0),exposure_sweep=False,right_first=None):
    lags=np.asarray(obs_lags,dtype='i8')
    n=len(lags)
    with np.load(path, allow_pickle=False) as z:
        rgb, state, hist = (z[k] for k in ('rgb','state','tactile_N' if newton else 'hist'))
        if exposure_sweep and ('obs_lags' not in z or z['obs_lags'].dtype.kind not in 'iu'
                or not np.array_equal(z['obs_lags'],lags)):
            raise ValueError('Observation NPZ must declare the exact checkpoint obs_lags')
        if 'observation_times_ns' in z:
            ts=z['observation_times_ns']
            if ts.shape!=(n,) or ts.dtype.kind not in 'iu' or not np.array_equal(ts[-1]-ts,lags*100_000_000):
                raise ValueError('Observation query times do not match the checkpoint lags')
        if rgb.ndim!=5 or rgb.shape[:2]!=(n,2) or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8:
            raise ValueError(f'rgb must be uint8 [{n} times,2 sides,H,W,3]')
        if state.shape!=(n,31) or hist.shape!=(4,32) or not all(np.isfinite(v).all() for v in (state,hist)):
            raise ValueError(f'Expected finite state[{n},31] and hist[4,32]')
        sample=dict(rgb=rgb.reshape(2*n,*rgb.shape[2:]),state=state.astype('f'),hist=hist.astype('f'))
        if right_first=='motion' and 'right_pose_history' not in z:
            raise ValueError('This checkpoint requires right_pose_history[4,9]')
        if 'right_pose_history' in z:
            from wzz_dp.right_first import increments
            previous=z['right_pose_history']
            common=lags<=3
            if (previous.shape!=(4,9) or not np.isfinite(previous).all() or
                    not np.allclose(previous[3-lags[common]],state[common,11:20])):
                raise ValueError('Dense right wrist history disagrees with the measured states')
            sample['right_motion']=increments(previous).reshape(18)
    return sample


def run_eval(a):
    if not a.checkpoint:
        raise ValueError('--checkpoint is required')
    device = torch.device(a.device)
    ck = torch.load(a.checkpoint, map_location='cpu',weights_only=False,mmap=True)
    external = a.mode=='predict' and a.observation is not None
    newton = a.task in NEWTON_TASKS
    schema = SCHEMA_N if newton else SCHEMA
    config=ck['config']
    lags=tuple(config.get('obs_lags',(1,0)))
    exposure_sweep=config.get('exposure_sweep',False)
    if exposure_sweep:
        schema={**schema,'obs_times_s':[-lag/10 for lag in lags]}
    ds = None if external else (NewtonDataset(a.task,a.variant,a.split,a.cache) if newton else Dataset(a.task,a.split,a.cache,a.release))
    if not external and exposure_sweep:
        from wzz_dp.history_sweep import attach
        if not a.sweep_index or hashlib.sha256(a.sweep_index.read_bytes()).hexdigest()!=config['sweep_index_sha256']:
            raise ValueError('Evaluation requires the exact training --sweep-index')
        attach(ds,a.sweep_index,lags,config.get('right_first'))
    elif not external and ck['config'].get('right_first'):
        from wzz_dp.right_first import attach_history
        attach_history(ds,a.history_index)
    if (ck['config']['task'] != a.task or ck['config']['schema'] != schema or
            (newton and ck['config'].get('force_unit')!='N') or
            (ds is not None and ck['config']['data_version'] != ds.version)):
        raise ValueError('Task or dataset mismatch')
    model = Policy(ck['stats'],prediction_type=ck['config'].get('prediction_type','epsilon'),
                   action_target=ck['config'].get('action_target','absolute'),
                   current_force=ck['config'].get('current_force',False),obs_lags=lags).to(device).eval()
    model.load_state_dict(ck['ema'])
    step = ck['step']
    del ck
    gen = torch.Generator(device=device).manual_seed(a.seed)
    a.output.mkdir(parents=True,exist_ok=True)
    if a.mode == 'predict':
        obs = load_observation(a.observation,newton,obs_lags=lags,exposure_sweep=exposure_sweep,
                               right_first=config.get('right_first')) if external else ds[a.index]
        sample = to_device(default_collate([obs]),device)
        with context(device):
            pred = model.predict(sample,gen)[0].float().cpu().numpy().reshape(16,2,13)
        if not np.isfinite(pred).all():raise ValueError('Nonfinite policy prediction')
        report = dict(task=a.task,step=step,schema=schema,prediction=pred.reshape(16,26).tolist())
        if not external:
            report.update(record=sample['record'][0],anchor_ns=sample['anchor_ns'].item())
        for k,side in enumerate(('left','right')):
            report[side] = {key:pred[:,k,sl].tolist() for key,sl in (
                ('anchor_xyz_m',slice(0,3)),('anchor_rot6_columns',slice(3,9)),
                ('joint_deg',slice(9,11)),('fingertip_force_N' if newton else 'fingertip_adc_counts',slice(11,13)))}
    else:
        totals = torch.zeros((2,16,2,6),dtype=torch.float64,device=device)
        count = 0
        if exposure_sweep:
            measured=np.concatenate([np.concatenate((
                r['state'][r['anchor'],:22].reshape(-1,2,11)[:,:,9:11],
                r['hist'][:,:,-1].reshape(-1,2,2)),axis=-1) for r in ds.records])
        loader = DataLoader(ds,batch_size=a.batch,num_workers=a.workers,shuffle=False)
        for batch in loader:
            batch = to_device(batch,device)
            with context(device):
                pred = model.predict(batch,gen)
            gt = batch['action'].view(-1,16,2,13).double()
            baseline=hold(batch)
            if exposure_sweep:
                baseline=baseline.clone()
                baseline[:,:,:,9:13]=torch.as_tensor(measured[count:count+len(gt)],device=device)[:,None]
            for idx, value in enumerate((pred.view_as(gt),baseline)):
                totals[idx] += errors(value.double(),gt).sum(0)
            count += len(gt)
        if count != len(ds) or not torch.isfinite(totals).all():
            raise RuntimeError('Incomplete or non-finite evaluation')
        names = ('position_mm','rotation_deg','q0_mae_deg','q1_mae_deg','adc0_mae_counts','adc1_mae_counts')
        if newton:names=(*names[:4],'force0_mae_N','force1_mae_N')
        values = (totals.mean(1)/count).tolist()
        report = dict(task=a.task,step=step,windows=count,horizon=16,seed=a.seed)
        for model_name,scores in zip(('ema','hold'),values):
            report[model_name] = {side:dict(zip(names,v)) for side,v in zip(('left','right'),scores)}
        if newton:
            report['split']=a.split
            report['horizons']={str(t):{m:{s:dict(zip(names,values)) for s,values in zip(('left','right'),hands)} for m,hands in zip(('ema','hold'),(totals[:,i]/count).tolist())} for t,i in ((0.1,0),(0.8,7),(1.6,15))}
    (a.output/(a.mode+'.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


def main(train_auxiliary=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('train','evaluate','predict'))
    p.add_argument('--task',choices=TASKS+NEWTON_TASKS,required=True)
    p.add_argument('--variant',choices=('core','expanded'),default='core')
    p.add_argument('--split',choices=('validation','test'),default='validation')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--release',type=Path,default=RELEASE)
    p.add_argument('--cache',type=Path,default=CACHE)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--right-first',choices=('motion','pose'))
    p.add_argument('--history-index',type=Path)
    p.add_argument('--exposure-sweep',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--obs-lags',type=lambda s:[int(x) for x in s.split(',')])
    p.add_argument('--sweep-index',type=Path)
    p.add_argument('--exclude-static',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--right-pose-coefficient',type=float)
    p.add_argument('--weights',type=Path,default=WEIGHTS)
    p.add_argument('--steps',type=int)
    p.add_argument('--epochs',type=int,help='Complete shuffled epochs on the common open-cap training windows')
    p.add_argument('--batch',type=int)
    p.add_argument('--micro-batch',type=int,help='Training examples per backward pass')
    p.add_argument('--vision-lr',type=float)
    p.add_argument('--policy-lr',type=float)
    p.add_argument('--joint-loss-weight',type=float)
    p.add_argument('--first4-loss-weight',type=float,help='Relative loss weight for the first four future steps')
    p.add_argument('--continue-after-approach',action='store_true',help='Continue core training after the 5,200-step approach probe')
    p.add_argument('--hand-loss',choices=('equal','left04_right16'))
    p.add_argument('--fork-hand-loss',action='store_true',help='Branch a 5k control checkpoint into the hand-loss experiment')
    p.add_argument('--current-force',action=argparse.BooleanOptionalAction,default=None,
                   help='Add current fingertip readings directly to the policy condition')
    p.add_argument('--fork-current-force',action='store_true',help='Initialize the current-force branch from a 5k control')
    p.add_argument('--save-initial',action='store_true',help='Also export the initial EMA for validation')
    p.add_argument('--rolling',action='store_true',help='Keep one full resume.pt plus milestone EMA snapshots')
    p.add_argument('--keep-resume-steps', type=int, nargs='+', default=[])
    p.add_argument('--stability-log',action='store_true',help='Log gradient norms and per-action-channel losses')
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
    defaults = dict(vision_lr=1e-5, policy_lr=2e-4, joint_loss_weight=1., first4_loss_weight=1., hand_loss='equal', current_force=False,
                    prediction_type='epsilon', action_target='absolute')
    if a.mode == 'train' and a.checkpoint:
        saved = torch.load(a.checkpoint, map_location='cpu', weights_only=False, mmap=True)['config']
        defaults.update(batch=saved['batch'], steps=saved['steps'])
        defaults.update({k:saved[k] for k in (*defaults,'micro_batch') if k in saved})
        if a.seed is None:
            a.seed = saved['seed']
        if a.right_first is None:a.right_first=saved.get('right_first')
        for opt in ('exposure_sweep','obs_lags','exclude_static','right_pose_coefficient','epochs'):
            if getattr(a,opt) is None:
                setattr(a,opt,saved.get(opt))
    else:
        if a.steps is None and a.stop_after is None and a.epochs is None:
            a.stop_after = preset.get('stop_after')
        defaults.update({k:v for k,v in preset.items() if k!='stop_after'})
    for key,value in defaults.items():
        if getattr(a,key) is None:
            setattr(a,key,value)
    if a.fork_current_force and not a.current_force:
        p.error('--fork-current-force requires --current-force')
    if a.epochs is not None and (a.mode!='train' or not a.exposure_sweep or a.epochs<=5 or a.exclude_static):
        p.error('--epochs requires more than five epochs and the full exposure-sweep window pool')
    if a.mode=='train' and a.exposure_sweep:
        from wzz_dp.history_sweep import validate_lags, SCHEDULE_DRAWS
        if (a.task!='cap_open_newton' or a.windows or a.sweep_index is None or a.prediction_type!='sample'
                or (a.epochs is None and a.steps*a.batch!=SCHEDULE_DRAWS)):
            p.error('The exposure sweep requires open Newton x0 training, a sweep index and 480000 schedule draws')
        a.obs_lags=validate_lags(a.obs_lags if a.obs_lags is not None else (1,0))
        a.exclude_static=bool(a.exclude_static)
        if a.right_first=='pose' and (a.right_pose_coefficient is None or
                not 0<a.right_pose_coefficient<float('inf')):
            p.error('The exposure sweep requires a fixed positive --right-pose-coefficient for B')
    elif a.mode=='train' and (a.obs_lags is not None or a.exclude_static or a.sweep_index):
        p.error('Historical observation and stationary-window options require --exposure-sweep')
    if a.mode=='train' and not a.exposure_sweep and a.right_first and (a.task!='cap_open_newton' or a.variant!='core' or a.windows or
            a.history_index is None or a.prediction_type!='sample' or a.micro_batch not in (None,a.batch)):
        p.error('Right-first requires core open Newton data, x0, complete batch, and a history index')
    if a.seed is None:
        a.seed = 42
    if a.mode=='train' and ((a.task in NEWTON_TASKS) != (a.action_target=='joint_force_delta')):
        p.error('Newton tasks require the joint_force_delta target and calibrated force data')
    a.micro_batch = a.batch if a.micro_batch is None else a.micro_batch
    if not 0 < a.micro_batch <= a.batch or not all(math.isfinite(v) and v>0 for v in
                                                  (a.vision_lr,a.policy_lr,a.joint_loss_weight,a.first4_loss_weight)):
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
        run_train(a,train_auxiliary)
    else:
        run_eval(a)


if __name__ == '__main__':
    main()
