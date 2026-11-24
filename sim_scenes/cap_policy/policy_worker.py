"""Observation-only EMA inference, persistent across all paired MuJoCo rollouts."""
import argparse
import contextlib
from inspect import signature
from pathlib import Path
import sys
import numpy as np
import torch
from policy_io import receive,send

def main(checkpoint,task,capture_vision):
    from wzz_dp.policy import Policy
    from wzz_dp.run import context
    from wzz_dp.newton import SCHEMA_N
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
    c=ck['config']
    lags=tuple(c.get('obs_lags',(1,0)))
    expected_schema=dict(SCHEMA_N,obs_times_s=[-k/10 for k in lags])
    if c['task']!=task:raise ValueError(f"Expected {task}, checkpoint is {c['task']}")
    assert c['schema']==expected_schema and c['action_target']=='joint_force_delta'
    assert c['force_unit']=='N'
    device=torch.device('cuda:0')
    with contextlib.redirect_stdout(sys.stderr):
        if not lags or tuple(sorted(set(lags),reverse=True))!=lags or lags[-1]!=0:
            raise ValueError(f'Invalid checkpoint observation ages {lags}')
        kwargs=dict(prediction_type=c['prediction_type'],action_target=c['action_target'])
        if 'obs_lags' in signature(Policy).parameters:kwargs['obs_lags']=lags
        elif lags!=(1,0):raise ValueError('Policy source does not support checkpoint observation ages')
        if 'current_force_proj.weight' in ck['ema']:kwargs['current_force']=True
        policy=Policy(ck['stats'],**kwargs)
        policy.load_state_dict(ck['ema']);policy.to(device).eval()
    has_motion='motion' in ck['stats']
    send(sys.stdout.buffer,step=ck['step'],obs_lags=lags,has_motion=has_motion,task=task);del ck
    captured={}
    if capture_vision:
        def record_rgb(module,args):
            pixels=((args[0].float()*policy.rgb_std+policy.rgb_mean)*255).round().clamp(0,255)
            captured['vision_rgb']=pixels.to(torch.uint8).permute(0,2,3,1).reshape(len(lags),2,224,224,3).cpu().numpy()
        policy.vision.register_forward_pre_hook(record_rgb)
    gen=torch.Generator(device=device)
    while (obs:=receive(sys.stdin.buffer)) is not None:
        if 'seed' in obs:
            gen.manual_seed(int(obs['seed']));send(sys.stdout.buffer,ready=1);continue
        rgb=obs['rgb']
        if tuple(obs['obs_lags'])!=lags:raise ValueError('Observed and checkpoint ages disagree')
        if rgb.dtype!=np.uint8 or rgb.shape[:2]!=(len(lags),2) or rgb.ndim!=5:raise ValueError('Invalid double wrist RGB')
        assert obs['state'].shape==(len(lags),31) and obs['tactile_N'].shape==(4,32)
        b={'rgb':rgb.reshape(2*len(lags),*rgb.shape[2:]),'state':obs['state'],'hist':obs['tactile_N']}
        if has_motion:
            from wzz_dp.right_first import increments
            assert obs['right_pose_history'].shape==(4,9)
            b['right_motion']=increments(obs['right_pose_history']).reshape(18).astype('f')
        b={k:torch.from_numpy(v).to(device)[None] for k,v in b.items()}
        captured.clear()
        with torch.inference_mode(),context(device):
            out=policy.predict(b,gen)[0].float().cpu().numpy()
        assert out.shape==(16,26) and np.isfinite(out).all()
        if capture_vision and 'vision_rgb' not in captured:raise RuntimeError('Missing visual encoder input')
        send(sys.stdout.buffer,pred=out,**captured)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path)
    p.add_argument('--task',choices=['cap_open_newton','cap_close_newton'],default='cap_open_newton')
    p.add_argument('--capture-vision',action='store_true')
    main(**vars(p.parse_args()))
