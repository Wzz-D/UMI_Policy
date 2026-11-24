"""Run a preconfirmed history candidate on one shard of the frozen simulation cases."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

def main(a):
    confirmed=json.loads(a.decision.read_bytes())
    if not confirmed['sim_candidate']:return
    if not confirmed['replicated']:raise ValueError('Candidate not confirmed')
    step=int(confirmed['step'])
    if a.decision.name=='decision.json' and a.decision.parent.parent.name=='right_first_v1':
        if confirmed['candidate'] not in ('A','B') or not confirmed['heldout_relative_gate']:
            raise ValueError('Unexpected right-first candidate')
        ck=f"/runs/right_first_v1/{confirmed['candidate']}42/step-{step}.pt"
        name=f"right_first_{confirmed['candidate']}{step}"
        code='/runs/right_first_v1/code'
    else:
        ck=confirmed['checkpoint']
        if confirmed.get('seed')!=42 or not ck.startswith('/runs/history_sweep_v1/') or not ck.endswith(f'/step-{step}.pt'):
            raise ValueError(f'Unexpected candidate path {ck}')
        name='history_candidate';code='/runs/history_sweep_v1/code'
    root=a.root.resolve()
    env=dict(os.environ,MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=str(a.egl),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    cmd=[sys.executable,'-u',str(root/'rollout.py'),str(root),ck,name,a.gpu,
         '--policy-code',code,'--shards',str(a.shards),'--shard',str(a.shard)]
    if a.registered:
        cmd[5]='registered-'+name
        cmd+=['--registered-yaw','270','--verify-registered']
    if a.wait_for_shard:cmd+=['--wait-for-shard',a.wait_for_shard]
    subprocess.run(cmd,cwd=root.parents[1],env=env,check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','decision'):p.add_argument(k,type=Path)
    p.add_argument('--gpu',required=True);p.add_argument('--egl',required=True,type=int)
    p.add_argument('--shards',type=int,default=1);p.add_argument('--shard',type=int,default=0)
    p.add_argument('--wait-for-shard')
    p.add_argument('--registered',action='store_true')
    main(p.parse_args())
