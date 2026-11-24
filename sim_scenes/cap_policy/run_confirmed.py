"""Run the confirmed observation-history policy on the frozen registered cases."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def wait_for(path):
    while not path.is_file():
        time.sleep(30)
    return json.loads(path.read_bytes())


def idle_devices():
    def query(fields):
        data = subprocess.check_output(['nvidia-smi',fields,'--format=csv,noheader,nounits'],text=True)
        return list(csv.reader(data.splitlines(),skipinitialspace=True))
    used = {r[0] for r in query('--query-compute-apps=gpu_uuid,pid') if r}
    devices = query('--query-gpu=index,uuid,memory.used')
    return [(int(idx),uuid) for idx,uuid,memory in devices if uuid not in used and int(memory) <= 20]


def run(root, cache):
    sweep = cache/'history_sweep_v1'
    decision_path = sweep/'confirmed.json'
    decision = wait_for(decision_path)
    if not decision['sim_candidate']:
        print('No additional simulation candidate.',decision,flush=True)
        return
    if not decision.get('replicated') or decision.get('seed') != 42:
        raise ValueError('The independent replication or seed-42 checkpoint is missing')
    wait_for(root/'deployment-delivery.json')
    devices = idle_devices()
    while not devices:
        time.sleep(30)
        devices = idle_devices()
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MUJOCO_GL='egl')
    cap = [sys.executable,'-u']
    # Two workers per free device bound the inference, rendering and host-memory load.
    lanes = devices * 2
    print('Confirmed geometry, weights and GPU allocation',decision,lanes,flush=True)
    procs = []
    for shard,(idx,uuid) in enumerate(lanes):
        log = root/f'history-candidate-shard-{shard}.log'
        args = [*cap,str(root/'start_candidate.py'),str(root),str(decision_path),'--registered',
                '--gpu',uuid,'--egl',str(idx),'--shards',str(len(lanes)),'--shard',str(shard)]
        with log.open('a') as out:
            procs.append(subprocess.Popen(args,stdout=out,stderr=subprocess.STDOUT,env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f'Incomplete shards: {codes}. Completed cases are resumable.')
    names = ['registered-H20','registered-H30','registered-right_first_A20000','registered-history_candidate']
    subprocess.run([*cap,str(root/'render_action_replays.py'),str(root),names[-1]],
                   env=dict(env,MUJOCO_EGL_DEVICE_ID=str(devices[0][0])),check=True)
    subprocess.run([*cap,str(root/'finalize_rollouts.py'),str(root),str(cache),'deployment-final',
                    *names,'--registered-main'],env=env,check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('cache',type=Path)
    args = parser.parse_args()
    with (args.root/'history-candidate.lock').open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.root.resolve(),args.cache.resolve())
