"""Train a separate task with the published pick-and-place settings and its own statistics."""
import argparse
import math
from pathlib import Path
from wzz_dp.paths import REPO
import time

from wzz_dp.experiments.sweep.sweep_driver import free_gpus, lock
from wzz_dp.experiments.sweep.sweep_score import FINAL_SEEDS, ROOT, SCREEN, read, write
from wzz_dp.experiments.sweep.sweep_worker import Worker

STEPS = (*SCREEN, 20000, 30000)


def prepare(task, out):
    import numpy as np
    from wzz_dp.data import Dataset

    counts = {}
    for split in ('train', 'validation'):
        dataset = Dataset(task, split)
        counts[split] = {name:len(record['anchor']) for name, record in zip(dataset.names, dataset.records)
                         if len(record['anchor'])}
    obs = dataset[0]
    np.savez(out/'observation.npz', rgb=obs['rgb'].reshape(2,2,*obs['rgb'].shape[1:]),
             state=obs['state'], hist=obs['hist'])
    write(out/'split.json', dict(task=task, data_version=dataset.version, **counts))


def train(task, out, seed):
    preset = read(REPO/'wzz_dp/tasks.json')['pick_and_place']
    cfg = {k:preset[k] for k in ('batch','policy_lr','vision_lr','joint_loss_weight','action_target','steps')}
    cfg.update(id=task, task=task)
    assert preset['prediction_type']=='sample' and STEPS[-1]==preset['stop_after']
    spec = dict(job=task, kind='train', config=cfg, seed=seed)
    params = dict(**cfg, seed=seed, prediction_type='sample', stop_after=STEPS[-1],
                  milestones=STEPS, inference_seeds=FINAL_SEEDS, pretrained='CLIP ViT-B/32')
    if (out/'parameters.json').is_file() and read(out/'parameters.json')!=dict(
            params,milestones=list(STEPS),inference_seeds=list(FINAL_SEEDS)):
        raise ValueError('Output directory has different training settings')
    write(out/'parameters.json', params)
    while True:
        for gpu, uuid in free_gpus():
            guard = lock(ROOT/'locks'/f'gpu-{gpu}')
            if guard:
                break
        else:
            time.sleep(10)
            continue
        break
    with guard:
        worker = Worker(spec, gpu, uuid)
        worker.state_path = out/'status.json'
        try:
            worker.update(operation='prepare', folder=str(out))
            worker.execute(['wzz_dp.experiments.baselines.task_baseline','prepare','--task',task,'--output',out],out/'prepare.log')
            counts = read(out/'split.json')['validation']
            sessions = {name:(1/len(counts), n) for name,n in counts.items()}
            for step in STEPS:
                dest = out/f'eval-{step}'
                if not (dest/'metrics.json').is_file():
                    worker.train(out,step,cfg['batch'],rolling=True)
                worker.evaluate(out/f'step-{step}.pt',dest,step,sessions=sessions)
            ck = out/f'step-{STEPS[-1]}.pt'
            worker.evaluate(ck,out/'final',STEPS[-1],FINAL_SEEDS,sessions=sessions)
            worker.execute(['wzz_dp.run','predict','--task',task,'--checkpoint',ck,'--observation',
                            out/'observation.npz','--output',out/'inference'],out/'inference.log')
            pred = read(out/'inference/predict.json')['prediction']
            assert len(pred)==16 and all(len(row)==26 and all(map(math.isfinite,row)) for row in pred)
            worker.update(status='done',operation='complete')
        except Exception as e:
            worker.update(status='failed',error=str(e)[-3000:])
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','train'))
    parser.add_argument('--task',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    if args.command=='prepare':
        prepare(args.task,args.output)
    else:
        guard=lock(args.output/'job.lock')
        if not guard:
            raise SystemExit('A trainer already owns this run')
        with guard:
            train(args.task,args.output,args.seed)
