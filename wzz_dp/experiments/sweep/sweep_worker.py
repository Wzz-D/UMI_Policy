"""Run one GPU-bound job inside the isolated sweep container."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from wzz_dp.experiments.sweep.sweep_score import FINAL_SEEDS, LONG, OLD, ROOT, SCREEN, checked_score, read, run_dir, write

from wzz_dp.paths import REPO, UPSTREAM, SWEEP_CONTAINER as CONTAINER


class Worker:
    def __init__(self, spec, gpu, uuid):
        self.spec,self.gpu,self.uuid=spec,gpu,uuid
        self.name=spec['job']
        self.state_path=ROOT/'jobs'/(self.name+'.json')
        self.cfg=spec.get('config',{})
        self.seed=spec.get('seed',42)
        self.commit=subprocess.check_output(['git','-c',f'safe.directory={UPSTREAM}',
                                               '-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip()
        self.state=dict(job=self.name,kind=spec['kind'],config=self.cfg.get('id'),seed=self.seed,
                        gpu=gpu,pid=os.getpid(),started=time.time(),status='running')

    def update(self,**changes):
        self.state.update(changes,updated=time.time())
        write(self.state_path,self.state)

    def execute(self, args, log):
        cmd=['docker','exec','-e','CUDA_VISIBLE_DEVICES='+self.uuid,'-e','UMIFT_COMMIT='+self.commit,
             '-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=2',
             '-w',str(REPO),CONTAINER,'python','-Bu','-m',*map(str,args)]
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('ab') as f:
            pos=f.tell()
            result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            with log.open('rb') as f:
                f.seek(max(pos,log.stat().st_size-4500))
                message=f.read().decode(errors='replace')
            raise RuntimeError(f'{args[0]} exited {result.returncode}: {message[-3800:]}')

    def train(self,folder,step,micro,extra=(),rolling=False,checkpoint=None):
        cfg=self.cfg
        cmd=['wzz_dp.run','train','--task',cfg.get('task','pick_and_place'),'--steps',cfg.get('steps',40000),'--stop-after',step,
             '--prediction-type','sample','--action-target',cfg.get('action_target','absolute'),
             '--seed',self.seed,'--batch',cfg['batch'],'--micro-batch',micro,
             '--vision-lr',cfg['vision_lr'],'--policy-lr',cfg['policy_lr'],'--joint-loss-weight',cfg['joint_loss_weight'],
             '--output',folder,*extra]
        if rolling:
            cmd.append('--rolling')
            if (folder/'resume.pt').exists():
                checkpoint=folder/'resume.pt'
        if checkpoint:
            cmd.extend(['--checkpoint',checkpoint])
        self.update(operation='train',target=step,micro=micro,folder=str(folder))
        self.execute(cmd,folder/'train.log')

    def evaluate(self,ck,out,step,seeds=(42,),sessions=None):
        metrics=out/'metrics.json'
        if not metrics.is_file():
            self.update(operation='validate',target=step,eval_seeds=seeds)
            self.execute(['wzz_dp.experiments.trajectory.trajectory_eval','--checkpoint',ck,'--output',out,'--seeds',*seeds],
                         out/'eval.log')
        result=checked_score(metrics,step,seeds,sessions=sessions)
        if not (out/'samples.npz').is_file():
            raise RuntimeError(f'Missing predictions in {out}')
        write(out/'score.json',result)
        self.update(last_score=result['total'],last_validated=step)
        return result

    def probe(self):
        b=self.cfg['batch']
        root=ROOT/'preflight'/f'b{b}'
        for micro in ([24,12] if b==24 else [b]):
            folder=root/f'micro-{micro}'
            folder.mkdir(parents=True,exist_ok=True)
            try:
                self.train(folder,2,micro,['--save-steps',1,'--fingerprint-step',2,'--probe',
                                          *(['--save-initial'] if b==12 else [])])
                self.train(folder,2,micro,['--compare',folder/'update-2.json','--fingerprint-step',2],
                           checkpoint=folder/'step-1.pt')
                self.execute(['wzz_dp.run','predict','--task','pick_and_place','--checkpoint',folder/'step-2.pt',
                              '--index',0,'--output',folder],folder/'predict.log')
            except RuntimeError as e:
                if b==24 and micro==24 and 'out of memory' in str(e).lower():
                    self.update(fallback='CUDA OOM at 24; retrying two microbatches of 12')
                    continue
                raise
            output=read(folder/'predict.json')['prediction']
            if len(output)!=16 or any(len(row)!=26 or not all(map(math.isfinite,row)) for row in output):
                raise ValueError('Preflight prediction contract')
            write(root/'passed.json',dict(batch=b,micro=micro,folder=str(folder),resume_fingerprint=True,
                                           finite_prediction_shape=[16,26]))
            return
        raise RuntimeError('No feasible microbatch')

    def run(self):
        kind=self.spec['kind']
        if kind=='probe':
            return self.probe()
        if kind=='initial':
            folder=Path(read(ROOT/'preflight/b12/passed.json')['folder'])
            return self.evaluate(folder/'step-0.pt',ROOT/'initial',0)
        if kind=='legacy':
            return self.evaluate(OLD/'step-20000.pt',ROOT/'legacy-three-seeds',20000,FINAL_SEEDS)
        folder=run_dir(self.cfg,self.seed)
        folder.mkdir(parents=True,exist_ok=True)
        micro=read(ROOT/'preflight'/f"b{self.cfg['batch']}"/'passed.json')['micro']
        write(folder/'parameters.json',dict(**self.cfg,seed=self.seed,micro_batch=micro,total_steps=40000))
        self.update(folder=str(folder),micro=micro)
        if kind in ('screen','long','repeat'):
            steps=SCREEN if kind=='screen' else LONG if kind=='long' else (*SCREEN,*LONG)
            for step in steps:
                out=folder/f'eval-{step}'
                if not (out/'metrics.json').exists():
                    self.train(folder,step,micro,rolling=True)
                self.evaluate(folder/f'step-{step}.pt',out,step)
        if kind in ('repeat','confirm'):
            step=self.spec['frozen']
            self.evaluate(folder/f'step-{step}.pt',folder/f'final-{step}',step,FINAL_SEEDS)


if __name__=='__main__':
    job=Worker(read(Path(sys.argv[1])),int(sys.argv[2]),sys.argv[3])
    try:
        job.update()
        job.run()
        job.update(status='done',operation='complete')
    except BaseException as exc:
        job.update(status='failed',error=str(exc)[-3800:])
        traceback.print_exc()
        raise

