"""Host-side workers for a single bounded open-task experiment, suitable for tmux."""
import argparse
import csv
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
MOUNT = '/runs/'+ROOT.name
PARENT = '/runs/open_stability_v1'
CONTAINER = 'wzz-cap-newton-train'


def container(args, gpu=None):
    cmd = ['docker','exec','-w',MOUNT+'/code','-e','PYTHONPATH='+MOUNT+'/code']
    if args[:3]==['-m','wzz_dp.run','train']:
        mounts=json.loads(subprocess.check_output(['docker','inspect','--format','{{json .Mounts}}',CONTAINER],text=True))
        source=next(m['Source'] for m in mounts if m['Destination']=='/umi')
        commit=subprocess.check_output(['git','-c','safe.directory='+source,'-C',source,'rev-parse','HEAD'],text=True).strip()
        cmd.extend(['-e','UMIFT_COMMIT='+commit])
    if gpu is not None:
        cmd.extend(['-e','CUDA_VISIBLE_DEVICES='+gpu])
    subprocess.run(cmd+[CONTAINER,'python','-u',*args],check=True)


def free_gpus():
    rows = subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'],text=True)
    used = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).split()
    return [u for u,m,p in csv.reader(rows.splitlines(),skipinitialspace=True) if u not in used and int(m)<500 and int(p)<10]


def launch(mode, seeds):
    gpus = free_gpus()
    if len(gpus)<len(seeds):
        raise RuntimeError('Insufficient idle GPUs')
    for seed,uuid in zip(seeds,gpus):
        name = mode+str(seed)
        cmd = f'python3 -u {Path(__file__).resolve()} {mode} --seed {seed} --gpu {uuid} > {ROOT/name}.log 2>&1'
        subprocess.run(['tmux','new-window','-d','-t','wzz-cap-open-targeted','-n',name,cmd],check=True)


def clips():
    container([MOUNT+'/tools/targeted_clips.py',MOUNT,'/runs'])
    for p in sorted((ROOT/'clips').glob('*.mjpg')):
        subprocess.run(['ffmpeg','-loglevel','error','-y','-f','mjpeg','-r','10','-i',str(p),'-an','-threads','2',
                        '-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(p.with_suffix('.mp4'))],check=True)
    assert len(list((ROOT/'clips').glob('*.mp4')))==24
    (ROOT/'clips.ready').touch()


def work(mode,seed,uuid):
    name=mode+str(seed)
    if mode=='weighted':
        gate = json.loads((ROOT/'gate.json').read_text())
        if gate.get('decision')!='test_hand_loss':
            raise ValueError('Diagnostic review gate has not passed')
        dest = ROOT/name
        dest.mkdir(exist_ok=True)
        if not (dest/'step-8000.pt').is_file():
            args=['-m','wzz_dp.run','train','--task','cap_open_newton','--cache','/runs','--output',MOUNT+'/'+name,
                  '--stop-after','8000','--rolling','--stability-log','--hand-loss','left04_right16']
            parent=PARENT+f'/medium-{seed}/resume-5000.pt'
            if (dest/'resume.pt').exists():
                args.extend(['--checkpoint',MOUNT+'/'+name+'/resume.pt'])
            else:
                args.extend(['--checkpoint',parent,'--fork-hand-loss'])
            container(args,uuid)
        checkpoint=MOUNT+'/'+name+'/step-8000.pt'
    else:
        checkpoint=PARENT+f'/medium-{seed}/step-8000.pt'
    if not (ROOT/(name+'.npz')).exists():
        container([MOUNT+'/tools/physical_replay.py',checkpoint,MOUNT+'/'+name+'.npz'],uuid)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['control','weighted','clips'])
    p.add_argument('--launch',action='store_true')
    p.add_argument('--seed',type=int,choices=[42,73])
    p.add_argument('--gpu')
    a=p.parse_args()
    if a.mode=='clips':
        clips()
    elif a.launch:
        launch(a.mode,[42,73])
    else:
        work(a.mode,a.seed,a.gpu)
