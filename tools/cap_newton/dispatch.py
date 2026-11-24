"""Host-side tmux dispatcher for exclusive idle GPUs and resumable training stages."""
import argparse,csv,fcntl,hashlib,json,os,shlex,subprocess,sys,time,traceback
from pathlib import Path
from score import score as hold_relative_score
R=Path(os.environ['CAP_RUNS']);C=os.environ.get('CAP_CONTAINER','wzz-cap-newton-train')
HERE=Path(__file__).resolve().parent
JOBS=[p+'-'+v for v in ('core','expanded') for p in ('open','close')]
STEPS=[2000,5000,10000,20000,30000]
def save(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)
def gpu_rows():
    fields='index,uuid,memory.used,utilization.gpu'
    lines=subprocess.check_output(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],text=True)
    busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).split()
    return [(i,u) for i,u,mem,util in csv.reader(lines.splitlines(),skipinitialspace=True) if u not in busy and int(mem)<500 and int(util)<10]
def status(job,**items):save(R/job/'status.json',items)
def work(job,stage,gpu):
    folder=R/job;folder.mkdir(exist_ok=True);phase,variant=job.split('-');local='/runs/'+job;task=f'cap_{phase}_newton'
    job_lock=(folder/'worker.lock').open('a')
    try:fcntl.flock(job_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    mounts=json.loads(subprocess.check_output(['docker','inspect','--format','{{json .Mounts}}',C],text=True))
    upstream=next(m['Source'] for m in mounts if m['Destination']=='/umi')
    sha=subprocess.check_output(['git','-c','safe.directory='+upstream,'-C',upstream,'rev-parse','HEAD'],text=True).strip()
    def run(args,log):
        cmd=['docker','exec','-e','CUDA_VISIBLE_DEVICES='+gpu,'-e','UMIFT_COMMIT='+sha,'-e','PYTHONPATH=/audit/newton_code',C,'python','-u',*map(str,args)]
        print(job,stage,' '.join(map(str,args)),flush=True)
        with (folder/log).open('a') as f:
            result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            with (folder/log).open('rb') as f:
                f.seek(max(0,f.seek(0,2)-4096))
                reason=f.read().decode(errors='replace').strip().splitlines()[-1]
            (folder/'last_error.txt').write_text(reason)
            raise subprocess.CalledProcessError(result.returncode,cmd)
    def cli(mode,*args,log='train.log'):run(['-m','wzz_dp.run',mode,'--cache','/runs','--task',task,'--variant',variant,*args],log)
    status(job,stage=stage,gpu=gpu)
    if stage=='smoke':
        run(['check.py',phase,variant],'smoke.log')
        s=local+'/smoke';args=['--output',s,'--windows',s+'/windows.json','--rolling','--workers','0']
        cli('train',*args,'--stop-after','1',log='smoke.log')
        cli('train',*args,'--checkpoint',s+'/resume.pt','--stop-after','2',log='smoke.log')
        cli('predict','--observation',s+'/obs.npz','--checkpoint',s+'/step-2.pt','--output',s,log='smoke.log')
        pred=json.loads((folder/'smoke/predict.json').read_text());assert len(pred['prediction'])==16 and all(len(x)==26 for x in pred['prediction'])
        (folder/'smoke.ok').touch()
    elif stage=='train':
        with (R/'cache-audit.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (R/'cache_acceptance.json').is_file():
                run(['cache_audit.py'],'acceptance.log')
        run(['check.py',phase,variant,'--full'],'acceptance.log')
        for step in STEPS:
            ck=f'step-{step}.pt';args=[]
            if not (folder/ck).exists() or not (folder/'resume.pt').exists():
                if (folder/'resume.pt').exists():args=['--checkpoint',local+'/resume.pt']
                status(job,stage='train',until=step,gpu=gpu)
                cli('train','--rolling','--output',local,'--stop-after',step,*args)
            target=folder/f'val-{step}'/'evaluate.json'
            if not target.exists():
                status(job,stage='validation',step=step,gpu=gpu)
                cli('evaluate','--checkpoint',local+'/'+ck,'--output',local+f'/val-{step}',log='validation.log')
        scores={}
        for step in STEPS:
            doc=json.loads((folder/f'val-{step}/evaluate.json').read_text())
            scores[step]=hold_relative_score(doc)
        best=min(scores,key=scores.get);save(folder/'selection.json',dict(step=best,scores=scores));(folder/'train.ok').touch()
    else:
        with (R/'test-selection.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            chosen={}
            for candidate in JOBS:
                sel=json.loads((R/candidate/'selection.json').read_text())
                candidate_phase=candidate.split('-')[0]
                score=min(sel['scores'].values())
                if candidate_phase not in chosen or score<chosen[candidate_phase]['score']:
                    chosen[candidate_phase]=dict(job=candidate,step=sel['step'],score=score)
            frozen=R/'frozen_winners.json'
            if frozen.exists():
                assert json.loads(frozen.read_text())==chosen
            else:save(frozen,chosen)
        step=json.loads((folder/'selection.json').read_text())['step']
        cli('evaluate','--split','test','--checkpoint',local+f'/step-{step}.pt','--output',local+'/test',log='test.log')
        cli('predict','--observation',local+'/smoke/obs.npz','--checkpoint',local+f'/step-{step}.pt','--output',local+'/test',log='test.log')
        (folder/'test.ok').touch()
    status(job,stage=stage+'_complete')
def supervise():
    lock=(R/'dispatch.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    children={};failures={};delay={}
    for j in JOBS:(R/j).mkdir(exist_ok=True)
    while True:
        for j,(p,u,st) in list(children.items()):
            if p.poll() is None:continue
            if p.returncode:
                key=j,st;failures[key]=failures.get(key,0)+1;delay[key]=time.monotonic()+40
                status(j,stage='failed',action=st,attempt=failures[key],exit=p.returncode)
            del children[j]
        if all((R/j/'test.ok').exists() for j in JOBS):break
        rgb_ready=(R/'rgb.ok').exists()
        if not rgb_ready and (R/'index.json').exists():
            if not hasattr(supervise,'keys'):
                data=json.loads((R/'index.json').read_text());supervise.keys={k for table in data['tables'].values() for k in table}
            if all((R/'rgb'/(k.replace('/','_')+'.zip')).is_file() for k in supervise.keys):
                (R/'rgb.ok').touch();rgb_ready=True
        gpu=gpu_rows();used={x[1] for x in children.values()};free=[u for i,u in gpu if u not in used]
        for j in JOBS:
            if j in children or not free:continue
            if not (R/j/'smoke.ok').exists():st='smoke'
            elif all((R/v/'smoke.ok').exists() for v in JOBS) and rgb_ready and not (R/j/'train.ok').exists():st='train'
            elif all((R/v/'train.ok').exists() for v in JOBS) and not (R/j/'test.ok').exists():st='test'
            else:continue
            if failures.get((j,st),0)>=3 or delay.get((j,st),0)>time.monotonic():continue
            u=free.pop(0)
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),j,st,u])
            children[j]=(p,u,st);time.sleep(1)
        if not children and any(n>=3 for n in failures.values()):raise RuntimeError(failures)
        time.sleep(15)
    subprocess.run([sys.executable,str(HERE/'report.py'),str(R)],check=True)
if __name__=='__main__':
    if len(sys.argv)==1:supervise()
    else:work(*sys.argv[1:])
