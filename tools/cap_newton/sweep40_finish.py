"""Re-evaluate frozen finalists, package verified weights, and render same-anchor replays."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tarfile
import time

from sweep40_job import ROOT,CACHE,inside,script,execute,replay,unique_link,next_gpu,free_gpus
from sweep40_spec import NOISE,load,save


def confirm_path(key,seed,step,noise):
    return ROOT/'confirmation'/f'{key}{seed}-{step}'/f'n{noise}.npz'


@contextmanager
def confirmation_lock():
    with (ROOT/'confirmation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield


def available_cards():
    reserved=set()
    if load(ROOT/'state.json')['stage'] in ('screen','repeat'):
        workers=load(ROOT/'dispatch.json')['active']
        reserved={card for run,card in workers.items() if not (ROOT/run/'complete').is_file()}
    return [card for card in free_gpus() if card not in reserved]


def run_replays(tasks):
    """One process per actually idle card. Share replays of identical weight files and noise."""
    canonical={};aliases=[]
    for ck,path,n,split in tasks:
        st=ck.stat();key=(st.st_dev,st.st_ino,n,split)
        if key in canonical:aliases.append((canonical[key][1],path))
        else:canonical[key]=(ck,path,n,split)
    pending=[t for t in canonical.values() if not t[1].with_suffix('.json').is_file()]
    active={};fails={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        while pending or active:
            for uid,(future,task) in list(active.items()):
                if not future.done():continue
                del active[uid]
                exc=future.exception()
                if exc:
                    name=str(task[1]);fails[name]=fails.get(name,0)+1
                    if fails[name]>1:raise exc
                    pending.append(task)
            if pending:
                for uid in available_cards():
                    if uid in active or not pending:continue
                    ck,path,n,split=task=pending.pop(0)
                    active[uid]=(pool.submit(replay,ck,path,uid,n,split),task)
            if pending or active:time.sleep(4)
    for canonical_path,path in aliases:
        if canonical_path==path:continue
        for ext in ('.npz','.json'):unique_link(canonical_path.with_suffix(ext),path.with_suffix(ext))


def confirm():
    conf=load(ROOT/'finalists.json')['finalists']
    cases=[(r['config'],s,r['step']) for r in conf for s in (42,73)]+[('old',42,5000)]
    tasks=[]
    for k,s,step in cases:
        job=ROOT/('A42' if k=='old' else f'{k}{s}')
        for n in NOISE:
            out=confirm_path(k,s,step,n)
            if n==42:
                for ext in ('.npz','.json'):unique_link(job/f'eval-{step}{ext}',out.with_suffix(ext))
            else:tasks.append((job/f'step-{step}.pt',out,n,'validation'))
    with confirmation_lock():
        run_replays(tasks)
    execute([script('sweep40_select.py'),'confirm',inside(ROOT)],None,ROOT/'selection.log')


def precompute():
    """Use idle cards for the already locked validations while the second seed finishes training."""
    frozen=load(ROOT/'finalists.json')['finalists']
    cases=[('old',42,5000)]+[(r['config'],s,r['step']) for s in (42,73) for r in frozen]
    while cases and load(ROOT/'state.json')['stage']=='repeat':
        ready=[]
        tasks=[]
        for k,s,step in cases:
            job='A42' if k=='old' else f'{k}{s}'
            ck=ROOT/job/f'step-{step}.pt'
            if ck.is_file():
                ready.append((k,s,step))
                tasks.extend((ck,confirm_path(k,s,step,n),n,'validation') for n in NOISE if n!=42)
        if tasks:
            with confirmation_lock():
                run_replays(tasks)
            cases=[case for case in cases if case not in ready]
            print('Completed frozen validation noise for',ready,flush=True)
        if cases:time.sleep(10)


def publish(root,decision):
    delivery=root/'delivery';weights=delivery/'weights';weights.mkdir(parents=True,exist_ok=True)
    oldck=root/'A42/step-5000.pt'
    w=decision['winner'];fixed=decision['fixed40k']
    choices={'confirmed':(w['config'],w['step']),'fixed40k':(fixed['config'],fixed['step'])}
    release={};checked={}
    for name,(k,step) in choices.items():
        ck=root/f'{k}42'/f'step-{step}.pt'
        dest=weights/f'cap_open_newton_{k}_s42_ema_{step}.pt'
        unique_link(ck,dest)
        if dest.name not in checked:
            target=delivery/'predict'/dest.stem
            execute(['-m','wzz_dp.run','predict','--task','cap_open_newton','--observation','/runs/open-core/smoke/obs.npz',
                     '--checkpoint',inside(dest),'--output',inside(target),'--seed',42],next_gpu(),root/'prediction.log')
            pred=load(target/'predict.json')
            assert pred['step']==step and len(pred['prediction'])==16
            assert all(len(row)==26 and all(map(math.isfinite,row)) for row in pred['prediction'])
            with dest.open('rb') as fp:
                hasher=hashlib.sha256()
                for data in iter(lambda:fp.read(4*1024**2),b''):hasher.update(data)
            checked[dest.name]=dict(file='weights/'+dest.name,bytes=dest.stat().st_size,sha256=hasher.hexdigest(),
                                    config=k,train_seed=42,step=step,predict_shape=[16,26])
        release[name]=checked[dest.name]
    if decision['test_eligible']:
        save(root/'state.json',dict(stage='historical_test',frozen=w))
        ck=root/f"{w['config']}42"/f"step-{w['step']}.pt"
        run_replays([(ck,root/'test/winner.npz',42,'test'),(oldck,root/'test/old.npz',42,'test')])
        new,old=(load(root/'test'/f'{s}.json') for s in ('winner','old'))
        assert new['identity']==old['identity'] and new['windows']==3430
        release['historical_test']=dict(winner_score=new['score'],old_score=old['score'],noise=42,windows=3430)
        release['recommended']='confirmed' if new['score']<old['score'] else 'original_5k'
    else:
        release['recommended']='original_5k'
    save(delivery/'weights.json',release)
    return delivery


def movies(delivery,w):
    folder=ROOT/'movies';folder.mkdir(exist_ok=True)
    src=ROOT/f"{w['config']}42"/f"eval-{w['step']}.npz"
    unique_link(src,folder/'diagnostic.npz')
    previous=CACHE/'open_targeted_v1/clips.csv'
    with previous.open() as f:rows=[r for r in csv.DictReader(f) if int(r['clip']) in (5,7,14,16)]
    assert len(rows)==4
    with (folder/'clips.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    execute([script('targeted_clips.py'),inside(folder),'/runs','--comparison',inside(ROOT/'A42/eval-5000.npz')],None,folder/'render.log')
    for p in (folder/'clips').glob('*.mjpg'):
        subprocess.run(['ffmpeg','-loglevel','error','-y','-f','mjpeg','-r','10','-i',str(p),'-an','-threads','2',
                        '-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(p.with_suffix('.mp4'))],check=True)
    unique_link(folder/'clips.csv',delivery/'clips.csv')
    for row in rows:
        p=folder/'clips'/(row['clip'].zfill(2)+'.mp4')
        check=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries',
             'stream=nb_read_frames','-of','default=noprint_wrappers=1:nokey=1',str(p)],text=True).strip()
        assert int(check)==18
        dest=delivery/'clips'/p.name
        dest.parent.mkdir(exist_ok=True)
        # ffmpeg rewrites only the experiment's own video on a report retry.
        if not dest.exists():unique_link(p,dest)


def finish():
    if not (ROOT/'decision.json').exists():confirm()
    decision=load(ROOT/'decision.json');delivery=publish(ROOT,decision)
    save(ROOT/'state.json',dict(stage='reporting'))
    movies(delivery,decision['winner'])
    execute([script('sweep40_report.py'),inside(ROOT)],None,ROOT/'report.log')
    tmp=ROOT/'reports.tgz.tmp'
    with tarfile.open(tmp,'w:gz') as archive:
        for p in sorted(delivery.rglob('*')):
            if p.is_file() and 'weights' not in p.relative_to(delivery).parts:
                archive.add(p,arcname=p.relative_to(delivery))
    os.replace(tmp,ROOT/'reports.tgz')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-validation',action='store_true')
    if parser.parse_args().frozen_validation:precompute()
    else:finish()
