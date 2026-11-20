"""Seal a staged release and publish it atomically on the audit host."""
import hashlib,json,os,shutil,sys,csv
from pathlib import Path
from bimanual import load,save,sha,ROOT
def publish(build,dest):
    if dest.exists():raise FileExistsError(dest)
    staging=dest.parent/(dest.name+'.staging')
    staging.mkdir()
    for src,target in [('verified','data'),('tools','tools'),('review','review')]:
        shutil.copytree(build/src,staging/target,ignore=shutil.ignore_patterns('__pycache__'))
    idx=load(staging/'data/index.json'); checks=load(staging/'data/checks.json');replay=load(staging/'data/replay.json')
    assert len(idx)==replay['records']==31
    old={r['record']:r for r in load(ROOT.parent/'review_r55_bimanual_v1/data/index.json')}
    ledger=load(staging/'review/sessions.json'); provenance=load(staging/'data/provenance.json')
    assert provenance['code']==sha(staging/'tools/bimanual.py') and provenance['clock_code']==sha(staging/'tools/clock_quality.py')
    for r in idx:
        path=staging/'data'/(r['record']+'.json');assert sha(path)==r['sha256']
        if old[r['record']]['approved_windows']:assert old[r['record']]['split']==r['split']
    for task,stats in checks['stats'].items():
        q=[r for r in idx if r['task']==task]
        for split in ('train','validation'):
            assert sum(r['approved_windows'] for r in q if r['split']==split)==stats[split+'_windows']
        directory=staging/'tasks'/task;directory.mkdir(parents=True)
        save(directory/'manifest.json',[dict(record=r['record'],session=r['session'],split=r['split'],windows=r['approved_windows'],
                data='../../data/'+r['record']+'.json',previous_task=old[r['record']]['task']) for r in q])
    save(staging/'review/user_corrections.json',dict(pick_and_place_016=dict(session='UMI004/20261109T021739Z',old_task='pick_and_place',task='screw_turning',authority='user-confirmed'),paper_rubbing_007=dict(session='UMI002/20261109T045458Z',excluded_relative_seconds=[10,130],reason='device relocation and repositioning',authority='user-confirmed')))
    with (staging/'review/sessions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(ledger[0]));w.writeheader();w.writerows(ledger)
    shutil.copyfile(build/'README.md',staging/'README.md')
    files=sorted(p for p in staging.rglob('*') if p.is_file())
    save(staging/'release_sha256.json',{p.relative_to(staging).as_posix():sha(p) for p in files});os.rename(staging,dest)
if __name__=='__main__':publish(*map(Path,sys.argv[1:3]))
