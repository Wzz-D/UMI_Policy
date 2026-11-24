"""Verify finalized comparison manifests against reviewed successes, holds and failed clips."""
import argparse,collections,csv,gzip,hashlib,json
from pathlib import Path
def read(path):
    with (gzip.open(path,'rt',encoding='utf-8-sig') if path.suffix=='.gz' else path.open(encoding='utf-8-sig')) as f:return list(csv.DictReader(f))
def identity(r):return r['device']+'/'+r['session'],int(r['grid_index']),r['phase']
def verify(source,run):
    split=json.loads((run/'split.json').read_bytes());hold=json.loads((source/'window_release.json').read_bytes())
    family=collections.defaultdict(set)
    for k,s in split['sessions'].items():family[split['groups'][k]].add(s)
    assert len(family)==106 and all(len(v)==1 for v in family.values())
    held=set(hold['manual_force_holds']+hold['incomplete'])
    adj=read(source/'delivery-v2-reviewed/adjudicated_clips.csv')
    failures=collections.defaultdict(list)
    for r in adj:
        if r['decision']=='close_failure':failures[r['device']+'/'+r['session']].append((float(r['start_s']),float(r['end_s'])))
    assert sum(map(len,failures.values()))==2
    reference=json.loads((run/'train_retrieval.json').read_bytes())
    assert all(split['sessions'][k]=='train' and k not in held for k in reference['sessions'])
    prior={identity(r) for r in read(source/'delivery-v2-reviewed/main_newton_windows.csv.gz')};assert len(prior)==69382
    tables={};counts={}
    for phase in ('open','close'):
        for sp in ('train','validation','test'):
            for variant in ('core','expanded'):
                label=f'{phase}-{variant}-{sp}';rr=read(run/'manifests'/(label+'.csv.gz'));ids={identity(r) for r in rr}
                assert len(rr)==len(ids) and all(d==phase and split['sessions'][k]==sp and k not in held for k,i,d in ids)
                assert all(i/10>=b or (i+16)/10<a for k,i,d in ids for a,b in failures.get(k,[]))
                tables[variant]=ids;counts[label]=len(ids)
            assert tables['core']=={v for v in prior if v[2]==phase and split['sessions'][v[0]]==sp}
            if sp=='train':assert tables['core']<=tables['expanded']
            else:assert tables['core']==tables['expanded']
    result=dict(groups=len(family),reviewed_success_windows=len(prior),failed_clips_checked=2,train_reference_sessions=len(reference['sessions']),manifest_windows=counts)
    (run/'split_acceptance.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('run',type=Path);a=p.parse_args();verify(a.source,a.run)
