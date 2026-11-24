"""Freeze nearby sessions together; match per-device window and session fractions."""
import csv,gzip,itertools,json,sys
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

def read(p):
    with (gzip.open(p,'rt',encoding='utf-8-sig') if p.suffix=='.gz' else p.open(encoding='utf-8-sig')) as f:return list(csv.DictReader(f))
def make(root):
    session_table=root/'sessions.csv'
    if not session_table.is_file():session_table=root/'delivery/sessions.csv'
    ss=read(session_table);stats=defaultdict(lambda:np.zeros(6,dtype=int))
    for off,tier in [(0,'main'),(2,'expanded')]:
        for r in read(root/'delivery-v2-reviewed'/(tier+'_newton_windows.csv.gz')):
            v=stats[r['device'],r['session']];v[off+int(r['phase']=='close')]+=1;v[4+off//2]=1
    groups={};result={}
    for d in sorted({r['device'] for r in ss}):
        prev=None;blocks=[]
        for r in sorted((r for r in ss if r['device']==d),key=lambda r:r['session']):
            s=r['session'];t=datetime.strptime(s,'%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc).timestamp()
            if prev is None or t-prev>=60:blocks.append([])
            blocks[-1].append(s);prev=t+float(r['duration_s'])
        vectors=np.array([sum((stats[d,s] for s in block),np.zeros(6,int)) for block in blocks])
        active=np.flatnonzero(vectors[:,5]);candidates=[]
        for n in range(1,min(5,len(active))+1):
            comb=np.array(list(itertools.combinations(active.tolist(),n)))
            scores=((((vectors[comb].sum(1)/vectors.sum(0))-.10)*[1.5,1.5,1,1,1,1])**2).sum(1)
            candidates.extend(zip(scores, map(tuple,comb.tolist())))
        candidates.sort();best=float('inf');pair=None
        for i,(v,first) in enumerate(candidates):
            if 2*v>best:break
            for w,second in itertools.islice(candidates,i+1,None):
                if v+w>best:break
                if set(first).isdisjoint(second):
                    if v+w<best:best=v+w;pair=(first,second)
                    break
        for j,block in enumerate(blocks):
            split='validation' if j in pair[0] else 'test' if j in pair[1] else 'train'
            for s in block:result[d+'/'+s]=split;groups[d+'/'+s]=d+'-'+str(j)
    summary={sp:sum((stats[tuple(k.split('/'))] for k,v in result.items() if v==sp),np.zeros(6,int)).tolist() for sp in ('train','validation','test')}
    return dict(sessions=result,groups=groups,summary=summary)
if __name__=='__main__':
    doc=make(Path(sys.argv[1]));Path(sys.argv[2]).write_text(json.dumps(doc,indent=2));print(doc['summary'])
