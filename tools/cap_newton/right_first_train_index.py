"""Freeze segment-valid observed pose history lengths on the exact previously cached grid."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def build(root,cache,audit):
    out=root/'history.npz'
    if out.exists():
        return
    all_tables=json.loads((cache/'index.json').read_bytes())['tables']
    tables={split:all_tables['open-core/'+split] for split in ('train','validation','test')}
    arrays={};coverage={}
    for split,records in tables.items():
        full=total=0
        for key,indices in records.items():
            if not indices:continue
            name=key.replace('/','_')
            if name not in arrays:
                with gzip.open(audit/'sessions'/key/'grid.json.gz','rt') as f:
                    rows=json.load(f)
                with np.load(cache/'numeric'/(name+'.npz')) as f:
                    ticks=f['grid']
                np.testing.assert_array_equal(ticks,[r['t'] for r in rows])
                span=np.zeros(len(ticks),dtype=np.int8)
                for i,r in enumerate(rows):
                    if not r['ok']:continue
                    linked=(i>0 and ticks[i]-ticks[i-1]==100_000_000 and rows[i-1]['segment']==r['segment'])
                    span[i]=min(4,span[i-1]+1) if linked else 1
                arrays[name]=span;arrays[name+'_bounds']=ticks[[0,-1]]
            n=arrays[name][np.asarray(indices,dtype='i8')]
            assert np.all(n>=2)
            full+=int((n>=4).sum());total+=len(n)
        coverage[split]={'full':full,'all':total}
    tmp=out.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(out)
    coverage['sha256']=hashlib.sha256(out.read_bytes()).hexdigest()
    (root/'history_coverage.json').write_text(json.dumps(coverage,indent=2))
    print(coverage,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    a=p.parse_args();build(a.root,Path('/runs'),Path('/audit'))
