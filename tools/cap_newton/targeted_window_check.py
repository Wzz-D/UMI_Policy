"""Trace the 24 inspected windows back through the audited native streams."""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def check(folder, audit):
    sys.path.insert(0,str(audit))
    from force_window import build_window
    with (folder/'clips.csv').open() as f:
        rows=list(csv.DictReader(f))
    with np.load(folder/'diagnostic.npz') as d:
        gt,idx,anchor,hold = (d[k] for k in ('gt','grid_index','anchor_ns','hold'))
    worst={k:0. for k in ('history_N','anchor_degrees','anchor_N','labels')}
    for row in rows:
        j=int(row['index'])
        name=row['session']
        ref=build_window(audit/'sessions'/name.replace('_','/',1),int(idx[j]))
        with np.load(folder.parent/'numeric'/(name+'.npz')) as d:
            pos=int(np.searchsorted(d['anchor'],idx[j]))
            assert d['anchor'][pos]==idx[j]
            fields={'history_N':(d['hist'][pos],ref['tactile_N']),
                    'anchor_degrees':(hold[j,0,:,9:11],ref['state'][-1,[9,10,20,21]].reshape(2,2)),
                    'anchor_N':(hold[j,0,:,11:13],ref['tactile_N'][:,-1].reshape(2,2)),
                    'labels':(gt[j],ref['action'].reshape(16,2,13))}
            for k,(actual,wanted) in fields.items():
                np.testing.assert_allclose(actual,wanted,atol=2e-5,rtol=1e-6)
                worst[k]=max(worst[k],float(np.abs(actual-wanted).max()))
            np.testing.assert_array_equal(d['refs'][idx[j]-1:idx[j]+1],ref['video_ns'])
        np.testing.assert_array_equal(ref['action_ns'],anchor[j]+100_000_000*np.arange(1,17))
    result=dict(sessions=len(set(r['session'] for r in rows)),windows=len(rows),max_abs=worst)
    print(json.dumps(result,indent=2))
    (folder/'window_check.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    check(Path(sys.argv[1]),Path(sys.argv[2]))
