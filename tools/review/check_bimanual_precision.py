"""Check numeric effect of Python 3.12+ compensated sum against replayed 3.10 labels."""
import hashlib,struct,sys
from pathlib import Path
import numpy as np
import bimanual
from bimanual_dataset import action
def sequential(values):
    out=0
    for v in values:out+=v
    return out
def main(root):
    h=hashlib.sha256();max64=max32=0.; unequal32=0
    for r in bimanual.load(root/'index.json'):
        d=bimanual.load(root/(r['record']+'.json'));anchors=[i for i,e in d['windows'] if e>=0]
        if not anchors:continue
        def values():return np.array([action(d,i,o) for i in anchors for o in range(1,17)],dtype='<f8')
        actual=values();bimanual.sum=sequential
        try:legacy=values()
        finally:del bimanual.sum
        h.update(legacy.tobytes());max64=max(max64,float(np.abs(legacy-actual).max()))
        x,y=actual.astype('f4'),legacy.astype('f4');unequal32+=int(np.count_nonzero(x!=y));max32=max(max32,float(np.abs(x-y).max()))
    remote=bimanual.load(root/'replay.json')['actions_sha256']
    if h.hexdigest()!=remote:raise RuntimeError('Sequential sum does not explain difference')
    report=dict(server_hash_reproduced=True,max_abs_float64=max64,max_abs_float32=max32,differing_float32_values=unequal32,server_actions_sha256=remote)
    bimanual.save(root/'cross_platform.json',report);print(report)
if __name__=='__main__':main(Path(sys.argv[1]))
