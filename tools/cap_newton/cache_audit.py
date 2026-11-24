"""Verify image availability, causal timing and physical units for every released anchor."""
import hashlib,json,os,zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
root=Path('/runs')
def one(k):
    nfile=root/'numeric'/(k.replace('/','_')+'.npz')
    with np.load(nfile) as z:
        anchors=z['anchor'];grid=z['grid'];refs=z['refs'];wanted=np.unique(np.concatenate([anchors-1,anchors]))
        clocks=refs[wanted];age=grid[wanted,None]-clocks
        assert (age>=0).all() and (age<=100_000_000).all() and (np.abs(clocks[:,0]-clocks[:,1])<=50_000_000).all()
        assert np.array_equal(grid[anchors+16]-grid[anchors],np.full(len(anchors),1_600_000_000))
        assert np.isfinite(z['action']).all() and np.isfinite(z['hist']).all()
    with zipfile.ZipFile(root/'rgb'/(k.replace('/','_')+'.zip')) as f:
        for h,side in enumerate(('left','right')):
            ts=np.unique(clocks[:,h])
            assert all(f'{side}/{t}' in f.NameToInfo for t in ts)
            with f.open(f'{side}/{ts[len(ts)//2]}') as buf,Image.open(buf) as im:
                im.load();assert im.mode=='RGB' and im.height==224
    return dict(session=k,anchors=len(anchors),max_video_age_ms=float(age.max()/1e6),max_stereo_skew_ms=float(np.max(np.abs(clocks[:,0]-clocks[:,1]))/1e6),numeric_sha256=hashlib.sha256(nfile.read_bytes()).hexdigest())
if __name__=='__main__':
    index=(root/'index.json').read_bytes();keys=sorted({k for table in json.loads(index)['tables'].values() for k in table})
    with ThreadPoolExecutor(6) as pool:rows=list(pool.map(one,keys))
    result=dict(checked_sessions=len(rows),unique_anchors=sum(r['anchors'] for r in rows),max_video_age_ms=max(r['max_video_age_ms'] for r in rows),max_stereo_skew_ms=max(r['max_stereo_skew_ms'] for r in rows),force_unit='N',index_sha256=hashlib.sha256(index).hexdigest(),sessions=rows)
    tmp=root/'cache_acceptance.tmp';tmp.write_text(json.dumps(result,indent=2));tmp.replace(root/'cache_acceptance.json')
