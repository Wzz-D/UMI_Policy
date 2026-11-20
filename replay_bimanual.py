from pathlib import Path
from collections import Counter
import hashlib,json,struct,subprocess,sys
from bimanual import load,save,sha
from bimanual_dataset import BimanualDataset,action,record
root,replay=map(Path,sys.argv[1:3])
idx=load(root/'index.json')
def digest(base):
    h=hashlib.sha256()
    for row in idx:
        p=base/(row['record']+'.json'); assert sha(p)==row['sha256'];d=load(p)
        for i,e in d['windows']:
            if e>=0:
                for o in range(1,17):h.update(struct.pack('<22d',*action(d,i,o)))
    return h.hexdigest()
assert sha(root/'index.json')==sha(replay/'index.json') and sha(root/'provenance.json')==sha(replay/'provenance.json')
a,b=digest(root),digest(replay);assert a==b
rgb={};ds=BimanualDataset(root,'train')
for j,(path,i,e) in enumerate(ds.samples):
    task=record(path)['task']
    if task in rgb:continue
    s=ds[j];buf=b''.join(bytes(p) for pair in s['rgb'] for p in pair)
    assert len(buf)==4*168*224*3 and len(s['state'][0])==35 and len(s['action'][0])==22 and len(s['action'])==16
    rgb[task]=dict(record=s['record'],time=s['anchor_ns'],rgb_sha256=hashlib.sha256(buf).hexdigest())
assert len(rgb)==4
save(root/'replay.json',dict(records=len(idx),actions_sha256=a,ffmpeg=subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0],rgb_samples=rgb))
