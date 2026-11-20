"""Produce per-session inference-precision and quantized fingerprints across Python versions."""
import hashlib,sys,struct,itertools,collections
from pathlib import Path
from bimanual import load,save
from bimanual_dataset import action
def audit(root):
    result={}
    for r in load(root/'index.json'):
        d=load(root/(r['record']+'.json')); f32=hashlib.sha256(); rounded=hashlib.sha256()
        for i,e in d['windows']:
            if e<0:continue
            for offset in range(1,17):
                a=action(d,i,offset)
                f32.update(struct.pack('<22f',*[0 if abs(x)<1e-12 else x for x in a]))
                rounded.update(struct.pack('<22q',*[round(x*1e7) for x in a]))
        result[r['record']]=[f32.hexdigest(),rounded.hexdigest()]
    return result
if __name__=='__main__':save(Path(sys.argv[2]),audit(Path(sys.argv[1])))
