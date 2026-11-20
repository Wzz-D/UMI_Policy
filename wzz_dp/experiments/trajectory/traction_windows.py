"""Choose deterministic, separated windows for the trajectory reproduction experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
from wzz_dp.data import Dataset


def select(out):
    ds = Dataset('pick_and_place','train')
    rng = np.random.default_rng(42)
    windows = []
    for name in ('pick_and_place_001','pick_and_place_014'):
        k = ds.names.index(name)
        d = ds.records[k]
        offset = ds.ends[k-1] if k else 0
        times = d['grid'][d['anchor']]
        peak = np.linalg.norm(d['action'].reshape(-1,16,2,13)[...,:3],axis=-1).max(axis=(1,2))
        candidates = []
        for i,t in enumerate(times):
            if not candidates or t-times[candidates[-1]] >= 2_000_000_000:
                candidates.append(i)
        ranked = sorted(candidates,key=lambda i:(peak[i],i))
        for quartile,group in enumerate(np.array_split(ranked,4)):
            for i in rng.choice(group,8,replace=False):
                windows.append(dict(record=name,index=int(offset+i),anchor_ns=int(times[i]),
                                    displacement_quartile=quartile+1,peak_translation_mm=float(peak[i]*1000)))
    windows.sort(key=lambda w:(w['record'],w['anchor_ns']))
    manifest = dict(task=ds.task,data_version=ds.version,seed=42,windows=windows)
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('x') as f:
        json.dump(manifest,f,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    select(p.parse_args().out)
