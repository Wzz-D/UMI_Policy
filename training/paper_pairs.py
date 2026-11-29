"""Build shared paper windows and the two action grids from calibrated recordings."""
import bisect
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from newton_preprocessing.alignment import STEPS, MS, bracket
from newton_preprocessing.dataset import Dataset
from newton_preprocessing.numeric import packed
from newton_preprocessing.recording import read_numeric
from newton_preprocessing.settings import OLD, NEW
from opening_cache import OUT, ROOT, session


def extend(arg):
    split, entry, offset, plan = arg
    key = entry["session"].replace("/", "_")
    audit = OLD if plan["batch"] == "nov22" else NEW
    folder = audit/"sessions"/entry["session"]
    files = sorted((audit.parent/"raw"/entry["session"]).glob("*/data.mcap"))
    quality = json.loads((folder/"quality.json").read_bytes())
    assert len(files) == quality["chunks"] and files
    data = read_numeric(files,quality,folder)
    clocks = [[x[0] for x in arr] for arr in [data["poses"], *data["sensors"]]]
    cuts = sorted(data["cuts"])
    blocks = sorted(data["blocked"])
    merged = []
    for a,b in blocks:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b,merged[-1][1])
        else:
            merged.append([a,b])
    ends = [b for a,b in merged]
    start = data["start"]
    def times(spans):
        return [(start+round(a*1e9),start+round(b*1e9)) for a,b in spans]
    bounds = [(times(l["spans"]),times(l["foreign"])) for l in plan["labels"]]
    with np.load(ROOT/"numeric"/(key+".npz")) as z:
        native = np.array(entry["rows"])
        anchors, refs, labels = [z[k][native] for k in ("anchor_ns","rgb_ns","label_index")]
        keep = []
        for i,t in enumerate(anchors):
            end = int(t) + 1600*MS
            spans,foreign = bounds[labels[i]]
            seg = bisect.bisect_right(cuts,t)
            lo = cuts[seg-1] if seg else -1
            hi = cuts[seg] if seg<len(cuts) else 2**63-1
            j = bisect.bisect_left(ends,t+1500*MS-20*MS)
            if (end < hi and any(a<=t and end<=b for a,b in spans)
                    and not any(a<end and b>t for a,b in foreign)
                    and (j==len(merged) or merged[j][0]>end+20*MS)
                    and all(bracket(clock,end,lo,hi) for clock in clocks)):
                keep.append(i)
        if not keep:
            return None
        ids = np.array(keep)
        seq = packed(data,refs[ids],steps=[*STEPS,1600*MS])["action"]
        np.testing.assert_allclose(seq[:,:16],z["action"][native[ids]],rtol=1e-6,atol=1e-6)
    subset = dict(entry,rows=native[ids].tolist(),count=len(ids))
    session((split,subset,offset+keep[0]),task="paper")
    dest = OUT/"cache"/split/key
    np.save(dest/"last1600.npy",seq[:,-1])
    np.save(dest/"anchors.npy",anchors[ids])
    subset["source_count"]=len(native)
    return subset


def main():
    plan=json.loads((ROOT/"plan.json").read_bytes())
    manifest={}
    for split in ("train","validation","test"):
        entries=Dataset(ROOT,"paper",split).entries
        offsets=np.cumsum([0]+[e["count"] for e in entries])
        with ProcessPoolExecutor(max_workers=12) as pool:
            rows=list(pool.map(extend,[(split,e,int(i),plan[e["session"]]) for e,i in zip(entries,offsets)]))
        manifest[split]=[e for e in rows if e]
        print(split,"retained",sum(e["count"] for e in manifest[split]),"of",offsets[-1],flush=True)
    raw=json.dumps(manifest,separators=(",",":")).encode()
    (OUT/"windows.json").write_bytes(raw)
    print("shared manifest",hashlib.sha256(raw).hexdigest(),flush=True)


if __name__=="__main__":
    main()
