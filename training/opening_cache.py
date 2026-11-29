"""Build a split-local clean RGB cache and align numeric rows to public reader order."""
import io
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from newton_preprocessing.dataset import Dataset, HANDS

ROOT = Path("/data")
OUT = Path("/runout")
FIELDS = ("own_pose9","right_in_left","joint_delta_deg","joint_now_deg","force_N","action")


def session(job, task="open"):
    split, entry, start = job
    key = entry["session"].replace("/", "_")
    folder = OUT/"cache"/split/key
    folder.mkdir(parents=True, exist_ok=True)
    rows = entry["rows"]
    with np.load(ROOT/"numeric"/(key+".npz")) as z:
        refs = z["rgb_ns"][rows]
        arrays = {k:z[k][rows] for k in FIELDS}
    unique, inverse = np.unique(refs.reshape(-1,2),axis=0,return_inverse=True)
    # Deduplicate timestamps independently because two pairs can share one wrist frame.
    indices = np.empty_like(unique)
    with zipfile.ZipFile(ROOT/"rgb"/(key+".zip")) as archive:
        for h, hand in enumerate(HANDS):
            times, indices[:,h] = np.unique(unique[:,h],return_inverse=True)
            pixels = np.lib.format.open_memmap(folder/(hand+".npy"), mode="w+",
                dtype="uint8", shape=(len(times),224,224,3))
            for i,t in enumerate(times):
                with Image.open(io.BytesIO(archive.read(f"{hand}/{t}.jpg"))) as im:
                    pixels[i] = np.asarray(im.convert("RGB"))
            pixels.flush()
            del pixels
    ids = indices[inverse.reshape(-1)].reshape(refs.shape)
    np.savez(folder/"rows.npz", **arrays, ids=ids)
    reader = Dataset(ROOT,task,split)
    sample = reader[start]
    expected = sample["obs"]
    for h,hand in enumerate(HANDS):
        np.testing.assert_array_equal(np.load(folder/(hand+".npy"),mmap_mode="r")[ids[0,:,h]], expected["rgb"][:,h])
    for field in FIELDS:
        np.testing.assert_array_equal(arrays[field][0],sample["action"] if field=="action" else expected[field])
    reader.close()
    return len(rows)


def build(split):
    entries = Dataset(ROOT,"open",split).entries
    offsets = np.cumsum([0]+[e["count"] for e in entries])
    with ProcessPoolExecutor(max_workers=16) as pool:
        count = sum(pool.map(session,[(split,e,int(i)) for e,i in zip(entries,offsets)]))
    assert count=={"train":95431,"validation":4429,"test":4044}[split]
    (OUT/"cache"/split/"ready.json").write_text(json.dumps(dict(count=count,sessions=len(entries))))


class Cached:
    def __init__(self,split,entries=None):
        self.entries = Dataset(ROOT,"open",split).entries if entries is None else entries
        self.groups = np.repeat([e["group"] for e in self.entries],[e["count"] for e in self.entries])
        self.ends = np.cumsum([e["count"] for e in self.entries])
        self.images = []
        values = {k:[] for k in (*FIELDS,"ids")}
        for e in self.entries:
            folder = OUT/"cache"/split/e["session"].replace("/","_")
            self.images.append([np.load(folder/(h+".npy"),mmap_mode="r") for h in HANDS])
            with np.load(folder/"rows.npz") as z:
                for k in values:
                    values[k].append(z[k])
        self.values = {k:np.concatenate(v) for k,v in values.items()}

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self,i):
        session_id = np.searchsorted(self.ends,i,side="right")
        ids = self.values["ids"][i]
        rgb = np.stack([self.images[session_id][h][ids[:,h]] for h in range(2)],axis=1)
        return dict(image=rgb, **{k:self.values[k][i] for k in FIELDS})


if __name__=="__main__":
    import sys
    for item in sys.argv[1:]:
        build(item)
