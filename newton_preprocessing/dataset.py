"""Read the release as Dataset(root, 'open'|'close'|'paper', split, augment=False)."""

import bisect
import io
import json
import os
import random
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

VERSION = "newton-caps-paper-v1"
HANDS = ("left", "right")
FIELDS = (
    "anchor_ns",
    "rgb_ns",
    "action",
    "own_pose9",
    "right_in_left",
    "joint_delta_deg",
    "joint_now_deg",
    "force_N",
    "tier",
    "label_index",
)
TIERS = {1: "confirmed_core", 2: "supported_extension", 3: "task_level_weak"}


def train_frames(frames):
    # Sample one crop and one colour transform per wrist for its entire history.
    result = np.empty_like(frames)
    for h in range(2):
        size = int(224 * 0.95)
        x, y = random.randrange(225 - size), random.randrange(225 - size)
        factors = [random.uniform(0.9, 1.1) for _ in range(3)]
        for i in range(len(frames)):
            img = (
                Image.fromarray(frames[i, h])
                .crop((x, y, x + size, y + size))
                .resize((224, 224), Image.Resampling.BILINEAR)
            )
            for effect, factor in zip(
                (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color), factors
            ):
                img = effect(img).enhance(factor)
            result[i, h] = np.asarray(img)
    return result


class Dataset:
    def __init__(self, root, task, split, augment=False):
        self.root = Path(root)
        index = json.loads((self.root / "index.json").read_bytes())
        if index["version"] != VERSION:
            raise ValueError(index["version"])
        if augment and split != "train":
            raise ValueError("Augmentation requires train split")
        self.entries = index["tasks"][task][split]
        self.ends = np.cumsum([r["count"] for r in self.entries]).tolist()
        self.augment = augment
        self._key = self._zip = self._arrays = None
        self._pid = os.getpid()

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def close(self):
        if self._zip:
            self._zip.close()
        self._key = self._zip = self._arrays = None

    def __getstate__(self):
        return dict(vars(self), _key=None, _zip=None, _arrays=None)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        e = bisect.bisect_right(self.ends, index)
        r = self.entries[e]
        ordinal = index - (self.ends[e - 1] if e else 0)
        row = r["rows"][ordinal]
        key = r["session"].replace("/", "_")
        if self._key != key or self._pid != os.getpid():
            self.close()
            with np.load(self.root / "numeric" / (key + ".npz"), allow_pickle=False) as src:
                self._arrays = {k: src[k] for k in FIELDS}
            self._zip = zipfile.ZipFile(self.root / "rgb" / (key + ".zip"))
            self._key = key
            self._pid = os.getpid()
        a = self._arrays
        refs = a["rgb_ns"][row]
        rgb = []
        for times in refs:
            pair = []
            for hand, t in zip(HANDS, times):
                with Image.open(io.BytesIO(self._zip.read(f"{hand}/{t}.jpg"))) as im:
                    pair.append(np.asarray(im.convert("RGB")))
            rgb.append(pair)
        rgb = np.asarray(rgb)
        obs = {
            k: a[k][row]
            for k in ("own_pose9", "right_in_left", "joint_delta_deg", "joint_now_deg", "force_N")
        }
        obs["rgb"] = train_frames(rgb) if self.augment else rgb
        return {
            "obs": obs,
            "action": a["action"][row],
            "anchor_ns": a["anchor_ns"][row],
            "rgb_ns": refs,
            "session": r["session"],
            "group": r["group"],
            "batch": r["batch"],
            "tier": TIERS[int(a["tier"][row])],
            "label_id": r["labels"][int(a["label_index"][row])],
        }
