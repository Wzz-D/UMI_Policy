"""Align native measurements and write self-describing per-session arrays and exact RGB requests."""

import collections
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .alignment import FORCE, STEPS, gates
from .geometry import pose9
from .recording import read_numeric
from .settings import NEW, OLD, OUT

CODE = {"open": 0, "close": 1, "paper": 2}
CORE, EXT, WEAK = 1, 2, 3


def support(times, queries):
    right = times.searchsorted(queries)
    assert (right < len(times)).all()
    left = right - (times[right] != queries)
    assert (left >= 0).all()
    dl = queries - times[left]
    dr = times[right] - queries
    assert (dl >= 0).all() and (dr >= 0).all() and max(dl.max(), dr.max()) <= 20_000_000
    return left, right, dl / np.maximum(1, dl + dr)


def relative(p, r, p0, r0):
    inv = r0.swapaxes(-1, -2)
    return pose9((inv @ (p - p0)[..., None])[..., 0], inv @ r)


def packed(data, refs, steps=STEPS):
    anchors = refs[:, 1].max(-1)
    if not len(steps) or steps[0] != 0:
        raise ValueError("The first query must define the current hand frame")
    q = np.concatenate([refs[:, 0].max(-1)[:, None], anchors[:, None] + np.asarray(steps)], axis=1)
    ft = anchors[:, None] + np.asarray(FORCE)
    raw = data["poses"]
    pt = np.array([x[0] for x in raw], np.int64)
    poses = np.array([x[1:] for x in raw], np.float64)
    xyz = poses[:, :, [2, 0, 1]] * [1, -1, 1]
    quat = poses[:, :, [6, 4, 5, 3]] * [-1, 1, -1, 1]
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    i, j, w = support(pt, q)
    mix = w[..., None, None]
    pos = xyz[i] + mix * (xyz[j] - xyz[i])
    qa, qb = quat[i], quat[j]
    dot = (qa * qb).sum(-1, keepdims=True)
    qb = qb * np.where(dot < 0, -1, 1)
    angle = np.arccos(np.clip(np.abs(dot), 0, 1))
    sin = np.sin(angle)
    denom = np.where(sin < 1e-7, 1, sin)
    qa_weight = np.where(sin < 1e-7, 1 - mix, np.sin((1 - mix) * angle) / denom)
    qb_weight = np.where(sin < 1e-7, mix, np.sin(mix * angle) / denom)
    qt = qa * qa_weight + qb * qb_weight
    rot = Rotation.from_quat(qt.reshape(-1, 4)).as_matrix().reshape(*qt.shape[:-1], 3, 3)
    sig = []
    force = []
    for side in data["sensors"]:
        t = np.array([x[0] for x in side], np.int64)
        values = np.array([list(x[1]) + list(x[2]) for x in side], np.float64)
        l, h, a = support(t, q)
        sig.append(values[l] + a[..., None] * (values[h] - values[l]))
        l, h, a = support(t, ft)
        force.append(values[l, 2:] + a[..., None] * (values[h, 2:] - values[l, 2:]))
    signals = np.stack(sig, axis=2)
    local = relative(pos, rot, pos[:, 1:2], rot[:, 1:2])
    pair = relative(pos[:, :2, 1], rot[:, :2, 1], pos[:, :2, 0], rot[:, :2, 0])
    joints = signals[..., :2]
    dq = joints - joints[:, 1:2]
    act = np.concatenate([local[:, 1:], dq[:, 1:], signals[:, 1:, :, 2:]], axis=-1)
    return {
        "anchor_ns": anchors,
        "rgb_ns": refs,
        "action": act.reshape(-1, len(steps), 26).astype("f4"),
        "own_pose9": local[:, :2].astype("f4"),
        "right_in_left": pair.astype("f4"),
        "joint_delta_deg": dq[:, :2].astype("f4"),
        "joint_now_deg": joints[:, 1].astype("f4"),
        "force_N": np.stack(force, axis=2).reshape(-1, 32, 4).astype("f4"),
        "pose_time_ns": pt,
        "floor_pose_wxyz": poses,
    }


def select(j, data):
    tiny = dict(
        data, poses=[x[0] for x in data["poses"]], sensors=[[x[0] for x in s] for s in data["sensors"]]
    )
    pairs, checks = gates(tiny)
    start = data["start"]
    rows = {}
    meta = []
    for i, x in enumerate(j["labels"]):
        counts = collections.Counter()
        task = x["task"]
        if x["low_open_coverage"]:
            status = "open_coverage_below_80"
        elif task != "paper" and not x["core"] and not x["expanded_train"]:
            status = "unconfirmed_or_heldout"
        else:
            status = "processed"
            spans = x["spans"] if x["expanded_train"] or task == "paper" else [[x["a"], x["b"]]]

            def ns(t):
                return start + round(t * 1e9)

            spans = [(ns(a), ns(b)) for a, b in spans]
            foreign = [(ns(a), ns(b)) for a, b in x["foreign"]]
            for t, reason, h, k in checks:
                end = t + STEPS[-1]
                if not any(a <= t and end <= b for a, b in spans):
                    continue
                if any(a < end and b > t for a, b in foreign):
                    reason = "other_label"
                if reason != "ok":
                    counts[reason] += 1
                    continue
                core = x["core"] and ns(x["a"]) <= t and end <= ns(x["b"])
                tier = WEAK if task == "paper" else CORE if core else EXT
                assert t not in rows, (j["session"], x["id"], t)
                rows[t] = (pairs[h], pairs[k], CODE[task], tier, i)
                counts[{CORE: "core", EXT: "expanded", WEAK: "weak"}[tier]] += 1
        meta.append(
            {
                "id": x["id"],
                "task": task,
                "source": x["source"],
                "core": x["core"],
                "span": [x["a"], x["b"]],
                "spans": x["spans"],
                "status": status,
                "counts": dict(counts),
            }
        )
    return [rows[t] for t in sorted(rows)], meta


def export(j):
    key = j["session"]
    stem = key.replace("/", "_")
    receipt = OUT / "receipts" / f"{stem}.json"
    if receipt.exists():
        return
    record = {k: j[k] for k in ("session", "batch", "group", "split", "hold")}
    record.update(windows=0, labels=[])
    if not j["hold"] and any(
        not x["low_open_coverage"] and (x["core"] or x["expanded_train"] or x["task"] == "paper")
        for x in j["labels"]
    ):
        ap = OLD if j["batch"] == "nov22" else NEW

        folder = ap / "sessions" / key
        files = sorted((ap.parent / "raw" / key).glob("*/data.mcap"))
        quality = json.loads((folder / "quality.json").read_bytes())
        assert len(files) == quality["chunks"] and files
        data = read_numeric(files, quality, folder)
        rows, record["labels"] = select(j, data)
        if rows:
            refs = np.asarray([[x[0], x[1]] for x in rows], np.int64)
            arr = packed(data, refs)
            arr.update(
                task=np.array([x[2] for x in rows], "u1"),
                tier=np.array([x[3] for x in rows], "u1"),
                label_index=np.array([x[4] for x in rows], "i4"),
                start_ns=np.int64(data["start"]),
            )
            dest = OUT / "numeric" / f"{stem}.npz"
            tmp = dest.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **arr)
            tmp.replace(dest)
            req = {hand: np.unique(refs[:, :, h]).tolist() for h, hand in enumerate(("left", "right"))}
            (OUT / "requests" / f"{stem}.json").write_text(json.dumps(req, separators=(",", ":")))
            record.update(
                windows=len(rows),
                start_ns=data["start"],
                end_ns=quality["end"],
                frames=sum(map(len, req.values())),
                raw_chunks=[p.parent.name for p in files],
            )
    else:
        record["labels"] = [
            {
                "id": x["id"],
                "task": x["task"],
                "source": x["source"],
                "status": "held"
                if j["hold"]
                else "open_coverage_below_80"
                if x["low_open_coverage"]
                else "unconfirmed_or_heldout",
                "counts": {},
            }
            for x in j["labels"]
        ]
    tmp = receipt.with_suffix(".part")
    tmp.write_text(json.dumps(record, separators=(",", ":")))
    tmp.replace(receipt)
