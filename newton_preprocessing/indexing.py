"""Read every numeric file, compare the preflight and independent pose reconstructions."""

import collections
import json

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .dataset import TIERS, VERSION
from .geometry import pose9, rotation6d_to_matrix
from .numeric import CODE
from .planning import SPLITS, save
from .settings import FIXTURES, OUT, PREFLIGHT

SHAPES = {
    "action": (16, 26),
    "own_pose9": (2, 2, 9),
    "right_in_left": (2, 9),
    "joint_delta_deg": (2, 2, 2),
    "joint_now_deg": (2, 2),
    "force_N": (32, 4),
}
ACTION_OFFSETS = np.arange(16, dtype=np.int64) * 100000000
FORCE_OFFSETS = [-round(i * 1e9 / 60) for i in reversed(range(32))]


def assert_rot6(v):
    a, b = np.split(v, 2, axis=-1)
    assert np.max(np.abs((a * b).sum(-1))) < 1e-5
    assert np.max(np.abs((a * a).sum(-1) - 1)) < 1e-5 and np.max(np.abs((b * b).sum(-1) - 1)) < 1e-5


def raw_roundtrip(z, anchor, refs, actions, own, inter):
    pt = z["pose_time_ns"]
    src = z["floor_pose_wxyz"]
    n = len(anchor)
    posmax = rotmax = 0.0
    for i in np.unique(np.linspace(0, n - 1, min(n, 3), dtype=int)):
        times = np.r_[refs[i, 0].max(), anchor[i] + ACTION_OFFSETS]
        # Use the SciPy SLERP implementation independent from the vectorised writer.
        lo = int(max(0, pt.searchsorted(times[0]) - 1))
        hi = int(min(len(pt), pt.searchsorted(times[-1], "right") + 1))
        sample_t = pt[lo:hi] - times[0]
        data = src[lo:hi]
        # Reversed clocks elsewhere in the raw stream can duplicate timestamps.
        # The local window's timing gates forbid such discontinuities.
        assert np.all(np.diff(sample_t) > 0)
        wrist_p = []
        wrist_r = []
        for h in range(2):
            pos = data[:, h, :3][:, [2, 0, 1]] * [1, -1, 1]
            quat = data[:, h, 3:][:, [3, 1, 2, 0]] * [-1, 1, -1, 1]
            p = np.stack(
                [np.interp(times - times[0], sample_t, pos[:, dim]) for dim in range(3)], axis=-1
            )
            r = Slerp(sample_t / 1.0e9, Rotation.from_quat(quat))((times - times[0]) / 1.0e9).as_matrix()
            wrist_p.append(p)
            wrist_r.append(r)
            for v, want_p, want_r in [(actions[i, :, h, :9], p[1:], r[1:]), (own[i, :, h], p[:2], r[:2])]:
                got_p = p[1] + (r[1] @ v[..., :3, None])[..., 0]
                got_r = r[1] @ rotation6d_to_matrix(v[..., 3:].astype(float))
                posmax = max(posmax, float(np.linalg.norm(got_p - want_p, axis=-1).max()))
                rotmax = max(
                    rotmax,
                    float(
                        np.rad2deg(
                            Rotation.from_matrix(got_r.swapaxes(-1, -2) @ want_r).magnitude()
                        ).max()
                    ),
                )
        rp = wrist_p[0][:2] + (wrist_r[0][:2] @ inter[i, :, :3, None])[..., 0]
        rr = wrist_r[0][:2] @ rotation6d_to_matrix(inter[i, :, 3:].astype(float))
        posmax = max(posmax, float(np.linalg.norm(rp - wrist_p[1][:2], axis=-1).max()))
        rotmax = max(
            rotmax,
            float(
                np.rad2deg(Rotation.from_matrix(rr.swapaxes(-1, -2) @ wrist_r[1][:2]).magnitude()).max()
            ),
        )
    assert posmax < 1e-6 and rotmax < 1e-4, (posmax, rotmax)
    return posmax, rotmax


def accumulate(stats, key, x):
    x = x.reshape(-1, x.shape[-1]).astype("f8")
    if key not in stats:
        stats[key] = [0, 0.0, 0.0, x.min(0), x.max(0)]
    s = stats[key]
    s[0] += len(x)
    s[1] += x.sum(0)
    s[2] += (x * x).sum(0)
    s[3] = np.minimum(s[3], x.min(0))
    s[4] = np.maximum(s[4], x.max(0))


def build_index(selected, partial=False):
    identity = np.array([1, 0, 0, 0, 1, 0])
    rz = rotation6d_to_matrix(np.array([0.0, 1.0, 0.0, -1.0, 0.0, 0.0]))
    np.testing.assert_equal(rz @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])
    np.testing.assert_equal(pose9(np.zeros(3), rz)[3:], [0.0, 1.0, 0.0, -1.0, 0.0, 0.0])
    selected = set(selected)
    pre = json.loads(PREFLIGHT.read_bytes())
    expected = {
        r["session"]: {int(v) for v in r["anchor_runs_ns"]}
        for r in pre
        if r["session"] in selected
        and r["tier"] == "core"
        and r["windows"]
        and r["covered_seconds"] >= 0.8 * r["label_seconds"]
    }
    golden = {
        (r["session"], int(r["anchor_ns"])): r
        for r in json.loads((FIXTURES / "golden_numeric.json").read_bytes())
        if r["session"] in selected
    }
    matched = []
    idx = {k: {s: [] for s in SPLITS} for k in CODE}
    totals = collections.defaultdict(collections.Counter)
    groups = collections.defaultdict(set)
    stats = {task: {} for task in CODE}
    maxerr = np.zeros(2)
    holds = collections.Counter()
    skipped = collections.Counter()
    receipts = sorted((OUT / "receipts").glob("*.json"))
    jobs = json.loads((OUT / "plan.json").read_bytes())
    assert {f.stem.replace("_", "/", 1) for f in receipts} == selected
    records = frames = checked = 0
    for f in receipts:
        r = json.loads(f.read_bytes())
        key = r["session"]
        groups[r["split"]].add(r["group"])
        holds.update(r["hold"])
        skipped.update(x["status"] for x in r["labels"] if x["status"] != "processed")
        if not r["windows"]:
            continue
        records += 1
        frames += r["frames"]
        split = r["split"]
        with np.load(OUT / "numeric" / (f.stem + ".npz"), allow_pickle=False) as z:
            anchor, refs, task, tier, labels = [
                z[k] for k in ("anchor_ns", "rgb_ns", "task", "tier", "label_index")
            ]
            assert (
                np.all(np.diff(anchor) > 0)
                and refs.shape == (len(anchor), 2, 2)
                and r["windows"] == len(anchor)
            )
            np.testing.assert_equal(refs[:, 1].max(-1), anchor)
            assert np.max(abs(refs[:, :, 0] - refs[:, :, 1])) <= 17_000_000
            assert np.max(abs(anchor - refs[:, 0].max(-1) - round(1e9 / 6))) <= 17_000_000
            a = {name: z[name] for name in SHAPES}
            for name, shape in SHAPES.items():
                assert a[name].shape == (len(anchor), *shape) and np.isfinite(a[name]).all()
            act = a["action"].reshape(-1, 16, 2, 13)
            own = a["own_pose9"]
            inter = a["right_in_left"]
            for v in (own[..., 3:], inter[..., 3:], act[..., 3:9]):
                assert_rot6(v)
            for v in (own[:, 1], act[:, 0, :, :9]):
                assert np.max(abs(v[..., :3])) < 1e-6 and np.max(abs(v[..., 3:] - identity)) < 1e-5
            assert np.max(abs(act[:, 0, :, 9:11])) == 0 and np.max(abs(a["joint_delta_deg"][:, 1])) == 0
            np.testing.assert_array_equal(act[:, 0, :, 11:].reshape(-1, 4), a["force_N"][:, -1])
            maxerr = np.maximum(maxerr, raw_roundtrip(z, anchor, refs, act, own, inter))
            checked += min(3, len(anchor))
            for (s, t), sample in golden.items():
                if s != key:
                    continue
                i = anchor.searchsorted(t)
                assert i < len(anchor) and anchor[i] == t
                np.testing.assert_allclose(a["action"][i], sample["action"], atol=1e-6, rtol=1e-6)
                np.testing.assert_allclose(a["force_N"][i], sample["forces"], atol=1e-6, rtol=1e-6)
                np.testing.assert_array_equal(refs[i], np.array(sample["rgb_ns"], dtype=np.int64))
                matched.append(s)
            seen_open = set(anchor[(task == CODE["open"]) & (tier == 1)].tolist())
            assert seen_open == expected.pop(key, set()), key
            for name, c in CODE.items():
                ids = np.flatnonzero(task == c)
                if not len(ids):
                    continue
                allowed = (3,) if name == "paper" else (1, 2) if split == "train" else (1,)
                assert set(tier[ids]) <= set(allowed)
                for n in np.unique(labels[ids]):
                    x = jobs[key]["labels"][int(n)]
                    mask = (labels == n) & (task == c)
                    windows = anchor[mask]
                    assert x["task"] == name
                    for num in set(tier[mask]):
                        spans = [(x["a"], x["b"])] if num == 1 else x["spans"]
                        t = anchor[mask & (tier == num)]
                        inside = np.zeros(len(t), dtype=bool)
                        for left, right in spans:
                            inside |= (t >= r["start_ns"] + round(left * 1e9)) & (
                                t + 1500000000 <= r["start_ns"] + round(right * 1e9)
                            )
                        assert inside.all()
                    for left, right in x["foreign"]:
                        assert not np.any(
                            (windows < r["start_ns"] + round(right * 1e9))
                            & (windows + 1500000000 > r["start_ns"] + round(left * 1e9))
                        )
                entry = {k: r[k] for k in ("session", "batch", "group")}
                entry.update(count=len(ids), rows=ids.tolist(), labels=[x["id"] for x in r["labels"]])
                idx[name][split].append(entry)
                cnt = totals[name + "/" + split]
                cnt["windows"] += len(ids)
                cnt["sessions"] += 1
                for n in allowed:
                    cnt[TIERS[n]] += int((tier[ids] == n).sum())
                if split == "train":
                    for field, v in a.items():
                        sample = v[ids]
                        if field in ("own_pose9", "joint_delta_deg", "joint_now_deg"):
                            sample = sample.reshape(*sample.shape[:-2], -1)
                        accumulate(stats[name], field, sample)
    assert not expected and len(matched) == len(golden)
    assert not any(groups[a] & groups[b] for i, a in enumerate(SPLITS) for b in SPLITS[i + 1 :])
    if not partial:
        for task in CODE:
            for split in SPLITS:
                assert idx[task][split]
    norm = {}
    for task, fields in stats.items():
        norm[task] = {}
        for field, (n, s, s2, lo, hi) in fields.items():
            mean = s / n
            std = np.sqrt(np.maximum(0, s2 / n - mean**2))
            norm[task][field] = {
                "count": n,
                "mean": mean.tolist(),
                "std": std.tolist(),
                "min": lo.tolist(),
                "max": hi.tolist(),
            }
    if not partial:
        save("train_stats.json", norm)
    save("index.json", {"version": VERSION, "tasks": idx})
    summary = {
        "version": VERSION,
        "remote_root": str(OUT),
        "scoped_sessions": len(receipts),
        "exported_sessions": records,
        "frames": frames,
        "windows": sum(r["windows"] for r in totals.values()),
        "per_task_split": totals,
        "acquisition_groups": {s: len(groups[s]) for s in SPLITS},
        "held_sessions_by_reason": holds,
        "excluded_labels": skipped,
        "checked_pose_windows": checked,
        "pose_max_m": maxerr[0],
        "pose_max_deg": maxerr[1],
        "golden_samples": matched,
        "exact_open_core_reference": True,
    }
    save("numeric_acceptance.json", summary)
    print(json.dumps(summary), flush=True)
