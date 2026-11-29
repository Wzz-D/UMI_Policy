"""Compare source, exported arrays, public reader results and the audited v1 release."""

import collections
import csv
import hashlib
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, Subset

from .dataset import Dataset
from .indexing import raw_roundtrip
from .recording import read_numeric
from .settings import FIXTURES, NEW, OLD, OUT, REFERENCE
from .workflow import load, write


def check_baseline():
    expected = load(FIXTURES / "release.json")
    actual = load(REFERENCE / "COMPLETE.json")
    if actual != expected:
        raise ValueError("Reference release differs from the recorded v1 acceptance")
    for name in (
        "index.json",
        "split.json",
        "plan.json",
        "retrieval.json",
        "source_open_preflight.json",
        "train_stats.json",
    ):
        assert (
            hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest() == expected["file_sha256"][name]
        ), name
    idx = load(REFERENCE / "index.json")["tasks"]
    groups = collections.defaultdict(set)
    split = load(REFERENCE / "split.json")
    for task, folds in idx.items():
        for fold, rows in folds.items():
            assert (
                sum(len(x["rows"]) for x in rows)
                == expected["per_task_split"][task + "/" + fold]["windows"]
            )
            for x in rows:
                assert split["groups"][x["group"]] == split["sessions"][x["session"]] == fold
                groups[fold].add(x["group"])
    assert not (
        groups["train"] & groups["test"]
        or groups["train"] & groups["validation"]
        or groups["test"] & groups["validation"]
    )
    receipts = [load(p) for p in (REFERENCE / "receipts").glob("*.json")]
    populated = [r for r in receipts if r["windows"]]
    assert (
        len(receipts) == expected["scoped_sessions"] and len(populated) == expected["exported_sessions"]
    )
    assert sum(r["windows"] for r in populated) == expected["windows"]
    assert sum(r["frames"] for r in populated) == expected["frames"]
    assert (
        sum(x["counts"].get("core", 0) for r in receipts for x in r["labels"] if x["task"] == "open")
        == 42392
    )
    return idx


def interpolate_native(times, ticks, values):
    return np.stack([np.interp(times, ticks, values[:, i]) for i in range(4)], axis=-1)


def check_fixed(case, ds, rank, entry):
    item = ds[rank]
    k = case["session"]
    assert item["session"] == k
    assert int(item["anchor_ns"]) == int(case["anchor_ns"])
    np.testing.assert_array_equal(item["rgb_ns"], case["rgb_ns"])
    ap = OLD if entry["batch"] == "nov22" else NEW
    folder = ap / "sessions" / k
    native = read_numeric(
        sorted((ap.parent / "raw" / k).glob("*/data.mcap")), load(folder / "quality.json"), folder
    )
    obs = item["obs"]
    anchor = item["anchor_ns"]
    act = item["action"].reshape(16, 2, 13)
    ft = np.asarray([-round(i * 1e9 / 60) for i in reversed(range(32))])
    worst_force = worst_joint = 0.0
    for h, stream in enumerate(native["sensors"]):
        ticks = np.array([v[0] for v in stream], np.int64) - anchor
        values = np.array([v[1] + v[2] for v in stream])

        future = interpolate_native(np.arange(16) * 100000000, ticks, values)
        now = future[0, :2]
        obs_sig = interpolate_native(item["rgb_ns"].max(-1) - anchor, ticks, values)
        worst_force = max(
            worst_force,
            np.abs(
                interpolate_native(ft, ticks, values)[:, 2:] - obs["force_N"][:, 2 * h : 2 * h + 2]
            ).max(),
            np.abs(future[:, 2:] - act[:, h, 11:]).max(),
        )
        worst_joint = max(
            worst_joint,
            np.abs(now - obs["joint_now_deg"][h]).max(),
            np.abs(obs_sig[:, :2] - now - obs["joint_delta_deg"][:, h]).max(),
            np.abs(future[:, :2] - now - act[:, h, 9:11]).max(),
        )
    assert worst_force < 1e-4 and worst_joint < 1e-4
    with np.load(OUT / "numeric" / (k.replace("/", "_") + ".npz")) as z:
        p, r = raw_roundtrip(
            z,
            np.array([anchor]),
            item["rgb_ns"][None],
            act[None],
            obs["own_pose9"][None],
            obs["right_in_left"][None],
        )
    return {
        "session": k,
        "task": case["task"],
        "split": case["split"],
        "anchor_ns": str(anchor),
        "position_m": p,
        "rotation_deg": r,
        "joint_error_deg": worst_joint,
        "force_error_N": worst_force,
    }


def session_table():
    with (OUT / "sessions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "session",
                "batch",
                "group",
                "split",
                "task",
                "interval_id",
                "source",
                "status",
                "start_s",
                "end_s",
                "core_windows",
                "expanded_windows",
                "weak_windows",
                "session_hold",
            ]
        )
        for p in sorted((OUT / "receipts").glob("*.json")):
            r = load(p)
            for x in r["labels"]:
                counts = x["counts"]
                writer.writerow(
                    [
                        r["session"],
                        r["batch"],
                        r["group"],
                        r["split"],
                        x["task"],
                        x["id"],
                        x["source"],
                        x["status"],
                        *x.get("span", ["", ""]),
                        *[counts.get(s, 0) for s in ("core", "expanded", "weak")],
                        ",".join(r["hold"]),
                    ]
                )


def finish(selected, replay):
    idx_ref = check_baseline()
    idx = load(OUT / "index.json")["tasks"]
    cases = load(FIXTURES / "nine_windows.json")
    selected = set(selected)
    cases = [c for c in cases if c["session"] in selected]
    checks = []
    smoke = []
    summary = load(OUT / "numeric_acceptance.json")
    for task, folds in idx.items():
        for fold, rows in folds.items():
            assert rows == [r for r in idx_ref[task][fold] if r["session"] in selected]
            ds = Dataset(OUT, task, fold)
            for case in (c for c in cases if (c["task"], c["split"]) == (task, fold)):
                before = 0
                for entry in rows:
                    if entry["session"] == case["session"]:
                        break
                    before += entry["count"]
                with np.load(OUT / "numeric" / (entry["session"].replace("/", "_") + ".npz")) as z:
                    row = int(np.searchsorted(z["anchor_ns"], int(case["anchor_ns"])))
                rank = before + entry["rows"].index(row)
                checks.append(check_fixed(case, ds, rank, entry))
            if len(ds) and (fold == "train" or replay):
                ranks = np.linspace(0, len(ds) - 1, min(len(ds), 4), dtype=int).tolist()
                direct = [ds[i] for i in ranks]
                loader = DataLoader(Subset(ds, ranks), batch_size=len(ranks), num_workers=2)
                batch = next(iter(loader))
                np.testing.assert_array_equal(batch["action"].numpy(), [v["action"] for v in direct])
                np.testing.assert_array_equal(
                    batch["obs"]["rgb"].numpy(), [v["obs"]["rgb"] for v in direct]
                )
                smoke.append(
                    {"task": task, "split": fold, "workers": 2, "actions": list(batch["action"].shape)}
                )
            ds.close()
    source = load(OUT / "source_image_checks.json")
    assert len(source) == len(cases) == len(checks)
    assert all(
        len(r["frames"]) == 4 and all(f["mean_pixel_error"] == 0 for f in r["frames"]) for r in source
    )
    compared = 0
    frames = 0
    for k in selected:
        stem = k.replace("/", "_")
        receipt = load(OUT / "receipts" / (stem + ".json"))
        assert receipt == load(REFERENCE / "receipts" / (stem + ".json"))
        if not receipt["windows"]:
            continue
        check = load(OUT / "verified_rgb" / (stem + ".json"))
        assert check == load(REFERENCE / "verified_rgb" / (stem + ".json"))
        frames += check["frames"]
        if replay:
            path = Path("numeric") / (stem + ".npz")
            with np.load(OUT / path) as new, np.load(REFERENCE / path) as old:
                assert set(new.files) == set(old.files)
                for f in new.files:
                    np.testing.assert_array_equal(new[f], old[f], err_msg=f"{k} {f}")
            compared += receipt["windows"]
    assert frames == summary["frames"]
    if not replay:
        for name in ("index.json", "split.json", "retrieval.json", "plan.json", "train_stats.json"):
            assert load(OUT / name) == load(REFERENCE / name), name
    session_table()
    write("loader_smoke.json", smoke)
    write(
        "REPLAY.json" if replay else "COMPLETE.json",
        {
            "mode": "session replay" if replay else "full export",
            "source_identity": load(OUT / "run.json")["identity"],
            "reference": load(FIXTURES / "release.json")["version"],
            "sessions": len(selected),
            "windows": summary["windows"],
            "jpeg_frames": frames,
            "windows_with_exact_numeric_comparison": compared,
            "global_plan_matches_reference": True,
            "source_rgb_frames": sum(len(x["frames"]) for x in source),
            "source_rgb_pixel_error": 0 if source else None,
            "per_task_split": summary["per_task_split"],
            "fixed_window_checks": checks,
            "loader_checks": smoke,
        },
    )
