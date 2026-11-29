"""Scan native time support and quantify open-interval coverage."""

import bisect
import collections
import gzip
import itertools
import json

from .alignment import STEPS, S, gates
from .labels import merge
from .recording import read_numeric
from .settings import NEW, OLD, OUT, REL, read_csv


def scan(job):
    batch, key = job
    dest = OUT / "native" / (key.replace("/", "_") + ".json.gz")
    if dest.exists():
        return "cached"
    audit = OLD if batch == "nov22" else NEW

    folder = audit / "sessions" / key
    quality = json.loads((folder / "quality.json").read_bytes())
    files = sorted((audit.parent / "raw" / key).glob("*/data.mcap"))
    if len(files) != quality["chunks"] or not files:
        raise ValueError(f"{key} missing chunks")
    d = read_numeric(files, quality, folder)
    d["poses"] = [p[0] for p in d["poses"]]
    d["finger_force"] = [[[p[0], *p[2]] for p in s[::8]] for s in d["sensors"]]
    d["sensors"] = [[p[0] for p in side] for side in d["sensors"]]
    d["issues"] = quality["issues"]
    with gzip.open(dest.with_suffix(".part"), "wt", compresslevel=1) as f:
        json.dump(d, f, separators=(",", ":"))
    dest.with_suffix(".part").replace(dest)
    return "ok"


def jobs():
    j = set()
    for r in read_csv(OLD / "delivery-v2/review_parts.csv.gz"):
        if r["phase"] == "open" and r["tier"]:
            j.add(("nov22", r["device"] + "/" + r["session"]))
    for r in read_csv(OLD / "delivery/phases.csv"):
        if r["phase"] == "open" and r["outcome"] == "success":
            j.add(("nov22", r["device"] + "/" + r["session"]))
    for r in read_csv(REL / "manifests/new_cap_review.csv"):
        if r["review_decision"] == "open_success" or r["mechanics"] == "open":
            j.add(("nov27", r["session"]))
    return sorted(j)


def duration(l, h, covered):
    return sum(max(0, min(y, h) - max(l, z)) for z, y in covered)


def in_spans(series, spans, t0):
    return sum(
        bisect.bisect_left(series, t0 + round(b * S)) - bisect.bisect_left(series, t0 + round(a * S))
        for a, b in spans
    )


def closest(s, mid):
    if not s:
        return None
    j = bisect.bisect_left(s, mid)
    return min(s[max(0, j - 1) : j + 1], key=lambda t: abs(t - mid))


def inspect(args):
    k, records, forbidden = args
    batch = next(iter(records.values()))["batch"]
    dev = k.split("/")[0]
    path = OUT / "native" / (k.replace("/", "_") + ".json.gz")
    d = None
    if path.exists():
        with gzip.open(path) as stream:
            d = json.load(stream)
    if d:
        pairs, anchors = gates(d)
        t0 = d["start"]
    else:
        pairs = anchors = []
        t0 = 0
    times = [row[0] for row in anchors]
    rows = []
    members = []
    for id, x in records.items():
        foreign = forbidden + [p for oid, y in records.items() if oid != id for p in y["pieces"]]
        for tier, spans in ([("core", [(x["a"], x["b"])])] if x["core"] else []) + [
            ("expanded", merge(x["pieces"]))
        ]:
            reasons = collections.Counter()
            ok = []
            marks = []
            buckets = collections.Counter()
            candidates = 0
            for a, b in spans:
                lo = t0 + round(a * S)
                hi = t0 + round(b * S) - STEPS[-1]
                if x["hold"] or not d or hi < lo:
                    continue
                for t, why, h, idx in anchors[
                    bisect.bisect_left(times, lo) : bisect.bisect_right(times, hi)
                ]:
                    candidates += 1
                    rel = (t - t0) / S
                    if any(c < rel + 1.5 - 1e-8 and e > rel + 1e-8 for c, e in foreign):
                        why = "label_conflict"
                    if why != "ok":
                        reasons[why] += 1
                        continue
                    ok.append(t)
                    frac = (rel - x["a"]) / max(x["b"] - x["a"], 1e-8)
                    buckets[
                        "before"
                        if frac < 0
                        else "first"
                        if frac < 1 / 3
                        else "middle"
                        if frac < 2 / 3
                        else "last"
                        if frac < 1
                        else "after"
                    ] += 1
                    marks.append([round(rel, 8), pairs[h], pairs[idx]])
            if ok:
                status = "retained"
            elif x["hold"]:
                status = "session_hold"
            elif not d:
                status = "scan_error"
            elif max(b - a for a, b in spans) < 1.5 - 1e-8:
                status = "shorter_than_1.5s"
            elif not candidates:
                status = "no_sampled_pair"
            else:
                status = reasons.most_common(1)[0][0]
            row = {
                "batch": batch,
                "device": dev,
                "session": k,
                "id": id,
                "tier": tier,
                "source": x["src"],
                "confirmed": x["core"],
                "start_s": x["a"],
                "end_s": x["b"],
                "intervals": spans,
                "hold": x["hold"],
                "windows": len(ok),
                "candidates": candidates,
                "status": status,
                "rejections": dict(reasons),
                "bins": dict(buckets),
            }
            if marks:
                row["examples"] = [marks[j] for j in sorted({0, len(marks) // 2, len(marks) - 1})]
            if d:
                # Count the union of the 1.5 s target spans, including the tails of full windows.
                covered = merge([((t - t0) / S, (t - t0) / S + 1.5) for t in ok])

                row["label_seconds"] = sum(b - a for a, b in spans)
                row["covered_seconds"] = sum(y - z for z, y in covered)
                row["coverage_by_third"] = []
                for third in range(3):
                    total = sum(
                        duration(a + (b - a) * third / 3, a + (b - a) * (third + 1) / 3, covered)
                        for a, b in spans
                    )
                    row["coverage_by_third"].append(total)
                row["unpaired_native_frames"] = []
                for side in (0, 1):
                    original = d["videos"][side]
                    matched = [p[side] for p in pairs]

                    count = in_spans(original, spans, t0)
                    row["unpaired_native_frames"].append([count - in_spans(matched, spans, t0), count])
                if tier == "core" and not x["hold"]:
                    # A diagnostic proxy for changes in grip, not a manual contact annotation.
                    vals = [
                        ((t - t0) / S, max(f0, f1))
                        for t, f0, f1 in d["finger_force"][1]
                        if x["a"] <= (t - t0) / S <= x["b"]
                    ]
                    events = {"rise": [], "fall": []}
                    for (t1, v1), (t2, v2) in itertools.pairwise(vals):
                        if t2 - t1 > 0.15:
                            continue
                        kind = "rise" if v1 < 1 <= v2 else "fall" if v1 >= 1 > v2 else None
                        if kind and (not events[kind] or t2 - events[kind][-1][0] > 0.35):
                            events[kind].append([t2, any(a <= t2 <= b for a, b in covered)])
                    row["force_events"] = events
                if ok:
                    row["anchor_runs_ns"] = [str(t) for t in ok]
            if d and not marks:
                mid = t0 + round((x["a"] + x["b"]) * S / 2)
                v = d["videos"]

                row["context_rgb"] = [closest(s, mid) for s in v]
            rows.append(row)
            members.extend((tier, t, id) for t in ok)
    if len({(tier, t) for tier, t, id in members}) != len(members):
        raise ValueError(f"duplicate anchors {k}")
    return rows
