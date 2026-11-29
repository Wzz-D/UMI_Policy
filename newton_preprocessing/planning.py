"""Build group-disjoint task indices from native-session review metadata."""

import collections
import json

import numpy as np

from .labels import labels, merge
from .settings import NEW, OLD, OUT, REL, read_csv

SPLITS = ("train", "validation", "test")
from .settings import PREFLIGHT


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def split_groups(jobs):
    groups = sorted({j["group"] for j in jobs.values()})
    cols = collections.defaultdict(lambda: np.zeros(len(groups), dtype=float))
    for j in jobs.values():
        if j["hold"]:
            continue
        for task in sorted({x["task"] for x in j["labels"] if x["core"] or x["task"] == "paper"}):
            i = groups.index(j["group"])
            cols[task][i] += 1
            cols[j["batch"] + "/" + task][i] += 1
    a = np.stack(list(cols.values()), axis=1)
    n = len(groups)
    counts = np.array([round(n * 0.8), round(n * 0.1)])
    ratio = np.array([0.8, 0.1, 0.1])[:, None]
    rng = np.random.default_rng(20261129)
    best = float("inf")
    for _ in range(6000):
        perm = rng.permutation(n)
        parts = np.split(perm, np.cumsum(counts))
        sizes = np.stack([a[ix].sum(0) for ix in parts])
        score = np.square((sizes / a.sum(0) - ratio) / ratio).mean()
        if score < best:
            best = score
            assigned = {groups[i]: s for s, ix in zip(SPLITS, parts) for i in ix}
    return assigned


def retrieval(jobs):
    # Refit the earlier seven-neighbour vote with the new training groups only.

    from .retrieval_features import features, overlap

    refs, targets = [], []
    old_rows = collections.defaultdict(list)
    excluded_ids = {x["id"] for j in jobs.values() for x in j["labels"] if x["low_open_coverage"]}
    positive_ids = {
        x["id"] for j in jobs.values() for x in j["labels"] if x["core"] and not x["low_open_coverage"]
    }
    revised = {
        r["id"]: r["decision"] for r in read_csv(OLD / "delivery-v2-reviewed/adjudicated_clips.csv")
    }
    for i, r in enumerate(read_csv(OLD / "delivery/phases.csv")):
        k = r["device"] + "/" + r["session"]
        if (
            k in jobs
            and jobs[k]["split"] == "train"
            and not jobs[k]["hold"]
            and r["review"] != "unassigned"
        ):
            old_rows[k].append((i, r))
    for k, j in jobs.items():
        if j["split"] != "train" or j["hold"] or j["labels"][0]["task"] == "paper":
            continue
        folder = (OLD if j["batch"] == "nov22" else NEW) / "sessions" / k
        ps = json.loads((folder / "clip_proposals.json").read_bytes())["proposals"]
        if not ps:
            continue
        candidates = {x["id"]: x for x in j["labels"] if not x["core"]}
        with np.load(folder / "clip_features.npz") as z:
            vs = features(z["v"])
        for pr, v in zip(ps, vs):
            if not pr["complete"]:
                continue
            if k in old_rows:
                ov, i, r = max(
                    (
                        (overlap(pr["a"], pr["b"], float(r["start_s"]), float(r["end_s"])), i, r)
                        for i, r in old_rows[k]
                    ),
                    key=lambda u: u[0],
                )
                if ov < 0.6:
                    continue
                ident = "P" + str(i)
                if ident in excluded_ids:
                    continue
                if ident in candidates:
                    targets.append((k, ident, candidates[ident]["task"], v))
                elif r["review"] in ("panel_checked", "visual_checked") and (
                    ident in positive_ids or r["outcome"] != "success" or ident in revised
                ):
                    label = revised.get(
                        ident, r["phase"] + "_success" if r["outcome"] == "success" else "other"
                    )
                    refs.append(
                        (k, label.removesuffix("_success") if label.endswith("_success") else "other", v)
                    )
            elif j["batch"] == "nov27":
                for x in candidates.values():
                    if abs(pr["a"] - x["a"]) < 1e-6 and abs(pr["b"] - x["b"]) < 1e-6:
                        targets.append((k, x["id"], x["task"], v))
    mat = np.stack([x[2] for x in refs])

    def votes(items):
        out = []
        for i in range(0, len(items), 64):
            batch = items[i : i + 64]
            for item, scores in zip(batch, np.stack([x[-1] for x in batch]) @ mat.T):
                seen = set()
                values = []
                for ix in np.argsort(-scores, kind="stable"):
                    name, label, _ = refs[ix]
                    if jobs[name]["group"] == jobs[item[0]]["group"] or name in seen:
                        continue
                    seen.add(name)
                    values.append(label)
                    if len(values) == 7:
                        break
                out.append(collections.Counter(values).most_common(1)[0])
        return out

    cv = votes(refs)
    thresholds = {}
    quality = {}
    for task in ("open", "close"):
        threshold = 8
        quality[task] = {}
        for n in range(4, 8):
            gt = [r[1] for r, (label, count) in zip(refs, cv) if label == task and count >= n]
            quality[task][n] = [gt.count(task), len(gt)]
            if len(gt) >= 15 and gt.count(task) / len(gt) >= 0.92:
                threshold = min(threshold, n)
        thresholds[task] = threshold
    accepted = {
        (k, id)
        for (k, id, task, _), (label, n) in zip(targets, votes(targets))
        if label == task and n >= thresholds[task]
    }
    save(
        "retrieval.json",
        {
            "thresholds": thresholds,
            "cv": quality,
            "reference_sessions": sorted({x[0] for x in refs}),
            "accepted": sorted(accepted),
        },
    )
    return accepted


def main():
    catalog = json.loads((REL / "sessions.json").read_bytes())
    gid = json.loads((REL / "split.json").read_bytes())["groups"]
    jobs = {}

    def job(k):
        r = catalog[k]
        return jobs.setdefault(
            k,
            {
                "session": k,
                "batch": r["source"],
                "group": gid[k],
                "hold": r.get("hold", []),
                "labels": [],
            },
        )

    for phase in ("open", "close"):
        for k, (entries, conflicts) in labels(phase).items():
            for ident, x in entries.items():
                foreign = conflicts + [
                    p for key, y in entries.items() if key != ident for p in y["pieces"]
                ]
                job(k)["labels"].append(
                    {
                        "task": phase,
                        "id": ident,
                        "core": x["core"],
                        "source": x["src"],
                        "a": x["a"],
                        "b": x["b"],
                        "spans": merge(x["pieces"]),
                        "foreign": merge(foreign),
                    }
                )
    for k, r in catalog.items():
        if r["source"] == "nov27" and r["task"] == "remove_paper_from_stack":
            job(k)["labels"].append(
                {
                    "task": "paper",
                    "id": k + "#task",
                    "core": False,
                    "source": "task_level_weak",
                    "a": 0,
                    "b": r["duration"],
                    "spans": [[0, r["duration"]]],
                    "foreign": [],
                }
            )
    checked = json.loads(PREFLIGHT.read_bytes())
    low = {
        (x["session"], x["id"])
        for x in checked
        if x["tier"] == "core" and x["windows"] and x["covered_seconds"] < 0.8 * x["label_seconds"]
    }
    assign = split_groups(jobs)
    for j in jobs.values():
        j["split"] = assign[j["group"]]
    for k, j in jobs.items():
        for x in j["labels"]:
            x["low_open_coverage"] = (k, x["id"]) in low and x["task"] == "open"
    accepted = retrieval(jobs)
    for k, j in jobs.items():
        for x in j["labels"]:
            x["expanded_train"] = j["split"] == "train" and (x["core"] or (k, x["id"]) in accepted)
    save(
        "split.json",
        {
            "seed": 20261129,
            "groups": assign,
            "sessions": {k: j["split"] for k, j in jobs.items()},
            "strategy": "whole acquisition groups; 80/10/10 by group; stratified on task and batch",
        },
    )
    save("plan.json", jobs)
    print("planned", len(jobs), "sessions", len(assign), "groups", len(accepted), "retrieved", flush=True)
