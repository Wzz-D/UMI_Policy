"""Apply the recorded task reviews, interval ownership and exclusion rules."""

import collections
import json

from .settings import NEW, OLD, REL, read_csv


def read(p):
    return json.loads(p.read_bytes())


def merge(ranges):
    out = []
    for a, b in sorted(ranges):
        if b <= a:
            continue
        if out and a <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def labels(target_phase="open"):
    if target_phase not in ("open", "close"):
        raise ValueError(target_phase)
    catalog = read(REL / "sessions.json")
    groups = collections.defaultdict(dict)
    forbidden = collections.defaultdict(list)

    def put(k, id, phase, core, src, a, b):
        if phase != target_phase:
            forbidden[k].append((a, b))
            return
        groups[k][id] = {
            "id": id,
            "core": core,
            "src": src,
            "a": a,
            "b": b,
            "pieces": [(a, b)],
            "hold": ",".join(catalog[k].get("hold", [])),
            "batch": catalog[k]["source"],
        }

    old = read_csv(OLD / "delivery-v2/review_parts.csv.gz")
    decisions = {
        r["id"]: r["decision"] for r in read_csv(OLD / "delivery-v2-reviewed/adjudicated_clips.csv")
    }
    for r in old:
        k = r["device"] + "/" + r["session"]
        ident = r["id"]
        d = decisions.get(ident)
        if r["attempt"] != ident and not d:
            continue
        a, b = float(r["start_s"]), float(r["end_s"])
        if d and not d.endswith("_success"):
            forbidden[k].append((a, b))
            continue
        if r["tier"] or d:
            put(
                k,
                ident,
                d.split("_")[0] if d else r["phase"],
                d.endswith("_success") if d else r["tier"] == "main",
                r["source"],
                a,
                b,
            )
    for r in old:
        k = r["device"] + "/" + r["session"]
        a, b = float(r["start_s"]), float(r["end_s"])
        if r["tier"] == "expanded" and r["attempt"] != r["id"]:
            if r["attempt"] in groups[k]:
                groups[k][r["attempt"]]["pieces"].append((a, b))
            elif r["phase"] in ("open", "close") and r["phase"] != target_phase:
                forbidden[k].append((a, b))
    for r in read_csv(OLD / "delivery/phases.csv"):
        if r["outcome"] == "failure":
            forbidden[r["device"] + "/" + r["session"]].append((float(r["start_s"]), float(r["end_s"])))
    reviews = read_csv(REL / "manifests/new_cap_review.csv")
    per = collections.defaultdict(list)
    for r in reviews:
        per[r["session"]].append(r)
    for k, rs in per.items():
        p = NEW / "sessions" / k
        context = read(p / "context.json") if (p / "context.json").exists() else []
        runs = read(p / "paired_review.json")["runs"]
        claims = collections.defaultdict(set)
        for r in rs:
            a, b = float(r["start_s"]), float(r["end_s"])
            decision = r["review_decision"]
            id = k + "#" + r["interval"]
            run = runs[int(r["interval"])]
            if decision in ("open_success", "close_success"):
                phase = decision.split("_")[0]
                core = True
            elif (
                decision not in ("exclude", "failure")
                and r["mechanics"] in ("open", "close")
                and run.get("answer", "").strip().upper() not in ("FAILED_OPEN", "FAILED_CLOSE", "RESET")
                and r["endpoint_visual"]
                in (("A", "C", "F") if r["mechanics"] == "open" else ("B", "C", "F"))
            ):
                phase = r["mechanics"]
                core = False
            else:
                forbidden[k].append((a, b))
                continue
            put(k, id, phase, core, "endpoint_review" if core else "retrieval_pending", a, b)
            for sign in (-1, 1):
                edge = t = a if sign == -1 else b
                by = {round(c["b" if sign == -1 else "a"], 6): c for c in context}
                while (c := by.pop(round(t, 6), None)) is not None:
                    t = c["a" if sign == -1 else "b"]
                    if abs(t - edge) > 9 or c["v"] not in ("AB" if sign == -1 else "BC"):
                        break
                    claims[c["a"], c["b"]].add(id)
        for seg, ids in claims.items():
            if len(ids) == 1 and next(iter(ids)) in groups[k]:
                groups[k][next(iter(ids))]["pieces"].append(seg)
            elif len(ids) > 1:
                forbidden[k].append(seg)
    return {k: (v, forbidden[k]) for k, v in groups.items() if v}
