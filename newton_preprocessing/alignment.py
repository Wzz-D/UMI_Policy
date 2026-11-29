"""Pair real camera frames and validate all observed and target times."""

import bisect

MS = 1_000_000
S = 1_000_000_000
HIST = round(S / 6)
FORCE = [-round(i * S / 60) for i in reversed(range(32))]
STEPS = [i * 100 * MS for i in range(16)]


def pair_frames(videos, cuts):
    l, r = videos
    i = j = 0
    pairs = []
    while i < len(l) and j < len(r):
        a, b = l[i], r[j]
        if abs(a - b) <= 17 * MS and bisect.bisect_right(cuts, a) == bisect.bisect_right(cuts, b):
            pairs.append((a, b))
            i += 1
            j += 1
        elif a < b:
            i += 1
        else:
            j += 1
    return pairs


def bracket(times, t, lo, hi):
    j = bisect.bisect_left(times, t)
    if j == len(times):
        return False
    a = times[j] if times[j] == t else times[j - 1] if j else -1
    return lo <= a <= t <= times[j] < hi and max(t - a, times[j] - t) <= 20 * MS


def gates(d):
    cuts = d["cuts"]
    pairs = pair_frames(d["videos"], cuts)
    at = [max(p) for p in pairs]
    blocked = sorted(d["blocked"])
    # Linearized closed-interval union for fast checks including point exclusions.
    merged = []
    for a, b in blocked:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    ends = [b for a, b in merged]
    out = []
    last = -2
    for k, t in enumerate(at):
        g = bisect.bisect_right(cuts, t)
        if g != last:
            first = k
            last = g
        if (k - first) % 3:
            continue
        h = bisect.bisect_left(at, t - HIST)
        h = min(range(max(0, h - 1), min(len(at), h + 1)), key=lambda j: abs(at[j] - (t - HIST)))
        lo = cuts[g - 1] if g else -1
        hi = cuts[g] if g < len(cuts) else 2**63 - 1
        reason = "ok"
        if h >= k or abs(at[h] - (t - HIST)) > 17 * MS:
            reason = "history_rgb_17ms"
        elif min(pairs[h]) < lo or t + STEPS[-1] >= hi or t + FORCE[0] < lo:
            reason = "continuity"
        else:
            j = bisect.bisect_left(ends, min(min(pairs[h]), t + FORCE[0]) - 20 * MS)
            if j < len(merged) and merged[j][0] <= t + STEPS[-1] + 20 * MS:
                reason = "blocked"
            else:
                pts = [at[h]] + [t + x for x in STEPS]
                if not all(bracket(d["poses"], a, lo, hi) for a in pts):
                    reason = "pose_20ms"
                elif not all(bracket(ss, a, lo, hi) for ss in d["sensors"] for a in pts):
                    reason = "joint_force_20ms"
                elif not all(bracket(ss, t + x, lo, hi) for ss in d["sensors"] for x in FORCE):
                    reason = "force_history_20ms"
        out.append((t, reason, h, k))
    return pairs, out
