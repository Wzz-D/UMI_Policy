"""Read calibrated Newton signals and continuity boundaries from native MCAP records."""

import bisect
import collections
import json
import math

from .mcap import mcap, rotation_distance

SIDES = ("left", "right")
VIDEO = ("/left/camera/video", "/right/camera/video")
SENSOR = ("/left/sensors", "/right/sensors")
MS = 1_000_000


def finite_vector(v, size):
    return (
        isinstance(v, list)
        and len(v) == size
        and all(type(x) in (int, float) and math.isfinite(x) for x in v)
    )


def cal_lookup(events):
    group = collections.defaultdict(list)
    for event in events:
        group[event["board"]].append(event)
    for rows in group.values():
        rows.sort(key=lambda x: x["t"])
    return group, {k: [e["t"] for e in v] for k, v in group.items()}


def read_numeric(files, quality, folder):
    counts = quality["issues"]
    if any(counts.get(key) for key in ("manifest_index", "interrupted", "final_marker")):
        raise ValueError("Session failed the continuity audit")
    if any(d["unusable"] or d["decoded"] != d["packets"] for d in quality["decoder"]):
        raise ValueError("Incomplete camera decode")
    events, cal_ticks = cal_lookup(quality["calibrations"])
    cuts = set()
    for rows in events.values():
        cuts.update(e["t"] for e in rows[1:])
    blocked = []

    def exclude_reversal(a, b):
        lo, hi = sorted((a, b))
        blocked.append((lo, hi))
        cuts.update((lo, hi + 1))

    clock_file = folder / "video_clock.json"
    if clock_file.is_file():
        for _, a, b in json.loads(clock_file.read_bytes())["reversals"]:
            exclude_reversal(a, b + 100 * MS)
    poses, sensors, videos = [], [[], []], [[], []]
    previous_pose = None
    previous_sensor = [None, None]
    boards = {}
    prev_end = None
    for part in files:
        first = last = None
        for topic, _, t, _, payload in mcap(part):
            first = t if first is None else min(first, t)
            last = t if last is None else max(last, t)
            if topic == "/gripper/sides":
                current = {
                    b: (v.get("side"), v.get("camera"))
                    for b, v in json.loads(payload).get("boards", {}).items()
                }
                if boards and boards != current:
                    cuts.add(t)
                boards = current
            elif topic == "/tracking/poses":
                d = json.loads(payload)
                fields = [d.get(s) or {} for s in SIDES]
                xyz = [[v.get(a) for a in "xyz"] for v in fields]
                quat = [v.get("q") for v in fields]
                ok = d.get("frame_id") == "floor" and all(
                    v.get("locked") is True
                    and finite_vector(p, 3)
                    and finite_vector(q, 4)
                    and abs(sum(x * x for x in q) - 1) < 0.01
                    for v, p, q in zip(fields, xyz, quat)
                )
                if previous_pose is not None:
                    tt, prev_xyz, prev_quat, prev_ok = previous_pose
                    if t <= tt:
                        exclude_reversal(t, tt)
                    if (
                        not ok
                        or not prev_ok
                        or t - tt > 100 * MS
                        or any(
                            math.dist(xyz[h], prev_xyz[h]) > 0.1
                            or rotation_distance(quat[h], prev_quat[h]) > 45
                            for h in (0, 1)
                        )
                    ):
                        cuts.add(t)
                previous_pose = (t, xyz, quat, ok)
                if ok:
                    poses.append([t, xyz[0] + quat[0], xyz[1] + quat[1]])
                else:
                    cuts.add(t)
                    blocked.append((t, t))
            elif topic in SENSOR:
                h = SENSOR.index(topic)
                d = json.loads(payload)
                q, f, b = d.get("encodersDeg"), d.get("forceN"), d.get("board")
                ver = d.get("forceVersion")
                idx = bisect.bisect_right(cal_ticks.get(b, []), t) - 1
                ok = (
                    finite_vector(q, 2)
                    and finite_vector(f, 2)
                    and finite_vector(d.get("loads"), 2)
                    and d.get("encoderStatus") == [0, 0]
                    and boards.get(b, (None,))[0] == SIDES[h]
                    and ver is not None
                    and idx >= 0
                    and events[b][idx]["version"] == ver
                    and not events[b][idx]["problems"]
                )
                signature = (b, ver, d.get("loadsNulled"))
                tick, seq = d.get("masterTimeTicks", 0), d.get("seq", 0)
                prev = previous_sensor[h]
                if prev:
                    tt, qprev, sprev, p_tick, p_seq, p_ok = prev
                    if t <= tt:
                        exclude_reversal(t, tt)
                    if (
                        not ok
                        or not p_ok
                        or t - tt > 50 * MS
                        or signature != sprev
                        or tick <= p_tick
                        or seq != p_seq + 1
                        or max(abs(x - y) for x, y in zip(q, qprev)) > 45
                    ):
                        cuts.add(t)
                previous_sensor[h] = (t, q, signature, tick, seq, ok)
                if ok:
                    sensors[h].append([t, q, f])
                else:
                    cuts.add(t)
                    blocked.append((t, t))
            elif topic in VIDEO:
                times = videos[VIDEO.index(topic)]
                if times:
                    if t <= times[-1]:
                        exclude_reversal(t, times[-1] + 100 * MS)
                    elif t - times[-1] > 100 * MS:
                        cuts.update((times[-1] + 100 * MS + 1, t))
                times.append(t)
        if first is None:
            raise ValueError("Empty MCAP chunk")
        if prev_end is not None and abs(first - prev_end) > 100 * MS:
            cuts.add(first)
        prev_end = last
    return {
        "start": quality["start"],
        "poses": sorted(poses, key=lambda a: a[0]),
        "sensors": [sorted(s, key=lambda a: a[0]) for s in sensors],
        "videos": [sorted(v) for v in videos],
        "cuts": sorted(cuts),
        "blocked": sorted(set(blocked)),
        "pose_frame": "floor/raw [x,y,z,qw,qx,qy,qz]",
    }
