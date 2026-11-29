"""Rebuild the v1 index from read-only arrays and compare two native preflight records."""

import contextlib
import hashlib
import json
import os
import sys
import tempfile


def main():
    with tempfile.TemporaryDirectory(prefix="newton-index-check-") as directory:
        os.environ["NEWTON_OUTPUT"] = directory
        from newton_preprocessing import preflight
        from newton_preprocessing.indexing import build_index
        from newton_preprocessing.labels import labels
        from newton_preprocessing.settings import OUT, REFERENCE
        from newton_preprocessing.workflow import load

        for name in ("numeric", "receipts", "plan.json", "source_open_preflight.json"):
            (OUT / name).symlink_to(REFERENCE / name)
        with contextlib.redirect_stdout(sys.stderr):
            build_index(load(OUT / "plan.json"))
        matched = {}
        for name in ("index.json", "train_stats.json"):
            assert load(OUT / name) == load(REFERENCE / name), name
            matched[name] = hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest()
        (OUT / "native").mkdir()
        published = load(REFERENCE / "source_open_preflight.json")
        attempts = labels("open")
        checked = {}
        for session in ("UMI005/20261121T200656Z", "UMI005/20261122T192103Z"):
            entries, forbidden = attempts[session]
            preflight.scan((next(iter(entries.values()))["batch"], session))
            actual = preflight.inspect((session, entries, forbidden))
            assert json.loads(json.dumps(actual)) == [r for r in published if r["session"] == session]
            checked[session] = {r["tier"]: r["windows"] for r in actual}
        numeric = load(OUT / "numeric_acceptance.json")
        report = {
            "sessions": numeric["exported_sessions"],
            "windows": numeric["windows"],
            "frames": numeric["frames"],
            "independent_pose_windows": numeric["checked_pose_windows"],
            "max_position_m": numeric["pose_max_m"],
            "max_rotation_deg": numeric["pose_max_deg"],
            "matching_reference_files": matched,
            "native_preflight_windows": checked,
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
