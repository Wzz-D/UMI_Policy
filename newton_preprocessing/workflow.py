"""Internal stage worker. The public run024.py entry point owns the output lock."""

import concurrent.futures
import json
import shutil
import sys

from .settings import FIXTURES, OUT, PREFLIGHT, REFERENCE


def load(path):
    return json.loads(path.read_bytes())


def write(name, data):
    path = OUT / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def parallel(fn, items, workers):
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))


def main(step, workers):
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    cfg = load(OUT / "run.json")
    replay = cfg["kind"] == "replay"
    if step == "preflight":
        from . import preflight
        from .labels import labels

        (OUT / "native").mkdir(exist_ok=True)
        parallel(preflight.scan, preflight.jobs(), workers)
        work = [(k, *args) for k, args in sorted(labels("open").items())]
        rows = [r for result in parallel(preflight.inspect, work, workers) for r in result]
        if any(r["status"] == "scan_error" for r in rows):
            raise ValueError("Incomplete preflight")
        write(PREFLIGHT.name, rows)
        return
    if step == "plan":
        from . import planning

        if replay:
            shutil.copyfile(REFERENCE / PREFLIGHT.name, PREFLIGHT)
        planning.main()
        jobs = load(OUT / "plan.json")
        if replay:
            for name in ("plan.json", "split.json", "retrieval.json"):
                if load(OUT / name) != load(REFERENCE / name):
                    raise ValueError("Global planning drift in " + name)
        keys = cfg["sessions"] or (
            sorted({r["session"] for r in load(FIXTURES / "nine_windows.json")})
            if replay
            else sorted(jobs)
        )
        if set(keys) - jobs.keys():
            raise ValueError("Unknown session selection")
        write("selection.json", keys)
        return
    selected = load(OUT / "selection.json")
    if step == "numeric":
        from .numeric import export

        for folder in (
            "receipts",
            "numeric",
            "requests",
            "rgb",
            "image_receipts",
            "scratch",
            "verified_rgb",
        ):
            (OUT / folder).mkdir(exist_ok=True)
        jobs = load(OUT / "plan.json")
        parallel(export, [jobs[k] for k in selected], workers)
        return
    keys = [k for k in selected if load(OUT / "receipts" / (k.replace("/", "_") + ".json"))["windows"]]
    if step == "rgb":
        from .rgb import extract

        parallel(extract, keys, workers)
    elif step == "index":
        from .indexing import build_index

        build_index(selected, partial=replay)
    elif step == "images":
        from .image_checks import verify

        parallel(verify, [k.replace("/", "_") for k in keys], workers)
    elif step == "source":
        from .source_images import check

        cases = [x for x in load(FIXTURES / "nine_windows.json") if x["session"] in keys]
        write("source_image_checks.json", parallel(check, cases, min(3, workers)))
    elif step == "finish":
        from .verification import finish

        finish(selected, replay)
    else:
        raise ValueError(step)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
