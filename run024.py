"""Run calibrated Newton preprocessing on 024 or on a self-contained Linux host."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "export", "replay", "verify"))
    parser.add_argument(
        "--output", required=True, type=Path, help="New or matching resumable run directory"
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config/024.json")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--session", action="append", help="Replay one session; repeat to select several")
    parser.add_argument(
        "--native",
        action="store_true",
        help="Use this Python for all stages; requires FFmpeg and PyTorch",
    )
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Run the preprocessing driver on Linux; the dataset reader also works on Windows.")
    import fcntl

    if args.workers < 1 or (args.session and args.command != "replay"):
        parser.error("Workers must be positive; --session is available for replay only")
    out, config = args.output.resolve(), args.config.resolve()
    cfg = json.loads(config.read_bytes())
    inputs = [Path(cfg[k]).resolve() for k in ("old_audit", "new_audit", "catalog", "reference")]
    mounts = [Path(p) for p in cfg["readonly_mounts"]]
    for protected in [ROOT, *inputs, *(m.resolve() for m in mounts)]:
        if out == protected or out in protected.parents or protected in out.parents:
            parser.error(f"Choose a separate output directory outside {protected}")
    if args.command == "verify" and not (out / "run.json").is_file():
        parser.error("Verify requires an existing run.json")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code = hashlib.sha256()
        for p in sorted(
            [*ROOT.glob("newton_preprocessing/*.py"), *ROOT.glob("baselines/*.json"), Path(__file__)]
        ):
            code.update(p.name.encode() + b"\0" + p.read_bytes())
        identity = {"code": code.hexdigest(), "config": hashlib.sha256(config.read_bytes()).hexdigest()}
        state = out / "run.json"
        prior = json.loads(state.read_bytes()) if state.exists() else None
        if prior and prior["identity"] != identity:
            parser.error("Run source or input configuration changed; choose a new output")
        sessions = sorted(set(args.session or ()))
        kind = args.command
        if kind == "verify":
            kind = prior["kind"]
            if kind not in ("replay", "export"):
                parser.error("Verify needs an export or replay")
            sessions = prior["sessions"]
        elif prior and (prior["kind"], prior["sessions"]) != (kind, sessions):
            if (prior["kind"], kind) != ("preflight", "export"):
                parser.error("The output belongs to a different selection")
        elif not prior and any(p.name != ".lock" for p in out.iterdir()):
            parser.error("Output directory contains unrelated files")
        record = {"identity": identity, "kind": kind, "sessions": sessions}
        if args.command != "verify":
            temp = state.with_suffix(".tmp")
            temp.write_text(json.dumps(record))
            temp.replace(state)
        env = dict(
            os.environ,
            NEWTON_CONFIG=str(config),
            NEWTON_OUTPUT=str(out),
            PYTHONDONTWRITEBYTECODE="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
        )
        if args.command == "preflight":
            steps = ["preflight"]
        elif args.command == "verify":
            steps = ["index", "images", "source", "finish"]
        else:
            steps = (["preflight"] if kind == "export" else []) + [
                "plan",
                "numeric",
                "rgb",
                "index",
                "images",
                "source",
                "finish",
            ]
        for step in steps:
            print(f"Running {step} in {out}", flush=True)
            call = ["-m", "newton_preprocessing.workflow", step, str(args.workers)]
            if args.native or step in ("rgb", "source"):
                cmd = [sys.executable, *call]
            else:
                cmd = [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "-e",
                    "PYTHONDONTWRITEBYTECODE=1",
                    "-e",
                    "OPENBLAS_NUM_THREADS=1",
                    "-e",
                    "OMP_NUM_THREADS=1",
                    "-e",
                    "NEWTON_OUTPUT=" + str(out),
                    "-e",
                    "NEWTON_CONFIG=" + str(config),
                    "-v",
                    f"{ROOT}:{ROOT}:ro",
                    "-w",
                    str(ROOT),
                ]
                if not config.is_relative_to(ROOT):
                    cmd += ["-v", f"{config}:{config}:ro"]
                for mount in mounts:
                    cmd += ["-v", f"{mount}:{mount}:ro"]
                cmd += [
                    "-v",
                    f"{out}:{out}",
                    "--entrypoint",
                    "/opt/envs/depth/bin/python",
                    cfg["image"],
                    *call,
                ]
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
