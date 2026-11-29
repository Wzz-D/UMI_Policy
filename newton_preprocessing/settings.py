"""Input locations are configured before any stage is imported by a worker."""

import csv
import gzip
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "baselines"
CONFIG = json.loads(Path(os.environ.get("NEWTON_CONFIG", REPO / "config/024.json")).read_bytes())
OLD, NEW, REL, REFERENCE = (
    Path(CONFIG[name]) for name in ("old_audit", "new_audit", "catalog", "reference")
)
OUT = Path(os.environ["NEWTON_OUTPUT"]).resolve()
PREFLIGHT = OUT / "source_open_preflight.json"


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))
