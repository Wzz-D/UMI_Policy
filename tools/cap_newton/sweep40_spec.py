"""Frozen configurations and selection rules for the open-cap 40k sweep."""
from dataclasses import dataclass
import json
import os
from pathlib import Path


@dataclass(frozen=True)
class Config:
    batch: int = 12
    lr: float = 2e-4
    vision_lr: float = 1e-5
    first4: float = 1.
    approach: bool = False


CONFIGS = {'A':Config(lr=4e-4), 'B':Config(), 'C':Config(lr=1e-4), 'D':Config(approach=True),
           'E':Config(batch=24), 'F':Config(batch=8,lr=5e-5), 'G':Config(vision_lr=1e-6), 'H':Config(first4=3.)}
STEPS = (5000, 5200, 10000, 20000, 30000, 40000)
NOISE = (17, 42, 97)
METRICS = ('position_mm','rotation_deg','q0_deg','q1_deg','F0_N','F1_N')
WEIGHTS = (.2,.2,.2,.2,.1,.1)
LEFT_LIMITS = (.5,.3,.15,.15,.05,.05)
RIGHT_LIMITS = (1.,.3,.3,.3)
CONTACT_LIMIT_N = .05


def save(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,allow_nan=False,indent=2),encoding='utf8')
    tmp.replace(path)


def read(path):
    return Path(path).read_text(encoding='utf8')


def load(path):
    return json.loads(read(path))
