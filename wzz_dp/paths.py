"""Resolve storage paths once for Python, Docker and tmux launchers."""
import os
from pathlib import Path
import shlex

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get('UMI_WORKSPACE', REPO.parent)).expanduser().resolve()


def location(variable, default):
    value = Path(os.environ.get(variable, default)).expanduser()
    return (WORKSPACE / value).resolve()


RUNS = location('UMI_RUNS', 'dp_runs')
RELEASE = location('UMI_RELEASE', 'datasets/review_r55_bimanual_v2')
AUDIT = location('UMI_AUDIT', 'data_audit/v1/chunks')
CACHE = location('UMI_CACHE', RUNS / 'cache')
SWEEP = location('UMI_SWEEP', RUNS / 'pnp_sweep_v2')
UPSTREAM = location('UMIFT_ROOT', 'UMI-FT')
WEIGHTS = location('UMI_CLIP_WEIGHTS', RUNS / 'weights/vit-b32.bin')
RAW = location('UMI_RAW_ROOT', '.') if os.environ.get('UMI_RAW_ROOT') else None
SWEEP_CONTAINER = os.environ.get('UMI_SWEEP_CONTAINER', 'wzz-pnp-sweep-v2')


def raw_session(record):
    """Use the release's recorded location or relocate it by its logical session ID."""
    return RAW / record['session'] if RAW is not None else Path(record['source_dir'])


if __name__ == '__main__':
    # The Bash launcher consumes these assignments without duplicating defaults.
    settings = dict(UMI_WORKSPACE=WORKSPACE, UMI_RUNS=RUNS, UMI_RELEASE=RELEASE,
                    UMI_AUDIT=AUDIT, UMI_CACHE=CACHE, UMI_SWEEP=SWEEP, UMIFT_ROOT=UPSTREAM,
                    UMI_CLIP_WEIGHTS=WEIGHTS, UMI_RAW_ROOT=RAW or '', UMI_SWEEP_CONTAINER=SWEEP_CONTAINER)
    for name, value in settings.items():
        print(f'export {name}={shlex.quote(str(value))}')
