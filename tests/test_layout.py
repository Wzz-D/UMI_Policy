import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from wzz_dp.data import Dataset, sha


class LayoutTest(unittest.TestCase):
    def test_paths_follow_workspace_from_another_directory(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix='umi layout ') as tmp:
            root = Path(tmp).resolve()
            env = {k: v for k, v in os.environ.items() if not k.startswith('UMI_')}
            env.update(PYTHONPATH=str(repo), UMI_WORKSPACE=str(root),
                       UMI_RUNS='my runs', UMI_RAW_ROOT='raw')
            command = ("from wzz_dp.paths import CACHE, SWEEP, raw_session; "
                       "print(CACHE, SWEEP, raw_session({'session': 'session01'}), sep=chr(10))")
            result = subprocess.check_output([sys.executable, '-c', command], env=env,
                                             cwd=root, text=True)
            self.assertEqual(list(map(Path, result.splitlines())),
                             [root/'my runs/cache', root/'my runs/pnp_sweep_v2', root/'raw/session01'])

    def test_published_numeric_cache_can_be_relocated(self):
        published = 'ccd39c740fef1d009cd36e708f195ee412e61d7f9b3cd9898199301fd71b6679'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root/'release/data/index.json'
            index.parent.mkdir(parents=True)
            index.write_text(json.dumps([dict(record='record', task='pick_and_place',
                                              split='validation', session='s', sha256='demo')]))
            numeric = root/'cache/numeric'
            numeric.mkdir(parents=True)
            fields = {k: [] for k in ('grid', 'state', 'hist', 'action', 'refs', 'hashes')}
            np.savez(numeric/'record.npz', anchor=[1], fingerprint='demo'+published, **fields)
            dataset = Dataset('pick_and_place', 'validation', root/'cache', root/'release')
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset.version, sha(index)+':'+published)
