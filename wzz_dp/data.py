"""R55 v2 training adapter. The release and raw MCAPs are read-only inputs."""
import argparse
import bisect
import collections
import concurrent.futures
import functools
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np
from PIL import Image
from wzz_dp.prepare_rgb import CACHE, RELEASE, SIDES, TASKS, read

from wzz_dp.paths import AUDIT

# Version of the numeric data format used by published caches and checkpoints.
# Bump when the numeric adapter changes the interpretation of a window.
NUMERIC_VERSION = 'ccd39c740fef1d009cd36e708f195ee412e61d7f9b3cd9898199301fd71b6679'
SCHEMA = dict(version=1, sides=SIDES, state_per_side=['world_xyz_m', 'world_rot6_columns', 'q0_deg', 'q1_deg'],
              state_tail='left_from_right_pose9', tactile='[left0,left1,right0,right1] x oldest_to_newest_32_counts',
              action_per_side=['anchor_xyz_m', 'anchor_rot6_columns', 'q0_deg', 'q1_deg', 'adc0_counts', 'adc1_counts'],
              obs_times_s=[-0.1, 0.0], future_steps=16, period_s=0.1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rotations(q):
    x, y, z, w = np.moveaxis(q, -1, 0)
    s = 2 / np.sum(q*q, axis=-1)
    values = [1-s*(y*y+z*z), s*(x*y-z*w), s*(x*z+y*w),
              s*(x*y+z*w), 1-s*(x*x+z*z), s*(y*z-x*w),
              s*(x*z-y*w), s*(y*z+x*w), 1-s*(x*x+y*y)]
    return np.stack(values, axis=-1).reshape(*q.shape[:-1], 3, 3)


def columns(r):
    return np.swapaxes(r[..., :, :2], -1, -2).reshape(*r.shape[:-2], 6)


def sensor_streams(doc, audit):
    streams = [dict(ts=[], values=[], last_break=[]) for _ in SIDES]
    previous = [None, None]
    for cid, digest in sorted(doc['hashes'].items()):
        chunk = audit / cid
        if read(chunk / 'audit.json')['source_sha256'] != digest:
            raise ValueError(f'Audit/source mismatch: {cid}')
        with gzip.open(chunk / 'signals.json.gz', 'rt') as f:
            signals = json.load(f)
        for k, side in enumerate(SIDES):
            stream = streams[k]
            for row in signals.get(f'/{side}/sensors', []):
                t, v = row['log_time_ns'], row['data']
                signature = (v.get('board'), v.get('loadsNulled'))
                adc = v.get('loads')
                ok = (signature[0] and v.get('encoderStatus') == [0, 0] and
                      isinstance(adc, list) and len(adc) == 2 and
                      all(isinstance(x, (int, float)) and np.isfinite(x) for x in adc))
                if not ok:
                    previous[k] = None
                    continue
                tick, seq = int(v['masterTimeTicks']), int(v['seq'])
                prev = previous[k]
                if stream['ts'] and t <= stream['ts'][-1]:
                    raise ValueError(f'Unordered ADC: {cid} {side}')
                contiguous = (prev is not None and t-prev[0] <= 50_000_000 and
                              signature == prev[1] and tick > prev[2] and seq == prev[3]+1)
                first = stream['last_break'][-1] if contiguous else len(stream['ts'])
                stream['ts'].append(t)
                stream['values'].append(adc)
                stream['last_break'].append(first)
                previous[k] = (t, signature, tick, seq)
    return [{k: np.asarray(v) for k, v in stream.items()} for stream in streams]


def build(job):
    release, audit, cache, row = job
    record = row['record']
    path = release / 'data' / (record + '.json')
    if sha(path) != row['sha256']:
        raise ValueError(f'Release record mismatch: {record}')
    target = cache / (record + '.npz')
    fingerprint = row['sha256'] + NUMERIC_VERSION
    if target.exists():
        with np.load(target) as z:
            if str(z['fingerprint']) == fingerprint:
                return record, row['approved_windows'], len(z['anchor'])
    d = read(path)
    frames = d['frames']
    grid = np.array([f['t'] for f in frames], dtype='int64')
    sides = [f['sides'] for f in frames]
    obs_times = np.array([[v['times'] for v in pair] for pair in sides])
    if (obs_times > grid[:, None, None]).any():
        raise ValueError(f'Future observation: {record}')
    windows = np.array([(i, ep) for i, ep in d['windows'] if ep >= 0], dtype='int64').reshape(-1, 2)
    anchor, episode = windows.T
    barriers = sorted(t for t, _ in d['barriers'])
    lower = np.array([max(d['episodes'][ep][0], barriers[bisect.bisect_right(barriers, grid[i])-1]
                          if bisect.bisect_right(barriers, grid[i]) else grid[0]) for i, ep in windows])
    hist, keep = [], np.ones(len(windows), dtype=bool)
    adc = np.array([[v['adc'] for v in pair] for pair in sides])
    for k, stream in enumerate(sensor_streams(d, audit)):
        ts = stream['ts']
        end = np.searchsorted(ts, grid[anchor], side='right')-1
        start = end-31
        idx = np.maximum(end, 0)
        ok = ((start >= 0) & (start >= stream['last_break'][idx]) &
              (ts[np.maximum(start, 0)] >= lower) & (ts[idx] == obs_times[anchor, k, 1]))
        if not np.array_equal(stream['values'][idx[ok]], adc[anchor[ok], k]):
            raise ValueError(f'ADC disagrees with v2: {record}')
        hist.append(stream['values'][np.maximum(start[:, None]+np.arange(32), 0)])
        keep &= ok
    hist = np.concatenate(hist, axis=-1)[keep].transpose(0, 2, 1)
    anchor, episode = anchor[keep], episode[keep]
    future = anchor[:, None]+np.arange(1, 17)
    np.testing.assert_array_equal(grid[future]-grid[anchor, None], np.broadcast_to(
                                  np.arange(1, 17)*100_000_000, future.shape))
    p = np.array([[v['p'] for v in pair] for pair in sides])
    rot = rotations(np.array([[v['r'] for v in pair] for pair in sides]))
    q = np.array([[v['q'] for v in pair] for pair in sides])
    inv = rot[anchor, None].swapaxes(-2, -1)
    translation = (inv @ (p[future]-p[anchor, None])[..., None])[..., 0]
    act = np.concatenate([translation, columns(inv @ rot[future]), q[future], adc[future]], axis=-1)
    state = np.concatenate([np.concatenate([p, columns(rot), q], axis=-1).reshape(len(grid), 22),
                            [f['inter_hand'] for f in frames]], axis=-1)
    hashes = sorted(d['hashes'])
    refs = [[[hashes.index(v['image'][0]), v['image'][1]] for v in pair] for pair in sides]
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as f:
        np.savez_compressed(f, fingerprint=fingerprint, anchor=anchor, grid=grid, state=state.astype('f'),
                            hist=hist.astype('f'), action=act.reshape(len(anchor), 16, 26).astype('f'),
                            refs=np.asarray(refs, dtype='int32'), hashes=[d['hashes'][cid] for cid in hashes])
        temp = f.name
    os.replace(temp, target)
    return record, row['approved_windows'], len(anchor)


@functools.lru_cache(maxsize=32)
def archive(path):
    return zipfile.ZipFile(path)


class Dataset:
    def __init__(self, task, split, cache=CACHE, release=RELEASE):
        self.release, self.cache, self.task = release, cache, task
        self.records, self.ends, self.names = [], [], []
        groups = collections.defaultdict(set)
        self.version = sha(release / 'data/index.json') + ':' + NUMERIC_VERSION
        for row in read(release / 'data/index.json'):
            groups[row['split']].add(row['session'])
            if row['task'] != task or row['split'] != split:
                continue
            with np.load(cache / 'numeric' / (row['record']+'.npz')) as z:
                if str(z['fingerprint']) != row['sha256'] + self.version.split(':')[1]:
                    raise ValueError('Stale numeric cache; rerun python -m wzz_dp.data for this task')
                d = {k: z[k] for k in ('anchor','grid','state','hist','action','refs','hashes')}
            self.records.append(d)
            self.names.append(row['record'])
            self.ends.append((self.ends[-1] if self.ends else 0)+len(d['anchor']))
        if groups['train'] & groups['validation'] or not self.ends or not self.ends[-1]:
            raise ValueError(f'Invalid split: {task} {split}')

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        k = bisect.bisect_right(self.ends, index)
        j = index - (self.ends[k-1] if k else 0)
        d = self.records[k]
        i = d['anchor'][j]
        images = []
        for frame in d['refs'][i-1:i+1]:
            for side, (cid, n) in zip(SIDES, frame):
                z = archive(self.cache/'rgb-v1'/(d['hashes'][cid]+'.zip'))
                with Image.open(io.BytesIO(z.read(f'{side}/{n}'))) as im:
                    images.append(np.asarray(im.convert('RGB')))
        return dict(rgb=np.stack(images), state=d['state'][i-1:i+1], hist=d['hist'][j],
                    action=d['action'][j], record=self.names[k], anchor_ns=d['grid'][i])


def fit(dataset):
    stats = {}
    for key in ('state', 'action', 'hist'):
        minima, maxima = [], []
        for d in dataset.records:
            if not len(d['anchor']):
                continue
            x = d[key]
            if key == 'state':
                x = x[np.unique(np.r_[d['anchor']-1, d['anchor']])]
            if key == 'hist':
                x = x.swapaxes(-2, -1)
            x = x.reshape(-1, x.shape[-1])
            minima.append(x.min(0))
            maxima.append(x.max(0))
        lo, hi = np.min(minima, 0), np.max(maxima, 0)
        center, scale = (lo+hi)/2, (hi-lo)/2
        scale[scale < 1e-6] = 1
        offsets = {'state':[3,14,25], 'action':[3,16], 'hist':[]}[key]
        for col in offsets:
            center[col:col+6], scale[col:col+6] = 0, 1
        stats[key] = dict(center=center.tolist(), scale=scale.tolist())
    return stats


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=TASKS+('all',), default='all')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--release', type=Path, default=RELEASE)
    p.add_argument('--audit', type=Path, default=AUDIT)
    p.add_argument('--cache', type=Path, default=CACHE)
    a = p.parse_args()
    out = a.cache/'numeric'
    out.mkdir(exist_ok=True, parents=True)
    rows = [r for r in read(a.release/'data/index.json') if a.task in (r['task'], 'all')]
    rows.sort(key=lambda r: TASKS.index(r['task']))
    with concurrent.futures.ProcessPoolExecutor(a.workers) as pool:
        for result in pool.map(build, [(a.release,a.audit,out,r) for r in rows]):
            print(*result, flush=True)
