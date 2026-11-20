"""Prepare source-indexed JPEGs on the host with ffmpeg, ffprobe and libzstd."""
import argparse
import bisect
import collections
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

RELEASE = Path('/root/Wzz/datasets/review_r55_bimanual_v2')
CACHE = Path('/root/Wzz/dp_runs/cache')
TASKS = ('pick_and_place', 'paper_rubbing', 'screw_turning', 'bottle_opening')
SIDES = ('left', 'right')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def decode(job):
    root, cache, src, digest, needed = job
    sys.path.insert(0, str(root / 'tools'))
    from audit import mcap, protobuf, sha

    dest = cache / (digest + '.zip')
    if dest.exists():
        with zipfile.ZipFile(dest) as z:
            if all(f'{side}/{i}' in z.NameToInfo for side in SIDES for i in needed[side]):
                return
    if sha(src) != digest:
        raise ValueError(f'MCAP digest mismatch: {src}')
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        tmp = Path(tmp)
        offsets = {s: [] for s in SIDES}
        streams = {s: (tmp / s).open('wb') for s in SIDES}
        try:
            for topic, _, _, _, data in mcap(src):
                if topic in ('/left/camera/video', '/right/camera/video'):
                    side = topic.split('/')[1]
                    offsets[side].append(streams[side].tell())
                    streams[side].write(protobuf(data)[3][0])
        finally:
            for stream in streams.values():
                stream.close()
        with zipfile.ZipFile(tmp / 'images.zip', 'w') as archive:
            for side in SIDES:
                if not needed[side]:
                    continue
                stream = str(tmp / side)
                probe = subprocess.check_output(['ffprobe', '-v', 'error', '-threads', '1',
                        '-show_frames', '-show_entries', 'frame=pkt_pos', '-of', 'json', stream])
                order = [bisect.bisect_right(offsets[side], int(f['pkt_pos'])) - 1
                         for f in json.loads(probe)['frames']]
                if sorted(order) != list(range(len(offsets[side]))):
                    raise ValueError(f'Non-bijective frame index: {src} {side}')
                # Sample source frames by their packet index, including streams with B-frames.
                chosen = [(n, i) for n, i in enumerate(order) if i in needed[side]]
                if len(chosen) != len(needed[side]):
                    raise ValueError(f'Missing frames in {src} {side}')
                expr = '+'.join(f'eq(n\\,{n})' for n, _ in chosen)
                folder = tmp / (side + '_jpeg')
                folder.mkdir()
                subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '1',
                      '-i', stream, '-vf', f'select={expr},scale=-2:224', '-vsync', '0',
                      '-threads', '1', '-q:v', '2', '-start_number', '0', str(folder / '%06d.jpg')],
                      check=True)
                for j, (_, packet) in enumerate(chosen):
                    archive.write(folder / f'{j:06d}.jpg', f'{side}/{packet}')
        os.replace(tmp / 'images.zip', dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release', type=Path, default=RELEASE)
    p.add_argument('--cache', type=Path, default=CACHE)
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    cache = args.cache / 'rgb-v1'
    cache.mkdir(parents=True, exist_ok=True)
    jobs = []
    for row in read(args.release / 'data/index.json'):
        if row['task'] != args.task:
            continue
        doc = read(args.release / 'data' / (row['record'] + '.json'))
        needs = collections.defaultdict(lambda: {s: set() for s in SIDES})
        indices = {j for i, ep in doc['windows'] if ep >= 0 for j in (i-1, i)}
        for j in indices:
            for side, value in zip(SIDES, doc['frames'][j]['sides']):
                cid, frame = value['image']
                needs[cid][side].add(frame)
        for cid, needed in needs.items():
            src = Path(doc['source_dir']) / cid.split('__')[-1] / 'data.mcap'
            jobs.append((args.release, cache, src, doc['hashes'][cid], needed))
    print(f'{args.task}: {len(jobs)} chunks', flush=True)
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        for n, _ in enumerate(pool.map(decode, jobs), 1):
            if n % 5 == 0 or n == len(jobs):
                print(f'{args.task}: {n}/{len(jobs)}', flush=True)


if __name__ == '__main__':
    main()
