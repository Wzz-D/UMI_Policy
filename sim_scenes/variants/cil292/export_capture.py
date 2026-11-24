"""Run on the capture server. Export source-resolution, packet-indexed RGB and tracking."""
import argparse
import bisect
import collections
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

RELEASE = Path('/root/Wzz/datasets/review_r55_bimanual_v2')
SIDES = ('left', 'right')
# Requested offsets in seconds from the first grid frame, snapped to reviewed intervals.
CLIPS = {'pick_and_place_001': None, 'bottle_opening_001': None,
         'pick_and_place_008': (29, 41), 'pick_and_place_009': (48, 66),
         'pick_and_place_010': (3, 12), 'bottle_opening_002': (2, 48)}


def extract(job):
    source, digest, needed = job
    from audit import mcap, protobuf, sha
    assert sha(source) == digest
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        offsets = [[], []]
        with (tmp/'left').open('wb') as left, (tmp/'right').open('wb') as right:
            for topic, _, _, _, data in mcap(source):
                if topic in ('/left/camera/video', '/right/camera/video'):
                    side = int(topic.startswith('/right'))
                    stream = (left,right)[side]
                    offsets[side].append(stream.tell())
                    stream.write(protobuf(data)[3][0])
        for side, name in enumerate(SIDES):
            if not needed[name]:
                continue
            inp = str(tmp/name)
            info = subprocess.check_output(['ffprobe','-v','error','-threads','1','-show_frames',
                '-show_entries','frame=pkt_pos','-of','json',inp])
            order = [bisect.bisect_right(offsets[side], int(x['pkt_pos']))-1 for x in json.loads(info)['frames']]
            assert sorted(order) == list(range(len(offsets[side])))
            chosen = [(n,i) for n,i in enumerate(order) if i in needed[name]]
            assert len(chosen) == len(needed[name])
            expr = '+'.join(f'eq(n\\,{n})' for n,_ in chosen)
            subprocess.run(['ffmpeg','-nostdin','-v','error','-threads','1','-i',inp,'-vf','select='+expr,
                '-vsync','0','-threads','1','-q:v','2','-start_number','0',str(tmp/(name+'-%05d.jpg'))],check=True)
            for n,(_,i) in enumerate(chosen):
                for dest in needed[name][i]:
                    shutil.copyfile(tmp/f'{name}-{n:05d}.jpg',dest)


def export(out):
    sys.path.insert(0,str(RELEASE/'tools'))
    jobs=[]
    for rec, period in CLIPS.items():
        d=json.loads((RELEASE/'data'/(rec+'.json')).read_text())
        outdir=out/rec
        outdir.mkdir(parents=True,exist_ok=True)
        src=d['frames']
        approved={j for i,ep in d['windows'] if ep>=0 for j in range(i,i+17)}
        selected=[i for i in sorted(approved) if (not period and i%4==0) or
                  (period and period[0]<=(src[i]['t']-src[0]['t'])/1e9<=period[1])]
        if period:
            segments=[[]]
            barriers=[b[0] for b in d['barriers']]
            for i in selected:
                if segments[-1]:
                    prev=src[segments[-1][-1]]['t']
                    if src[i]['t']-prev!=100_000_000 or any(prev<b<=src[i]['t'] for b in barriers):
                        segments.append([])
                segments[-1].append(i)
            selected=max(segments,key=len)
        refs=collections.defaultdict(lambda:{s:collections.defaultdict(list) for s in SIDES})
        frames=[]
        for i in selected:
            frame=src[i]
            for side,v in zip(SIDES,frame['sides']):
                cid,packet=v['image']
                refs[cid][side][packet].append(outdir/f'{i:04d}_{side}.jpg')
            frames.append(dict(i=i,t=frame['t'],sides=frame['sides']))
        (outdir/'frames.json').write_text(json.dumps(dict(record=rec,role='replay' if period else 'fit',
            release_sha256=d['hashes'],frames=frames),separators=(',',':')))
        for cid,needed in refs.items():
            jobs.append((Path(d['source_dir'])/cid.split('__')[-1]/'data.mcap',d['hashes'][cid],needed))
        print(rec,len(frames),flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(extract,jobs))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path)
    export(p.parse_args().output)
