"""Extract native tracking clocks for selected open-task sessions using the original MCAP reader."""
import argparse
import gzip
import json
import sys
from pathlib import Path


def main(root, audit, split):
    root=root.resolve()
    sys.path.insert(0, str(audit))
    from audit import mcap
    names = json.loads((root.parent/'index.json').read_bytes())['tables']['open-core/'+split]
    target = root/'native'
    target.mkdir(parents=True, exist_ok=True)
    for name, ids in names.items():
        dest = target/(name.replace('/','_')+'.json.gz')
        if not ids or dest.exists():
            continue
        tracks = []
        for chunk in sorted((audit.parent/'raw'/name).glob('*/data.mcap')):
            for topic, _, t, _, raw in mcap(chunk):
                if topic != '/tracking/poses':
                    continue
                h = json.loads(raw).get('right')
                if h:
                    tracks.append([t, h.get('locked',False), h.get('x'),h.get('y'),h.get('z'),h.get('q')])
        assert tracks and all(a[0]<=b[0] for a,b in zip(tracks,tracks[1:])),name
        tmp = dest.with_suffix('.tmp')
        with gzip.open(tmp,'wt') as f:
            json.dump(tracks, f, separators=(',',':'))
        tmp.replace(dest)
    print('Native tracking ready',split,len(names),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('audit',type=Path);p.add_argument('split')
    a=p.parse_args();main(a.root,a.audit,a.split)
