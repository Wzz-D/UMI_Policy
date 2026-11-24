"""Classify training-only extension windows by reviewed interval containment."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path


def read(path):
    with gzip.open(path,'rt',encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def key(row):
    return row['device'],row['session'],int(row['grid_index'])


def classify(audit,manifests,out):
    core={key(x) for x in read(manifests/'open-core-train.csv.gz')}
    extra={key(x) for x in read(manifests/'open-expanded-train.csv.gz')}-core
    parts={p['id']:p for p in read(audit/'delivery-v2/review_parts.csv.gz')}
    contexts=defaultdict(list)
    labels={'linked_contact_or_hold':'contact_or_hold','linked_approach_or_grasp':'approach_or_grasp',
            'linked_place_release_or_retract':'release_or_retract'}
    for p in parts.values():
        if p['source']=='unassigned' and p['phase']=='open' and p['attempt']:
            contexts[p['attempt']].append((p,labels.get(p['reason'],'ambiguous')))
    group=defaultdict(list)
    out.mkdir(exist_ok=True,parents=True)
    with gzip.open(out/'phase_windows.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow(['device','session','grid_index','attempt','phase'])
        for row in read(audit/'delivery-v2-reviewed/expanded_newton_windows.csv.gz'):
            k=key(row)
            if k not in extra:continue
            attempt=row['attempt_id']
            owner=parts[attempt]
            assert owner['device']==k[0] and owner['session']==k[1] and owner['phase']=='open'
            spans=[(float(p['start_s']),float(p['end_s']),label)
                   for p,label in [(owner,'twist_candidate'),*contexts[attempt]]]
            segment=set()
            for tick in range(k[2],k[2]+17):
                matches={label for start,end,label in spans if start<=tick/10+1e-8<end}
                segment.add(next(iter(matches)) if len(matches)==1 else 'ambiguous')
            label=next(iter(segment)) if len(segment)==1 else 'transition'
            w.writerow([*k,attempt,label])
            group[label].append((k,attempt))
    assert sum(map(len,group.values()))==len(extra)
    with (out/'phase_support.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['phase','windows','attempts','sessions'])
        for label,items in sorted(group.items()):
            w.writerow([label,len(items),len({a for k,a in items}),len({k[:2] for k,a in items})])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('audit','manifests','out'): p.add_argument(arg,type=Path)
    a=p.parse_args();classify(a.audit,a.manifests,a.out)

