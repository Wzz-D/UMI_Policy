"""Freeze episode-safe open-cap history, startup coverage and stationary windows."""
import argparse
from collections import Counter, defaultdict
import csv
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

PERIOD = 100_000_000


def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8-sig') as stream:
        yield from csv.DictReader(stream)


def json_gz(path):
    with gzip.open(path, 'rb') as stream:
        return json.load(stream)


def merged(spans):
    result = []
    for a,b in sorted(spans):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1],b))
        else:
            result.append((a,b))
    return result


def episode_starts(audit):
    parts = {r['id']: r for r in rows(audit/'delivery-v2/review_parts.csv.gz')}
    def span(row):
        return tuple(round(float(row[key])*1e9) for key in ('start_s','end_s'))
    intervals = defaultdict(list)
    for row in parts.values():
        if row['source']=='unassigned' and row['phase']=='open' and row['attempt']:
            owner = parts[row['attempt']]
            if (owner['device'],owner['session']) != (row['device'],row['session']):
                raise ValueError('Linked interval belongs to a different recording')
            intervals[row['attempt']].append(span(row))
    result = defaultdict(dict)
    for tier,filename in [('core','main'),('expanded','expanded')]:
        for r in rows(audit/f'delivery-v2-reviewed/{filename}_newton_windows.csv.gz'):
            if r['phase'] != 'open':
                continue
            key = r['device']+'/'+r['session']
            i = int(r['grid_index'])
            owner = r['attempt_id']
            part = parts[owner]
            if (part['device'],part['session']) != (r['device'],r['session']):
                raise ValueError('Attempt owner belongs to a different recording')
            pieces = [span(part)]
            if tier=='expanded':
                pieces += intervals[owner]
            possible = [a for a,b in merged(pieces) if a <= i*PERIOD < b]
            if len(possible) != 1 or i in result[tier,key]:
                raise ValueError(f'Ambiguous attempt membership {tier} {key} {i}')
            result[tier,key][i] = (possible[0],int(r['anchor_ns']))
    return result


def stationary(actions, state, hist):
    actions = actions[:,:4].reshape(-1,4,2,13).astype(np.float64)
    first, second = actions[...,3:6], actions[...,6:9]
    trace = first[...,0]+second[...,1]+np.cross(first,second)[...,2]
    wrists = ((np.linalg.norm(actions[...,:3],axis=-1)<=.002) &
              ((trace-1)*.5 >= np.cos(np.deg2rad(.5))))
    angles = state[:,:22].reshape(-1,2,11)[:,:,9:11]
    forces = hist[:,:,-1].reshape(-1,2,2)
    return (wrists.all((1,2)) & (np.abs(actions[...,9:11]-angles[:,None])<=1.).all((1,2,3))
            & (np.abs(actions[...,11:13]-forces[:,None])<=.2).all((1,2,3)))


def record_index(job):
    cache,audit,key,groups=job
    name=key.replace('/','_')
    folder = audit/'sessions'/key
    rows = json_gz(folder/'grid.json.gz')
    native = json_gz(folder/'native_sensors.json.gz')
    native_ts = [np.array([r[0] for r in hand],dtype='i8') for hand in native]
    native_ok = [np.array([r[4] for r in hand],dtype=bool) for hand in native]
    sys.path.insert(0,str(audit))
    from audit import mcap
    tracker=np.sort(np.array([t for chunk in sorted((audit.parent/'raw'/key).glob('*/data.mcap'))
                              for topic,_,t,_,_ in mcap(chunk) if topic=='/tracking/poses'],dtype='i8'))
    if not len(tracker):
        raise ValueError('No native tracking timestamps in '+key)
    with np.load(cache/'numeric'/(name+'.npz'),allow_pickle=False) as z:
        ticks,refs,state,all_ids,action,hist = (z[k] for k in ('grid','refs','state','anchor','action','hist'))
    np.testing.assert_array_equal(ticks,[r['t'] for r in rows])
    first_ok = np.arange(len(ticks))
    for i in range(1,len(ticks)):
        if (rows[i]['ok'] and rows[i-1]['ok'] and rows[i]['segment']==rows[i-1]['segment']
                and ticks[i]-ticks[i-1]==PERIOD):
            first_ok[i]=first_ok[i-1]
    output,counts={},{}
    for tier,split,anchors,starts in groups:
        base=f'open-{tier}/{name}/'
        output[base+'bounds']=ticks[[0,-1]]
        ids=np.array(anchors,dtype='i8')
        pos=np.searchsorted(all_ids,ids)
        np.testing.assert_array_equal(all_ids[pos],ids)
        static=np.zeros(len(ticks),bool)
        static[ids]=stationary(action[pos],state[ids],hist[pos])
        start=np.full(len(ticks),-1,dtype='i4')
        cam=np.full((len(ticks),2),-1,dtype='i4')
        joint=np.full((len(ticks),2),-1,dtype='i4')
        pose=np.full(len(ticks),-1,dtype='i4')
        force=np.zeros((len(ticks),2),dtype='u1')
        complete=np.zeros(len(ticks),bool)
        for i in ids:
            offset,time=starts[int(i)]
            if ticks[i]!=time or not rows[i]['ok']:
                raise ValueError(f'Anchor time or validity mismatch at {key}/{i}')
            # Reviewed labels are in seconds from grid tick zero. Acquisition resets split an attempt.
            lower=max(ticks[i]-int(i)*PERIOD+offset,ticks[first_ok[i]])
            start[i]=max(first_ok[i],int(np.searchsorted(ticks,lower)))
            if start[i]>i:
                raise ValueError(f'Invalid episode start at {key}/{i}')
            lo=max(i-6,start[i])
            local_ticks=ticks[lo:i+1]
            tracking_rows=np.searchsorted(tracker,local_ticks,side='right')-1
            pose_times=tracker[tracking_rows]
            if (np.any(tracking_rows<0) or np.any(pose_times>local_ticks) or np.any(local_ticks-pose_times>PERIOD)):
                raise ValueError(f'Pose source time differs from the original audit at {key}/{i}')
            first_pose=int(np.searchsorted(pose_times,lower))
            if first_pose<len(local_ticks):
                pose[i]=lo+first_pose
            for h in range(2):
                # Only the requested six backwards ticks and the anchor are needed.
                # Each valid cached grid ref is the recording's as-of image for that grid tick.
                view=refs[lo:i+1,h]
                if (view>ticks[lo:i+1]).any() or (np.diff(view)<0).any():
                    raise ValueError(f'Noncausal or reversed video at {key}/{i}/{h}')
                first=int(np.searchsorted(view,lower))
                cam[i,h]=lo+first if first<len(view) else -1
                sensor_indices=[r['hands'][h]['sensor_index'] for r in rows[lo:i+1]]
                joint_times=native_ts[h][sensor_indices]
                if np.any(joint_times>local_ticks) or np.any(np.diff(joint_times)<0):
                    raise ValueError(f'Noncausal joint source {key}/{i}/{h}')
                first_joint=int(np.searchsorted(joint_times,lower))
                if first_joint<len(local_ticks):
                    joint[i,h]=lo+first_joint
                end=rows[i]['hands'][h]['sensor_index']
                times=native_ts[h][end-31:end+1]
                if (len(times)!=32 or not native_ok[h][end-31:end+1].all() or
                        (times>ticks[i]).any() or (np.diff(times)<0).any()):
                    raise ValueError(f'Invalid cached force history {key}/{i}/{h}')
                force[i,h]=32-np.searchsorted(times,lower)
            complete[i]=(start[i]<=i-6 and np.all(cam[i]==i-6) and np.all(force[i]==32)
                         and pose[i]==i-6 and np.all(joint[i]==i-6))
        for k,v in dict(start=start,camera=cam,pose=pose,joint=joint,force=force,complete=complete,static=static).items():
            output[base+k]=v
        counts[f'open-{tier}/{split}']=dict(windows=len(ids),complete=int(complete.sum()),
            incomplete=int((~complete[ids]).sum()),stationary=int(static.sum()),
            complete_stationary=int((static & complete).sum()),moving_complete=int((~static & complete).sum()),
            left_no_rgb=int((cam[ids,0]<0).sum()),right_no_rgb=int((cam[ids,1]<0).sum()),
            left_force_padded=int((force[ids,0]<32).sum()),right_force_padded=int((force[ids,1]<32).sum()),
            left_no_force=int((force[ids,0]==0).sum()),right_no_force=int((force[ids,1]==0).sum()),
            left_no_joint=int((joint[ids,0]<0).sum()),right_no_joint=int((joint[ids,1]<0).sum()),
            no_pose=int((pose[ids]<0).sum()),pose_source_before_episode_at_first_tick=int(
                ((pose[ids]<0)|(pose[ids]>np.maximum(start[ids],ids-6))).sum()),
            left_joint_source_before_episode_at_first_tick=int(
                ((joint[ids,0]<0)|(joint[ids,0]>np.maximum(start[ids],ids-6))).sum()),
            right_joint_source_before_episode_at_first_tick=int(
                ((joint[ids,1]<0)|(joint[ids,1]>np.maximum(start[ids],ids-6))).sum()))
    return output,counts


def build(root,cache,audit,workers):
    root.mkdir(exist_ok=True,parents=True)
    index_payload=(cache/'index.json').read_bytes()
    tables=json.loads(index_payload)['tables']
    start=episode_starts(audit)
    jobs=defaultdict(list)
    for tier in ('core','expanded'):
        for split in ('train','validation','test'):
            source='expanded' if tier=='expanded' and split=='train' else 'core'
            for key,ids in tables[f'open-{tier}/{split}'].items():
                if ids:
                    jobs[key].append((tier,split,sorted(ids),{i:start[source,key][i] for i in ids}))
    totals=defaultdict(Counter)
    arrays={'cache_sha256':np.array(hashlib.sha256(index_payload).hexdigest()),'format_version':np.int64(2)}
    with ProcessPoolExecutor(workers) as pool:
        for idx,(group,counts) in enumerate(pool.map(record_index,
                ((cache,audit,key,groups) for key,groups in sorted(jobs.items()))),1):
            arrays.update(group)
            for key,counts_for_split in counts.items():
                totals[key].update(counts_for_split)
            if idx%50==0:
                print(f'Indexed {idx}/{len(jobs)} sessions',flush=True)
    out=root/'history_sweep.npz'
    with tempfile.NamedTemporaryFile(dir=root,delete=False) as stream:
        temp=Path(stream.name)
        np.savez_compressed(stream,**arrays)
    temp.replace(out)
    coverage=dict(splits=totals,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                  cache_sha256=str(arrays['cache_sha256']))
    (root/'history_sweep_coverage.json').write_text(json.dumps(coverage,indent=2))
    print(json.dumps(coverage),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--cache',type=Path,default=Path('/runs'))
    parser.add_argument('--audit',type=Path,default=Path('/audit'))
    parser.add_argument('--workers',type=int,default=4)
    a=parser.parse_args()
    build(a.root,a.cache,a.audit,a.workers)
