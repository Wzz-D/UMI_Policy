"""R55 bimanual builder. Run on the audit host with Python 3.10+."""
from clock_quality import gate_clock, POLICY
import argparse
import bisect
import collections
import concurrent.futures
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
from pathlib import Path

from audit import mcap, protobuf, sha, tf_decode, rotation_distance, pose_transform

WORKSPACE = Path(os.environ.get('UMI_WORKSPACE', Path(__file__).resolve().parents[3])).expanduser().resolve()
ROOT = WORKSPACE / 'datasets/review_r55_20261118'
AUDIT = WORKSPACE / 'data_audit/v1'
SIDES = ('left', 'right')
STEP = 100_000_000
RULES = dict(period_ns=STEP, history=2, future=16, pose_age_ns=100_000_000,
             video_age_ns=100_000_000, sensor_age_ns=50_000_000,
             position_jump_m=.1, rotation_jump_deg=45, encoder_jump_deg=45,
             quat_squared_norm_tolerance=.01, internal_hold_weight=1)
def save(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')),encoding='utf8')

def load(path):
    return json.loads(path.read_text(encoding='utf8'))

def valid(xs,n):
    return isinstance(xs,list) and len(xs)==n and all(type(x) in (int,float) and math.isfinite(x) for x in xs)

def rotation(q):
    x,y,z,w=q
    s=2/sum(v*v for v in q)
    return [[1-s*(y*y+z*z),s*(x*y-w*z),s*(x*z+w*y)],
            [s*(x*y+w*z),1-s*(x*x+z*z),s*(y*z-w*x)],
            [s*(x*z-w*y),s*(y*z+w*x),1-s*(x*x+y*y)]]

def relative(base,target):
    A,B=rotation(base['r']),rotation(target['r'])
    d=[y-x for x,y in zip(base['p'],target['p'])]
    return [sum(A[k][i]*d[k] for k in range(3)) for i in range(3)]+[
        sum(A[k][i]*B[k][j] for k in range(3)) for j in range(2) for i in range(3)]

def latest(stream,t):
    idx=bisect.bisect_right(stream[0],t)-1
    return None if idx<0 else (stream[0][idx],stream[1][idx])

def process(args):
    row, out, chunks, decisions, split=args
    cuts=collections.defaultdict(set)
    entries=collections.defaultdict(list)
    prev={}; hashes={}; last_seen={}
    clocks={side:[] for side in SIDES}; cameras={side:[] for side in SIDES}; meta={}
    def cut(t,why):cuts[t].add(why)
    for cid in sorted(row['source_chunks']):
        chunk=chunks[cid]; path=Path(row['source_session_path'])/cid.split('__')[-1]/'data.mcap'
        hashes[cid]=sha(path)
        if hashes[cid]!=row['source_sha256'][cid]:raise ValueError(f'hash mismatch {cid}')
        if 'retime' in chunk:
            meta[cid]=load(path.with_name('retime.json'))
            if meta[cid]!=chunk['retime']:raise ValueError('changed retime '+cid)
        index=collections.Counter()
        for topic,enc,t,pt,data in mcap(path):
            if topic not in ('/tracking/poses','/tf','/gripper/sides') and not topic.endswith(('/sensors','/camera/video')):continue
            if topic in last_seen and t<=last_seen[topic] and topic not in ('/gripper/sides','/tf'):
                raise ValueError(f'nonmonotone {cid} {topic} {t}')
            last_seen[topic]=t
            if topic=='/gripper/sides':
                d=json.loads(data)
                signature={uid:(v.get('side'),v.get('camera')) for uid,v in d['boards'].items()}
                if 'map' in prev and signature!=prev['map']:cut(t,'side_mapping_change')
                prev['map']=signature
            elif topic=='/tf':entries['tf'].append((t,tf_decode(data)))
            elif topic=='/tracking/poses':
                d=json.loads(data)
                for side in SIDES:
                    v=d.get(side,{}); q=v.get('q'); p=[v.get(k) for k in 'xyz']
                    ok=d.get('frame_id')=='floor' and v.get('locked') is True and valid(q,4) and valid(p,3) and abs(sum(x*x for x in q)-1)<.01
                    value=None
                    if ok:
                        pos,rot=pose_transform(v); value={'p':pos,'r':rot,'frame':d.get('frame_id')}
                        old=prev.get(side+'p')
                        if old and (value['frame']!=old['frame'] or math.dist(pos,old['p'])>.1 or rotation_distance(rot,old['r'])>45):
                            cut(t,side+'_pose_jump'); value=None
                    else:cut(t,side+'_invalid_pose')
                    prev[side+'p']=value; entries[side+'p'].append((t,value))
            elif topic.endswith('/sensors'):
                side=topic.split('/')[1]; d=json.loads(data); key=side+'s'
                q=d.get('encodersDeg'); adc=d.get('loads'); uid=d.get('board'); zero=d.get('loadsNulled')
                ok=valid(q,2) and valid(adc,2) and d.get('encoderStatus')==[0,0] and uid and prev.get('map',{}).get(uid,(None,))[0]==side
                value=dict(q=q,adc=adc,uid=uid,zero=zero) if ok else None
                if meta:clocks[side].append((t,int(d['masterTimeTicks']),int(d['timerHz']),int(d['seq']),uid,cid))
                old=prev.get(key)
                if old and value:
                    if old['uid']!=uid or old['zero']!=zero:cut(t,side+'_board_or_zero_change')
                    if max(abs(a-b) for a,b in zip(q,old['q']))>45:cut(t,side+'_encoder_jump');value=None
                    if int(d['masterTimeTicks'])<=prev[side+'ticks']:cut(t,side+'_clock_reset')
                if not value:cut(t,side+'_invalid_sensor')
                prev[key]=value;prev[side+'ticks']=int(d.get('masterTimeTicks',0));entries[key].append((t,value))
            else:
                side=topic.split('/')[1]; info=chunk['videos'][topic]
                ref=[cid,index[topic]] if info.get('timing_verified') else None
                cameras[side].append((t,[cid,index[topic]]))
                entries[side+'v'].append((t,ref));index[topic]+=1
        for topic,n in index.items():
            if n!=chunk['videos'][topic]['message_count']:raise ValueError(cid)
    tf=dict(entries.pop('tf',[]))
    for side in SIDES:
        for i,(t,p) in enumerate(entries[side+'p']):
            other=tf.get(t,{}).get(side+'_controller')
            if p and other and (math.dist(other['p'],p['p'])>1e-5 or rotation_distance(other['q'],p['r'])>.01):
                cut(t,side+'_tf_mismatch');entries[side+'p'][i]=(t,None)
    streams={}
    for side in SIDES:
        for kind,age in [('p',RULES['pose_age_ns']),('v',RULES['video_age_ns']),('s',RULES['sensor_age_ns'])]:
            key=side+kind; events=entries[key]
            streams[key]=([t for t,_ in events],[v for _,v in events])
            for (a,_),(b,_) in zip(events,events[1:]):
                if b-a>age:cut(a+age+1,key+'_gap')
    accepted=[(int(a),int(b)) for a,b in row['quality_intervals_ns']['both_sides_simultaneous']]
    bad=[]; clock_events=[];reference=None
    if meta:
        accepted,bad,clock_events,reference=gate_clock(clocks,cameras,meta,accepted,int(row['start_ns']),int(row['end_ns']))
    for a,b in accepted:
        cut(a,'quality_epoch_start');cut(b+1,'quality_epoch_end')
    barriers=sorted(cuts); start=int(row['start_ns']);end=int(row['end_ns'])
    spans=[[int(a),int(b)] for a,b in decisions.get(row['record_id'],[])]
    for a,b in spans:
        if not start<=a<b<=end:raise ValueError('invalid approved boundary')
    if sorted(spans)!=spans or any(b>c for (_,b),(c,_) in zip(spans,spans[1:])):raise ValueError('overlapping boundaries')
    frames=[]; windows=[]; runs=[]; streak=0;last_group=None
    review_samples=[];previous=None
    for t in range(start,end+1,STEP):
        barrier=bisect.bisect_right(barriers,t)
        epoch=barriers[barrier-1] if barrier else start
        episode=next((i for i,(a,b) in enumerate(spans) if a<=t<b),-1)
        gate=next(((a,b) for a,b in accepted if a<=t<=b),None)
        if gate is None:
            streak=0;previous=None;continue
        epoch=max(epoch,gate[0],spans[episode][0] if episode>=0 else start)
        group=(barrier,episode)
        sides=[]
        for side in SIDES:
            readings=[latest(streams[side+k],t) for k in 'psv']
            if any(r is None or r[1] is None or r[0]<epoch or t-r[0]>age for r,age in zip(readings,(100_000_000,50_000_000,100_000_000))):break
            (tp,p),(ts,s),(tv,v)=readings
            sides.append(dict(**p,**s,image=v,times=[tp,ts,tv]))
        if len(sides)!=2 or abs(sides[0]['times'][2]-sides[1]['times'][2])>50_000_000:
            streak=0;previous=None;continue
        if group!=last_group:streak=0
        if not streak:runs.append([t,t])
        runs[-1][1]=t
        if previous and streak:
            active=any(math.dist(x['p'],y['p'])>.001 or rotation_distance(x['r'],y['r'])>.5 or max(abs(a-b) for a,b in zip(x['q'],y['q']))>.5 or max(abs(a-b) for a,b in zip(x['adc'],y['adc']))>8 for x,y in zip(previous,sides))
            review_samples.append([t,active])
        previous=sides
        frames.append(dict(t=t,sides=sides,inter_hand=relative(*sides)))
        streak+=1;last_group=group
        if streak>=RULES['history']+RULES['future']:
            anchor=len(frames)-1-RULES['future']
            if episode<0 or all(spans[episode][0]<=z<spans[episode][1] for side in frames[anchor-1]['sides'] for z in side['times']):
                windows.append([anchor,episode])
    hints=[]; quiet=[]
    for t,active in review_samples+[[end,True]]:
        if quiet and (active or t-quiet[-1]>STEP):
            if quiet[-1]-quiet[0]>=1_000_000_000:hints.append([quiet[0],quiet[-1]])
            quiet=[]
        if not active:quiet.append(t)
    obj=dict(record=row['record_id'],session=row['session'],task=row['task'],split=split,
             frames=frames,windows=windows,runs=runs,episodes=spans,quiet_review_hints=hints,
             alignment=dict(quarantine=bad,events=clock_events,master_offset_ns=reference,accepted=accepted),
             source_dir=row['source_session_path'],hashes=hashes,
             barriers=[[t,sorted(cuts[t])] for t in barriers])
    path=out/(row['record_id']+'.json');save(path,obj)
    return dict(record=row['record_id'],session=row['session'],task=row['task'],split=split,
                quality_grid_seconds=sum((b-a)/1e9 for a,b in runs),old_seconds=row['quality_seconds']['both_sides_simultaneous'],
                grid_runs=len(runs),episodes=len(spans),candidate_windows=len(windows),approved_windows=sum(i>=0 for _,i in windows),sha256=sha(path))

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--boundaries',type=Path);a=p.parse_args()
    rows=load(ROOT/'selected_records.json');dec=load(a.boundaries) if a.boundaries else {}
    for r in rows:
        if r['record_id']=='pick_and_place_016':
            assert r['session']=='UMI004/20261109T021739Z'
            r['task']='screw_turning';dec[r['record_id']]=[[r['start_ns'],r['end_ns']]]
        if r['record_id']=='paper_rubbing_007':
            lo=int(r['start_ns'])+10*10**9;hi=lo+120*10**9
            assert all(int(b)<=lo or int(a)>=hi for a,b in dec[r['record_id']])
    v1={r['session']:r for r in load(ROOT.parent/'review_r55_bimanual_v1/data/index.json')}
    if set(dec)-{r['record_id'] for r in rows}:raise ValueError('unknown record')
    chunks={c['id']:c for c in load(AUDIT/'chunks.json')}
    a.out.mkdir(exist_ok=False,parents=True); jobs=[]
    for task in sorted({r['task'] for r in rows}):
        group=sorted((r for r in rows if r['task']==task),key=lambda r:hashlib.sha256(r['session'].encode()).digest())
        for i,r in enumerate(group):
            jobs.append((r,a.out,{k:chunks[k] for k in r['source_chunks']},dec,'validation' if i<max(1,round(len(group)*.2)) else 'train'))
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:summary=list(pool.map(process,jobs))
    for task in sorted({r['task'] for r in summary}):
        usable=[r for r in summary if r['task']==task and r['approved_windows']]
        val={r['record'] for r in summary if v1[r['session']]['approved_windows'] and v1[r['session']]['split']=='validation'}
        fresh=[r for r in usable if not v1[r['session']]['approved_windows']]
        slots=max(0, max(1,round(len(usable)*.2))-sum(r['record'] in val for r in usable))
        val.update(r['record'] for r in fresh[:slots])
        for r in summary:
            if r['task']!=task:continue
            split='validation' if r['record'] in val else 'train'
            path=a.out/(r['record']+'.json')
            if r['split']!=split:
                d=load(path);d['split']=r['split']=split;save(path,d);r['sha256']=sha(path)
    save(a.out/'index.json',summary)
    save(a.out/'provenance.json',dict(clock_policy=POLICY,clock_code=sha(Path(__file__).with_name('clock_quality.py')),rules=RULES,python=platform.python_version(),code=sha(Path(__file__)),parser=sha(Path(__file__).with_name('audit.py')),selection=sha(ROOT/'selected_records.json'),audit=sha(AUDIT/'chunks.json'),boundaries=dec))
if __name__=='__main__':main()

