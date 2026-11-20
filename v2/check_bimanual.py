"""Full release validation and independent source spot checks (numpy/scipy/python-mcap)."""
import argparse,bisect,hashlib,importlib.metadata,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from mcap.reader import NonSeekingReader
from bimanual import load,save,STEP
from bimanual_dataset import action,observation
from audit import tf_decode

def validate(root,raw):
    idx=load(root/'index.json'); stats=defaultdict(Counter);sessions=set(); picked={}; norm=defaultdict(list); targets=hashlib.sha256()
    requested=load(root.parent/'review/samples.json')
    for row in idx:
        d=load(root/(row['record']+'.json')); group=stats[d['task']]; group['sessions']+=1
        assert d['session'] not in sessions;sessions.add(d['session'])
        barriers=[t for t,_ in d['barriers']]; frames=d['frames']
        group['quality_seconds']+=row['quality_grid_seconds'];group['work_spans']+=len(d['episodes'])
        used=set(); intervals=[]
        for i,e in d['windows']:
            if e<0:continue
            hist=frames[i-1:i+17]; assert len(hist)==18
            a,b=d['episodes'][e]; assert a<=hist[0]['t'] and hist[-1]['t']<b
            assert all(y['t']-x['t']==STEP for x,y in zip(hist,hist[1:]))
            assert bisect.bisect_right(barriers,hist[0]['t'])==bisect.bisect_right(barriers,hist[-1]['t'])
            assert all(a<=ts<=f['t'] and f['t']-ts<=age for f in hist for side in f['sides'] for ts,age in zip(side['times'],(STEP,STEP//2,STEP)))
            used.update((i-1,i));intervals.append((hist[0]['t'],hist[-1]['t']))
            vals=np.array([action(d,i,o) for o in range(1,17)],dtype='<f8')
            assert vals.shape==(16,22) and np.isfinite(vals).all();targets.update(vals.tobytes())
            if d['split']=='train':norm['action'].append(vals)
            group[d['split']+'_windows']+=1
            for key,(rid,anchor,stamp) in requested.items():
                if rid==d['record'] and i==anchor:
                    assert hist[1]['t']==stamp;picked[key]=(d,i)
            assert all(abs(f['sides'][0]['times'][2]-f['sides'][1]['times'][2])<=50_000_000 for f in hist)
            if d['record']=='paper_rubbing_007':
                lo=int(d['episodes'][0][1]);hi=lo+120*10**9
                assert hist[-1]['t']<lo or hist[0]['t']>=hi
        if used and d['split']=='train':
            norm['state'].append(np.array([[v for side in frames[i]['sides'] for v in observation(side)]+frames[i]['inter_hand'] for i in sorted(used)]))
        group['contributing_sessions']+=bool(intervals)
        end=0
        for a,b in intervals:
            group['window_union_seconds']+=(b-max(a,end))/1e9 if b>end else 0;end=max(b,end)
    fit={}
    for k,arrays in norm.items():
        x=np.concatenate(arrays);fit[k]=dict(count=len(x),mean=x.mean(0).tolist(),std=np.maximum(x.std(0),1e-6).tolist())
    evidence=[]
    for key,(d,i) in picked.items():
        fs=d['frames'][i-1:i+17]; look=defaultdict(dict); vis=defaultdict(dict)
        for cid in d['hashes']:
            # Only chunks containing selected times, plus neighbor pose/sensor chunks if needed.
            s=Path(d['session']); path=raw/s/cid.split('__')[-1]/'data.mcap'
            if not any(cid==s['image'][0] for f in fs for s in f['sides']):continue
            from audit import sha
            assert sha(path)==d['hashes'][cid]
            with path.open('rb') as h:
                counts=Counter()
                for schema,ch,m in NonSeekingReader(h,validate_crcs=True).iter_messages(log_time_order=False):
                    t=m.log_time;topic=ch.topic
                    if topic.endswith('/camera/video'):
                        vis[topic][(cid,counts[topic])]=t;counts[topic]+=1
                    elif topic=='/tf':look[topic][t]=tf_decode(m.data)
                    elif topic.endswith('/sensors'):look[topic][t]=json.loads(m.data)
        for f in fs:
            for j,side in enumerate(('left','right')):
                v=f['sides'][j];tp,ts,tv=v['times']; tf=look['/tf'][tp][side+'_controller'];sen=look['/'+side+'/sensors'][ts]
                assert vis['/'+side+'/camera/video'][tuple(v['image'])]==tv
                assert sen['encodersDeg']==v['q'] and sen['loads']==v['adc']
                np.testing.assert_allclose(tf['p'],v['p'],atol=1e-5)
        for offset in (1,8,16):
            actual=np.array(action(d,i,offset)).reshape(2,11)
            for j,side in enumerate(('left','right')):
                x,y=fs[1]['sides'][j],fs[offset+1]['sides'][j]
                a,b=[look['/tf'][v['times'][0]][side+'_controller'] for v in (x,y)]
                A,B=[Rotation.from_quat(v['q']) for v in (a,b)]
                expected=np.r_[A.inv().apply(np.subtract(b['p'],a['p'])),(A.inv()*B).as_matrix()[:,:2].T.flatten(),y['q']]
                np.testing.assert_allclose(actual[j],expected,atol=2e-5)
        evidence.append([key,d['task'],d['record'],fs[1]['t']])
    assert set(requested)==set(picked)
    save(root/'normalizer.json',fit)
    save(root/'checks.json',dict(stats=stats,independent_source_samples=evidence,approved_actions_sha256=targets.hexdigest(),
                                dependencies={p:importlib.metadata.version(p) for p in ('numpy','scipy','mcap')},python=sys.version))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('raw',type=Path);a=p.parse_args();validate(a.root,a.raw)
