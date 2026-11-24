"""Check source frame convention directly against the recorded controller transforms."""
import csv,gzip,json,math,sys
from pathlib import Path
def verify(audit,root):
    sys.path.insert(0,str(audit));from audit import mcap,tf_decode,pose_transform,rotation_distance
    split=json.loads((root/'split.json').read_bytes())['sessions'];selected={}
    with gzip.open(audit/'delivery-v2-reviewed/main_newton_windows.csv.gz','rt',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            k=r['device']+'/'+r['session']
            if split[k]=='train':selected.setdefault((r['device'],r['phase']),(k,int(r['anchor_ns'])))
    rows=[]
    for (device,phase),(k,t0) in sorted(selected.items()):
        tracking={};tfs={}
        for chunk in sorted((audit.parent/'raw'/k).glob('*/data.mcap')):
            for topic,_,t,_,raw in mcap(chunk):
                if abs(t-t0)>200_000_000:continue
                if topic=='/tracking/poses':tracking[t]=json.loads(raw)
                if topic=='/tf':tfs[t]=tf_decode(raw)
        for side in ('left','right'):
            deltas=[]
            for t in tracking.keys()&tfs.keys():
                v=tracking[t].get(side);tf=tfs[t].get(side+'_controller')
                if tf and v and v['locked']:
                    p,q=pose_transform(v);deltas.append((math.dist(p,tf['p']),rotation_distance(q,tf['q'])))
            if not deltas:raise ValueError((k,side,'no comparable locked samples'))
            p,q=map(max,zip(*deltas));assert p<1e-5 and q<.01,(k,side,p,q)
            rows.append(dict(session=k,phase=phase,hand=side,n=len(deltas),max_m=p,max_deg=q))
    assert len(rows)==16
    (root/'axes_check.json').write_text(json.dumps(rows,indent=2));print('Matching tracking/tf pairs:',sum(r['n'] for r in rows))
if __name__=='__main__':verify(Path(sys.argv[1]).resolve(),Path(sys.argv[2]))
