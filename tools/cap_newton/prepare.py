"""Build train-only retrieval references and causal numeric caches in Newtons."""
import argparse,collections,csv,gzip,hashlib,json,os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from split import read
A=Path(os.environ.get('CAP_AUDIT','/audit')); OUT=Path(os.environ.get('CAP_RUNS','/runs'))
sys.path.insert(0,str(A));sys.path.insert(0,str(A/'delivery'))
from fuse_labels import features,overlap
from force_window import poses,columns,build_window
from calibration_check import validate

def key(r):return r['device']+'/'+r['session']
def readjson(p):return json.loads(p.read_bytes())
def dump(p,value):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,sort_keys=True,allow_nan=False));tmp.replace(p)

def evidence(split,held):
    labs=collections.defaultdict(list)
    for i,r in enumerate(read(A/'delivery/phases.csv')):
        k=key(r)
        if split['sessions'][k]=='train' and k not in held and r['review']!='unassigned':labs[k].append((i,r))
    vec=[];truth=[];keys=[];targets=[]
    for k,rows in sorted(labs.items()):
        folder=A/'sessions'/k
        ps=readjson(folder/'clip_proposals.json')['proposals']
        if not ps:continue
        with np.load(folder/'clip_features.npz') as z:vs=features(z['v'])
        for p,v in zip(ps,vs):
            if not p['complete']:continue
            ov,i,r=max(((overlap(p['a'],p['b'],float(r['start_s']),float(r['end_s'])),i,r) for i,r in rows),key=lambda x:x[0])
            if ov<.6:continue
            if r['review']=='automatic_candidate':
                targets.append((i,k,p.get('direction'),v))
            elif r['review'] in ('panel_checked','visual_checked'):
                vec.append(v);truth.append(r['phase'] if r['outcome']=='success' else 'other');keys.append(k)
    x=np.stack(vec);groups=np.asarray([split['groups'][k] for k in keys])
    def predict(k,v):
        sims=x@v;near=[];used=set()
        for j in np.argsort(-sims):
            if groups[j]==split['groups'][k] or keys[j] in used:continue
            near.append(truth[j]);used.add(keys[j])
            if len(near)==7:break
        return collections.Counter(near).most_common(1)[0]
    cv=[(*predict(k,v),y) for k,v,y in zip(keys,vec,truth)]
    gates={};rates={}
    for y in ('open','close'):
        gates[y]=8;rates[y]={}
        for m in range(4,8):
            matches=[z for z in cv if z[0]==y and z[1]>=m]
            good=sum(z[2]==y for z in matches);rates[y][m]=[good,len(matches)]
            if len(matches)>=15 and good>=.92*len(matches):gates[y]=min(gates[y],m)
    accepted={}
    for i,k,d,v in targets:
        y,n=predict(k,v)
        if d==y and n>=gates.get(y,8):accepted['P'+str(i)]=y
    dump(OUT/'train_retrieval.json',dict(sessions=sorted(set(keys)),thresholds=gates,cross_validation=rates,accepted=accepted))
    return accepted

def numeric(job):
    k,anchors=job;folder=A/'sessions'/k;dest=OUT/'numeric'/(k.replace('/','_')+'.npz')
    indices=np.array(sorted(anchors),dtype=np.int64)
    if dest.exists():
        with np.load(dest) as z:
            if np.array_equal(z['anchor'],indices):return
    grid=json.loads(gzip.decompress((folder/'grid.json.gz').read_bytes()))
    _,native=validate(folder,readjson(folder/'quality.json'),grid)
    safe=next(r for r in grid if r['ok'])
    data=[r if r['ok'] else safe for r in grid]
    pos,rot=poses(data);q=np.array([[h['q'] for h in r['hands']] for r in data]);f=np.array([[h['f'] for h in r['hands']] for r in data])
    li=rot[:,0].swapaxes(-1,-2)
    state=np.concatenate((np.concatenate((pos,columns(rot),q),axis=-1).reshape(-1,22),
                 (li@(pos[:,1]-pos[:,0])[...,None])[...,0],columns(li@rot[:,1])),axis=-1)
    assert all(grid[i]['anchor'] and grid[i]['t']==anchors[int(i)] for i in indices)
    fut=indices[:,None]+np.arange(1,17);inv=rot[indices,None].swapaxes(-1,-2)
    xyz=(inv@(pos[fut]-pos[indices,None])[...,None])[...,0]
    act=np.concatenate((xyz,columns(inv@rot[fut]),q[fut],f[fut]),axis=-1).reshape(-1,16,26)
    histories=[]
    for h,samples in enumerate(native):
        end=np.array([grid[i]['hands'][h]['sensor_index'] for i in indices])
        ids=end[:,None]+np.arange(-31,1)
        N=np.asarray([s[3] if s[4] else [0.,0.] for s in samples],dtype=float)
        histories.append(N[ids].transpose(0,2,1))
        np.testing.assert_array_equal(N[end],f[indices,h])
    hist=np.concatenate(histories,axis=1)
    times=np.array([r['t'] for r in grid]);refs=np.array([[h['video_ns'] for h in r['hands']] for r in data],dtype='int64')
    ref=build_window(folder,int(indices[0]))
    for x,y in [(ref['action'],act[0]),(ref['tactile_N'],hist[0]),(ref['state'],state[indices[0]-1:indices[0]+1])]:
        np.testing.assert_allclose(x,y,rtol=1e-5,atol=1e-6)
    assert np.isfinite(hist).all() and np.isfinite(act).all() and np.isfinite(state).all()
    with dest.with_suffix('.tmp').open('wb') as fp:np.savez_compressed(fp,anchor=indices,grid=times,state=state.astype('f'),action=act.astype('f'),hist=hist.astype('f'),refs=refs)
    dest.with_suffix('.tmp').replace(dest)

def main():
    split=readjson(OUT/'split.json');release=readjson(A/'delivery/window_release.json')
    held=set(release['manual_force_holds']+release['incomplete']);accept=evidence(split,held)
    parts={r['id']:r for r in read(A/'delivery-v2/review_parts.csv.gz')}
    mainset=read(A/'delivery-v2-reviewed/main_newton_windows.csv.gz');ext=read(A/'delivery-v2-reviewed/expanded_newton_windows.csv.gz')
    tables=collections.defaultdict(lambda:collections.defaultdict(list));eligible=collections.defaultdict(dict)
    def add(r,tier):
        k=key(r);sp=split['sessions'][k];phase=r['phase'];i=int(r['grid_index'])
        assert k not in held
        tables[f'{phase}-{tier}/{sp}'][k].append(i);eligible[k][i]=int(r['anchor_ns'])
    for r in mainset:add(r,'core')
    dropped=collections.Counter()
    for r in ext:
        k=key(r);sp=split['sessions'][k];src=parts[r['attempt_id']]['source']
        if sp!='train':
            continue
        if src=='automatic_candidate' and r['review']!='user_reviewed' and accept.get(r['attempt_id'])!=r['phase']:
            dropped[r['phase']]+=1;continue
        add(r,'expanded')
    for p in ('open','close'):
        for sp in ('validation','test'):tables[f'{p}-expanded/{sp}']=tables[f'{p}-core/{sp}']
        for k,ids in tables[f'{p}-core/train'].items():assert set(ids)<=set(tables[f'{p}-expanded/train'][k])
    (OUT/'numeric').mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        for i,_ in enumerate(pool.map(numeric,sorted(eligible.items())),1):
            if i%50==0:print('numeric',i,len(eligible),flush=True)
    doc=dict(version='newton-v1',split_sha=hashlib.sha256((OUT/'split.json').read_bytes()).hexdigest(),tables=tables,removed_by_train_only_retrieval=dropped)
    dump(OUT/'index.json',doc)
    print({k:sum(map(len,v.values())) for k,v in tables.items()},flush=True)
if __name__=='__main__':main()
