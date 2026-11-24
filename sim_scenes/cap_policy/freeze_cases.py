"""Freeze initial states and one common gravity-aligned tracking reference from training data."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def main(samples,out):
    session=next(samples.glob('UMI007/*'))
    grid=json.load(gzip.open(session/'grid.json.gz','rt'))
    times=json.loads((session/'thumbnails.json').read_bytes())
    g=min((g for g in grid if g['ok'] and min(g['hands'][0]['f'])>1 and min(g['hands'][1]['f'])>1),
          key=lambda g:abs(g['t']-times[1][38]))
    poses=[]
    for hand in g['hands']:
        w,x,y,z=hand['r'];mat=np.eye(4);mat[:3,3]=np.array(hand['p'])[[2,0,1]]*[1,-1,1]
        mat[:3,:3]=Rotation.from_quat([-z,x,-y,w]).as_matrix()
        poses.append(mat.tolist())
    cases=[dict(tier=t,seed=i,noise_seed=9000+i) for t in ('contact','approach') for i in range(1100,1120)]
    payload=dict(cases=cases,reference=poses,training_session=session.name,reference_ns=g['t'],
                 max_seconds=90,control_hz=10,success_clearance_m=.04,success_dwell_s=.5)
    out.write_text(json.dumps(payload,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('samples',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();main(a.samples,a.output)
