"""Refine the bottle extrinsics with a common lens and the training-session matches."""
import argparse,json
import numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from camera_fit import ROOT,SIDES,pairs,residual

def solve(cap):
    for side in SIDES:
        prev=json.loads((ROOT/'assets'/f'board_{side}.json').read_text())
        lens=prev['lens'];base=np.r_[Rotation.from_matrix(prev['tracker_R_camera']).as_rotvec(),prev['tracker_p_camera']]
        obs,_=pairs(cap/'bottle_opening_001',side);ix=np.random.default_rng(14).choice(len(obs[0]),min(len(obs[0]),1500),replace=False)
        small=[v[ix] for v in obs]
        def fun(x):
            return np.r_[residual(np.r_[x,lens],small), (x[:3]-base[:3])/.22,(x[3:]-base[3:])/.009]
        sol=least_squares(fun,base,loss='soft_l1',max_nfev=120,bounds=(base-[.75,.75,.75,.05,.05,.05],base+[.75,.75,.75,.05,.05,.05]))
        x=sol.x
        new=dict(prev,lens=lens,tracker_R_camera=Rotation.from_rotvec(x[:3]).as_matrix().tolist(),tracker_p_camera=x[3:].tolist())
        del new['training_marks'],new['median_px']
        new.update(matches=len(obs[0]),epipolar_median_px=float(np.median(abs(residual(np.r_[x,lens],obs)))),
                  positive_depth_fraction=float(np.mean(residual(np.r_[x,lens],obs,True)>0)))
        (ROOT/'assets'/f'bottle_{side}.json').write_text(json.dumps(new,indent=2))
        print(side,new,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);solve(p.parse_args().capture)

