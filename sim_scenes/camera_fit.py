"""Estimate wrist-camera rays and tracker-to-camera transforms from static multi-view features."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
SIDES = ('left', 'right')
W = 480
cv2.setNumThreads(1)


def load_frames(folder):
    return json.loads((folder/'frames.json').read_text())['frames']


def read_image(folder, frame, side):
    from PIL import Image
    with Image.open(folder/f"{frame['i']:04d}_{side}.jpg") as im:
        return np.asarray(im.convert('RGB').resize((W, round(im.height*W/im.width)), Image.Resampling.LANCZOS))


def rays(p, lens):
    f,cx,cy,k=lens
    uv=(np.asarray(p)-[cx,cy])/f
    return np.concatenate((uv,(1+k*(uv*uv).sum(axis=-1))[...,None]),axis=-1)


def project(v,lens):
    f,cx,cy,k=lens
    rad=np.linalg.norm(v[...,:2],axis=-1)
    den=v[...,2]+np.sqrt(np.maximum(1e-12,v[...,2]**2-4*k*rad**2))
    return f*2*v[...,:2]/np.maximum(den[...,None],1e-8)+[cx,cy]


def pairs(folder, side):
    fs=load_frames(folder)[::2]
    key=[];sift=cv2.SIFT_create(nfeatures=900,contrastThreshold=.018)
    for fr in fs:
        im=read_image(folder,fr,side);h,w=im.shape[:2]
        mask=np.zeros((h,w),np.uint8);mask[:int(.66*h),:]=255
        pts,desc=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),mask)
        key.append((np.array([p.pt for p in pts]),desc))
    poses=[f['sides'][SIDES.index(side)] for f in fs]
    rot=Rotation.from_quat([s['r'] for s in poses]).as_matrix()
    pos=np.array([s['p'] for s in poses]);result=[]
    matcher=cv2.BFMatcher()
    for i,(pixels,desc) in enumerate(key):
        for j in (i+1,i+3,i+7):
            if j>=len(fs) or min(len(pixels),len(key[j][0]))<15:continue
            matches=[m for m,n in matcher.knnMatch(desc,key[j][1],k=2) if m.distance<.72*n.distance]
            if len(matches)<13:continue
            a=pixels[[m.queryIdx for m in matches]];b=key[j][0][[m.trainIdx for m in matches]]
            try:
                F,inl=cv2.findFundamentalMat(a,b,cv2.USAC_MAGSAC,1.3,.995)
            except cv2.error:
                continue
            if inl is None:continue
            good=np.flatnonzero(inl.ravel() & (np.linalg.norm(a-b,axis=1)>4))
            if len(good)<10:continue
            chosen=good[np.linspace(0,len(good)-1,min(18,len(good)),dtype=int)]
            A=rot[j].T@rot[i];v=rot[j].T@(pos[i]-pos[j])
            for n in chosen:result.append((a[n],b[n],A,v))
    if len(result)<50:raise ValueError(f'Insufficient static matches in {folder} {side}')
    return [np.stack(x) for x in zip(*result)],h


def residual(par,obs,depth=False):
    a,b,A,v=obs
    R=Rotation.from_rotvec(par[:3]).as_matrix()
    o=par[3:6];lens=par[6:10]
    ra=rays(a,lens)@R.T;rb=rays(b,lens)@R.T
    ra/=np.linalg.norm(ra,axis=1,keepdims=True);rb/=np.linalg.norm(rb,axis=1,keepdims=True)
    ra=np.einsum('nij,nj->ni',A,ra);t=v+A@o-o
    norm=np.cross(ra,rb)
    if depth:
        return -np.sum(np.cross(t,rb)*norm,axis=1)/np.maximum(1e-9,np.sum(norm*norm,axis=1))
    return lens[0]*np.sum(norm*t,axis=1)/np.maximum(1e-7,np.linalg.norm(np.cross(t,ra),axis=1))


def fit(obs,h):
    count=len(obs[0]);rng=np.random.default_rng(42)
    subset=rng.choice(count,min(360,count),replace=False)
    small=[x[subset] for x in obs];base=np.array([0,0,0,0,0,0,.50*W,W/2,h/2,-.23])
    lo=[-8]*3+[-.18]*3+[.22*W,.43*W,.40*h,-.55]
    hi=[8]*3+[.18]*3+[1.1*W,.57*W,.60*h,-.001]
    starts=Rotation.create_group('O').as_rotvec();candidates=[]
    for rv in starts:
        x=base.copy();x[:3]=rv
        sol=least_squares(lambda y: residual(np.r_[y,base[3:]],small),rv,loss='soft_l1',max_nfev=24)
        x[:3]=sol.x
        z=residual(x,small,True)
        candidates.append((np.median(abs(residual(x,small)))+4*np.mean(z<=0),x))
    solved=[]
    for _,x in sorted(candidates,key=lambda t:t[0])[:4]:
        x[:3]=Rotation.from_rotvec(x[:3]).as_rotvec()
        def err(p,data):
            return np.r_[residual(p,data),p[3:6]/.03,(p[6]-.5*W)/30,(p[7]-W/2)/5,(p[8]-h/2)/5]
        sol=least_squares(err,x,args=(small,),bounds=(lo,hi),loss='soft_l1',max_nfev=110)
        score=np.median(abs(residual(sol.x,obs)))+4*np.mean(residual(sol.x,obs,True)<=0)
        solved.append((score,sol.x))
    x=min(solved,key=lambda s:s[0])[1]
    ix=rng.choice(count,min(count,1800),replace=False);larger=[v[ix] for v in obs]
    out=least_squares(err,x,args=(larger,),bounds=(lo,hi),loss='soft_l1',max_nfev=55).x
    return dict(lens=out[6:].tolist(),tracker_R_camera=Rotation.from_rotvec(out[:3]).as_matrix().tolist(),
                tracker_p_camera=out[3:6].tolist(),size=[W,h],matches=count,
                epipolar_median_px=float(np.median(abs(residual(out,obs)))),
                positive_depth_fraction=float(np.mean(residual(out,obs,True)>0)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('--record',nargs='+',default=['pick_and_place_001','bottle_opening_001']);args=p.parse_args()
    target=ROOT/'assets';target.mkdir(exist_ok=True)
    for rec in args.record:
        for side in SIDES:
            obs,h=pairs(args.capture/rec,side)
            cal=fit(obs,h)
            (target/f'{rec}_{side}_camera.json').write_text(json.dumps(cal,indent=2))
            print(rec,side,cal,flush=True)

