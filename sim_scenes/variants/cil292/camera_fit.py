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


# Full active area, square 3 um pixels, 2.3 mm nominal equidistant lens.
# The principal point is assumed centered in the pixel-center convention.
def nominal_lens():
    return np.array([2.3 / .003 * (W / 1600), (W-1)/2, (360-1)/2])


def rays(p, lens):
    f, cx, cy = lens
    xy = (np.asarray(p) - [cx, cy]) / f
    theta = np.linalg.norm(xy, axis=-1)
    return np.concatenate([xy * np.sinc(theta[..., None] / np.pi),
                           np.cos(theta)[..., None]], axis=-1)


def project(v, lens):
    f, cx, cy = lens
    v = np.asarray(v)
    r = np.linalg.norm(v[..., :2], axis=-1)
    theta = np.arctan2(r, v[..., 2])
    scale = np.divide(theta, r, out=np.zeros_like(theta), where=r>0)
    return v[..., :2] * (scale*f)[..., None] + [cx, cy]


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


