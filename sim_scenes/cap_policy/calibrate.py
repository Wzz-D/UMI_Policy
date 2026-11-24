"""Fit camera, encoder and appearance priors on the November training recordings."""
import argparse
import gzip
import json
from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SIDES = ('left', 'right')
FOCAL = 2.3/.003*192/1600
CENTER = np.array([95.5,71.5])

def rigid(R,p):
    T=np.eye(4); T[:3,:3]=R; T[:3,3]=p
    return T

def project(x):
    radial=np.linalg.norm(x[:,:2],axis=1)
    return CENTER+FOCAL*x[:,:2]*((np.arctan2(radial,x[:,2])/np.maximum(radial,1e-12))[:,None])

def rays(uv):
    d=(uv-CENTER)/FOCAL; a=np.linalg.norm(d,axis=1)
    return np.column_stack((d*np.sinc(a[:,None]/np.pi),np.cos(a)))

def camera_points(M,x):
    return (x-M[:3,3])@M[:3,:3]

def origin(urdf,joint):
    node=urdf.find(f".//joint[@name='{joint}']/origin")
    return rigid(Rotation.from_euler('xyz',np.fromstring(node.get('rpy'),sep=' ')).as_matrix(),np.fromstring(node.get('xyz'),sep=' '))

def tip_positions(transforms,q):
    # The center of the visible blue distal pad, in the hinge's CAD coordinates.
    tips=(np.array([.015121,-.112,-.007995]),np.array([-.031401,-.108,-.007995]))
    out=[]
    for j in range(2):
        u,w,z=tips[j];c=np.cos(q[:,j]);s=np.sin(q[:,j])
        v=np.column_stack((u*c-w*s,u*s+w*c,np.full(len(q),z)))
        out.append(v@transforms[j][:3,:3].T+transforms[j][:3,3])
    return np.stack(out,axis=1)

def tip_pixels(im):
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(85,70,95),(109,255,255));mask[:65]=0;mask[120:]=0
    out=[]
    for lo,hi in ((14,94),(98,179)):
        n,labels,stats,centers=cv2.connectedComponentsWithStats(mask[:,lo:hi])
        good=[i for i in range(1,n) if 28<=stats[i,4]<=520 and 67<=centers[i,1]<=115]
        if not good:return None
        i=max(good,key=lambda i:stats[i,4])
        out.append(centers[i]+[lo,0])
    return np.array(out)

def frames(session,side,h):
    grid=json.load(gzip.open(session/'grid.json.gz','rt'))
    times=np.array([g['t'] for g in grid])
    thumbs=json.loads((session/'thumbnails.json').read_bytes())[h]
    out=[]
    for n,t in enumerate(thumbs):
        j=int(np.searchsorted(times,t))
        if j==len(grid) or j==0:continue
        a,b=grid[j-1],grid[j]
        if not(a['ok'] and b['ok'] and a['segment']==b['segment']):continue
        f=(t-a['t'])/(b['t']-a['t'])
        a,b=a['hands'][h],b['hands'][h]
        def pose(row):
            w,x,y,z=row['r']
            return Rotation.from_quat([-z,x,-y,w]),np.array(row['p'])[[2,0,1]]*[1,-1,1]
        ra,pa=pose(a);rb,pb=pose(b)
        R=ra*Rotation.from_rotvec(f*(ra.inv()*rb).as_rotvec())
        im=cv2.imread(str(session/'frames'/f'{side}_{n:05d}.jpg'))
        uv=tip_pixels(im)
        q=(1-f)*np.array(a['q'])+f*np.array(b['q'])
        out.append((n,im,rigid(R.as_matrix(),(1-f)*pa+f*pb),q,uv,
                    (1-f)*np.array(a['f'])+f*np.array(b['f']),session.parent.name))
    return out

def background_pairs(fr):
    sift=cv2.SIFT_create(nfeatures=350,contrastThreshold=.017)
    entries=[];out=[]
    for n,im,T,q,uv,_,_ in fr[::2]:
        mask=np.zeros(im.shape[:2],np.uint8);mask[:75]=255
        kp,de=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask)
        entries.append((np.array([p.pt for p in kp]),de,T))
    for i,(u,d,T) in enumerate(entries):
        for v,e,U in entries[i+1:i+5:2]:
            if d is None or e is None or min(len(d),len(e))<10:continue
            matches=[m for m,n in cv2.BFMatcher().knnMatch(d,e,k=2) if m.distance<.72*n.distance]
            if len(matches)<12:continue
            a=u[[m.queryIdx for m in matches]];b=v[[m.trainIdx for m in matches]]
            _,mask=cv2.findFundamentalMat(a,b,cv2.FM_RANSAC,.8,.99)
            if mask is None:continue
            ids=np.flatnonzero(mask.ravel() & (np.linalg.norm(a-b,axis=1)>2))[::2]
            rel=np.linalg.inv(U)@T
            for j in ids[:16]:out.append((rays(a[j:j+1])[0],rays(b[j:j+1])[0],rel[:3,:3],rel[:3,3]))
    return out

def hand_eye(train,val,prior):
    def pack(src):return [np.stack(z) for z in zip(*src)]
    def residual(x,obs):
        a,b,R,p=obs; C=Rotation.from_rotvec(x[:3]).as_matrix()
        ra=(R@(a@C.T)[:,:,None])[:,:,0]; rb=b@C.T
        t=p+R@x[3:]-x[3:]
        cross=np.cross(t,ra)
        return FOCAL*(cross*rb).sum(1)/np.maximum(np.linalg.norm(cross,axis=1),1e-8)
    p=np.r_[Rotation.from_matrix(prior['tracker_R_camera']).as_rotvec(),prior['tracker_p_camera']]
    obs=pack(train); v=pack(val)
    x=least_squares(lambda x:np.r_[residual(x,obs),(x-p)/[.25,.25,.25,.01,.01,.01]],p,
                    loss='soft_l1',max_nfev=100,bounds=(p-[1,1,1,.07,.07,.07],p+[1,1,1,.07,.07,.07])).x
    return rigid(Rotation.from_rotvec(x[:3]).as_matrix(),x[3:]),dict(train_matches=len(train),held_matches=len(val),
        train_epipolar_px=float(np.median(abs(residual(x,obs)))),held_epipolar_px=float(np.median(abs(residual(x,v)))),
        held_old_epipolar_px=float(np.median(abs(residual(p,v)))))

def fit_tips(train,val,Ts,side):
    def data(fr):return (np.stack([r[3] for r in fr if r[4] is not None]), np.stack([r[4] for r in fr if r[4] is not None]))
    q,uv=data(train);qv,uvv=data(val)
    grasp=np.stack([r[3] for r in train if r[6] in ('UMI007','UMI008') and
                    (30<=r[0]<=48 if side=='right' else 25<=r[0]<=48) and min(r[5])>1.])
    results=[]
    # Camera looks along the tool +Z with image-X crossing the jaw gap.
    for handed in (-1,1):
        guess=np.column_stack(([0,handed,0],[-handed,0,0],[0,0,1]))
        meanUV=uv if handed<0 else uv[:,::-1]
        for swap,s1,s2 in product((False,True),(-1,1),(-1,1)):
            order=[1,0] if swap else [0,1];sg=np.array([s1,s2])
            def pred(x,ang):
                rot=guess@Rotation.from_rotvec(x[:3]).as_matrix()
                qrad=np.deg2rad(ang[:,order])*sg*x[8:]+x[6:8]
                pts=tip_positions(Ts,qrad).reshape(-1,3)
                cam=(pts-x[3:6])@rot
                return project(cam).reshape(-1,2,2)
            params=np.array([0.,0.,0.,.035,0.,.075,0.,0.,1.,1.])
            def err(x):
                loaded=tip_positions(Ts,np.deg2rad(grasp[:,order])*sg*x[8:]+x[6:8])
                gap=loaded[:,0,1]-loaded[:,1,1]
                return np.r_[(pred(x,q[::3])-meanUV[::3]).ravel(),x[:3]/.25,(x[3:6]-params[3:6])/.008,x[6:8]/.1,
                             (x[8:]-1)/.15,(gap-(.0292 if side=='right' else .064))/.0015]
            res=least_squares(err,params,loss='soft_l1',max_nfev=75,
                bounds=([-.9,-.9,-.9,-.08,-.028,.017,-.65,-.65,.25,.25],[.9,.9,.9,.08,.028,.14,.65,.65,1.5,1.5]))
            x=res.x;train_e=np.linalg.norm(pred(x,q)-meanUV,axis=2)
            v_e=np.linalg.norm(pred(x,qv)-(uvv if handed<0 else uvv[:,::-1]),axis=2)
            results.append((res.cost,dict(camera_in_mount=rigid(guess@Rotation.from_rotvec(x[:3]).as_matrix(),x[3:6]).tolist(),
                channel_for_finger=order,angle_sign=sg.tolist(),angle_gain=x[8:].tolist(),angle_offset_rad=x[6:8].tolist(),
                train_pad_median_px=float(np.median(train_e)),held_pad_median_px=float(np.median(v_e)),held_pad_p90_px=float(np.percentile(v_e,90)),
                train_frames=len(q),held_frames=len(qv),image_order=[0,1] if handed<0 else [1,0])))
    results.sort(key=lambda r:r[0]); out=results[0][1];out['alternate']=results[1][1].copy();return out

def main(samples,scene,urdf,out):
    cv2.setNumThreads(1);cv2.setRNGSeed(42)
    groups=sorted(samples.glob('*/*'));doc={'resolution':[192,144],'focal_px':FOCAL,'hands':{},
        'training':[str(g.relative_to(samples)) for g in groups if g.parent.name!='UMI005'],
        'validation':[str(g.relative_to(samples)) for g in groups if g.parent.name=='UMI005']}
    tree=ET.parse(urdf)
    for h,s in enumerate(SIDES):
        train=[];val=[];tr=[];va=[]
        for g in groups:
            f=frames(g,s,h)
            (val if g.parent.name=='UMI005' else train).extend(f)
            (va if g.parent.name=='UMI005' else tr).extend(background_pairs(f))
        Ts=[origin(tree,s+'_actuated_mount')@origin(tree,s+'_joint_0')@origin(tree,s+f'_joint_{j}') for j in (1,2)]
        tip=fit_tips(train,val,Ts,s)
        prior=json.loads((scene/'assets'/f'bottle_{s}.json').read_bytes())
        tc,metrics=hand_eye(tr,va,prior);tip.update(metrics)
        tip['tracker_from_camera']=tc.tolist()
        tip['mount_from_tracker']=(np.asarray(tip['camera_in_mount'])@np.linalg.inv(tc)).tolist()
        doc['hands'][s]=tip
        print(s,tip['held_pad_median_px'],metrics,flush=True)
    out.parent.mkdir(exist_ok=True,parents=True);out.write_text(json.dumps(doc,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('samples','scene','urdf','out'):p.add_argument(key,type=Path)
    a=p.parse_args();main(a.samples,a.scene,a.urdf,a.out)
