"""Joint bundle adjustment from labelled digit centres in the two training wrists."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from camera_fit import ROOT,SIDES,load_frames,rays,project

# Observations at 384x288. Digit order 0,4,5,9. Missing digits can be occluded.
LABELS=[
 {4:[(186,168),(257,150),(205,181),(273,162)],208:[(108,24),None,(111,51),(264,9)],
 344:[(121,131),(314,122),(115,211),(328,187)],512:[(80,148),(297,115),(82,227),(317,191)],
 752:[(107,132),None,(123,139),None],1024:[(166,81),(315,54),(181,143),(345,94)],
 1164:[(152,138),(263,106),(165,178),(289,139)],1468:[(180,131),(238,90),(200,134),(264,91)]},
 {4:[(80,92),(145,120),(53,99),(122,133)],208:[(74,144),(134,152),(52,154),(111,167)],
 344:[(106,165),(155,165),(83,175),None],512:[None,(176,178),None,None],
 752:[(65,95),(255,164),(34,149),None],1024:[(121,118),(185,133),(108,130),(170,148)],
 1164:[(117,130),(178,144),(90,140),(156,154)],1468:[(174,17),(288,73),(147,32),(273,90)]}]
# Units of one column pitch and one row pitch, with y increasing toward the top row.
DIG=np.array([[-2,.5],[2,.5],[-2,-.5],[2,-.5]])

def solve(folder):
    fs={f['i']:f for f in load_frames(folder)}
    obs=[]
    lens0=np.array([.55*480,240,180,-.22]);cameras=[];worlds=[]
    for h,labels in enumerate(LABELS):
        ts=[];cs=[]
        for i,pts in labels.items():
            v=fs[i]['sides'][h];T=Rotation.from_quat(v['r']).as_matrix();p=np.array(v['p'])
            idx=np.array([j for j,z in enumerate(pts) if z is not None])
            pix=np.array([pts[j] for j in idx])*1.25
            obs.append((h,T,p,idx,pix))
            if len(idx)<4:continue
            uv=rays(pix,lens0); uv=uv[:,:2]/uv[:,2:]
            obj=np.c_[DIG*[.044,.056],np.zeros(4)]
            ok,r,t=cv2.solvePnP(obj,uv,np.eye(3),None,flags=cv2.SOLVEPNP_IPPE)
            if ok:ts.append((T,p));cs.append((Rotation.from_rotvec(r.ravel()).as_matrix(),t.ravel()))
        R,o=cv2.calibrateHandEye([x[0] for x in ts],[x[1] for x in ts],[x[0] for x in cs],[x[1] for x in cs],method=cv2.CALIB_HAND_EYE_TSAI)
        o=np.clip(o.ravel(),-.12,.12);cameras.extend([*Rotation.from_matrix(R).as_rotvec(),*o])
        for (T,p),(C,t) in zip(ts,cs):worlds.append((T@R@C,p+T@(o+R@t)))
    B=Rotation.from_matrix(np.stack([a for a,b in worlds])).mean()
    x0=np.r_[cameras,lens0,B.as_rotvec(),np.median([b for a,b in worlds],axis=0),.044,.056]
    def fun(x):
        lens=x[12:16];B=Rotation.from_rotvec(x[16:19]).as_matrix()
        points=(DIG*x[-2:])@B[:,:2].T+x[19:22]
        err=[]
        for h,T,p,idx,pix in obs:
            c=x[6*h:6*h+6];R=T@Rotation.from_rotvec(c[:3]).as_matrix()
            v=(points[idx]-p-T@c[3:])@R
            err.extend(np.clip(project(v,lens)-pix,-500,500).ravel())
            err.extend(1000*np.minimum(v[:,2]-.015,0))
        return np.r_[err,(lens-lens0)/[65,10,10,.15],x[3:6]/.05,x[9:12]/.05,
                     (x[-2:] - [.044,.056])/[.012,.016]]
    lo=np.r_[[-9]*3,[-.2]*3,[-9]*3,[-.2]*3,[140,210,150,-.65],[-9]*6,.02,.027]
    hi=np.r_[[9]*3,[.2]*3,[9]*3,[.2]*3,[440,270,210,-.001],[9]*6,.085,.095]
    s=least_squares(fun,x0,bounds=(lo,hi),loss='soft_l1',f_scale=2.5,max_nfev=550)
    x=s.x;root=ROOT/'assets';root.mkdir(exist_ok=True)
    B=Rotation.from_rotvec(x[16:19]).as_matrix();print('board xyz, basis + pitch',x[19:],B,flush=True)
    points=(DIG*x[-2:])@B[:,:2].T+x[19:22]
    for h,side in enumerate(SIDES):
        c=x[h*6:h*6+6];R=Rotation.from_rotvec(c[:3]).as_matrix();errors=[]
        for ih,T,p,idx,pix in obs:
            if ih==h:errors.extend(np.linalg.norm(project((points[idx]-p-T@c[3:])@(T@R),x[12:16])-pix,axis=1))
        cal=dict(lens=x[12:16].tolist(),tracker_R_camera=R.tolist(),tracker_p_camera=c[3:].tolist(),size=[480,360],training_marks=len(errors),median_px=float(np.median(errors)))
        (root/f'board_{side}.json').write_text(json.dumps(cal,indent=2));print(side,cal,flush=True)
    (root/'board_geometry.json').write_text(json.dumps(dict(pitch=x[-2:].tolist(),training_world_center=x[19:22].tolist(),training_world_basis=B.tolist()),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);solve(p.parse_args().capture/'pick_and_place_001')

