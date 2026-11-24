"""Register the first image pair once, then replay measured SE(3) and encoder motion."""
import json
import numpy as np
from scipy.optimize import least_squares,minimize
from scipy.spatial.transform import Rotation
from camera_fit import ROOT,SIDES,project,rays
from board_fit import DIG

# All pixel positions refer to the 480 x 360 inspection frame, not the native 1600 x 1200.
LANDMARKS={
 '008':[[(284,139),(389,109),(315,170),(414,138)],[(67,104),(150,127),(36,127),(116,151)]],
 '009':[[(16,252),(90,62),(73,279),(145,57)],[(279,131),(352,186),(248,132),(317,198)]],
 '010':[[(223,117),(298,24),(308,171),(358,46)],[(156,112),(299,166),(121,145),None]]}
# Digit centres on the desk in the first pair. Other visible seated pieces use their mark.
LOOSE={
 '008':{3:(1,194,153),4:(1,239,268),5:(0,382,235),6:(1,119,190),7:(0,236,176),8:(0,223,147),9:(1,223,138)},
 '009':{4:(0,237,204),5:(1,389,187),8:(1,343,261),9:(0,220,26)},
 '010':{}}

def read(name):return json.loads((ROOT/'assets'/name).read_text())
def cam(side,cal):
    T=Rotation.from_quat(side['r']).as_matrix()
    return np.array(side['p'])+T@cal['tracker_p_camera'],T@cal['tracker_R_camera']

def board_align(seq,first,cals):
    pitch=np.array(read('board_geometry.json')['pitch'])
    pts=np.c_[DIG*pitch,np.zeros(4)]
    raw=[cam(v,c) for v,c in zip(first['sides'],cals)]
    ref=read('board_geometry.json');x0=np.r_[Rotation.from_matrix(ref['training_world_basis']).as_rotvec(),ref['training_world_center']]
    def fun(x):
        R=Rotation.from_rotvec(x[:3]).as_matrix();world=pts@R.T+x[3:]
        result=[]
        for labels,(p,C),cal in zip(LANDMARKS[seq],raw,cals):
            for j,uv in enumerate(labels):
                if uv is not None:result.extend(project((world[j]-p)@C,cal['lens'])-uv)
        result.extend(R[2,:2]*7)
        return result
    x=least_squares(fun,x0,loss='soft_l1',f_scale=4,max_nfev=150).x
    B=Rotation.from_rotvec(x[:3]).as_matrix();origin=x[3:]-B[:,2]*.0083
    regs=[(B.T@(p-origin),B.T@C,B.T) for p,C in raw]
    digits={}
    for i in range(10):
        pos=np.array([(i%5-2)*pitch[0],(.5-i//5)*pitch[1],.0126])
        if i in LOOSE[seq]:
            hand,u,v=LOOSE[seq][i];p,C,_=regs[hand];dr=C@rays([u,v],cals[hand]['lens']);pos=p+dr*((.0043-p[2])/dr[2])
        digits[i]=pos
    loose=list(LOOSE[seq])
    if seq=='009':
        # Occluded by the near wrist at initialisation. Keep both behind other loose pieces.
        for i,pos in [(6,[.15,-.16,.0043]),(7,[.20,-.15,.0043])]:digits[i]=np.array(pos);loose.append(i)
    if loose:
        xy=np.array([digits[i][:2] for i in loose]);half=pitch*[2.595,1.105]
        def clearance(v):
            pts=v.reshape(-1,2)
            gaps=[np.linalg.norm(a-b)-.052 for j,a in enumerate(pts) for b in pts[:j]]
            return np.r_[gaps,[np.max(np.abs(a)-half-[.022,.028]) for a in pts]]
        result=minimize(lambda v:np.sum((v.reshape(-1,2)-xy)**2),xy.ravel(),
            constraints=[{'type':'ineq','fun':clearance}],method='SLSQP',options={'ftol':1e-11})
        if np.min(clearance(result.x))<-.0003:raise ValueError('Overlapping initial loose pieces')
        for i,pt in zip(loose,result.x.reshape(-1,2)):digits[i][:2]=pt
    return regs,digits,float(np.sqrt(np.mean(np.square(fun(x)[:-2]))))

def bottle_align(first,cals):
    raw=[cam(v,c) for v,c in zip(first['sides'],cals)]
    fwd=raw[0][1][:,2];theta=np.arctan2(fwd[1],fwd[0])
    G=Rotation.from_euler('z',np.pi/2-theta).as_matrix()
    # Horizontal visible tangencies on label and cap rims, and their image centre.
    # h, r, signed horizontal fraction, x, y.
    labels=[[(.129,.032,-1,154,88),(.129,.032,0,232,102),(.129,.032,1,321,85),
             (.071,.032,-1,166,181),(.071,.032,0,231,205),(.071,.032,1,305,180)],
            [(.204,.0146,0,238,163),(.200,.0146,-1,214,180),(.200,.0146,1,261,181),
             (.129,.032,-1,202,253),(.129,.032,0,239,276),(.129,.032,1,276,253),
             (.071,.032,0,239,303)]]
    regs=[];errors=[]
    for h,((pr,Cr),cal,labels1) in enumerate(zip(raw,cals,labels)):
        fw=(G@Cr)[:,2];fw[2]=0;fw/=np.linalg.norm(fw);right=np.cross(fw,[0,0,1.])
        # Horizontal yaw is a gauge freedom for an axially symmetric bottle.
        basis=np.column_stack((right,[0,0,-1],fw))
        def params(x):
            p=-fw*x[0]+np.array([0,0,x[1]])
            C=basis@Rotation.from_rotvec(x[2:]).as_matrix()
            return p,C
        def fun(x):
            p,C=params(x);err=[]
            for z,r,sgn,u,v in labels1:
                radial=min(.99,r/max(.01,x[0]));rim=-fw*r*radial+right*sgn*r*np.sqrt(1-radial**2) if sgn else -fw*r
                if h==1 and z==.204:rim=np.zeros(3)
                err.extend(project((np.array([0,0,z])+rim-p)@C,cal['lens'])-[u,v])
            return err
        init=[.12,.15,-.1,0,0] if h==0 else [.10,.28,-.8,0,0]
        x=least_squares(fun,init,bounds=([.045,.04,-1.55,-.65,-.65],[.4,.52,1,.65,.65]),loss='soft_l1',f_scale=3).x
        p,C=params(x);regs.append((p,C,G));errors+=fun(x)
    return regs,{},float(np.sqrt(np.mean(np.square(errors))))

class Track:
    def __init__(self,record,frames):
        self.task=record.rsplit('_',1)[0]
        pref='board' if self.task=='pick_and_place' else 'bottle'
        self.cals=[read(f'{pref}_{s}.json') for s in SIDES]
        self.fingers=read(self.task+'_fingers.json')
        if pref=='board':self.regs,self.digits,self.fit_px=board_align(record[-3:],frames[0],self.cals)
        else:self.regs,self.digits,self.fit_px=bottle_align(frames[0],self.cals)
        self.ref=[cam(v,c) for v,c in zip(frames[0]['sides'],self.cals)]
    def sample(self,fr):
        out=[]
        for j,s in enumerate(SIDES):
            side=fr['sides'][j];p,C=cam(side,self.cals[j]);p0,C0=self.ref[j];pos,rot,G=self.regs[j]
            ang=[v['offset_rad']+v['gain']*np.deg2rad(side['q'][v['channel']]) for v in self.fingers[s]]
            out.append((pos+G@(p-p0),G@C@C0.T@G.T@rot,np.array(ang)))
        return out

