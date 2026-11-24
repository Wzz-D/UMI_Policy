"""Fit each finger's angle convention to the observed blue fingertip position."""
import argparse,json
import cv2, numpy as np
from scipy.optimize import least_squares
from camera_fit import ROOT,SIDES,load_frames,read_image

PIVOTS=[(-.034,.037,.035),(.010,.037,.035)]
TIP_FORWARD=.063

def fit(folder,side,lens):
    q=[];xy=[]
    for f in load_frames(folder)[::2]:
        im=read_image(folder,f,side)
        hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
        mask=cv2.inRange(hsv,(87,65,60),(111,255,255))
        mask[:174]=0;mask[234:]=0
        pts=[]
        for a,b in [(65,239),(240,411)]:
            h=mask[:,a:b];n,_,stat,cent=cv2.connectedComponentsWithStats(h)
            good=[j for j in range(1,n) if stat[j,4]>310 and stat[j,3]>15]
            if not good:break
            j=max(good,key=lambda j:stat[j,4]);pts.append(cent[j,0]+a)
        if len(pts)==2:q.append(f['sides'][SIDES.index(side)]['q']);xy.append(pts)
    q=np.deg2rad(q);xy=np.array(xy);candidates=[]
    from camera_fit import project
    for indices in [(0,1),(1,0)]:
        conf=[];loss=0
        for j,col in enumerate(indices):
            def residual(p):
                angle=p[0]+p[1]*q[:,col]
                pivot=np.array(PIVOTS[j])
                coords=pivot+np.stack((TIP_FORWARD*np.sin(angle),np.full(len(q),-.036),TIP_FORWARD*np.cos(angle)),axis=1)
                return project(coords,lens)[:,0]-xy[:,j]
            sol=least_squares(residual,[0,0],loss='soft_l1',bounds=([-6,-2],[6,2]))
            loss+=np.median(abs(sol.fun))
            conf.append(dict(channel=col,offset_rad=sol.x[0],gain=sol.x[1],median_px=float(np.median(abs(sol.fun))),n=len(q)))
        candidates.append((loss,conf))
    return min(candidates,key=lambda c:c[0])[1]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('capture',type=__import__('pathlib').Path);args=p.parse_args()
    for task in ['pick_and_place','bottle_opening']:
        conf={}
        for s in SIDES:
            # Identical image dimension; use task-specific fitted lens where populated.
            f=ROOT/'assets'/(('board_' if task=='pick_and_place' else 'bottle_')+s+'.json')
            cal=json.loads(f.read_text())
            conf[s]=fit(args.capture/(task+'_001'),s,cal['lens'])
        (ROOT/'assets'/f'{task}_fingers.json').write_text(json.dumps(conf,indent=2));print(task,conf)

