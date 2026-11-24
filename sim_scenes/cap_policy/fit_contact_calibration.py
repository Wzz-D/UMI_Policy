"""Fit one encoder mapping per hand with a physically attainable loaded posture.

The original image-only calibration leaves the absolute encoder zero ambiguous.
Use the frozen recording's loaded frame and simulated encoder readings for the
same bottle/cap diameter. Select the image fit on training views and report
errors on a separate headset. Policy outcomes never enter this fit.
"""
import argparse
import gzip
import json
from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from calibrate import SIDES, camera_points, frames, origin, project, rigid, tip_positions


def fit_hand(train, held, transform, anchor, robot_anchor, cap_in_mount, side):
    def labeled(rows):
        return tuple(np.stack(values) for values in zip(*[(r[3],r[4]) for r in rows if r[4] is not None]))
    q,uv=labeled(train)
    qv,uvv=labeled(held)
    runs=[]
    for handed,swap,s1,s2 in product((-1,1),(False,True),(-1,1),(-1,1)):
        order=np.array([1,0] if swap else [0,1])
        sign=np.array([s1,s2]); expected=uv if handed<0 else uv[:,::-1]
        basis=np.column_stack(([0,handed,0],[-handed,0,0],[0,0,1]))
        def matrix(x):return rigid(basis@Rotation.from_rotvec(x[:3]).as_matrix(),x[3:6])
        def pixels(x,enc):
            rad=np.deg2rad(robot_anchor+(enc[:,order]-anchor[order])*sign*x[6:8])
            return project(camera_points(matrix(x),tip_positions(transform,rad).reshape(-1,3))).reshape(-1,2,2)
        # Keep the lens above the centerline of the proximal frame. Off-axis
        # solutions through finger 2 can project the correct 2-D landmarks
        # while occluding the actual lid in the solid robot model.
        min_x=.070 if side=='right' else .040
        x0=np.array([0,0,0,min_x+.005,0,.105,.65,.65])
        def residual(x):
            cap=camera_points(matrix(x),cap_in_mount[None])[0]
            u,v=project(cap[None])[0]
            tips=tip_positions(transform,np.deg2rad(robot_anchor)[None])[0]
            proximal=np.mean([tips,np.array([T[:3,3] for T in transform])],axis=0)
            tip_y=project(camera_points(matrix(x),tips))[:,1]
            mid_y=project(camera_points(matrix(x),proximal))[:,1]
            # Both finger shafts enter from the lower half of a real wrist
            # image. Tip locations alone also admit an upside-down camera.
            shaft=np.maximum(0,tip_y+24-mid_y)
            if side=='right':
                # The fully visible cap at frame 38 is ~27 px wide.
                cap_residual=[u-97,v-73,92*.0146/np.linalg.norm(cap)-13.5]
            else:
                # The upper lid is partly cropped in this view.
                cap_residual=[u-94,v-np.clip(v,-12,1)]
            return np.r_[(pixels(x,q)-expected).ravel(),x[:3]/.25,(x[3:6]-x0[3:6])/.008,(x[6:]-1)/.15,
                         12*np.asarray(cap_residual),15*shaft]
        res=least_squares(residual,x0,loss='soft_l1',max_nfev=100,
            bounds=([-.9,-.9,-.9,min_x,-.004,.090,.2,.2],[.9,.9,.9,.085,.004,.118,1.7,1.7]))
        x=res.x; gain=x[6:]; held_err=np.linalg.norm(pixels(x,qv)-(uvv if handed<0 else uvv[:,::-1]),axis=2)
        train_err=np.linalg.norm(pixels(x,q)-expected,axis=2)
        runs.append((res.cost,dict(camera_in_mount=matrix(x).tolist(),channel_for_finger=order.tolist(),
            angle_sign=sign.tolist(),angle_gain=gain.tolist(),
            angle_offset_rad=np.deg2rad(robot_anchor-anchor[order]*sign*gain).tolist(),
            train_pad_median_px=float(np.median(train_err)),held_pad_median_px=float(np.median(held_err)),
            held_pad_p90_px=float(np.percentile(held_err,90)),train_frames=len(q),held_frames=len(qv),
            image_order=[0,1] if handed<0 else [1,0],sim_contact_angle_deg=robot_anchor.tolist(),
            demonstration_contact_angle_deg=anchor.tolist())))
    runs.sort(key=lambda r:r[0])
    return runs[0][1],runs[1][1]


def main(a):
    import cv2
    cv2.setNumThreads(1)
    config=json.loads(a.input.read_bytes());manifest=json.loads(a.cases.read_bytes())
    session=next(a.samples.glob('*/'+manifest['training_session']))
    anchor=next(r for r in json.load(gzip.open(session/'grid.json.gz','rt')) if r['t']==manifest['reference_ns'])
    robot_q=np.asarray(json.loads(a.contact_q),dtype=float)
    assert robot_q.shape==(2,2) and np.isfinite(robot_q).all()
    tree=ET.parse(a.urdf)
    for h,side in enumerate(SIDES):
        groups=sorted(a.samples.glob('*/*'))
        # Calibrate on the same mechanism/device as the frozen world reference.
        train=frames(session,side,h)
        held=[r for g in groups if g.parent.name=='UMI005' for r in frames(g,side,h)]
        T=[origin(tree,side+'_actuated_mount')@origin(tree,side+'_joint_0')@origin(tree,side+f'_joint_{j}') for j in (1,2)]
        cap_locations=np.asarray(json.loads(a.cap_in_mount),dtype=float)
        fit,second=fit_hand(train,held,T,np.array(anchor['hands'][h]['q']),robot_q[h],cap_locations[h],side)
        d=config['hands'][side]
        d.update(fit);d['alternate']=second
        if side=='right':
            # This post-release image shows an empty, visibly open right jaw.
            opened=next(r for r in train if r[0]==45)
            if max(abs(opened[5]))>.75:raise ValueError('Open reference unexpectedly loaded')
            angle=np.array(d['angle_offset_rad'])+np.deg2rad(opened[3][d['channel_for_finger']])*d['angle_sign']*np.array(d['angle_gain'])
            config['approach_reference']=dict(device=session.parent.name,session=session.name,frame=45,
                measured_N=opened[5].tolist(),demonstration_angle_deg=opened[3].tolist(),robot_q_rad=angle.tolist())
        d['mount_from_tracker']=(np.array(d['camera_in_mount'])@np.linalg.inv(d['tracker_from_camera'])).tolist()
        print(side,fit['angle_gain'],fit['train_pad_median_px'],fit['held_pad_median_px'])
    config['encoder_contact_reference']=dict(device=session.parent.name,session=session.name,ns=anchor['t'],
        method='Frozen loaded pose with measured simulated finger joints, unit degrees; pixel fit over recording',
        held_device='UMI005',cap_in_mount_m=cap_locations.tolist())
    a.output.write_text(json.dumps(config,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('samples','urdf','input','cases','output'):p.add_argument(k,type=Path)
    p.add_argument('--contact-q',required=True)
    p.add_argument('--cap-in-mount',required=True)
    main(p.parse_args())
