"""Freeze all registered reset checks without loading or evaluating any policy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from cap_vision import WristImages
from check_reset_support import main as support
from robot_cap import ARM,CapRobot,SIDES
from rollout import prepare_case

def project(camera,point):
    v=(point-camera.xpos)@camera.xmat.reshape(3,3)*[1,-1,-1]
    rng=np.linalg.norm(v[:2])
    return np.array([148.5,111.5])+v[:2]*(2.3/.003*298/1600*np.arctan2(rng,v[2])/max(rng,1e-12))

def main(a):
    root=a.root.resolve();out=root/'registered-reset-acceptance';out.mkdir(exist_ok=True)
    cal=json.loads((root/'calibration.json').read_bytes());manifest=json.loads((root/'cases.json').read_bytes())
    robot=CapRobot(root.parent/'actuated_grippers_2dof/actuated.xml',root/'bottle/scenes/bottle_opening.xml',cal)
    view=WristImages(robot)
    rows=[];errors=[]
    for case in manifest['cases']:
        try:
            reset,initial,mp,states,rgb,wrist,hist=prepare_case(robot,view,cal,manifest,case,(1,0),registered_yaw=270.)
            model=robot.model;data=robot.data;cam=data.camera('right_dp_rgb')
            qn=[model.joint(n) for side in SIDES for n in ARM[side]]
            q=np.array([data.qpos[j.qposadr[0]] for j in qn]);bounds=np.array([j.range for j in qn])
            limited=np.array([bool(j.limited[0]) for j in qn])
            margin=float(np.rad2deg(np.minimum(q[limited]-bounds[limited,0],bounds[limited,1]-q[limited]).min()))
            p=project(cam,data.body('cap').xpos)
            b=project(cam,data.body('bottle').xpos+data.body('bottle').xmat.reshape(3,3)@np.array([0,0,.1]))
            dx,dy=b-p;angle=float(np.rad2deg(np.arctan2(dx,dy)))
            view.renderer.enable_segmentation_rendering()
            view.renderer.update_scene(data,camera='right_dp_rgb',scene_option=view.option)
            seg=cv2.remap(view.renderer.render()[...,0].astype('f'),view.uv,None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=-1)
            view.renderer.disable_segmentation_rendering()
            x,y=np.rint(p).astype(int);idx=int(seg[y,x]) if 0<=x<298 and 0<=y<224 else -1
            lid_visible=idx>=0 and model.body(model.geom_bodyid[idx]).name=='cap'
            rr=np.stack([m[:3,:3] for m in (mp.world@wrist@mp.mount_tracker)])
            ref=np.array(manifest['reference']);dr=rr@ref[:,:3,:3].transpose(0,2,1)
            angle_error=np.rad2deg(Rotation.from_matrix(dr).magnitude())
            pos=(mp.world@wrist@mp.mount_tracker)[:,:3,3]
            sep=float(np.linalg.norm((pos[1]-pos[0])-(ref[1,:3,3]-ref[0,:3,3]))*1000)
            f=hist[:,-1];compressed=min(f[:2])>=1 and (min(f[2:])>=1 if case['tier']=='contact' else max(f[2:])<=.5)
            ok=(margin>0 and compressed and lid_visible and abs(angle)<=15 and max(angle_error)<2)
            signature=hashlib.sha256()
            for value in (wrist,states[-1],hist):signature.update(value.tobytes())
            name=f"{case['tier']}-{case['seed']}"
            np.savez_compressed(out/(name+'.npz'),state=np.array(states)[-2:],rgb=np.array(rgb)[-2:],tactile_N=hist)
            row=dict(**case,accepted=bool(ok),cap_center_visible=bool(lid_visible),right_image_axis_deg=angle,
                left_orientation_error_deg=angle_error[0],right_orientation_error_deg=angle_error[1],
                wrist_separation_residual_mm=sep,min_joint_limit_margin_deg=margin,initial_contact=initial['right_cap'],
                left_bottle=initial['left_bottle'],L0_N=f[0],L1_N=f[1],R0_N=f[2],R1_N=f[3],initial_sha256=signature.hexdigest())
            rows.append(row)
            if not ok:errors.append(name)
        except RuntimeError as err:
            errors.append(dict(**case,error=str(err)))
    view.close()
    if rows:
        with (out/'acceptance.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    if len(rows)==len(manifest['cases']):
        support(SimpleNamespace(root=root,cache=a.cache,policy='registered-H20',observations=out,out=out/'support'))
    result=dict(accepted=len(rows)==40 and not errors,cases=len(rows),errors=errors,yaw_deg=270,
        cases_sha256=hashlib.sha256((root/'cases.json').read_bytes()).hexdigest(),
        calibration_sha256=hashlib.sha256((root/'calibration.json').read_bytes()).hexdigest())
    (out/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)
    if not result['accepted']:raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('cache',type=Path)
    main(p.parse_args())
