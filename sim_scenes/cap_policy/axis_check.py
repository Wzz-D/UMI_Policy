"""Compare the visible bottle-axis direction in recordings and registered MuJoCo resets."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from cap_vision import WristImages
from robot_cap import CapRobot,registered_frames

# Dataset pixels (192 x 144). The second click lies on the visible body
# centerline below the lid. Its precise axial distance is unobservable in RGB.
CLICK=[('UMI007',38,(98,74),(98,124)),('UMI007',50,(99,83),(98,127)),
       ('UMI007',55,(98,78),(97,126)),('UMI008',32,(94,78),(95,127)),
       ('UMI008',38,(101,78),(98,129)),('UMI005',32,(96,81),(93,128))]

def angle(a,b):
    dx,dy=np.subtract(b,a)
    return float(np.rad2deg(np.arctan2(dx,dy)))

def mark(im,a,b,color=(50,238,255)):
    start=tuple(np.rint(a).astype(int));end=tuple(np.rint(b).astype(int))
    ok,a,b=cv2.clipLine((0,0,im.shape[1],im.shape[0]),start,end)
    if ok:cv2.arrowedLine(im,a,b,(24,32,30),4,cv2.LINE_AA,tipLength=.2);cv2.arrowedLine(im,a,b,color,2,cv2.LINE_AA,tipLength=.2)

def main(a):
    calib=json.loads(a.calibration.read_bytes());manifest=json.loads(a.cases.read_bytes())
    robot=CapRobot(a.robot,a.scene,calib);imager=WristImages(robot)
    rows=[];thumbnails=[];panels=[]
    for device,k,begin,end in CLICK:
        path=next((a.samples/device).glob('*'))/'frames'/f'right_{k:05d}.jpg'
        im=cv2.imread(str(path));mark(im,begin,end)
        rows.append(dict(domain='recorded',tier='contact',side='right',reference=f'{device}-{k}',
            cap_u=begin[0],cap_v=begin[1],body_u=end[0],body_v=end[1],angle_deg_from_down_toward_right=angle(begin,end),
            cap_visible=True,cap_center_surface='visible lid'))
        cv2.putText(im,device+' '+str(k),(4,14),cv2.FONT_HERSHEY_SIMPLEX,.37,(0,0,0),2,cv2.LINE_AA)
        cv2.putText(im,device+' '+str(k),(4,14),cv2.FONT_HERSHEY_SIMPLEX,.37,(255,255,255),1,cv2.LINE_AA)
        thumbnails.append(im)
    for name,yaw in [('paired',None),('registered',270)]:
        frames=registered_frames(robot,manifest['reference'],yaw) if yaw is not None else None
        for tier in ('contact','approach'):
            robot.reset(1100,tier,frames=frames)
            rgb=imager.read();data=robot.data;m=robot.model
            imager.renderer.enable_segmentation_rendering()
            for h,side in enumerate(('left','right')):
                cam=data.camera(side+'_dp_rgb')
                def pixel(p):
                    v=(p-cam.xpos)@cam.xmat.reshape(3,3)*[1,-1,-1]
                    u=v[:2];norm=np.linalg.norm(u)
                    return np.array([148.5,111.5])+u*(2.3/.003*298/1600*np.arctan2(norm,v[2])/max(norm,1e-9))
                begin=pixel(data.body('cap').xpos)
                end=pixel(data.body('bottle').xpos+data.body('bottle').xmat.reshape(3,3)@np.array([0.,0.,.10]))
                imager.renderer.update_scene(data,camera=side+'_dp_rgb',scene_option=imager.option)
                seg=cv2.remap(imager.renderer.render()[...,0].astype('f'),imager.uv,None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=-1)
                x,y=np.rint(begin).astype(int);idx=int(seg[y,x]) if 0<=x<298 and 0<=y<224 else -1
                surface=m.body(m.geom_bodyid[idx]).name if idx>=0 else 'offscreen'
                rows.append(dict(domain=name,tier=tier,side=side,reference='seed1100',
                    cap_u=begin[0],cap_v=begin[1],body_u=end[0],body_v=end[1],
                    angle_deg_from_down_toward_right=angle(begin,end),cap_visible=surface=='cap',cap_center_surface=surface))
                im=cv2.cvtColor(rgb[h],cv2.COLOR_RGB2BGR);mark(im,begin,end)
                if h==0:views=[im]
                else:views.append(im)
            imager.renderer.disable_segmentation_rendering()
            panel=cv2.copyMakeBorder(np.hstack(views),27,0,0,0,cv2.BORDER_CONSTANT,value=(43,37,29))
            cv2.putText(panel,f'{name} / {tier}      left wrist                                 right wrist',
                (7,18),cv2.FONT_HERSHEY_SIMPLEX,.47,(245,245,245),1,cv2.LINE_AA);panels.append(panel)
    imager.close();a.out.mkdir(exist_ok=True,parents=True)
    cv2.imwrite(str(a.out/'axis_recordings.jpg'),np.vstack([np.hstack(thumbnails[:3]),np.hstack(thumbnails[3:])]))
    cv2.imwrite(str(a.out/'axis_simulation.jpg'),np.vstack(panels))
    with (a.out/'bottle_axis.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for r in rows:print(r['domain'],r['tier'],r['side'],r['angle_deg_clockwise_from_down'],r['cap_center_surface'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('robot','scene','calibration','cases','samples','out'):p.add_argument(k,type=Path)
    main(p.parse_args())
