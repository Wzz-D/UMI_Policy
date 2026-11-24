"""Measure visibility of the cap, pads and nearby surfaces at frozen resets."""
import argparse
import cv2
import json
from pathlib import Path
import numpy as np
import mujoco
from cap_vision import WristImages
from robot_cap import CapRobot, SIDES

def check(root,tier,model_path=None,scene=None,calibration=None,image=None):
    cal=json.loads((calibration or root/'calibration.json').read_bytes())
    robot=CapRobot(model_path or root.parent/'actuated_grippers_2dof/actuated.xml',scene or root/'bottle/scenes/bottle_opening.xml',cal)
    robot.reset(1100,tier)
    images=WristImages(robot)
    renderer=images.renderer
    rgb=images.read()
    if image is not None:cv2.imwrite(str(image),cv2.cvtColor(np.hstack(rgb),cv2.COLOR_RGB2BGR))
    result={}
    renderer.enable_segmentation_rendering()
    for i,side in enumerate(SIDES):
        name=side+'_dp_rgb'
        model,data=robot.model,robot.data
        renderer.update_scene(data,camera=name,scene_option=images.option)
        labels=renderer.render()
        ids=cv2.remap(labels[...,0].astype('f'),images.uv,None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=-1).astype(int)
        bodies={}
        for idx,count in zip(*np.unique(ids,return_counts=True)):
            body=model.body(model.geom_bodyid[idx]).name if idx>=0 else 'background'
            bodies[body]=bodies.get(body,0)+int(count)
        cam=data.camera(name);orientation=cam.xmat.reshape(3,3)
        def query(position):
            v=(position-cam.xpos)@orientation*np.array([1,-1,-1])
            xy=np.array([148.5,111.5])+v[:2]*((2.3/.003*298/1600)*np.arctan2(np.linalg.norm(v[:2]),v[2])/max(1e-10,np.linalg.norm(v[:2])))
            x,y=np.rint(xy).astype(int)
            geo=int(ids[y,x]) if 0<=x<298 and 0<=y<224 else -1
            ray=position-cam.xpos;ray_len=np.linalg.norm(ray);target_id=np.array([-1],dtype=np.int32)
            hit=mujoco.mj_ray(model,data,cam.xpos,ray/ray_len,np.array([1,1,1,0,0,0],dtype=np.uint8),True,-1,target_id)
            return dict(pixel=xy.round(1).tolist(),depth_m=round(float(v[2]),3),visible_first=model.body(model.geom_bodyid[geo]).name if geo>=0 else None,
                        geom=model.geom(geo).name if geo>=0 else None,ray_hit_m=round(float(hit),3),target_dist_m=round(float(ray_len),3),
                        ray_body=model.body(model.geom_bodyid[target_id[0]]).name if target_id[0]>=0 else None)
        result[side]=dict(cap_pixels=bodies.get('cap',0),surfaces=dict(sorted(bodies.items(),key=lambda r:-r[1])[:9]),
            cap=query(data.body('cap').xpos),tips=[query(data.site(f'{side}_finger{j}_face').xpos) for j in [1,2]],
            near_m=float(model.vis.map.znear*model.stat.extent))
    images.close()
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('tier',choices=('contact','approach'))
    for k in ('model','scene','calibration','image'):p.add_argument('--'+k,type=Path)
    a=p.parse_args();check(a.root,a.tier,a.model,a.scene,a.calibration,a.image)
