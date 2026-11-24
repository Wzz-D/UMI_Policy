"""Native MuJoCo object dynamics and two independently actuated tracked wrists."""
import math
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from build_models import load_model

SIDES=('left','right')
RELEASE_RAD=1.25*math.tau

def quat(rot):return np.roll(Rotation.from_matrix(rot).as_quat(),1)

class Scene:
    def __init__(self,task):
        self.task=task;self.m=load_model(task);self.d=mujoco.MjData(self.m)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.m,self.d)
        mujoco.mj_forward(self.m,self.d)

    def pose(self,body,position,rotation):
        joint=self.m.body(body).jntadr[0];a=self.m.jnt_qposadr[joint]
        self.d.qpos[a:a+3]=position;self.d.qpos[a+3:a+7]=quat(rotation)

    def command(self,side,p,R,angles,snap=False):
        mc=self.m.body(side+'_target').mocapid[0]
        self.d.mocap_pos[mc]=p;self.d.mocap_quat[mc]=quat(R)
        for j,angle in enumerate(angles):
            name=side+f'_f{j}';angle=np.clip(angle,-.88,.88)
            self.d.ctrl[self.m.actuator(name+'_command').id]=angle
            if snap:self.d.qpos[self.m.joint(name+'_hinge').qposadr[0]]=angle
        if snap:self.pose(side,p,R)

    def step(self):
        d=self.d;m=self.m
        before=d.time
        if self.task=='bottle_opening':
            weld=m.equality('cap_engaged').id
            if d.eq_active[weld] and d.joint('turn').qpos[0]>=RELEASE_RAD and d.joint('rise').qpos[0]>=.0035:
                d.eq_active[weld]=0
        mujoco.mj_step(m,d)
        if abs(d.time-before-m.opt.timestep)>1e-8:
            raise RuntimeError(f'MuJoCo reset the integration at {before:g} s')

    def contacts(self,body):
        bid=self.m.body(body).id;seen=set()
        for c in self.d.contact:
            ids=self.m.geom_bodyid[c.geom];roots=[self.m.body(i).name for i in ids]
            if bid in ids:
                seen.update(n.split('_')[0] for n in roots if n.startswith(('left_f','right_f')))
        return sorted(seen)

    def render(self,renderer,cam='overview',seg=False):
        if seg:renderer.enable_segmentation_rendering()
        else:renderer.disable_segmentation_rendering()
        option=mujoco.MjvOption();option.geomgroup[3]=0;option.sitegroup[:]=0
        renderer.update_scene(self.d,camera=cam,scene_option=option)
        return renderer.render().copy()

