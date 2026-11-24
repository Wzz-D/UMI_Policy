"""Contact-driven bottle environment with measured wrist poses and the Hexfellow Pink IK."""
from collections import deque
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from hashlib import sha256
from scipy.spatial.transform import Rotation


SIDES = ('left','right')
MOUNT = dict(left='maver_x4_asm_mount1',right='maver_x4_asm_mount2')
ARM = {s:[f'maver_x4_asm_7_urdf_{asm}_joint_{i}' for i in range(1,8)]
       for s,asm in zip(SIDES,('SLDASM','SLDASM2'))}
LIFT = 'maver_x4_asm_URDF_joint_1'
FINGERS = [f'{s}_joint_{i}' for s in SIDES for i in (1,2)]
SENSORS = [f'{s}_finger{i}_reaction' for s in SIDES for i in (1,2)]
FACES = [f'{s}_finger{i}_face' for s in SIDES for i in (1,2)]
TABLE_ORIGIN=np.array([.38,0,.67])


def geom_pose(data,link):
    b=data.body(link)
    result=np.eye(4)
    result[:3,:3]=b.xmat.reshape(3,3)
    result[:3,3]=b.xpos
    return result

def registered_frames(robot,reference,yaw_deg):
    world=Rotation.from_euler('z',yaw_deg,degrees=True).as_matrix()
    mount=robot.mount_from_tracker
    recorded_mount=np.array(reference)@np.linalg.inv(mount)
    return {s:world.T@pose[:3,:3] for s,pose in zip(SIDES,recorded_mount)}


def pad_recess(points, board):
    # Subtract the sensor face from the housing collider so a housing contact
    # cannot bypass the independent force plate when pressing its center.
    origin=np.fromstring(board.get('pos'),sep=' ')
    x,y=np.fromstring(board.get('xyaxes'),sep=' ').reshape(2,3)
    axes=np.stack([x,y,np.cross(x,y)])
    size=np.fromstring(board.find('geom').get('size'),sep=' ')
    lower=np.r_[-size[:2],0.]
    upper=np.r_[size[:2],.012]
    local=(points-origin)@axes.T
    if np.any(local.max(0)<=lower) or np.any(local.min(0)>=upper):return [points]
    pieces=[]
    for axis in range(3):
        for limit,sign in ((lower[axis],1),(upper[axis],-1)):
            signed=sign*(local[:,axis]-limit)
            if signed.min()>=0:continue
            if signed.max()<=0:return pieces+[local@axes+origin]
            faces=ConvexHull(local).simplices
            pairs=faces[:,[0,1,1,2,2,0]].reshape(-1,2)
            a,b=pairs[(signed[pairs[:,0]]<0)!=(signed[pairs[:,1]]<0)].T
            cut=local[a]+(signed[a]/(signed[a]-signed[b]))[:,None]*(local[b]-local[a])
            for inside,keep in ((False,signed<0),(True,signed>=0)):
                part=np.unique(np.vstack([local[keep],cut]),axis=0)
                if len(part)<4 or np.linalg.matrix_rank(part-part[0],tol=1e-9)<3:
                    if inside:return pieces
                    continue
                hull=ConvexHull(part)
                if hull.volume<1e-14:
                    if inside:return pieces
                    continue
                part=part[hull.vertices]
                if inside:local=part
                else:pieces.append(part@axes+origin)
    return pieces


def contact_hulls(xml, robot):
    """Use CAD-derived convex parts for the curved jaws and wrist assemblies."""
    from copy import deepcopy
    asset=xml.find('asset')
    for mesh in list(asset.findall('mesh')):
        name=mesh.get('name')
        key=name.replace('_sldasm2_', '_sldasm_')
        if key not in ('finger1_link','finger2_link','maver_x4_asm_7_urdf_sldasm_link_5'):
            continue
        parts=[]
        board=xml.find(f".//body[@name='left_{name.replace('_link','')}_loadcell']")
        with np.load(Path(__file__).with_name('collision')/(key+'.npz')) as hulls:
            if sha256((robot.parent/mesh.get('file')).read_bytes()).hexdigest()!=str(hulls['source_sha256']):
                raise ValueError(f'Collision asset does not match {name}')
            for field in hulls.files:
                if field=='source_sha256':continue
                pieces=pad_recess(hulls[field],board) if board is not None else [hulls[field]]
                for i,piece in enumerate(pieces):
                    part=f'{name}_{field}_{i}'
                    vertices=' '.join(f'{v:.9g}' for v in piece.flat)
                    ET.SubElement(asset,'mesh',name=part,vertex=vertices)
                    # These proximal transmission pieces interleave at the hinge.
                    hinge=board is not None and piece[:,1].min()>-.030 and piece[:,2].min()>.020
                    parts.append((part,hinge))
        for body in xml.findall('.//body'):
            for geom in body.findall(f"geom[@mesh='{name}']"):
                geom.attrib.update(contype='0',conaffinity='0')
                for part,hinge in parts:
                    proxy=deepcopy(geom)
                    proxy.attrib.update(mesh=part,group='3',rgba='0 0 0 0',mass='0',contype='8',conaffinity='15')
                    if hinge:
                        left=body.get('name').startswith('left_')
                        proxy.attrib.update(contype='16' if left else '32',conaffinity='47' if left else '31')
                    body.append(proxy)


def composed_model(robot,scene,calibration):
    xml=ET.parse(robot).getroot()
    obj=ET.parse(scene).getroot()
    for side in SIDES:
        flange=xml.find(f".//body[@name='{MOUNT[side]}']")
        base=flange.find(f"body[@name='{side}_base_link']")
        if base is None:raise ValueError(f'Unexpected flange assembly for {side}')
        bracket=[g for g in flange.findall('geom') if '_adapter_' in g.get('name','')]
        clocked=ET.SubElement(flange,'body',name=side+'_tool_install',quat='0 0 0 1')
        for part in [*bracket,base]:
            flange.remove(part)
            clocked.append(part)
    # The actuator asset is a kinematic preview with only the load cells enabled.
    # Restore solid links before importing the object's separate visual geometry.
    for geom in xml.findall('.//body/geom'):
        if geom.get('mesh') or geom.get('name','').endswith('_collision'):
            geom.attrib.update(contype='8',conaffinity='15')
    xml.find("worldbody/geom[@name='ground']").attrib.update(contype='1',conaffinity='15')
    contact_hulls(xml,robot)
    # The carriage slides inside the column. Their nested CAD volumes overlap by design.
    contact=xml.find('contact')
    if contact is None:contact=ET.SubElement(xml,'contact')
    ET.SubElement(contact,'exclude',body1='maver_x4_asm_URDF_base_link',body2='maver_x4_asm_URDF_link_1')
    for g in xml.findall('asset/*[@file]'):
        g.set('file',str((robot.parent/g.get('file')).resolve()))
    home=np.fromstring(xml.find('keyframe/key').get('qpos'),sep=' ')
    xml.remove(xml.find('keyframe'))
    assets=scene.parent/obj.find('compiler').get('meshdir')
    for g in obj.find('asset'):
        if g.get('file'):g.set('file',str((assets/g.get('file')).resolve()))
        xml.find('asset').append(g)
    xml.find('option').attrib.update(gravity='0 0 -9.81',iterations='65',cone='elliptic')
    # Gravity compensation on the supported robot only. Bottle and cap are freely dynamic.
    for b in xml.findall('.//worldbody//body'):
        if b.find('inertial') is not None:b.set('gravcomp','1')
    for j in xml.findall('actuator/position'):
        j.set('kv','4' if j.get('joint') not in FINGERS else '.15')
        if j.get('joint') in FINGERS:
            j.attrib.update(kp='9',forcerange='-.65 .65',forcelimited='true')
    for body in obj.find('worldbody'):
        name=body.get('name','')
        if name in ('floor','left','right','left_target','right_target','spare0','spare1'):continue
        if name in ('keyboard','mouse','monitor','monitor_foot','monitor_stand','back_wall'):
            body.attrib.update(contype='1',conaffinity='15')
        # Offset the workstation into the robot's reachable front workspace.
        xyz=np.fromstring(body.get('pos','0 0 0'),sep=' ')+TABLE_ORIGIN
        body.set('pos',' '.join(map(str,xyz)))
        for g in list(body.iter('geom')):
            for k,v in obj.find('default/geom').attrib.items():
                if k not in g.attrib:g.set(k,v)
        xml.find('worldbody').append(body)
    eq=ET.SubElement(xml,'equality')
    for item in obj.find('equality'):
        if item.get('name') in ('thread_pitch','cap_engaged'):eq.append(item)
    xml.append(obj.find('tendon'))
    if calibration is not None:
        from cap_vision import apply_visuals
        apply_visuals(xml,calibration)
    binary={}
    for idx,item in enumerate(xml.findall('asset/*[@file]')):
        p=Path(item.get('file'));name=f'asset_{idx}{p.suffix}'
        binary[name]=p.read_bytes();item.set('file',name)
    return mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'),assets=binary),home


class CapRobot:
    def __init__(self, robot_xml, scene_xml, calibration=None):
        self.model,self.home=composed_model(Path(robot_xml),Path(scene_xml),calibration)
        self.approach_q=np.array((calibration or {}).get('approach_reference',{}).get('robot_q_rad',[.08,-.08]))
        self.data=mj.MjData(self.model)
        m=self.model
        if calibration is not None:
            mj.mj_forward(m,self.data)
            transforms=[]
            for side in SIDES:
                cam=self.data.camera(side+'_dp_rgb')
                optical=np.eye(4)
                optical[:3,:3]=cam.xmat.reshape(3,3)@np.diag([1,-1,-1])
                optical[:3,3]=cam.xpos
                flange_camera=np.linalg.solve(geom_pose(self.data,MOUNT[side]),optical)
                transforms.append(flange_camera@np.linalg.inv(calibration['hands'][side]['tracker_from_camera']))
            self.mount_from_tracker=np.stack(transforms)
        self.arms={s:np.array([m.joint(j).qposadr[0] for j in ARM[s]]) for s in SIDES}
        self.arm_act={s:np.array([m.actuator('position_'+j).id for j in ARM[s]]) for s in SIDES}
        self.finger_q=np.array([m.joint(j).qposadr[0] for j in FINGERS])
        self.finger_a=np.array([m.actuator('position_'+j).id for j in FINGERS])
        self.bottle_q=m.joint('bottle_free').qposadr[0]
        self.cap_q=m.joint('cap_free').qposadr[0]
        self.engaged=m.equality('cap_engaged').id
        self.kin=mj.MjData(m)

    def wrist_pose(self,side):
        return geom_pose(self.data,MOUNT[side])

    def joint_angles_deg(self):
        return np.rad2deg(self.data.qpos[self.finger_q]).reshape(2,2)

    def normal_forces(self):
        return np.maximum(0,[self.data.sensor(n).data[2] for n in SENSORS]).reshape(2,2)

    def force_history(self):
        return np.stack(self.history,axis=-1).reshape(4,32)

    def _kinematics(self,side,q):
        m,d=self.model,self.kin
        d.qpos[self.arms[side]]=q
        mj.mj_kinematics(m,d)
        return geom_pose(d,MOUNT[side])

    def _reset_ik(self,side,target):
        qids=self.arms[side]
        bounds=np.array([self.model.joint(n).range.copy() for n in ARM[side]]).T
        # The controller profile narrows the URDF limits. Keep reset postures inside
        # both and provide room for contact deflection at startup.
        bounds[0]=np.maximum(bounds[0],[-2.7,-1.1,-2.7,-.90,-2.60,-.75,-.68])
        bounds[1]=np.minimum(bounds[1],[2.7,1.90,2.7,2.08,2.60,.75,.68])
        def residual(q):
            pose=self._kinematics(side,q)
            dr=Rotation.from_matrix(target[:3,:3]@pose[:3,:3].T).as_rotvec()
            return np.r_[pose[:3,3]-target[:3,3],dr*.16]
        rng=np.random.default_rng(52)
        neutral={'left':[.982,.939,-.014,1.444,.694,-.369,-.147],
                 'right':[.452,1.748,.840,1.872,.294,-.101,.5]}
        seeds=[neutral[side],self.home[qids]]
        best=None
        for i in range(20):
            q=seeds[i] if i<len(seeds) else rng.uniform(*bounds)
            res=least_squares(residual,np.clip(q,bounds[0]+1e-7,bounds[1]-1e-7),bounds=bounds,
                              max_nfev=85,gtol=5e-8)
            if best is None or res.cost<best.cost:best=res
            if np.linalg.norm(res.fun)<.0007:break
        if np.linalg.norm(best.fun)>.002:
            raise RuntimeError(f'{side} reset IK residual {best.fun.tolist()}')
        return best.x

    def pad_target(self,side,center,frame):
        pose=np.eye(4);pose[:3,:3]=frame
        pose[:3,3]=center-frame@self.pad_offsets[side]
        return pose

    def reset(self,seed,tier,frames=None,*,settle=True,desk_shift=0.,hand_offsets=None):
        rng=np.random.default_rng(seed)
        m,d=self.model,self.data
        mj.mj_resetData(m,d);d.qpos[:len(self.home)]=self.home
        self.xyz=TABLE_ORIGIN+np.r_[rng.uniform(-.008,.008,2),0.]
        self.xyz[0]+=desk_shift
        self.frames={s:Rotation.from_matrix(frame).as_matrix() for s,frame in
                     [('left',[[.07497,-.95394,.29047],[-.23855,-.29999,-.92364],[.96823,-.00005,-.25005]]),
                      ('right',[[-.74369,-.63758,.20105],[-.61547,.77038,.16646],[-.26102,.00006,-.96533]])]}
        if frames is not None:self.frames={s:np.asarray(frames[s]).copy() for s in SIDES}
        self.centers=dict(left=self.xyz+[0,0,.093],right=self.xyz+[0,0,.198])
        if tier=='approach': self.centers['right']+=np.array([0,-.018,.045])
        elif tier!='contact':raise ValueError(tier)
        if hand_offsets is not None:
            for side in SIDES:self.centers[side]+=hand_offsets[side]
        d.qpos[self.bottle_q:self.bottle_q+3]=self.xyz+[0,0,.0015]
        d.qpos[self.cap_q:self.cap_q+3]=self.xyz+[0,0,.1995]
        hand=np.array([[.01,-.01],[-.147,.147] if tier=='contact' else self.approach_q])
        d.qpos[self.finger_q]=hand.ravel()
        self.kin.qpos[:]=d.qpos;mj.mj_kinematics(m,self.kin)
        self.pad_offsets={}
        for i,s in enumerate(SIDES):
            b=geom_pose(self.kin,MOUNT[s])
            center=np.mean([self.kin.site(n).xpos for n in FACES[2*i:2*i+2]],axis=0)
            self.pad_offsets[s]=b[:3,:3].T@(center-b[:3,3])
            q=self._reset_ik(s,self.pad_target(s,self.centers[s],self.frames[s]))
            d.qpos[self.arms[s]]=q;d.ctrl[self.arm_act[s]]=q
        d.ctrl[m.actuator('position_'+LIFT).id]=d.qpos[m.joint(LIFT).qposadr[0]]
        d.ctrl[self.finger_a]=np.r_[[-.058,.058],[-.22,.22] if tier=='contact' else self.approach_q]
        mj.mj_forward(m,d)
        self.history=deque(maxlen=32);self.next_force=0.;self.held=0.;self.success=False
        self.peak_turn=0.;self.max_lift=0.;self.ik=None
        if settle:
            for _ in range(250):self._physics()
        return self.task_status()

    def _physics(self):
        m,d=self.model,self.data
        turn=float(d.joint('turn').qpos[0])
        self.peak_turn=max(self.peak_turn,turn)
        if d.eq_active[self.engaged] and turn>=2.5*np.pi and d.joint('rise').qpos[0]>=.0035:
            d.eq_active[self.engaged]=0
        prev=d.time
        mj.mj_step(m,d)
        if d.time<=prev or not np.isfinite(d.qpos).all():raise RuntimeError('MuJoCo instability')
        if d.time+1e-9>=self.next_force:
            self.history.append(self.normal_forces().copy())
            self.next_force+=1/120
        if not d.eq_active[self.engaged]:
            s=self.task_status();self.max_lift=max(self.max_lift,s['lift_m'])
            self.held=self.held+m.opt.timestep if s['lift_m']>.04 and s['left_bottle'] and s['right_cap'] and s['bottle_tilt_deg']<30 else 0.
            self.success|=self.held>=.5

    def task_status(self):
        m,d=self.model,self.data
        R=d.body('bottle').xmat.reshape(3,3)
        local=R.T@(d.body('cap').xpos-d.body('bottle').xpos)
        objects={'left_bottle':False,'right_cap':False}
        for c in d.contact:
            bodies=[m.body(i).name for i in m.geom_bodyid[c.geom]]
            for key,(s,obj) in zip(objects,(('left','bottle'),('right','cap'))):
                if obj in bodies and any(b.startswith(s+'_finger') for b in bodies):objects[key]=True
        return dict(success=bool(self.success),released=not bool(d.eq_active[self.engaged]),
                    lift_m=float(local[2]-.197),turn_rad=float(d.joint('turn').qpos[0]),
                    bottle_tilt_deg=float(np.rad2deg(np.arccos(np.clip(R[2,2],-1,1)))),
                    peak_turn_rad=float(self.peak_turn),**objects)

    def _controller(self):
        from hexfellow_deploy.control.umi_ik import UMIPinkIK
        import pinocchio as pin
        env=self
        class MountFK:
            def update(self,joints):
                for n,v in joints.items():env.kin.qpos[env.model.joint(n).qposadr[0]]=v
                mj.mj_kinematics(env.model,env.kin)
            def pose(self,side):
                p=geom_pose(env.kin,MOUNT[side]);return pin.SE3(p[:3,:3],p[:3,3])
        self.ik=UMIPinkIK(MountFK())
        self.next_ik=self.data.time

    def step_targets(self,wrist_targets,joint_deg,dt=.1):
        if self.ik is None:self._controller()
        m,d=self.model,self.data
        tgt={s:(p[:3,3].copy(),p[:3,:3].copy()) for s,p in zip(SIDES,wrist_targets)}
        self.ik.track(tgt)
        d.ctrl[self.finger_a]=np.deg2rad(np.asarray(joint_deg).reshape(4))
        for _ in range(round(dt/m.opt.timestep)):
            if d.time+1e-8>=self.next_ik:
                js=(LIFT,*ARM['left'],*ARM['right'])
                packet=dict(timestamp_s=float(d.time),joint_positions={n:float(d.joint(n).qpos[0]) for n in js},
                            joint_velocities={n:float(d.joint(n).qvel[0]) for n in js},
                            gripper_state={s:'between' for s in SIDES})
                q,_=self.ik.step(packet)
                for s in SIDES:d.ctrl[self.arm_act[s]]=[q[n] for n in ARM[s]]
                self.next_ik+=self.ik.dt
            self._physics()
        return self.task_status()
