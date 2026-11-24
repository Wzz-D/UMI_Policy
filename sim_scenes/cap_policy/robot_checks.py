"""Scripted commissioning of the articulated arm, sensor pads and threaded objects."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
from robot_cap import CapRobot,SIDES,registered_frames


def run(env,mode,seed,log,frames=None,record=None):
    initial=env.reset(seed,'contact',frames)
    print('reset',initial,env.normal_forces().round(2),flush=True)
    if not initial['right_cap'] or not initial['left_bottle']:raise RuntimeError('invalid positive-control reset')
    poses=[env.wrist_pose(s) for s in SIDES]
    right_base=poses[1][:3,:3].copy()
    center0=env.data.body('cap').xpos.copy()
    local=right_base.T@(center0-poses[1][:3,3])
    joints=np.array([[-.058,.058],[-.22,.22]])
    def goto(yaw,dz,angle,duration):
        R=Rotation.from_euler('z',yaw).as_matrix()@right_base
        center=env.data.body('cap').xpos.copy()
        # Follow lateral bottle displacement only, use a commanded axial lift.
        center[2]=center0[2]+dz
        target=np.eye(4);target[:3,:3]=R;target[:3,3]=center-R@local
        prev=poses[1].copy();prev_angle=joints[1,0];N=round(duration*10)
        dr=Rotation.from_matrix(R@prev[:3,:3].T).as_rotvec()
        for i in range(1,N+1):
            frac=i/N
            poses[1][:3,3]=(1-frac)*prev[:3,3]+frac*target[:3,3]
            poses[1][:3,:3]=Rotation.from_rotvec(dr*frac).as_matrix()@prev[:3,:3]
            joints[1,0]=(1-frac)*prev_angle+frac*angle;joints[1,1]=-joints[1,0]
            status=env.step_targets(poses,np.rad2deg(joints))
            if record is not None:record(status)
            log.write(json.dumps(dict(time=env.data.time,phase=mode,forces=env.normal_forces().tolist(),
                                       joints=env.joint_angles_deg().tolist(),**status))+'\n')
        log.flush()
    goto(0,0,-.22,.4)
    if mode=='hold':goto(0,0,-.22,1)
    elif mode=='pull':goto(0,.045,-.22,2)
    else:
        angle=.68 if mode=='open' else -.68
        for cycle in range(32 if mode=='open' else 2):
            rise=env.data.joint('rise').qpos[0]
            goto(angle,rise+.0003,-.22,1.7)
            goto(angle,rise+.0003,-.22,.45)
            print(cycle,env.task_status(),env.normal_forces().round(2),flush=True)
            if env.task_status()['released']:
                goto(angle,.055,-.22,1.6)
                goto(angle,.055,-.22,1.0)
                break
            goto(angle,rise+.0003,-.075,.35)
            goto(0,rise+.0003,-.075,1.7)
            goto(0,rise+.0003,-.22,.55)
    return env.task_status()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('mode',choices=('open','hold','wrong','pull'))
    p.add_argument('--seed',type=int,default=42);p.add_argument('--registered-yaw',type=int);p.add_argument('--movie',type=Path)
    a=p.parse_args();start=time.monotonic()
    cal=json.loads((a.root/'calibration.json').read_bytes()) if a.registered_yaw is not None or a.movie else None
    frames=None;tag=''
    env=CapRobot(a.root.parent/'actuated_grippers_2dof/actuated.xml',a.root/'bottle/scenes/bottle_opening.xml',cal)
    if a.registered_yaw is not None:
        ref=json.loads((a.root/'cases.json').read_bytes())['reference']
        frames=registered_frames(env,ref,a.registered_yaw);tag=f'-registered-{a.registered_yaw}'
    writer=view=None;record=None
    if a.movie:
        import cv2
        from cap_vision import WristImages
        if cal is None:raise ValueError('Recording requires the calibrated wrist cameras')
        tag+='-movie';view=WristImages(env)
        writer=cv2.VideoWriter(str(a.movie),cv2.VideoWriter_fourcc(*'mp4v'),10,(894,276))
        if not writer.isOpened():raise RuntimeError('Cannot open positive-control recording')
        def record(status):
            wrists=view.read()
            view.renderer.update_scene(env.data,camera='overview',scene_option=view.option)
            overview=view.renderer.render()
            panel=cv2.cvtColor(np.hstack([overview,*wrists]),cv2.COLOR_RGB2BGR)
            panel=cv2.copyMakeBorder(panel,25,27,0,0,cv2.BORDER_CONSTANT,value=(41,33,26))
            for i,title in enumerate(('Scripted positive control','Left wrist','Right wrist')):
                cv2.putText(panel,title,(6+298*i,17),cv2.FONT_HERSHEY_SIMPLEX,.47,(245,245,245),1,cv2.LINE_AA)
            label=(f"Turn {np.rad2deg(status['turn_rad']):.0f} deg    Axial lift {1000*status['lift_m']:.1f} mm    "
                   f"Thread {'released' if status['released'] else 'engaged'}    Success {status['success']}")
            cv2.putText(panel,label,(6,267),cv2.FONT_HERSHEY_SIMPLEX,.47,(245,245,245),1,cv2.LINE_AA)
            writer.write(panel)
    try:
        with (a.root/f'positive-{a.mode}{tag}.jsonl').open('w') as f:s=run(env,a.mode,a.seed,f,frames,record)
    finally:
        if writer is not None:writer.release()
        if view is not None:view.close()
    print('result',s,'elapsed',time.monotonic()-start,flush=True)
    if bool(s['success'])!=(a.mode=='open'):raise SystemExit(1)
