"""Run paired 10 Hz wrist-camera rollouts through a persistent observation-only DP process."""
import argparse
from collections import defaultdict,deque
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import os
import subprocess
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from cap_vision import WristImages
from policy_io import receive,send
from robot_cap import CapRobot,SIDES,registered_frames

def pose9(T):
    return np.r_[T[:3,3],T[:3,:2].T.ravel()]

def transform(v):
    T=np.eye(4);T[:3,3]=v[:3]
    x=v[3:6]/np.linalg.norm(v[3:6]);y=v[6:9]-x*np.dot(x,v[6:9])
    if np.linalg.norm(y)<1e-7:raise ValueError('Degenerate predicted rotation')
    y/=np.linalg.norm(y);T[:3,:3]=np.column_stack((x,y,np.cross(x,y)))
    return T

@contextmanager
def case_lock(path):
    import fcntl
    # A stale filename is harmless; the OS releases its lock if a worker exits.
    with path.with_suffix('.lock').open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX)
        yield

class Mapping:
    def __init__(self,calibration,reference,robot,flip,registered_yaw=None):
        h=[calibration['hands'][s] for s in SIDES]
        self.mount_tracker=robot.mount_from_tracker
        self.order=np.array([v['channel_for_finger'] for v in h])
        self.force_order=self.order[:,::-1] if flip else self.order
        self.slope=np.array([np.array(v['angle_sign'])*v['angle_gain'] for v in h])
        self.bias=np.rad2deg([v['angle_offset_rad'] for v in h])
        trackers=np.array([robot.wrist_pose(s) for s in SIDES])@self.mount_tracker
        a,b=[np.diff(v[:,:3,3],axis=0)[0] for v in (trackers,np.array(reference))]
        self.world=np.eye(4)
        yaw=np.arctan2(b[1],b[0])-np.arctan2(a[1],a[0]) if registered_yaw is None else np.deg2rad(registered_yaw)
        self.world[:3,:3]=Rotation.from_euler('z',yaw).as_matrix()
        self.world[:3,3]=np.mean(np.array(reference)[:,:3,3],axis=0)-self.world[:3,:3]@np.mean(trackers[:,:3,3],axis=0)

    def read(self,robot):
        wrist=np.array([robot.wrist_pose(s) for s in SIDES])
        tracker=self.world@wrist@self.mount_tracker
        q=np.take_along_axis((robot.joint_angles_deg()-self.bias)/self.slope,self.order.argsort(1),axis=1)
        hist=np.take_along_axis(robot.force_history().reshape(2,2,32),self.force_order.argsort(1)[:,:,None],axis=1)
        state=np.r_[pose9(tracker[0]),q[0],pose9(tracker[1]),q[1],pose9(np.linalg.solve(tracker[0],tracker[1]))]
        return wrist,state.astype('f'),hist.reshape(4,32).astype('f')

    def targets(self,wrist,action):
        act=action.reshape(2,13)
        targets=wrist@self.mount_tracker@np.stack([transform(v) for v in act])@np.linalg.inv(self.mount_tracker)
        q=np.take_along_axis(act[:,9:11],self.order,axis=1)*self.slope+self.bias
        return targets,q

def prepare_case(robot,view,cal,manifest,case,lags,flip=False,registered_yaw=None):
    tier,seed=case['tier'],case['seed']
    frames=registered_frames(robot,manifest['reference'],registered_yaw) if registered_yaw is not None else None
    reset=robot.reset(seed,tier,frames=frames)
    def check_init(status):
        if not status['left_bottle'] or status['right_cap']!=(tier=='contact'):
            raise RuntimeError(f'Invalid {tier} initial contact {status}')
    check_init(reset)
    mp=Mapping(cal,manifest['reference'],robot,flip,registered_yaw)
    history_ticks=max(7,max(lags)+1)
    states=deque(maxlen=history_ticks);rgb=deque(maxlen=history_ticks)
    # The gripper keeps the preload targets used for reset while the camera history fills.
    home=np.stack([robot.wrist_pose(s) for s in SIDES])
    q0=np.rad2deg(robot.data.ctrl[robot.finger_a].copy().reshape(2,2))
    for i in range(history_ticks):
        if i:robot.step_targets(home,q0)
        wrist,state,hist=mp.read(robot);states.append(state)
        rgb.append(view.read())
    initial=robot.task_status();check_init(initial)
    if 'encoder_contact_reference' in cal:
        expected=np.asarray([cal['hands'][side]['demonstration_contact_angle_deg'] for side in SIDES])
        if tier=='approach':
            expected[1]=cal['approach_reference']['demonstration_angle_deg']
        measured=state[[9,10,20,21]].reshape(2,2)
        if np.max(np.abs(measured-expected))>6.:
            raise RuntimeError(f'{tier} initial encoder angles disagree with the recorded posture: {measured} vs {expected}')
    return reset,initial,mp,states,rgb,wrist,hist

def run_case(robot,view,worker,cal,manifest,case,p,steps,movie,flip,registered_yaw=None):
    start=time.monotonic()
    tier,seed=case['tier'],case['seed']
    lags=worker.obs_lags
    reset,initial,mp,states,rgb,wrist,hist=prepare_case(robot,view,cal,manifest,case,lags,flip,registered_yaw)
    control_start=robot.data.time
    send(worker.stdin,seed=case['noise_seed']);assert receive(worker.stdout)['ready']==1
    rows=defaultdict(list);writer=None;reason='time_limit';fault=None
    if movie:
        writer=cv2.VideoWriter(str(p.with_suffix('.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),10,(596,260))
        if not writer.isOpened():raise RuntimeError('Cannot write replay')
    try:
        for n in range(steps):
            obs=dict(state=np.stack([states[-1-k] for k in lags]),rgb=np.stack([rgb[-1-k] for k in lags]),
                     obs_lags=np.asarray(lags,dtype=np.int64),tactile_N=hist,
                     right_pose_history=np.array(states)[-4:,11:20].copy())
            if n==0 and movie:np.savez_compressed(p.with_suffix('.observation.npz'),**obs)
            send(worker.stdin,**obs);reply=receive(worker.stdout)
            if reply is None:raise RuntimeError('Policy process exited')
            action=reply['pred'][0]
            targets,q=mp.targets(wrist,action)
            try:
                st=robot.step_targets(targets,q)
            except RuntimeError as error:
                if not str(error).startswith('UMI IK stopped:'):raise
                reason='controller_stop';fault=str(error);st=robot.task_status()
            after,state,hist_next=mp.read(robot)
            record=dict(control_step=n+1,observed_wrist=wrist,observed_state=states[-1],measured_force_history=hist,
                        target_action=action,wrist_target=targets,reached_wrist=after,target_robot_q=q,
                        actual_robot_q=robot.joint_angles_deg(),predicted_force=action.reshape(2,13)[:,11:],
                        actual_force=hist_next[:,-1].reshape(2,2),turn_rad=st['turn_rad'],lift_m=st['lift_m'],
                        left_hold=st['left_bottle'],right_contact=st['right_cap'],released=st['released'],
                        tilt_deg=st['bottle_tilt_deg'],bottle_position=robot.data.body('bottle').xpos.copy(),
                        cap_position=robot.data.body('cap').xpos.copy(),
                        ik_pos_mm=np.linalg.norm(targets[:,:3,3]-after[:,:3,3],axis=1)*1000,
                        ik_rot_deg=np.rad2deg(Rotation.from_matrix(targets[:,:3,:3]@after[:,:3,:3].transpose(0,2,1)).magnitude()))
            for key,value in record.items():rows[key].append(value)
            if writer:
                panel=cv2.cvtColor(np.hstack(rgb[-1]),cv2.COLOR_RGB2BGR)
                panel=cv2.copyMakeBorder(panel,0,36,0,0,cv2.BORDER_CONSTANT)
                cv2.putText(panel,f'{p.parent.name}  {tier}  {n/10:.1f}s   turn {st["turn_rad"]:.2f}rad   lift {st["lift_m"]*1000:.0f}mm',
                            (6,247),cv2.FONT_HERSHEY_SIMPLEX,.47,(245,245,245),1,cv2.LINE_AA);writer.write(panel)
            if fault:break
            if st['success']:reason='opened';break
            if record['bottle_position'][2]<robot.xyz[2]-.15:reason='bottle_fell';break
            states.append(state);rgb.append(view.read());wrist=after;hist=hist_next
        if reason=='time_limit':
            reason=('lift_or_hold_incomplete' if st['released'] else 'insufficient_thread_travel'
                    if st['peak_turn_rad']>.05 else 'no_forward_thread_travel')
    finally:
        if writer:writer.release()
    result=dict(**case,checkpoint_step=int(worker.checkpoint_step),duration_s=robot.data.time-control_start,
                reset=reset,initial=initial,final=st,reason=reason,tracking_world=mp.world.tolist(),
                ik_mm_mean=np.mean(rows['ik_pos_mm'],axis=0).tolist(),ik_deg_mean=np.mean(rows['ik_rot_deg'],axis=0).tolist(),
                wall_seconds=time.monotonic()-start,force_map_reversed=flip,controller_fault=fault,obs_lags=list(lags),
                registered_yaw_deg=registered_yaw)
    np.savez_compressed(p.with_suffix('.npz'),**rows)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));os.replace(tmp,p)
    print(seed,tier,reason,result['duration_s'],round(result['wall_seconds'],1),flush=True)

def main(a):
    root=a.root.resolve()
    cal=json.loads((root/'calibration.json').read_bytes());cases=json.loads((root/'cases.json').read_bytes())
    if a.verify_registered:
        frozen=json.loads((root/'registered-reset-acceptance'/'decision.json').read_bytes())
        if not frozen['accepted'] or frozen['yaw_deg']!=a.registered_yaw:raise ValueError('Unverified registered reset')
        for label in ('calibration','cases'):
            if frozen[label+'_sha256']!=hashlib.sha256((root/(label+'.json')).read_bytes()).hexdigest():
                raise ValueError(f'Frozen {label} changed')
    robot=CapRobot(root.parent/'actuated_grippers_2dof/actuated.xml',root/'bottle/scenes/bottle_opening.xml',cal)
    view=WristImages(robot)
    work=a.policy_code
    cmd=['docker','exec','-i','-e','PYTHONPATH='+work,'-e','CUDA_VISIBLE_DEVICES='+a.gpu,
         '-e','CUBLAS_WORKSPACE_CONFIG=:4096:8','-w',work,'wzz-cap-newton-train','python',
         '/runs/right_first_v1/sim_bridge/policy_worker.py',a.checkpoint]
    out=root/'results'/a.name;out.mkdir(exist_ok=True,parents=True)
    try:
        with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as worker:
            try:
                reply=receive(worker.stdout)
                if reply is None:raise RuntimeError('Could not load checkpoint')
                worker.checkpoint_step=int(reply['step'])
                worker.obs_lags=tuple(map(int,reply['obs_lags']))
                if a.wait_for_shard:
                    policy,part,total=a.wait_for_shard.split(':')
                    part,total=int(part),int(total)
                    if policy not in ('H20','H30') or not 0<=part<total:raise ValueError(a.wait_for_shard)
                    prereq=[root/'results'/policy/f"{c['tier']}-{c['seed']}.json"
                            for i,c in enumerate(cases['cases']) if i%total==part]
                    print('Policy loaded; waiting for',policy,'shard',part,flush=True)
                    while not all(p.exists() for p in prereq):time.sleep(8)
                for i,case in enumerate(cases['cases']):
                    if (a.case is not None and i!=a.case) or i%a.shards!=a.shard:continue
                    if a.case_seeds and case['seed'] not in a.case_seeds:continue
                    p=out/f"{case['tier']}-{case['seed']}.json"
                    with case_lock(p):
                        if not p.exists():
                            run_case(robot,view,worker,cal,cases,case,p,a.steps or cases['max_seconds']*10,
                                     case['seed']==1100 or a.case is not None,a.flip,a.registered_yaw)
                        else:
                            previous=json.loads(p.read_bytes())
                            if any(previous.get(k)!=v for k,v in {**case,'checkpoint_step':worker.checkpoint_step,
                                'registered_yaw_deg':a.registered_yaw,'obs_lags':list(worker.obs_lags),
                                'force_map_reversed':a.flip}.items()):
                                raise ValueError(f'Existing trial has a different protocol {p}')
            finally:worker.stdin.close()
    finally:view.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('root','checkpoint','name','gpu'):parser.add_argument(k,type=Path if k=='root' else str)
    for k,default in [('steps',0),('shard',0),('shards',1),('case',None)]:parser.add_argument('--'+k,type=int,default=default)
    parser.add_argument('--flip',action='store_true')
    parser.add_argument('--case-seeds',type=int,nargs='+')
    parser.add_argument('--registered-yaw',type=float)
    parser.add_argument('--verify-registered',action='store_true')
    parser.add_argument('--wait-for-shard')
    parser.add_argument('--policy-code',default='/runs/right_first_v1/code')
    main(parser.parse_args())
