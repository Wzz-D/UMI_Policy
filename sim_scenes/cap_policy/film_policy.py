"""Film a checkpoint controlling Hexfellow through Pink IK from a tabletop start."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import cv2
import mujoco as mj
import numpy as np
from cap_vision import WristImages
from policy_io import receive, send
from robot_cap import CapRobot, SIDES, registered_frames
from rollout import Mapping


def tabletop_scene(source,out):
    # The robot faces +X. The desk begins at x=.40 and the display faces -X.
    tree=ET.parse(source)
    compiler=tree.find('compiler')
    compiler.set('meshdir',str((source.parent/compiler.get('meshdir')).resolve()))
    world=tree.find('worldbody')
    table=world.find("geom[@name='table']")
    table.set('pos','.36 0 -.025');table.set('size','.34 .49 .025')
    for name,pos,size in [('monitor','.58 0 .235','.012 .26 .151'),
                          ('keyboard','.38 0 .011','.065 .19 .01'),
                          ('mouse','.36 -.245 .016','.042 .027 .015'),
                          ('back_wall','1.04 0 .62','.019 1.7 1.30')]:
        world.find(f"geom[@name='{name}']").attrib.update(pos=pos,size=size)
    for name,pos,size,color in [('monitor_stand','.59 0 .073','.016 .025 .073','.16 .17 .18 1'),
                                ('monitor_foot','.56 0 .008','.07 .095 .007','.14 .15 .16 1'),
                                ('monitor_screen','.567 0 .235','.001 .249 .141','.10 .21 .30 1')]:
        ET.SubElement(world,'geom',name=name,type='box',pos=pos,size=size,rgba=color,contype='0',conaffinity='0')
    for i,x in enumerate((.05,.67)):
        for j,y in enumerate((-.41,.41)):
            ET.SubElement(world,'geom',name=f'desk_leg_{i}_{j}',type='box',
                          pos=f'{x} {y} -.36',size='.018 .018 .31',rgba='.27 .28 .30 1')
    scene=out/'tabletop.xml';tree.write(scene)
    return scene


def reset_tabletop(robot, view, cal, manifest, seed, loose_angle=0., right_contact=False,
                   left_offset=(-.065,.045,.035)):
    frames = registered_frames(robot, manifest['reference'], 270)
    pitch=robot.model.equality('thread_pitch').data[1]
    offset=np.zeros(3) if right_contact else np.array([-.012,-.025,.015])
    offset[2]+=pitch*loose_angle
    robot.reset(seed,'contact' if right_contact else 'approach',frames,settle=False,
                desk_shift=.115,hand_offsets=dict(left=left_offset,right=offset))
    d=robot.data
    d.qpos[robot.cap_q:robot.cap_q+3] = robot.xyz+[0,0,.1995+pitch*loose_angle]
    d.qpos[robot.cap_q+3:robot.cap_q+7]=[np.cos(loose_angle/2),0,0,np.sin(loose_angle/2)]
    d.joint('turn').qpos[0]=loose_angle
    d.joint('rise').qpos[0]=pitch*loose_angle
    d.ctrl[robot.finger_a[:2]]=d.qpos[robot.finger_q[:2]]=robot.approach_q
    robot.ik = None
    robot.history = deque(maxlen=32)
    robot.next_force = robot.held = robot.max_lift = robot.peak_turn = 0.
    robot.success = False
    mj.mj_forward(robot.model,d)
    for _ in range(250):robot._physics()
    mapping=Mapping(cal,manifest['reference'],robot,False,270)
    fixed=np.stack([robot.wrist_pose(s) for s in SIDES])
    q=np.rad2deg(d.ctrl[robot.finger_a].reshape(2,2))
    states,images=deque(maxlen=7),deque(maxlen=7)
    for i in range(7):
        if i:robot.step_targets(fixed,q)
        wrist,state,hist=mapping.read(robot)
        states.append(state);images.append(view.read())
    initial=robot.task_status()
    assert not initial['left_bottle'] and initial['right_cap']==right_contact and not initial['released'],initial
    return mapping,states,images,wrist,hist


def visibility(robot,view,cropped=False):
    counts={}
    view.renderer.enable_segmentation_rendering()
    try:
        for side in SIDES:
            view.renderer.update_scene(robot.data,camera=side+'_dp_rgb',scene_option=view.option)
            raw=view.renderer.render()
            counts[side]={}
            for obj in ('bottle','cap'):
                ids=np.flatnonzero(robot.model.geom_bodyid==robot.model.body(obj).id)
                mask=(np.isin(raw[:,:,0],ids)&(raw[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))).astype('uint8')
                mapped=cv2.remap(mask,view.uv,None,cv2.INTER_NEAREST)
                if cropped:mapped=mapped[:,37:261]
                counts[side][obj]=int(mapped.sum())
    finally:view.renderer.disable_segmentation_rendering()
    return counts


def workstation_check(robot):
    m,d=robot.model,robot.data
    chassis=[i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith(
        ('maver_x4_asm_maver_x4_base','maver_x4_asm_maver_x4_link_wheel','maver_x4_asm_maver_x4_link_yaw'))]
    def extent(i):
        a=m.geom_aabb[i];R=d.geom_xmat[i].reshape(3,3)
        return d.geom_xpos[i]+R@a[:3]+abs(R)@a[3:]
    t=m.geom('table').id
    edge=d.geom_xpos[t,0]-m.geom_size[t,0]
    gap=float(edge-max(extent(i)[0] for i in chassis))
    monitor=d.geom('monitor').xpos
    assert gap>.06 and abs(monitor[1])<1e-4 and monitor[0]>robot.xyz[0]>edge
    robot_geoms=[i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name.startswith(('maver','left_','right_'))]
    furniture=[t]+[m.geom(f'desk_leg_{i}_{j}').id for i in range(2) for j in range(2)]
    centers=d.geom_xpos[furniture].copy()
    halves=m.geom_size[furniture].copy()
    local=m.geom_aabb[robot_geoms]
    def clearance():
        rotations=d.geom_xmat[robot_geoms].reshape(-1,3,3)
        rc=d.geom_xpos[robot_geoms]+(rotations@local[:,:3,None])[:,:,0]
        rh=(np.abs(rotations)@local[:,3:,None])[:,:,0]
        outside=np.maximum(abs(rc[:,None]-centers)-halves-rh[:,None],0.)
        return float(np.sqrt(np.min(np.sum(outside**2,axis=2))))
    return dict(chassis_to_desk_x_m=gap,desk_front_x_m=float(edge),monitor_xyz=monitor.tolist()),clearance


def main(a):
    root,out=a.root.resolve(),a.output.resolve()
    out.mkdir(exist_ok=True,parents=True)
    cal=json.loads((root/'calibration.json').read_bytes())
    manifest=json.loads((root/'cases.json').read_bytes())
    scene=tabletop_scene(root/'bottle/scenes/bottle_opening.xml',out)
    robot=CapRobot(root.parent/'actuated_grippers_2dof/actuated.xml',scene,cal)
    robot.model.vis.global_.offwidth=max(848,robot.model.vis.global_.offwidth)
    robot.model.vis.global_.offheight=max(640,robot.model.vis.global_.offheight)
    view=WristImages(robot)
    wide=mj.Renderer(robot.model,height=640,width=848)
    camera=mj.MjvCamera()
    camera.lookat[:]=[.34,0,.67];camera.distance=2.30;camera.azimuth=66;camera.elevation=-14
    mapping,states,images,wrist,hist=reset_tabletop(robot,view,cal,manifest,a.seed)
    seen=visibility(robot,view)
    layout,clearance=workstation_check(robot)
    closest=float(clearance());assert closest>0
    # Stop at a positive clearance while executing the policy's actual IK target.
    physics=robot._physics
    def guarded_physics():
        nonlocal closest
        physics()
        if robot.data.time>=guarded_physics.next_check:
            guarded_physics.next_check=robot.data.time
            distance=float(clearance())
            closest=min(closest,distance)
            if distance<=.015:
                raise RuntimeError('Desk proximity stop')
    guarded_physics.next_check=robot.data.time
    robot._physics=guarded_physics
    print('Desk geometry',layout,'initial clearance',closest,flush=True)
    def frame(rgb,seconds,status):
        wide.update_scene(robot.data,camera=camera,scene_option=view.option)
        world=wide.render()
        sides=[cv2.resize(x,(424,320)) for x in rgb]
        panel=cv2.cvtColor(np.hstack([world,np.vstack(sides)]),cv2.COLOR_RGB2BGR)
        for text,x,y in [('Hexfellow | MuJoCo',12,27),('Left wrist',860,27),('Right wrist',860,347)]:
            cv2.putText(panel,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.65,(15,15,15),4,cv2.LINE_AA)
            cv2.putText(panel,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
        panel=cv2.copyMakeBorder(panel,0,48,0,0,cv2.BORDER_CONSTANT,value=(32,29,24))
        line=f'{a.label}  |  DP + Pink IK   {seconds:5.1f} s     Turn {np.rad2deg(status["turn_rad"]):+.1f} deg     Lift {1000*status["lift_m"]:+.1f} mm     '+('Released' if status['released'] else 'Thread engaged')
        cv2.putText(panel,line,(12,672),cv2.FONT_HERSHEY_SIMPLEX,.64,(250,250,250),1,cv2.LINE_AA)
        return panel
    status=robot.task_status()
    initial=frame(images[-1],0,status)
    cv2.imwrite(str(out/'initial.jpg'),initial)
    print('Visible object pixels in policy images',seen,flush=True)
    if min(c[o] for c in seen.values() for o in ('cap','bottle'))<50:raise RuntimeError('Target visibility insufficient')
    if a.preview:
        wide.close();view.close();return
    cmd=['docker','exec','-i','-e','PYTHONPATH='+a.code,'-e','CUDA_VISIBLE_DEVICES='+a.gpu,
         '-e','CUBLAS_WORKSPACE_CONFIG=:4096:8','-w',a.code,'wzz-cap-newton-train','python',
         '/runs/right_first_v1/sim_bridge/policy_worker.py',a.checkpoint]
    movie=out/'rollout.partial.mp4'
    encode=['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
            '-s','1272x688','-r','10','-i','-','-an','-c:v','libx264','-threads','2','-crf','20',
            '-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)]
    rows=[];reason='time_limit';start=robot.data.time
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as worker, subprocess.Popen(encode,stdin=subprocess.PIPE) as encoder:
        try:
            meta=receive(worker.stdout);lags=list(map(int,meta['obs_lags']))
            send(worker.stdin,seed=a.seed);assert receive(worker.stdout)['ready']==1
            encoder.stdin.write(initial.tobytes())
            for tick in range(a.steps):
                send(worker.stdin,state=np.stack([states[-1-k] for k in lags]),rgb=np.stack([images[-1-k] for k in lags]),
                     obs_lags=np.array(lags),tactile_N=hist,right_pose_history=np.array(states)[-4:,11:20].copy())
                chunk=receive(worker.stdout)['pred']
                assert chunk.shape==(16,26) and np.isfinite(chunk).all()
                targets,q=mapping.targets(wrist,chunk[0])
                try:status=robot.step_targets(targets,q)
                except RuntimeError as error:
                    if not (str(error).startswith('UMI IK stopped:') or str(error)=='Desk proximity stop'):raise
                    reason=str(error);status=robot.task_status()
                wrist,state,hist=mapping.read(robot);states.append(state);images.append(view.read())
                closest=min(closest,float(clearance()))
                if closest < 0:raise RuntimeError('Robot intersects desk geometry')
                rows.append((chunk[0].copy(),targets.copy(),wrist.copy(),q.copy(),hist[:,-1].copy(),status['turn_rad'],status['lift_m']))
                encoder.stdin.write(frame(images[-1],robot.data.time-start,status).tobytes())
                if status['success']:reason='opened'
                if robot.data.body('bottle').xpos[2]<robot.xyz[2]-.15:reason='bottle_fell'
                if reason!='time_limit':break
        finally:
            worker.stdin.close();encoder.stdin.close()
        if encoder.wait() or worker.wait():raise RuntimeError('Worker or encoder failed')
    movie.replace(out/'rollout.mp4')
    keys=('action','target_wrist','actual_wrist','target_q','measured_force','turn_rad','lift_m')
    np.savez_compressed(out/'trajectory.npz',**{k:np.array(v) for k,v in zip(keys,zip(*rows))})
    receipt=dict(checkpoint=a.checkpoint,checkpoint_step=int(meta['step']),seed=a.seed,lags=lags,
                 initial_visible_pixels=seen,layout=layout,clearance_method='world AABB lower bound, every physics tick',
                 minimum_robot_desk_clearance_m=closest,
                 duration_s=robot.data.time-start,policy_calls=len(rows),
                 reason=reason,final=status,sha256=hashlib.sha256((out/'rollout.mp4').read_bytes()).hexdigest())
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print(receipt,flush=True);wide.close();view.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('root','output'):parser.add_argument(k,type=Path)
    for k in ('label','checkpoint','code','gpu'):parser.add_argument(k)
    parser.add_argument('--preview',action='store_true');parser.add_argument('--seed',type=int,default=1100)
    parser.add_argument('--steps',type=int,default=900)
    main(parser.parse_args())
