"""Record a cap-closing checkpoint and its actual visual encoder inputs in MuJoCo."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import cv2
import mujoco as mj
import numpy as np

from cap_vision import WristImages
from film_policy import reset_tabletop, tabletop_scene, visibility, workstation_check
from policy_io import receive, send
from robot_cap import CapRobot


def label(panel, message, x, y, size=.55):
    cv2.putText(panel, message, (x,y), cv2.FONT_HERSHEY_SIMPLEX, size,
                (238,241,242), 1, cv2.LINE_AA)


def panel_for(world, tiles, tick, status, start_angle):
    panel=np.full((570,1120,3),26,np.uint8)
    panel[32:512,:648]=world
    for row,y in enumerate([32,284]):
        for col,x in enumerate([656,888]):
            panel[y:y+224,x:x+224]=tiles[row,col]
            label(panel, ['Left','Right'][col]+['   t - 0.1 s','   current'][row],x,y-8)
    label(panel,'Hexfellow   /   MuJoCo',12,24)
    remaining=np.rad2deg(status['turn_rad'])
    label(panel, f'Cap closing   |   DP + Pink IK   |   {tick/10:.1f} s   |   thread angle {remaining:.1f} deg   |   net tightening {start_angle-remaining:+.1f} deg',12,536)
    label(panel,'Wrist panels show the four encoder inputs for this decision at their native 224 x 224 resolution.',12,559,.46)
    return panel


def run(a):
    root,out=a.root.resolve(),a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    cal=json.loads((root/'calibration.json').read_bytes())
    manifest=json.loads((root/'cases.json').read_bytes())
    scene=tabletop_scene((a.scene or root/'bottle/scenes/bottle_opening.xml').resolve(),out)
    robot=CapRobot((a.robot_model or root.parent/'actuated_grippers_2dof/actuated.xml').resolve(),scene,cal)
    camera=mj.MjvCamera()
    camera.lookat[:]=[.34,0,.67]
    camera.distance=2.30
    camera.azimuth=66
    camera.elevation=-14
    command=['docker','exec','-i','-e','PYTHONPATH='+a.code,'-e','CUDA_VISIBLE_DEVICES='+a.gpu,
             '-e','CUBLAS_WORKSPACE_CONFIG=:4096:8','-w',a.code,a.container,'python',
             a.worker,a.checkpoint,'--task','cap_close_newton','--capture-vision']
    movie=out/'rollout.partial.mp4'
    encode=['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1120x570',
            '-r','10','-i','-','-an','-c:v','libx264','-threads','2','-crf','15','-preset','fast','-pix_fmt',
            'yuv420p','-movflags','+faststart',str(movie)]
    with ExitStack() as stack:
        view=WristImages(robot,render_scale=4)
        stack.callback(view.close)
        wide=mj.Renderer(robot.model,height=480,width=648)
        stack.callback(wide.close)
        # Lift the free left wrist for a sight line over the right fingers on the cap.
        left_offset=(-.035,0.,.12) if a.contact else (-.065,.045,.035)
        mapping,states,images,wrist,hist=reset_tabletop(
            robot,view,cal,manifest,a.seed,np.pi,a.contact,left_offset)
        seen=visibility(robot,view,cropped=True)
        layout,clearance=workstation_check(robot)
        initial=robot.task_status()
        start_angle=float(np.rad2deg(initial['turn_rad']))
        print('Initial',initial,'visible crop pixels',seen,flush=True)
        if min(n for side in seen.values() for n in side.values())<50 or abs(start_angle-180)>10:
            raise ValueError('Initial thread travel or encoder-view visibility failed')
        minimum=clearance()
        physics=robot._physics
        seated=0.
        touched=False
        closed=False
        def guarded():
            nonlocal minimum,seated,touched,closed
            physics()
            minimum=min(minimum,clearance())
            s=robot.task_status()
            touched |= s['right_cap']
            near=(abs(np.rad2deg(s['turn_rad']))<=5 and abs(s['lift_m'])<=.0005 and
                  s['bottle_tilt_deg']<15 and not s['released'] and touched)
            seated=seated+robot.model.opt.timestep if near else 0.
            closed |= seated>=.5
            if minimum<=.015:raise RuntimeError('Desk proximity stop')
        robot._physics=guarded
        worker=stack.enter_context(subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE))
        stack.callback(worker.stdin.close)
        meta=receive(worker.stdout)
        if meta is None or str(meta['task'])!='cap_close_newton' or list(meta['obs_lags'])!=[1,0]:
            raise ValueError(f'Unexpected policy metadata {meta}')
        send(worker.stdin,seed=a.seed)
        assert receive(worker.stdout)['ready']==1
        encoder=stack.enter_context(subprocess.Popen(encode,stdin=subprocess.PIPE))
        stack.callback(encoder.stdin.close)
        archive=stack.enter_context(ZipFile(out/'encoder_inputs.zip','w'))
        rows=defaultdict(list)
        reason='time_limit'
        status=initial
        start=robot.data.time
        for tick in range(a.steps):
            raw=np.stack([images[-2],images[-1]])
            send(worker.stdin,state=np.stack([states[-2],states[-1]]),rgb=raw,obs_lags=np.array([1,0]),
                 tactile_N=hist,right_pose_history=np.array(states)[-4:,11:20].copy())
            reply=receive(worker.stdout)
            if reply is None:raise RuntimeError('Inference worker exited')
            tiles,chunk=reply['vision_rgb'],reply['pred']
            if not np.array_equal(tiles,raw[:,:,:,37:261]):raise ValueError('Encoder pixels differ from expected crop')
            assert chunk.shape==(16,26) and np.isfinite(chunk).all()
            mosaic=np.vstack([np.hstack(row) for row in tiles])
            ok,png=cv2.imencode('.png',cv2.cvtColor(mosaic,cv2.COLOR_RGB2BGR))
            if not ok:raise RuntimeError('PNG capture failed')
            archive.writestr(f'{tick:04}.png',png.tobytes())
            wide.update_scene(robot.data,camera=camera,scene_option=view.option)
            panel=panel_for(wide.render(),tiles,tick,status,start_angle)
            encoder.stdin.write(panel.tobytes())
            if tick==0:
                cv2.imwrite(str(out/'initial.png'),cv2.cvtColor(panel,cv2.COLOR_RGB2BGR))
                (out/'encoder_first.png').write_bytes(png.tobytes())
            targets,q=mapping.targets(wrist,chunk[0])
            try:status=robot.step_targets(targets,q)
            except RuntimeError as error:
                if str(error)!='Desk proximity stop' and not str(error).startswith('UMI IK stopped:'):raise
                reason=str(error)
                status=robot.task_status()
            wrist,state,hist=mapping.read(robot)
            record=dict(action=chunk[0],ik_targets=targets,reached_wrist=wrist,target_deg=q,
                        measured_N=hist[:,-1],time=robot.data.time-start,turn_rad=status['turn_rad'],
                        lift_m=status['lift_m'],right_contact=status['right_cap'],left_contact=status['left_bottle'])
            for key,value in record.items():rows[key].append(value)
            if closed:reason='geometrically_seated'
            elif status['released']:reason='unthreaded'
            elif robot.data.body('bottle').xpos[2]<robot.xyz[2]-.15:reason='bottle_fell'
            if reason!='time_limit' or tick+1==a.steps:break
            states.append(state)
            images.append(view.read())
            if tick%50==0:print('Decision',tick+1,'remaining angle',np.rad2deg(status['turn_rad']),flush=True)
        encoder.stdin.close()
        worker.stdin.close()
        if encoder.wait() or worker.wait():raise RuntimeError('Worker or encoder failed')
    movie.replace(out/'rollout.mp4')
    np.savez_compressed(out/'trajectory.npz',**rows)
    angles=np.rad2deg(rows['turn_rad'])
    receipt=dict(task=str(meta['task']),checkpoint=a.checkpoint,step=int(meta['step']),seed=a.seed,
                 start='right_contact' if a.contact else 'approach',simulation_s=float(robot.data.time-start),
                 policy_calls=len(angles),initial_angle_deg=start_angle,final_angle_deg=float(angles[-1]),
                 net_tightening_deg=float(start_angle-angles[-1]),max_tightening_deg=float(max(0.,start_angle-angles.min())),
                 right_touched_cap=bool(touched),seated=bool(closed),stop_reason=reason,layout=layout,
                 minimum_clearance_m=float(minimum),visible_pixels=seen,initial=initial,
                 final={k:v for k,v in status.items() if k!='success'},
                 vision='1192x896 perspective source; 298x224 fisheye RGB; 224x224 center crop; all four encoder tiles byte-verified at every call',
                 observation_lags_s=[-.1,0.],movie_sha256=hashlib.sha256((out/'rollout.mp4').read_bytes()).hexdigest())
    receipt['initial'].pop('success',None)
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','output'):p.add_argument(k,type=Path)
    p.add_argument('--gpu',required=True)
    p.add_argument('--container',default='wzz-cap-newton-train')
    p.add_argument('--scene',type=Path)
    p.add_argument('--robot-model',type=Path)
    p.add_argument('--code',default='/runs/history_sweep_v1/code')
    p.add_argument('--worker',default='/runs/close_policy_film/policy_worker.py')
    p.add_argument('--checkpoint',default='/runs/close-core/step-20000.pt')
    p.add_argument('--seed',type=int,default=1100)
    p.add_argument('--steps',type=int,default=300)
    p.add_argument('--contact',action='store_true')
    run(p.parse_args())
