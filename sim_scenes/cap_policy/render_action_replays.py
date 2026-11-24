"""Reintegrate saved commands, verify the realized state, then publish three-view H.264 replays."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import cv2
import numpy as np
from robot_cap import CapRobot
from cap_vision import WristImages
from rollout import prepare_case

def one(robot,view,root,manifest,cal,name,case,source):
    state=json.loads(source.read_bytes())
    destination=root/'verified-replays'/name
    destination.mkdir(exist_ok=True,parents=True)
    report=destination/(source.stem+'.json')
    if report.is_file() and (destination/(source.stem+'.mp4')).is_file():return
    _,_,_,_,_,_,_=prepare_case(robot,view,cal,manifest,case,tuple(state['obs_lags']),registered_yaw=state['registered_yaw_deg'])
    with np.load(source.with_suffix('.npz')) as z:
        target=np.array(z['wrist_target']);q=np.array(z['target_robot_q'])
        wrists=np.array(z['reached_wrist']);joints=np.array(z['actual_robot_q'])
        turns=np.array(z['turn_rad']);heights=np.array(z['lift_m'])
    draft=destination/(source.stem+'.partial.mp4')
    cmd=['ffmpeg','-loglevel','error','-nostdin','-y','-f','rawvideo','-pix_fmt','bgr24','-s','894x276','-r','10','-i','-',
         '-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(draft)]
    error=np.zeros(4)
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        try:
            for i,(w,angle) in enumerate(zip(target,q)):
                try:status=robot.step_targets(w,angle)
                except RuntimeError as err:
                    if i!=len(target)-1 or state['reason']!='controller_stop' or str(err)!=state['controller_fault']:raise
                    status=robot.task_status()
                actual=np.stack([robot.wrist_pose(s) for s in ('left','right')])
                error=np.maximum(error,[np.max(abs(actual-wrists[i])),np.max(abs(robot.joint_angles_deg()-joints[i])),
                    abs(status['turn_rad']-turns[i]),abs(status['lift_m']-heights[i])])
                if np.any(error>[1e-6,1e-4,1e-6,1e-7]):raise RuntimeError(f'{name} {source.stem} step {i} diverged: {error}')
                rgb=view.read();view.renderer.update_scene(robot.data,camera='overview',scene_option=view.option)
                panel=cv2.cvtColor(np.hstack([view.renderer.render(),*rgb]),cv2.COLOR_RGB2BGR)
                panel=cv2.copyMakeBorder(panel,24,28,0,0,cv2.BORDER_CONSTANT,value=(42,33,26))
                for j,title in enumerate((name+'   robot','Left wrist','Right wrist')):
                    cv2.putText(panel,title,(j*298+6,16),cv2.FONT_HERSHEY_SIMPLEX,.44,(244,244,242),1,cv2.LINE_AA)
                label=f"{case['tier']}    {(i+1)/10:.1f} s    Turn {np.rad2deg(status['turn_rad']):.1f} deg    Lift {1000*status['lift_m']:.1f} mm    Thread {'released' if status['released'] else 'engaged'}"
                cv2.putText(panel,label,(6,267),cv2.FONT_HERSHEY_SIMPLEX,.48,(244,244,242),1,cv2.LINE_AA)
                encoder.stdin.write(panel.tobytes())
        finally:encoder.stdin.close()
        if encoder.wait():raise RuntimeError('H.264 replay encoding failed')
    assert abs(status['turn_rad']-state['final']['turn_rad'])<1e-6 and status['success']==state['final']['success']
    draft.replace(destination/(source.stem+'.mp4'))
    report.write_text(json.dumps(dict(policy=name,**case,steps=len(q),outcome=state['reason'],
        max_wrist_transform_abs_error=error[0],max_joint_error_deg=error[1],
        max_turn_error_rad=error[2],max_lift_error_m=error[3]),indent=2)+'\n')
    print(name,source.stem,len(q),error.tolist(),flush=True)

def main(a):
    root=a.root.resolve();cal=json.loads((root/'calibration.json').read_bytes());manifest=json.loads((root/'cases.json').read_bytes())
    robot=CapRobot(root.parent/'actuated_grippers_2dof/actuated.xml',root/'bottle/scenes/bottle_opening.xml',cal)
    view=WristImages(robot)
    queue=[(name,case) for name in a.policies for case in manifest['cases'] if case['seed']==1100]
    try:
        while queue:
            for name,case in list(queue):
                src=root/'results'/name/f"{case['tier']}-{case['seed']}.json"
                if src.is_file():
                    one(robot,view,root,manifest,cal,name,case,src);queue.remove((name,case));break
            else:time.sleep(15)
    finally:view.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('policies',nargs='+')
    main(p.parse_args())
