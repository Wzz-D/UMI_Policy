"""Measure force retention when the same simulated grasp receives two hold commands."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from robot_cap import CapRobot,SIDES
from rollout import prepare_case

class NoImages:
    def read(self):return None

def main(root):
    cal=json.loads((root/'calibration.json').read_bytes());manifest=json.loads((root/'cases.json').read_bytes())
    robot=CapRobot(root.parent/'actuated_grippers_2dof/actuated.xml',root/'bottle/scenes/bottle_opening.xml',cal)
    out=[];seeds=(1100,1101,1102,1103)
    for case in [c for c in manifest['cases'] if c['tier']=='contact' and c['seed'] in seeds]:
        for mode in ('maintain_servo_preload','hold_measured_angle'):
            _,initial,mp,states,_,wrist,hist=prepare_case(robot,NoImages(),cal,manifest,case,(1,0),registered_yaw=270)
            preload=np.rad2deg(robot.data.ctrl[robot.finger_a]).reshape(2,2)
            actual=robot.joint_angles_deg()
            offsets=(preload-actual).ravel()
            def row(t,status,forces):
                return dict(seed=case['seed'],command=mode,time_s=t,left_contact=status['left_bottle'],right_contact=status['right_cap'],
                    L0_N=forces[0],L1_N=forces[1],R0_N=forces[2],R1_N=forces[3],preload_minus_angle_L1_deg=offsets[0],
                    preload_minus_angle_L2_deg=offsets[1],preload_minus_angle_R1_deg=offsets[2],preload_minus_angle_R2_deg=offsets[3])
            out.append(row(0,initial,hist[:,-1]))
            for step in range(1,21):
                q=preload if mode=='maintain_servo_preload' else robot.joint_angles_deg()
                status=robot.step_targets(wrist,q)
                actual_force=mp.read(robot)[2][:,-1]
                out.append(row(step/10,status,actual_force))
    with (root/'grasp_hold_force.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    for mode in ('maintain_servo_preload','hold_measured_angle'):
        for t in (0,.1,.4,1.,2.):
            rows=[r for r in out if r['command']==mode and r['time_s']==t]
            print(mode,t,np.round([np.mean([r[c] for r in rows]) for c in ('L0_N','L1_N','R0_N','R1_N')],3))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);main(p.parse_args().root)
