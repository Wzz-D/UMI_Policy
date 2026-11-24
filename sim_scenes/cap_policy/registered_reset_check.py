"""Check whether the robot can reach the two recorded contact orientations together."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from robot_cap import CapRobot,SIDES

def main(a):
    cal=json.loads(a.calibration.read_bytes());cases=json.loads(a.cases.read_bytes())
    model=CapRobot(a.robot,a.scene,cal)
    reference=np.array(cases['reference'])
    mount=model.mount_from_tracker
    rotations=(reference@np.linalg.inv(mount))[:,:3,:3]
    trials=[]
    for yaw in range(0,360,a.increment):
        world=Rotation.from_euler('z',yaw,degrees=True).as_matrix()
        target={s:world.T@R for s,R in zip(SIDES,rotations)}
        result=dict(yaw_deg=yaw)
        try:
            status=model.reset(1100,'contact',frames=target)
        except RuntimeError as error:
            if 'reset IK residual' not in str(error):raise
            result.update(reachable=False,reason=str(error))
        else:
            poses=np.stack([model.wrist_pose(s) for s in SIDES])@mount
            residual=world@(poses[1,:3,3]-poses[0,:3,3])-(reference[1,:3,3]-reference[0,:3,3])
            dR=(world@poses[:,:3,:3])@reference[:,:3,:3].transpose(0,2,1)
            result.update(reachable=True,pose_error_deg=np.rad2deg(Rotation.from_matrix(dR).magnitude()).tolist(),
                relative_center_error_mm=float(np.linalg.norm(residual)*1000),force_N=model.normal_forces().tolist(),**status)
        trials.append(result)
        print(yaw,result['reachable'],flush=True)
        a.output.write_text(json.dumps(trials,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('robot','scene','calibration','cases','output'):p.add_argument(k,type=Path)
    p.add_argument('--increment',type=int,default=30)
    main(p.parse_args())
