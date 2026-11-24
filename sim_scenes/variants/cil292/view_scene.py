"""Open either interactive scene or play a recorded trajectory in the MuJoCo viewer."""
import argparse,json,time,threading
from collections import deque
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from replay import TASKS,OUT,init,advance
from runtime import Scene,SIDES
from build_models import HAND_SCALE

def main(args):
    if args.record:
        frames=json.loads((OUT/args.record/'motion.json').read_text())['frames']
        track,sc=init(args.record,frames)
    else:sc=Scene(args.task)
    if args.check:
        for _ in range(50):sc.step()
        print(sc.task,sc.m.nbody,'bodies;',sc.m.nu,'actuators;',round(sc.d.time,3),'s');return
    import mujoco.viewer as viewer
    queue=deque();guard=threading.Lock()
    def key(code):
        with guard:queue.append(code)
    with viewer.launch_passive(sc.m,sc.d,key_callback=key) as window:
        window.cam.lookat[:]=[0,0,.06];window.cam.distance=.68;window.cam.azimuth=125;window.cam.elevation=-36
        side=0;angles=np.zeros((2,2));index=0;pause=False;last=time.perf_counter()
        while window.is_running():
            with guard:keys=list(queue);queue.clear()
            for code in keys:
                if code==32:pause=not pause;continue
                char=chr(code).upper() if 0<=code<256 else ''
                if char=='R':
                    if args.record:
                        sc.reset()
                        for i,pos in track.digits.items():sc.pose(f'digit{i}',pos,np.eye(3))
                        for s,(p,C,q) in zip(SIDES,track.sample(frames[0])):sc.command(s,p,C,q,snap=True)
                        mujoco.mj_forward(sc.m,sc.d);index=0
                    else:sc.reset();angles[:]=0
                    pause=False;continue
                if args.record:continue
                if char in ('1','2'):side=int(char)-1;continue
                s=SIDES[side];mc=sc.m.body(s+'_target').mocapid[0]
                p=sc.d.mocap_pos[mc].copy();C=Rotation.from_quat(np.roll(sc.d.mocap_quat[mc],-1)).as_matrix()
                move={'A':[-1,0,0],'D':[1,0,0],'W':[0,1,0],'S':[0,-1,0],'E':[0,0,1],'Q':[0,0,-1]}
                if char in move:p+=np.array(move[char])*.004
                if char in ('Z','X','C','V','B','N'):
                    axis,sgn={'Z':('z',1),'X':('z',-1),'C':('y',1),'V':('y',-1),'B':('x',1),'N':('x',-1)}[char]
                    off=np.array([-.012,.001,.098])*HAND_SCALE[sc.task][s]
                    new=Rotation.from_euler(axis,5*sgn,degrees=True).as_matrix()@C;p+=(C-new)@off;C=new
                for j,(inc,dec) in enumerate([('J','K'),('U','I')]):
                    if char==inc:angles[side,j]+=.04
                    if char==dec:angles[side,j]-=.04
                if char in ('F','G'):angles[side]+=np.array([.04,-.04])*(1 if char=='F' else -1)
                angles[side]=np.clip(angles[side],-.88,.88);sc.command(s,p,C,angles[side])
            if not pause:
                if args.record:
                    if index+1<len(frames):
                        a,b=frames[index:index+2];dt=(b['t']-a['t'])*1e-9
                        advance(sc,track.sample(a),track.sample(b),dt);index+=1
                    else:pause=True
                else:
                    for _ in range(5):sc.step()
            window.sync();period=.1 if args.record and not pause else .01
            time.sleep(max(0,last+period-time.perf_counter()));last=time.perf_counter()

if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group()
    g.add_argument('--task',choices=['pick_and_place','bottle_opening'],default='pick_and_place')
    g.add_argument('--record',choices=TASKS);p.add_argument('--check',action='store_true')
    main(p.parse_args())

