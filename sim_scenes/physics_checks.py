"""Reproducible positive and negative contact tests, independent of demonstration replay."""
import json,math
import mujoco,numpy as np
from scipy.spatial.transform import Rotation
from runtime import Scene,RELEASE_RAD
from build_models import BASE,HAND_SCALE

DOWN=np.diag([1.,-1.,-1.])
def grip(scene,side,center,R,close,snap=False):
    # angle changes the tip's axial setback on the exact symmetric test grip.
    center=np.asarray(center)
    local=np.array([-.012,.001,.035+.063*np.cos(close)])
    scene.command(side,center-R@(local*HAND_SCALE[scene.task][side]),R,[close,-close],snap)

def run_n(scene,n,callback):
    for k in range(n):callback((k+1)/n);scene.step()

def digit(miss=False,sc=None):
    sc=sc or Scene('pick_and_place');d=sc.d;target='digit0'
    # Place the numeral upright; the receiver can clamp its opposite face.
    p=np.array([.20,-.23,.019]);sc.pose(target,p,np.array([[0.,0,-1],[0,1,0],[1,0,0]]))
    donor=np.diag([1.,-1.,-1.])
    receiver=np.diag([-1.,1.,-1.])
    a=p+[.065 if miss else 0,-0.018,0];b=p+[0,.018,.080]
    grip(sc,'left',a+[0,0,.06],donor,-.25,True)
    grip(sc,'right',b+[0,.09,.045],receiver,-.26,True);mujoco.mj_forward(sc.m,d)
    run_n(sc,240,lambda u:grip(sc,'left',a+[0,0,.06*(1-u)],donor,-.25))
    run_n(sc,200,lambda u:grip(sc,'left',a,donor,-.25+.46*u))
    run_n(sc,330,lambda u:grip(sc,'left',a+[0,0,.080*u],donor,0.21))
    obj=d.body(target);xyz=obj.xpos.copy();contacts=sc.contacts(target)
    out=dict(lift_m=float(xyz[2]-p[2]),lift_contacts=contacts)
    if miss:return out
    def aim():
        C=obj.xmat.reshape(3,3).copy()
        return obj.xpos+C@np.array([0,0.018,0]),C@np.array([[0.,0,-1],[0,1,0],[1,0,0]]).T@receiver
    B,R=aim()
    run_n(sc,200,lambda u:grip(sc,'right',B+[0,.08*(1-u),.06],R,-.26))
    run_n(sc,210,lambda u:grip(sc,'right',B+[0,0,.06*(1-u)],R,-.26))
    run_n(sc,210,lambda u:grip(sc,'right',B,R,-.26+.55*u))
    out['both_before_release']=sc.contacts(target)
    run_n(sc,190,lambda u:grip(sc,'left',a+[0,0,.080],donor,0.21-.56*u))
    run_n(sc,180,lambda u:grip(sc,'left',a+[0,-.08*u,.080],donor,-.26))
    run_n(sc,320,lambda u:grip(sc,'right',B+[.07*u,.09*u,0],R,.29))
    out.update(transfer_m=float(obj.xpos[0]-xyz[0]),receiver_contacts=sc.contacts(target),transfer_height_m=float(obj.xpos[2]))
    run_n(sc,150,lambda u:grip(sc,'right',B+[.07,.09,0],R,.29-.49*u))
    run_n(sc,280,lambda u:None);out['resting_height_m']=float(obj.xpos[2])
    return out


def board(sc=None):
    sc=sc or Scene('pick_and_place');d=sc.d;center=np.array([.588,.0,.0043]);sc.pose('board',center,np.eye(3))
    # Clamp the exposed upper/lower faces of the overhanging edge.
    R=np.array([[0.,0,-1],[0.,-1,0],[-1.,0,0]])
    anchor=center+[.098,0,0]
    grip(sc,'right',anchor,R,-.33,True);mujoco.mj_forward(sc.m,d)
    run_n(sc,200,lambda t:grip(sc,'right',anchor,R,-.33+.72*t))
    def move(t):
        tilt=Rotation.from_euler('y',-78*t,degrees=True).as_matrix()
        # Prescribe the wrist target; the board is driven only by pad contact.
        grip(sc,'right',center+[0,0,.145*t]+tilt@(anchor-center),tilt@R,.39)
    run_n(sc,650,move)
    normal=d.body('board').xmat.reshape(3,3)[:,2]
    return dict(board_tilt_deg=float(np.degrees(np.arccos(np.clip(normal[2],-1,1)))),height_m=float(d.body('board').xpos[2]),contacts=sc.contacts('board'))

def cap(mode):
    sc=Scene('bottle_opening');d,m=sc.d,sc.m
    b=m.body('bottle').id;c=m.body('cap').id;start=d.body('bottle').xpos.copy();first=None;rise=None
    # Switch on the bench fixture only for this isolated component test.
    d.eq_active[m.equality('test_fixture').id]=1
    def load(t):
        nonlocal first,rise
        d.xfrc_applied[:]=0
        engaged=bool(d.eq_active[m.equality('cap_engaged').id])
        if mode=='pull':d.xfrc_applied[c,2]=.26
        else:
            cv=np.zeros(6);mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,c,cv,0)
            if engaged:
                direction=1 if mode=='unscrew' else -1
                torque=np.clip(direction*.0007+.00014*(direction*5.5-cv[2]),-.0016,.0016)
                d.xfrc_applied[c,5]=torque
            elif first is None:first=d.time;rise=float(d.joint('rise').qpos[0])
            if first is not None and d.time-first<.14:d.xfrc_applied[c,2]=.065
    maxsep=0
    for k in range(1900):
        load(k);sc.step()
        if abs(d.time-(k+1)*m.opt.timestep)>.0001 or not np.isfinite(d.qpos).all():raise RuntimeError(f'Unstable bench test: {mode}')
        maxsep=max(maxsep,float(np.linalg.norm(d.body('cap').xpos-d.body('thread_guide').xpos)))
    return dict(released=not bool(d.eq_active[m.equality('cap_engaged').id]),release_time_s=first,
                rise_at_release_m=rise,max_separation_from_guide_m=maxsep,turn_rad=float(d.joint('turn').qpos[0]))

def two_hand(sc=None):
    sc=sc or Scene('bottle_opening');d,m=sc.d,sc.m
    body=np.array([0,0,.081]);cap=np.array([0,0,.208])
    side_on=Rotation.from_euler('x',-65,degrees=True).as_matrix()@DOWN
    grip(sc,'left',body,side_on,-.48,True);grip(sc,'right',cap,DOWN,-.34,True)
    mujoco.mj_forward(m,d)
    run_n(sc,320,lambda t:(grip(sc,'left',body,side_on,-.48+.37*t),grip(sc,'right',cap,DOWN,-.34+.49*t)))
    run_n(sc,200,lambda u:None)
    bottle_contacts=sc.contacts('bottle');cap_contacts=sc.contacts('cap')
    peak=0.
    for k in range(3300):
        angle=k*.0035
        R=Rotation.from_euler('z',angle).as_matrix()@DOWN
        grip(sc,'right',cap+[0,0,min(angle,math.tau*1.25)*.000477465],R,.15)
        sc.step();peak=max(peak,float(d.joint('turn').qpos[0]))
    released=not bool(d.eq_active[m.equality('cap_engaged').id])
    start=d.body('cap').xpos[2]
    run_n(sc,350,lambda u:grip(sc,'right',cap+[0,0,.004+.055*u],R,.15))
    return dict(body_grasp=bottle_contacts,cap_grasp=cap_contacts,max_turn_rad=peak,
                released=released,cap_lift_m=float(d.body('cap').xpos[2]-start),final_cap_contacts=sc.contacts('cap'))



if __name__=='__main__':
    results={'digit_handoff':digit(),'missed_grasp':digit(True),'board_tilt':board(),
             'two_gripper_unscrew':two_hand(),'correct_turn':cap('unscrew'),'wrong_turn':cap('tighten'),'axial_pull':cap('pull')}
    a=results['digit_handoff'];b=results['board_tilt'];u=results['correct_turn']
    results['checks']={'digit_lift':a['lift_m']>.04 and 'left' in a['lift_contacts'],
        'unassisted_handoff':a['transfer_height_m']>.04 and a['transfer_m']>.035 and a['receiver_contacts']==['right'],
        'release_to_table':0<a['resting_height_m']<.015,'miss_stays_down':results['missed_grasp']['lift_m']<.01,
        'board_tilt':b['board_tilt_deg']>55 and b['height_m']>.04 and 'right' in b['contacts'],
        'unscrew_detaches':u['released'] and u['max_separation_from_guide_m']>.012,
        'axial_pull_retained':not results['axial_pull']['released'],'wrong_turn_retained':not results['wrong_turn']['released']}
    two=results['two_gripper_unscrew']
    results['checks']['two_gripper_unscrew']=two['released'] and two['cap_lift_m']>.04 and two['final_cap_contacts']==['right']
    path=BASE/'results'/'physics_checks.json';path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
    if not all(results['checks'].values()):raise SystemExit(1)

