"""Replay source-timed wrist and finger commands and render independent physical outcomes."""
import argparse,json,math
from pathlib import Path
import cv2,imageio_ffmpeg,mujoco,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from camera_fit import ROOT,SIDES,rays,project,load_frames,read_image
from registration import Track
from runtime import Scene

OUT=ROOT/'results'
SELECTED={'008':[12,42,74,110],'009':[12,66,115,163],'010':[9,39,63,85],
          '002':[5,22,42,62,82,102,122,142,162,182,202,209,221]}
TASKS=['pick_and_place_008','pick_and_place_009','pick_and_place_010','bottle_opening_002']

def init(record,frames):
    track=Track(record,frames);scene=Scene(track.task)
    for i,pos in track.digits.items():
        scene.pose(f'digit{i}',pos,np.eye(3))
    first=track.sample(frames[0])
    for s,(p,R,q) in zip(SIDES,first):scene.command(s,p,R,q,snap=True)
    mujoco.mj_forward(scene.m,scene.d)
    # The RGB registration can put a pad millimetres inside a rigid surface.
    # Find the smallest initial translation that removes overlap before integration.
    from scipy.optimize import minimize
    m,d=scene.m,scene.d
    for j,(s,(p,R,q)) in enumerate(zip(SIDES,first)):
        pads={i for i in range(m.ngeom) if m.geom(i).name.startswith(s+'_') and m.geom_contype[i]}
        pairs={tuple(sorted(c.geom)) for c in d.contact if len(pads.intersection(c.geom))==1 and c.dist<-.00025}
        correction=np.zeros(3)
        def constraints(v):
            scene.command(s,p+v,R,q,snap=True);mujoco.mj_forward(m,d)
            return [mujoco.mj_geomDistance(m,d,int(a),int(b),.04,None)+.00025 for a,b in sorted(pairs)]
        for _ in range(4):
            if not pairs:break
            sol=minimize(lambda v:np.dot(v,v),correction,method='SLSQP',bounds=[(-.018,.018)]*3,
                constraints=[{'type':'ineq','fun':constraints}],options={'ftol':1e-12,'maxiter':75})
            correction=sol.x;constraints(correction)
            extra={tuple(sorted(c.geom)) for c in d.contact if len(pads.intersection(c.geom))==1 and c.dist<-.00035}
            if extra<=pairs:break
            pairs.update(extra)
        pos,rot,G=track.regs[j];track.regs[j]=(pos+correction,rot,G)
        scene.command(s,p+correction,R,q,snap=True)
    mujoco.mj_forward(m,d)
    track.initial_offsets=[(v[0]-f[0]).tolist() for v,f in zip(track.regs,first)]
    track.initial_penetration=float(max([0]+[-c.dist for c in d.contact]))
    return track,scene

def advance(scene,before,after,dt):
    count=round(dt/scene.m.opt.timestep)
    if count<=0 or abs(count*scene.m.opt.timestep-dt)>.0005:raise ValueError(f'invalid source interval {dt}')
    intervals=[]
    for (p0,R0,q0),(p1,R1,q1) in zip(before,after):
        r=Rotation.from_matrix(R0.T@R1).as_rotvec()
        intervals.append((p0,p1-p0,R0,r,q0,q1-q0))
    ws=np.arange(1,count+1)/count
    rotations=[R@Rotation.from_rotvec(ws[:,None]*r).as_matrix() for _,_,R,r,_,_ in intervals]
    for k,v in enumerate(ws):
        for j,(p,dp,_,__,q,dq) in enumerate(intervals):scene.command(SIDES[j],p+v*dp,rotations[j][k],q+v*dq)
        scene.step()

def remap(cal,h=360,w=480):
    y,x=np.indices((h,w));r=rays(np.stack((x,y),-1),cal['lens'])
    ff=540/(2*np.tan(np.deg2rad(140)/2));uv=r[...,:2]/np.maximum(r[...,2:3],1e-8)*ff+[(720-1)/2,(540-1)/2]
    uv[r[...,2]<.001]=-1
    return np.float32(uv)

def write_video(path,size):
    writer=imageio_ffmpeg.write_frames(str(path),size,fps=10,codec='libx264',pix_fmt_out='yuv420p',
        output_params=['-crf','20','-preset','veryfast','-threads','2'],macro_block_size=1)
    writer.send(None);return writer

def label(im,s):
    im=im.copy()
    cv2.rectangle(im,(0,0),(min(im.shape[1],len(s)*9+8),22),(26,28,32),-1)
    cv2.putText(im,s,(4,15),cv2.FONT_HERSHEY_SIMPLEX,.44,(245,245,245),1,cv2.LINE_AA)
    return im

def run(record,cap):
    folder=cap/record;frames=load_frames(folder);track,scene=init(record,frames)
    dst=OUT/record;dst.mkdir(parents=True,exist_ok=True);maskdir=dst/'samples';maskdir.mkdir(exist_ok=True)
    motion=dict(record=record,role='replay',frames=frames,release_sha256=json.loads((folder/'frames.json').read_text())['release_sha256'])
    (dst/'motion.json').write_text(json.dumps(motion,separators=(',',':')))
    maps=[remap(c) for c in track.cals]
    d,m=scene.d,scene.m
    writer=write_video(dst/'comparison.mp4',(960,720));obs=track.sample(frames[0]);trace=[]
    target={'008':'digit3','009':'digit5','010':'board','002':'cap'}[record[-3:]]
    with mujoco.Renderer(m,height=540,width=720) as renderer:
        for j,f in enumerate(frames):
            if j:
                new=track.sample(f);advance(scene,obs,new,(f['t']-frames[j-1]['t'])*1e-9);obs=new
            item={'i':f['i'],'t':f['t'],'object_xyz':d.body(target).xpos.tolist(),
                  'object_wxyz':d.body(target).xquat.tolist(),'contact':scene.contacts(target)}
            if track.task=='bottle_opening':
                item.update(bottle_xyz=d.body('bottle').xpos.tolist(),turn_rad=float(d.joint('turn').qpos[0]),
                    engaged=bool(d.eq_active[m.equality('cap_engaged').id]))
            trace.append(item)
            top=[];bottom=[]
            for h,s in enumerate(SIDES):
                real=read_image(folder,f,s);sim=scene.render(renderer,s+'_rgb')
                sim=cv2.remap(sim,maps[h],None,cv2.INTER_LINEAR)
                if j in SELECTED[record[-3:]]:
                    ids=scene.render(renderer,s+'_rgb',seg=True)
                    ids=np.where(ids[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM),ids[:,:,0]+1,0).astype('uint16')
                    ids=cv2.remap(ids,maps[h],None,cv2.INTER_NEAREST)
                    key=f'{j:03}_{s}'
                    cam=d.camera(s+'_rgb');C=cam.xmat.reshape(3,3)@np.diag([1,-1,-1]);p=cam.xpos
                    if track.task=='pick_and_place':
                        points={f'digit{i}':d.body(f'digit{i}').xpos for i in range(10)}
                    else:
                        b=d.body('bottle');R=b.xmat.reshape(3,3);v=(p-b.xpos)@R;unit=v[:2]/max(np.linalg.norm(v[:2]),1e-9)
                        points={'label':b.xpos+R@np.r_[unit*.0322,.071],
                                'cap':d.body('cap').xpos+d.body('cap').xmat.reshape(3,3)[:,2]*.0067}
                    uv={n:project((v-p)@C,track.cals[h]['lens']).tolist() if ((v-p)@C)[2]>.001 else None for n,v in points.items()}
                    (maskdir/(key+'_keypoints.json')).write_text(json.dumps(uv))
                    Image.fromarray(ids).save(maskdir/(key+'_id.png'))
                    Image.fromarray(real).save(maskdir/(key+'_real.jpg'),quality=92)
                    Image.fromarray(sim).save(maskdir/(key+'_sim.jpg'),quality=92)
                t=(f['t']-frames[0]['t'])*1e-9
                top.append(label(real,f'{record}  {s} RGB   +{t:.1f}s'));bottom.append(label(sim,f'{s} MuJoCo'))
            writer.send(np.ascontiguousarray(np.vstack((np.hstack(top),np.hstack(bottom)))))
            if not np.isfinite(d.qpos).all() or (j and abs(d.time-t)>.005):raise RuntimeError('Simulation diverged')
        overview=scene.render(renderer)
        Image.fromarray(overview).save(dst/'last_overview.jpg')
    writer.close()
    (dst/'physics.json').write_text(json.dumps(dict(first_pair_registration_rms_px=track.fit_px,
        initial_wrist_corrections_m=track.initial_offsets,initial_max_penetration_m=track.initial_penetration,
        target=target,frames=trace),separators=(',',':')))
    print(record,len(frames),track.fit_px,'done',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('records',nargs='*',default=TASKS)
    a=p.parse_args()
    for rec in a.records:run(rec,a.capture)

