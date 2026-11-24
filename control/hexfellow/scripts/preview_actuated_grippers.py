"""Build and render the dual actuated-gripper variant with the deployment scene builder."""
import argparse
from pathlib import Path
import math
import subprocess
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np
import yaml

from hexfellow_deploy.robotics.control.robot import build_scene

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "robot_resources/urdf"
TIP = ([.019298,-.125276,-.007927],[-.037729,-.121015,-.007944])
SIDES = ("left", "right")
FPS = 24
WIDTH, HEIGHT = 1280, 720

def make_scene(name, urdf, folder):
    path = folder / (name + ".xml")
    build_scene(urdf, path, base_mode="fixed", preserve_fixed_inertias=True)
    xml = ET.parse(path)
    source = ET.parse(urdf)
    world = xml.find("worldbody")
    for body in world.iter("body"):
        link = source.find(f"link[@name='{body.get('name')}']")
        if link is None:
            continue
        material = link.find("visual/material/color")
        if material is not None:
            for geom in body.findall("geom"):
                geom.set("rgba", material.get("rgba"))
    if source.getroot().get("name") == "maver_x4_actuated_grippers_2dof":
        from hexfellow_deploy.sim.fingertip_force import add_force_pads
        add_force_pads(xml.getroot())
    if name == "actuated":
        for side in SIDES:
            for i, tip in enumerate(TIP, 1):
                body = world.find(f".//body[@name='{side}_finger{i}_link']")
                ET.SubElement(body, "site", name=f"{side}_tip{i}", pos=" ".join(map(str, tip)), size=".001", rgba="0 0 0 0")
    ground = xml.find(".//geom[@name='ground']")
    ground.attrib.pop("material", None)
    ground.set("rgba", ".17 .21 .24 1")
    xml.find("visual/headlight").set("ambient", ".48 .48 .48")
    xml.find("visual/headlight").set("diffuse", ".53 .53 .53")
    xml.find("visual/quality").set("offsamples", "2")
    xml.find("visual/quality").set("shadowsize", "2048")
    xml.find("visual/global").set("offwidth", str(WIDTH))
    xml.find("visual/global").set("offheight", str(HEIGHT))
    xml.write(path, encoding="utf-8")
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    q = yaml.safe_load((ROOT/"configs/scenes/apple_on_table.yaml").read_text())["robot"]["initial_joints"]
    for arm in ("SLDASM", "SLDASM2"):
        q[f"maver_x4_asm_7_urdf_{arm}_joint_4"] = -.65
    for j, value in q.items():
        d.qpos[m.joint(j).qposadr[0]] = value
        d.ctrl[m.actuator("position_"+j).id] = value
    mujoco.mj_forward(m,d)
    k = xml.find("keyframe/key")
    k.set("qpos", " ".join(map(str,d.qpos)))
    k.set("ctrl", " ".join(map(str,d.ctrl)))
    xml.write(path, encoding="utf-8")
    m = mujoco.MjModel.from_xml_path(str(path)); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m,d,0); mujoco.mj_forward(m,d)
    return m,d

def camera(target,distance,eye):
    eye = np.asarray(eye); eye = eye / np.linalg.norm(eye)
    cam = mujoco.MjvCamera();cam.lookat[:] = target; cam.distance = distance
    cam.azimuth = math.degrees(math.atan2(-eye[1],-eye[0]))
    cam.elevation = -math.degrees(math.asin(eye[2]))
    return cam

def fingertips(d,side):
    return np.array([d.site(f"{side}_tip{i}").xpos.copy() for i in (1,2)])

def pose(m,d,angle):
    for side in SIDES:
        for i,sign in ((1,-1),(2,1)):
            key=f"{side}_joint_{i}";d.qpos[m.joint(key).qposadr[0]]=sign*angle
            d.ctrl[m.actuator("position_"+key).id]=sign*angle
    mujoco.mj_forward(m,d)

def label(img, title, subtitle):
    cv2.rectangle(img,(0,0),(WIDTH,76),(26,33,40),-1)
    cv2.rectangle(img,(27,18),(32,57),(76,196,194),-1)
    cv2.putText(img,title,(48,38),cv2.FONT_HERSHEY_SIMPLEX,.86,(247,247,247),2,cv2.LINE_AA)
    cv2.putText(img,subtitle,(49,61),cv2.FONT_HERSHEY_SIMPLEX,.49,(170,191,197),1,cv2.LINE_AA)
    return img

def verify_mounts(old, od, model, data):
    settings = yaml.safe_load((ROOT/"configs/robot/maver_gp80.yaml").read_text())
    tcp = np.asarray(settings["gripper"]["tcp_in_tool_m"])
    initial_old, initial_new = od.qpos.copy(), data.qpos.copy()
    worst_angle = 0.0
    worst_offset = 0.0
    for elbow in (-.65, .50):
        for arm in ("SLDASM", "SLDASM2"):
            name = f"maver_x4_asm_7_urdf_{arm}_joint_4"
            od.qpos[old.joint(name).qposadr[0]] = elbow
            data.qpos[model.joint(name).qposadr[0]] = elbow
        mujoco.mj_forward(old, od)
        for angle in np.linspace(0, .27, 10):
            pose(model, data, angle)
            for side, gp80 in zip(SIDES, ("robot_base", "robot2_base")):
                tool = od.body(gp80)
                axis = tool.xmat.reshape(3, 3) @ tcp
                axis /= np.linalg.norm(axis)
                ray = fingertips(data, side).mean(axis=0) - tool.xpos
                length = ray @ axis
                offset = np.linalg.norm(ray - axis * length)
                error = math.degrees(math.atan2(offset, length))
                if length <= 0 or (angle == 0 and error > .01) or offset > .0005:
                    raise ValueError(f"{side} GP80 axis mismatch: {error:.5f} deg, {1000*offset:.4f} mm")
                worst_angle = max(worst_angle, error)
                worst_offset = max(worst_offset, offset)
                if angle == 0:
                    print(f"{side} elbow {elbow:+.2f}: open tip midpoint {length*1000:.2f} mm along GP80, axis error {error:.5f} deg")
    print(f"Peak closing-sweep error: {worst_angle:.5f} deg, {worst_offset*1000:.4f} mm", flush=True)
    od.qpos[:] = initial_old
    data.qpos[:] = initial_new
    mujoco.mj_forward(old, od)
    pose(model, data, 0)

def draw_axis(image, renderer, model, start, end):
    gl = renderer.scene.camera
    eye = (gl[0].pos + gl[1].pos) / 2
    forward, up = gl[0].forward, gl[0].up
    right = np.cross(forward, up)
    focal = HEIGHT / (2 * math.tan(math.radians(model.vis.global_.fovy)/2))
    def project(point):
        v = point - eye
        pos = np.array([WIDTH/2, HEIGHT/2]) + focal * np.array([v@right, -v@up]) / (v@forward)
        return tuple(np.rint(pos).astype(int))
    delta = end - start
    color = (65, 186, 248)
    for f in np.arange(0, .92, .065):
        cv2.line(image, project(start+f*delta), project(start+(f+.034)*delta), color, 2, cv2.LINE_AA)
    cv2.arrowedLine(image, project(start+.91*delta), project(end), color, 2, cv2.LINE_AA, tipLength=.48)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=ROOT/"runs/actuated_grippers")
    ap.add_argument("--stills", action="store_true")
    args=ap.parse_args();folder=args.output.resolve();folder.mkdir(exist_ok=True,parents=True)
    old,od=make_scene("gp80",URDF/"maver_x4_gp80_zed_40deg.urdf",folder)
    m,d=make_scene("actuated",URDF/"maver_x4_actuated_grippers.urdf",folder)
    assert all("gp80" not in (m.mesh(i).name or "").lower() for i in range(m.nmesh))
    verify_mounts(old, od, m, d)
    for side in SIDES:
        assert all(m.body(f"{side}_{k}").id>0 for k in ("base_link","middle_link","finger1_link","finger2_link"))
    for angle in (0,.15,.27):
        pose(m,d,angle)
        print("angle",angle,"tip marker distances (mm)",[round(np.linalg.norm(np.diff(fingertips(d,s),axis=0))*1000,1) for s in SIDES],flush=True)
    pose(m,d,0)
    for s in SIDES:
        print(s,"mount",d.body("maver_x4_asm_mount"+("1" if s=="left" else "2")).xpos,"tip midpoint",fingertips(d,s).mean(0),flush=True)
    def grab(r,data,cam):
        r.update_scene(data,camera=cam)
        return cv2.cvtColor(r.render(),cv2.COLOR_RGB2BGR)
    with mujoco.Renderer(old,HEIGHT,WIDTH) as ro, mujoco.Renderer(m,HEIGHT,WIDTH) as rn:
        def frame(t):
            side="left" if t<12 else "right"
            num="1" if side=="left" else "2"
            phase=(t-8)/4 if t<12 else (t-12)/4
            angle=.27*(1-math.cos(2*math.pi*max(0,min(1,phase))))/2
            pose(m,d,angle)
            if t<4:
                first=t<2
                eye=[2.7,-1.38+0.10*(t if first else t-2),.7]
                cam=camera([.02,0,.72],2.38,eye)
                im=grab(ro if first else rn,od if first else d,cam)
                return label(im,"HexFellow Maver X4  /  "+("GP80" if first else "Actuated Gripper"),
                             "Original end effectors" if first else "Both grippers aligned with the GP80 approach direction")
            wrist=d.body("maver_x4_asm_mount"+num)
            basis=wrist.xmat.reshape(3,3)
            mount=wrist.xpos
            outward=1 if side=="left" else -1
            normal = basis[:,0].copy()
            if normal @ np.array([1.,outward*.7,.15]) < 0:
                normal *= -1
            if t<8:
                axis=basis[:,2]
                cam=camera(mount+.062*axis, .59, normal+.09*basis[:,1]+.08*axis)
                first,second=grab(ro,od,cam),grab(rn,d,cam)
                for im,renderer,model in ((first,ro,old),(second,rn,m)):
                    draw_axis(im,renderer,model,mount,mount+.249*axis)
                image=np.hstack((first[:,320:960],second[:,320:960]))
                cv2.line(image,(640,76),(640,HEIGHT),(74,86,94),2)
                for x,title in ((24,"Original GP80"),(664,"Actuated Gripper")):
                    cv2.rectangle(image,(x-8,HEIGHT-54),(x+245,HEIGHT-12),(26,33,40),-1)
                    cv2.putText(image,title,(x,HEIGHT-25),cv2.FONT_HERSHEY_SIMPLEX,.76,(240,244,245),2,cv2.LINE_AA)
                return label(image,"Left wrist  /  Mount orientation","Same pose and scale  |  Dashed arrow: original GP80 approach axis")
            target=.52*mount+.48*fingertips(d,side).mean(axis=0)
            view=normal+(.30+.14*math.sin(t*1.4))*basis[:,1]+.28*basis[:,2]
            cam=camera(target,.46,view)
            return label(grab(rn,d,cam),side.capitalize()+" wrist  /  Actuated Gripper",
                         f"Opposed finger rotation   {math.degrees(angle):04.1f} deg per finger   |   Kinematic preview")
        if args.stills:
            for i,t in enumerate([1,3,6,8.05,10,12.05,14]):
                cv2.imwrite(str(folder/f"check-{i}.jpg"),frame(t))
            return
        filename=folder/"hexfellow-actuated-grippers.mp4"
        proc=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s",f"{WIDTH}x{HEIGHT}","-r",str(FPS),"-i","-","-c:v","libx264","-preset","fast","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(filename)],stdin=subprocess.PIPE)
        try:
            for i in range(16*FPS):
                proc.stdin.write(frame(i/FPS).tobytes())
        finally:
            proc.stdin.close(); result=proc.wait()
        if result: raise RuntimeError(f"ffmpeg exited with {result}")
        print(filename,flush=True)
if __name__=="__main__":
    main()

