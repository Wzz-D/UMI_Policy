"""Load and cross-check all four fingertip load cells, then render the contact test."""
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import mujoco as mj
import numpy as np

from hexfellow_deploy.sim import fingertip_force as sensors
from preview_actuated_grippers import ROOT, URDF, camera, make_scene

OUT = ROOT/"runs/actuated_grippers_2dof"
MODEL = OUT/"actuated.xml"
RADIUS = .004
CHANNELS = sensors.CHANNELS


def load_fixture():
    tree = ET.parse(MODEL)
    for asset in tree.findall("./asset/*[@file]"):
        asset.set("file", str((OUT/asset.get("file")).resolve()))
    if tree.find("keyframe") is not None:
        tree.getroot().remove(tree.find("keyframe"))
    world = tree.find("worldbody")
    for i in range(2):
        probe = ET.SubElement(world, "body", name=f"probe{i}", pos=f"0 0 {4+i}")
        ET.SubElement(probe, "freejoint", name=f"probe_joint{i}")
        ET.SubElement(probe, "geom", name=f"ball{i}", type="sphere", size=str(RADIUS),
                      mass=".025", friction=".7 .005 .0001", rgba=".94 .39 .13 1")
    return mj.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding="unicode"))


def package_model(report):
    tree = ET.parse(MODEL)
    files = {}
    for node in tree.findall("./asset/*[@file]"):
        path = (OUT/node.get("file")).resolve()
        name = path.relative_to(URDF).as_posix()
        files[name] = path
        node.set("file", name)
    note = """MuJoCo 3.10.0 • HexFellow 双腕两自由度夹爪

解压整个目录。actuated.xml 是带接触力传感的入口。每个蓝色指尖面向夹持间隙的一面有一个模拟压敏面，四路各输出一个法向力标量，单位 N，压缩为正。

import mujoco
from fingertip_force import read_normal_forces
model = mujoco.MjModel.from_xml_path("actuated.xml")
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)
print(read_normal_forces(data))
# 在应用中每次 mj_step(model, data) 后读取。

顺序为 left_finger1、left_finger2、right_finger1、right_finger2。该顺序为仿真命名；实物板卡通道 0/1 与 URDF finger1/2 的接线对应关系待确认。若对接策略，先确认指序和受压符号。

模型用固定在手指上的零质量感应板和局部坐标系测量支撑反力。MuJoCo 内部命名为 <通道>_reaction 的原生传感器保存三个分量；公开读数只取局部 Z 分量并将拉力截为零。感应板随手指转动。旁边的支撑面位于单独的受力路径上。

测量面法向取自 STL 的内侧平面。有效区暂设 10 × 10 mm、厚 0.8 mm；该尺寸、噪声、ADC 零点、量程均未按这副硬件标定。场景保留原运动学预览中的简化，接触求解已在指尖感应面与邻近支撑面启用。加入抓取物时，应为其配置可碰撞的动态几何体（如默认的 contype=1、conaffinity=1）。force-check.json 记录四路校验结果。
"""
    destination = OUT/"hexfellow-2dof-fingertip-force.zip"
    with ZipFile(destination,"w",ZIP_DEFLATED,compresslevel=4) as z:
        for name,path in files.items():
            z.write(path,name)
        z.write(URDF/"maver_x4_actuated_grippers_2dof.urdf","maver_x4_actuated_grippers_2dof.urdf")
        z.write(URDF/"meshes/actuated_gripper/provenance.json","meshes/actuated_gripper/provenance.json")
        z.writestr("actuated.xml",ET.tostring(tree.getroot(),encoding="utf-8",xml_declaration=True))
        z.write(Path(sensors.__file__),"fingertip_force.py")
        z.writestr("README.txt",note)
        z.writestr("force-check.json",json.dumps(report,indent=2))
    return destination


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    urdf = URDF/"maver_x4_actuated_grippers_2dof.urdf"
    nominal, home = make_scene("actuated",urdf,OUT)
    assert nominal.nv == nominal.nu == 19
    m = load_fixture()
    d = mj.MjData(m)
    d.qpos[:nominal.nq] = home.qpos
    d.ctrl[:] = home.ctrl
    def reset():
        mj.mj_resetData(m,d)
        d.qpos[:nominal.nq] = home.qpos
        d.ctrl[:] = home.ctrl
        for i in range(2):
            d.joint(f"probe_joint{i}").qpos[:] = (0,0,4+i,1,0,0,0)
        mj.mj_forward(m,d)
    def pose(channel):
        site = d.site(channel+"_face")
        return site.xpos.copy(),site.xmat.reshape(3,3).copy()
    def place(channel, depth, velocity=0., offset=0., probe=0):
        p,R = pose(channel)
        j = d.joint(f"probe_joint{probe}")
        j.qpos[:3] = p + R[:,2]*(RADIUS-depth) + R[:,1]*offset
        j.qvel[:3] = R[:,1]*velocity
    def measured():
        return np.array(list(sensors.read_normal_forces(d).values()))
    def contact_load(geom):
        ident = m.geom(geom).id
        result = np.zeros(3)
        for c in range(d.ncon):
            contact = d.contact[c]
            if ident not in (contact.geom1, contact.geom2):
                continue
            f = np.empty(6)
            mj.mj_contactForce(m,d,c,f)
            sign = 1 if ident == contact.geom2 else -1
            result += sign * (contact.frame.reshape(3,3).T @ f[:3])
        return result
    reset()
    assert np.max(measured()) < 1e-9
    report = {"mujoco":mj.__version__, "joint_dof":nominal.nv, "unit":"N",
              "unloaded_N":measured().tolist(), "channels":{},
              "reference":"Load checks (0.6, 4.5, 6.2 N) rounded from P50, P95 and P99 of absolute signed force in 79,696 valid board/version-matched finger readings in four local November 21/22 bottle-cap sample sessions (UMI005-UMI008). These are test magnitudes, not sensor ratings."}
    for index,channel in enumerate(CHANNELS):
        reset()
        _,R = pose(channel)
        plate = m.body(channel+"_loadcell").id
        entry = {"reference_loads_N":[]}
        for force in (.6, 4.5, 6.2):
            d.xfrc_applied[plate,:3] = R @ np.array([1.5, -.8, -force])
            mj.mj_forward(m,d)
            expected = np.zeros(4)
            expected[index] = force
            np.testing.assert_allclose(measured(),expected,atol=1e-7)
            entry["reference_loads_N"].append(float(measured()[index]))
        for load in ([2.,0,0],[0,0,1.]):
            d.xfrc_applied[plate,:3] = R @ load
            mj.mj_forward(m,d)
            np.testing.assert_allclose(measured(),0.,atol=1e-8)
        reset()
        place(channel,.00045,velocity=.045)
        mj.mj_forward(m,d)
        local = R.T @ contact_load(channel+"_pad")
        normal = -local[2]
        assert normal>0 and np.linalg.norm(local[:2])>.001, (channel,local)
        expected = np.zeros(4)
        expected[index] = normal
        np.testing.assert_allclose(measured(),expected,rtol=1e-6,atol=1e-7)
        entry.update(sliding_contact_normal_N=float(normal),
                     sliding_contact_tangent_N=float(np.linalg.norm(local[:2])),
                     single_contact_channels_N=measured().tolist())
        reset()
        place(channel,.00105,offset=.008)
        mj.mj_forward(m,d)
        assert np.linalg.norm(contact_load(channel+"_backing"))>1e-4
        np.testing.assert_allclose(measured(),0.,atol=1e-8)
        entry["off_pad_channels_N"] = measured().tolist()
        report["channels"][channel] = entry
    reset()
    place(CHANNELS[0],.00035)
    place(CHANNELS[1],.00055,probe=1)
    mj.mj_forward(m,d)
    assert np.all(measured()[:2]>.001) and np.max(measured()[2:])<1e-8
    report["simultaneous_left_N"] = measured().tolist()
    # Exercise the actual time-stepping solver with a free probe approaching a moving finger.
    reset()
    place(CHANNELS[0],-.001)
    _,R = pose(CHANNELS[0])
    d.joint("probe_joint0").qvel[:3] = -.15*R[:,2]
    peak = 0.
    for _ in range(60):
        mj.mj_step(m,d)
        peak = max(peak,measured()[0])
        assert np.max(measured()[1:]) < 1e-7
    assert peak>.01
    report["free_probe_impact_peak_N"] = float(peak)
    film = OUT/"fingertip-force.mp4"
    fps=24
    steps = round(2/m.opt.timestep)
    jac = np.empty((3,m.nv))
    probe_id = m.body("probe0").id
    encoder=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1280x720","-r",str(fps),
             "-i","-","-c:v","libx264","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(film)]
    with mj.Renderer(m,720,840) as renderer, subprocess.Popen(encoder,stdin=subprocess.PIPE) as proc:
        for frame in range(8*fps):
            idx = frame//(2*fps)
            channel = CHANNELS[idx]
            tick = frame%(2*fps)
            if tick == 0:
                reset()
                place(channel,-.003)
                steady = []
            site = d.site(channel+"_face")
            probe = d.joint("probe_joint0")
            for k in range(round(tick*steps/(2*fps)),round((tick+1)*steps/(2*fps))):
                mj.mj_forward(m,d)
                rot = site.xmat.reshape(3,3)
                relative = rot.T @ (probe.qpos[:3]-site.xpos)
                mj.mj_jacSite(m,d,jac,None,site.id)
                speed = rot.T @ (probe.qvel[:3]-jac@d.qvel)
                t = k*m.opt.timestep
                commanded = 4.5*max(0., min(1., (t-.10)/.50, (1.70-t)/.40))
                # A laterally guided free ball pushes on the face, then retracts.
                axial = -commanded-.35*speed[2] if commanded>0 else 140*(.007-relative[2])-.6*speed[2]
                d.xfrc_applied[probe_id,:3] = rot @ np.r_[-350*relative[:2]-3*speed[:2], axial]
                mj.mj_step(m,d)
                forces = measured()
                assert np.max(np.delete(forces,idx)) < 1e-7
                if .80 <= t < 1.24:
                    steady.append(float(forces[idx]))
            if tick == 2*fps-1:
                assert min(steady)>4.45 and max(steady)<4.55 and forces[idx]<1e-7
                report["channels"][channel]["probe_4p5N_steady_range_N"] = [min(steady),max(steady)]
            p,R = pose(channel)
            normal=R[:,2]
            along=R[:,1].copy()
            # Prefer the distal view so that the opposite finger does not hide the pad.
            if along @ (p-d.body(channel+"_link").xpos) < 0: along *= -1
            cam=camera(p,.096,normal*.52 + along*.83 + .76*R[:,0])
            renderer.update_scene(d,camera=cam)
            im=np.full((720,1280,3),(36,32,29),np.uint8)
            im[:,:840]=cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR)
            def label(message, x,y,scale=.7,color=(235,238,238)):
                cv2.putText(im,message,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
            label("Fingertip normal force",865,65,.92)
            label("Contact test  /  MuJoCo",865,111,.68)
            label("Probe on "+channel.replace("_"," "),865,187,.75,(122,217,230))
            for j,(name,value) in enumerate(sensors.read_normal_forces(d).items()):
                y=269+84*j
                label(name.replace("_"," "),868,y,.67)
                label(f"{value:.2f} N",1110,y,.72)
                cv2.rectangle(im,(868,y+13),(1226,y+22),(79,78,75),-1)
                if value>.0001:
                    cv2.rectangle(im,(868,y+13),(868+int(358*min(1,value/5)),y+22),(91,198,213),-1)
            label(f"Probe load    {commanded:.2f} N",865,635,.66)
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait(): raise RuntimeError("ffmpeg encoding failed")
    print(json.dumps(report),flush=True)
    (OUT/"force-check.json").write_text(json.dumps(report,indent=2)+"\n")
    package_model(report)
    print(film,flush=True)


if __name__=="__main__":
    main()
