"""Inspect the axial gripper model with the central carrier fixed at its exported zero."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np
from scipy.optimize import brentq
from preview_actuated_grippers import ROOT, URDF, camera, fingertips, make_scene

OUT = ROOT / "runs/actuated_grippers_2dof"
SOURCE = URDF / "maver_x4_actuated_grippers.urdf"
VARIANT = URDF / "maver_x4_actuated_grippers_2dof.urdf"
SIDES = ("left", "right")
WIDTH_MM = 56.
SWEEP_RAD = .08


def create_variant():
    tree = ET.parse(SOURCE)
    tree.getroot().set("name", "maver_x4_actuated_grippers_2dof")
    for side in SIDES:
        central = tree.find(f"./joint[@name='{side}_joint_0']")
        assert central.get("type") == "continuous"
        central.set("type", "fixed")
        central.remove(central.find("axis"))
    tree.write(VARIANT, encoding="utf-8", xml_declaration=True)


def main():
    create_variant()
    OUT.mkdir(exist_ok=True, parents=True)
    model, data = make_scene("actuated", VARIANT, OUT)
    original = mujoco.MjModel.from_xml_path(str(ROOT/"runs/actuated_grippers/actuated.xml"))
    assert (model.nv, model.nu) == (original.nv-2, original.nu-2)
    for side in SIDES:
        for i in range(3):
            joint = f"{side}_joint_{i}"
            assert original.actuator("position_"+joint).trnid[0] == original.joint(joint).id
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "position_"+joint)
            assert (jid >= 0, aid >= 0) == (i != 0, i != 0)

    def set_joints(q1, q2):
        for side in SIDES:
            for i, q in enumerate((q1, q2), 1):
                name = f"{side}_joint_{i}"
                data.qpos[model.joint(name).qposadr[0]] = q
                data.ctrl[model.actuator("position_"+name).id] = q
        mujoco.mj_forward(model, data)

    def local_tips(side):
        mount = "maver_x4_asm_mount" + ("1" if side == "left" else "2")
        wrist = data.body(mount)
        return (fingertips(data, side) - wrist.xpos) @ wrist.xmat.reshape(3, 3) * 1000

    def apply_width(bias, width):
        def residual(close):
            set_joints(bias-close, bias+close)
            tips = local_tips("left")
            return tips[0, 1]-tips[1, 1]-width
        close = brentq(residual, -.10, .30, xtol=1e-12)
        residual(close)
        return np.array([bias-close, bias+close])

    neutral = apply_width(0, WIDTH_MM)
    reference = {side: local_tips(side) for side in SIDES}
    delta = 1e-5
    report = {}
    for side in SIDES:
        columns = []
        for direction in np.eye(2):
            set_joints(*(neutral+delta*direction))
            plus = local_tips(side)
            set_joints(*(neutral-delta*direction))
            minus = local_tips(side)
            velocity = (plus-minus)/(2*delta)
            columns.append((velocity[0]-velocity[1])[1:])
        jacobian = np.array(columns).T
        assert np.linalg.matrix_rank(jacobian) == 2
        report[side] = {"jacobian_y_gap_z_offset_mm_per_rad": jacobian.tolist()}
        samples = []
        for bias in np.linspace(-SWEEP_RAD, SWEEP_RAD, 33):
            apply_width(bias, WIDTH_MM)
            points = local_tips(side)
            assert abs(points[0,1]-points[1,1]-WIDTH_MM) < 1e-4
            samples.append(points)
        start, end = samples[0], samples[-1]
        travel = end-start
        assert travel[0,2] * travel[1,2] < 0
        report[side].update(finger_z_travel_over_sweep_mm=travel[:,2].tolist(),
            relative_z_travel_mm=float(abs(travel[0,2]-travel[1,2])),
            midpoint_y_travel_mm=float(travel.mean(axis=0)[1]))
    record = {"assumption":"middle_link fixed to base_link at the exported zero angle",
              "source_urdf_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "test_urdf_sha256":hashlib.sha256(VARIANT.read_bytes()).hexdigest(),
              "original_whole_robot_nv_nu":[original.nv, original.nu],
              "fixed_carrier_whole_robot_nv_nu":[model.nv, model.nu],
              "span_between_tip_markers_along_wrist_y_mm":WIDTH_MM,
              "common_finger_angle_sweep_rad":[-SWEEP_RAD, SWEEP_RAD],
              "measurement":"kinematics of fingertip reference markers in the wrist frame; no contacted object",
              "results":report}
    (OUT/"check.json").write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps(record), flush=True)

    apply_width(0, WIDTH_MM)
    wrist = data.body("maver_x4_asm_mount1")
    basis = wrist.xmat.reshape(3, 3).copy()
    normal = basis[:,0].copy()
    if normal @ np.array([1., .7, .15]) < 0:
        normal *= -1
    cam = camera(wrist.xpos+.15*basis[:,2], .36, normal+.08*basis[:,1]+.08*basis[:,2])
    fps, seconds = 24, 8
    set_joints(0., 0.)
    open_tips = local_tips("left")
    reference_width = open_tips[0,1] - open_tips[1,1]
    film = OUT/"gripper-2dof-rubbing.mp4"
    cmd = ["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24",
           "-s","1280x720","-r",str(fps),"-i","-","-c:v","libx264","-crf","18",
           "-pix_fmt","yuv420p","-movflags","+faststart",str(film)]
    with mujoco.Renderer(model,720,840) as renderer, subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        history = []
        for i in range(seconds*fps):
            t = i/fps
            if t < 2:
                width = WIDTH_MM + (reference_width-WIDTH_MM)*(1+math.cos(math.pi*t/2))/2
                bias, title = 0., "01   Close to test width"
            else:
                width = WIDTH_MM
                bias = SWEEP_RAD*math.sin(2*math.pi*(t-2)/3)
                title = "02   Fore-aft motion"
            apply_width(bias, width)
            p = local_tips("left")
            diff = p-reference["left"]
            renderer.update_scene(data,camera=cam)
            frame = np.full((720,1280,3),(33,31,27),dtype=np.uint8)
            frame[:,:840] = cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR)
            def text(value, x, y, scale=.68, color=(235,238,238)):
                cv2.putText(frame,value,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
            text("Fixed-carrier test",868,69,.95)
            text(title,869,116,.76,(93,213,225))
            text(f"Tip span (Y)    {p[0,1]-p[1,1]:.2f} mm",869,191)
            text("Tip travel along arm (Z)",869,269,.78)
            colors=[(65,185,248),(226,194,92)]
            for j in (0,1):
                text(f"Finger {j+1}     {diff[j,2]:+.2f} mm",869,312+36*j,.74,colors[j])
            if t>=2:
                history.append(diff[:,2].copy())
                cv2.line(frame,(879,454),(1248,454),(85,85,85),1)
                for j in (0,1):
                    pts=np.array([[879+k*369/(6*fps-1),454-v[j]*44] for k,v in enumerate(history)],np.int32)
                    if len(pts)>1:
                        cv2.polylines(frame,[pts],False,colors[j],2,cv2.LINE_AA)
            text("Midpoint sideways (Y)",869,581)
            text(f"{diff[:,1].mean():+.2f} mm",869,621,.83)
            text("Kinematics / no object contact",869,680,.53,(170,178,181))
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg encoding failed")


if __name__ == "__main__":
    main()
