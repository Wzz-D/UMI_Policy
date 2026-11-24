"""Render a moving-camera tour of the reconstructed contact scenes."""
from pathlib import Path
import math
import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from physics_checks import board, digit, two_hand
from runtime import Scene

W, H, FPS = 1280, 720, 25
OUT = Path(__file__).resolve().parent / 'results' / 'reconstructed_scenes_tour.mp4'

class Record(Scene):
    def __init__(self, task):
        super().__init__(task)
        self.poses = []
        self.steps = 0

    def step(self):
        if self.steps % 10 == 0:
            self.poses.append((self.d.qpos.copy(), self.d.time))
        super().step()
        self.steps += 1

def smooth(u):
    return u*u*(3-2*u)

def shot(writer, task, fn, title, focus, distance, azimuth, elevation, seconds):
    sc = Record(task)
    result = fn(sc=sc)
    sc.poses.append((sc.d.qpos.copy(), sc.d.time))
    print(title, result, flush=True)
    sc.m.vis.global_.offwidth = W
    sc.m.vis.global_.offheight = H
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    with mujoco.Renderer(sc.m, height=H, width=W) as renderer:
        for i in range(round(seconds*FPS)):
            u = i/(round(seconds*FPS)-1)
            # Let the viewer see the initial layout, follow the contact, then orbit the final state.
            phase = np.clip((u-.16)/.68, 0, 1)
            q, t = sc.poses[round(phase*(len(sc.poses)-1))]
            sc.d.qpos[:] = q
            sc.d.time = t
            mujoco.mj_forward(sc.m,sc.d)
            wide = 1-smooth(min(u/.30,1))
            cam.lookat[:] = focus
            cam.distance = distance*(1+.75*wide+.12*smooth(max(0,(u-.8)/.2)))
            cam.azimuth = azimuth-43+90*smooth(u)
            cam.elevation = elevation-17*wide-6*math.sin(math.pi*u)
            rgb = sc.render(renderer, cam)
            cv2.rectangle(rgb,(24,24),(44+int(cv2.getTextSize(title,cv2.FONT_HERSHEY_SIMPLEX,.74,1)[0][0]),65),(32,39,41),-1)
            cv2.putText(rgb,title,(34,52),cv2.FONT_HERSHEY_SIMPLEX,.74,(248,248,242),1,cv2.LINE_AA)
            writer.send(np.ascontiguousarray(rgb))

if __name__ == '__main__':
    writer = imageio_ffmpeg.write_frames(str(OUT),(W,H),fps=FPS,codec='libx264',pix_fmt_out='yuv420p',macro_block_size=1,output_params=['-crf','18','-threads','3','-movflags','+faststart'])
    writer.send(None)
    try:
        shot(writer,'pick_and_place',digit,'Pick and place  /  Digit handoff',[.22,-.19,.084],.50,110,-22,9)
        shot(writer,'pick_and_place',board,'Pick and place  /  Board tilt',[.57,.0,.09],.62,115,-22,6)
        shot(writer,'bottle_opening',two_hand,'Bottle opening  /  Twist and lift',[0,0,.162],.54,114,-18,13)
    finally:
        writer.close()
