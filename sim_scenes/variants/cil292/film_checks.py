"""Record free-camera views of the three scripted contact checks."""
import json
import imageio_ffmpeg,mujoco,numpy as np
from PIL import Image
from physics_checks import digit,board,two_hand
from runtime import Scene
from replay import OUT,label

class Film(Scene):
    def __init__(self,task,name,focus,distance,azi,ele):
        super().__init__(task);self.count=0;self.name=name
        self.cam=mujoco.MjvCamera();self.cam.lookat[:]=focus;self.cam.distance=distance;self.cam.azimuth=azi;self.cam.elevation=ele
        self.renderer=mujoco.Renderer(self.m,height=480,width=640)
        self.writer=imageio_ffmpeg.write_frames(str(OUT/(name+'.mp4')),(640,480),fps=25,codec='libx264',
            macro_block_size=1,output_params=['-crf','18','-threads','2']);self.writer.send(None)
    def step(self):
        super().step();self.count+=1
        if self.count%20==0:
            frame=self.render(self.renderer,self.cam)
            if self.count==1200:Image.fromarray(frame).save(OUT/(self.name+'_preview.jpg'))
            self.writer.send(np.ascontiguousarray(label(frame,f'Controlled contact test | {self.name} | {self.d.time:.2f}s')))
    def close(self):self.writer.close();self.renderer.close()

if __name__=='__main__':
    cases=[('pick_and_place','digit_handoff',digit,[.23,-.19,.055],.39,112,-19),
           ('pick_and_place','board_tilt',board,[.59,0,.095],.56,118,-23),
           ('bottle_opening','cap_unscrew',two_hand,[0,0,.14],.50,115,-14)]
    for task,name,fn,focus,distance,az,el in cases:
        scene=Film(task,name,focus,distance,az,el)
        try:print(name,fn(sc=scene),flush=True)
        finally:scene.close()

