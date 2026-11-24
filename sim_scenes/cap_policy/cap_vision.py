"""MuJoCo camera/appearance adapter. Calibration matrices use OpenCV optical coordinates."""
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np

def apply_visuals(root,calibration):
    if isinstance(root,ET.ElementTree):root=root.getroot()
    visual=root.find('visual')
    near=visual.find('map')
    if near is None:near=ET.SubElement(visual,'map')
    near.set('znear','.001')
    head=visual.find('headlight')
    head.attrib.update(ambient='.32 .32 .32',diffuse='.30 .30 .30',specular='.05 .05 .05')
    for light in root.findall('worldbody/light'):
        if light.get('name') in ('key_light','fill_light'):
            root.find('worldbody').remove(light)
    asset=root.find('asset')
    here=Path(__file__).resolve().parent
    # The 26 mm aperture on T_Camera-1, transformed from assembly CAD to base_link.
    # Front rim is the mechanical viewpoint proxy. Image horizontal follows the screw row.
    for side in ('left','right'):
        body=root.find(f".//body[@name='{side}_base_link']")
        ET.SubElement(body,'camera',name=side+'_dp_rgb',pos='-.0437611325 -.061056 -.0121446448',
            xyaxes='-.98052668 0 .196385902 -.0981929511 -.866025395 -.490263340',fovy='140')
    for name,file,repeat in [('november_table','table.png','3 2'),('november_label','label.png','1 1')]:
        tex=here/file
        if tex.is_file():
            ET.SubElement(asset,'texture',name=name+'_tex',type='2d',file=str(tex))
            ET.SubElement(asset,'material',name=name,texture=name+'_tex',texrepeat=repeat)
    for g in root.iter('geom'):
        n=g.get('name','').lower()
        if g.get('mesh') in ('finger1_link','finger2_link','middle_link','base_link'):
            g.set('rgba','.86 .88 .87 1')
        if n in ('cap_lid','cap_visual') or n.startswith('knurl'):
            g.set('rgba','.055 .135 .295 1');g.attrib.pop('material',None)
        if n in ('bottle_visual','bottle_pet','pet','bottle_skin','main_shell'):
            g.set('rgba','.70 .75 .78 1');g.attrib.pop('material',None)
        if n in ('table','work_table') and (here/'table.png').is_file():
            g.set('material','november_table');g.attrib.pop('rgba',None)
        if ('label' in n or n=='main_wrap') and g.get('group','0')!='3' and (here/'label.png').is_file():
            g.set('material','november_label');g.attrib.pop('rgba',None)

def remap(height,width):
    y,x=np.mgrid[:height,:width];f=2.3/.003*width/1600
    dx=(x-(width-1)/2)/f;dy=(y-(height-1)/2)/f;t=np.hypot(dx,dy)
    a=np.tan(t)/np.maximum(t,1e-12)
    pf=(height/2)/np.tan(np.deg2rad(70))
    return np.stack([(width-1)/2+pf*dx*a,(height-1)/2+pf*dy*a],axis=-1).astype('f')

class WristImages:
    def __init__(self,robot,render_scale=1):
        import mujoco
        self.robot=robot
        if not isinstance(render_scale,int) or render_scale<1:
            raise ValueError('render_scale must be a positive integer')
        width,height=298*render_scale,224*render_scale
        limits=robot.model.vis.global_
        limits.offwidth=max(limits.offwidth,width)
        limits.offheight=max(limits.offheight,height)
        self.renderer=mujoco.Renderer(robot.model,height=height,width=width)
        self.option=mujoco.MjvOption();self.option.geomgroup[3]=0;self.option.sitegroup[:]=0
        self.uv=(remap(224,298)+.5)*render_scale-.5
    def read(self):
        frames=[]
        for side in ('left','right'):
            self.renderer.update_scene(self.robot.data,camera=side+'_dp_rgb',scene_option=self.option)
            frames.append(cv2.remap(self.renderer.render(),self.uv,None,cv2.INTER_LINEAR))
        return np.stack(frames)
    def close(self):self.renderer.close()
