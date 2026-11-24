"""Generate the two standalone MJCF scenes. World length unit is the metre."""
import json,math
from pathlib import Path
from xml.etree import ElementTree as ET
from make_assets import ASSETS,BASE,COLORS
from finger_fit import PIVOTS
from scipy.spatial.transform import Rotation

def fmt(x):
    if isinstance(x,(list,tuple)):return ' '.join(f'{v:.8g}' for v in x)
    return str(x)
def tag(parent,typ,**kw):
    return ET.SubElement(parent,typ,{k:fmt(v) for k,v in kw.items()})
def geom(parent,name,shape,**kw):return tag(parent,'geom',name=name,type=shape,**kw)
def visual(parent,name,shape,**kw):return geom(parent,name,shape,contype=0,conaffinity=0,group=1,mass=0,**kw)
def collider(parent,name,shape,**kw):return geom(parent,name,shape,group=3,rgba='0 0 0 0',**kw)
def inertia(body,mass,diag,pos=(0,0,0)):tag(body,'inertial',mass=mass,diaginertia=diag,pos=pos)

HAND_SCALE={'pick_and_place':{'left':1.49,'right':1.44},'bottle_opening':{'left':1.15,'right':1.55}}

def hand(w,eq,act,s,start,scale):
    target=tag(w,'body',name=s+'_target',mocap='true',pos=start,quat='0 1 0 0')
    hand=tag(w,'body',name=s,pos=start,quat='0 1 0 0');tag(hand,'freejoint',name=s+'_wrist')
    inertia(hand,.18,(.00016,.00015,.0002))
    tag(eq,'weld',name=s+'_servo',body1=target.get('name'),body2=s,solref='.005 1',solimp='.96 .995 .0005',torquescale='.25')
    tag(hand,'camera',name=s+'_rgb',pos='0 0 0',xyaxes='1 0 0 0 -1 0',fovy=140)
    visual(hand,s+'_bridge','box',pos='-.012 .040 .024',size='.039 .009 .014',material='ivory')
    visual(hand,s+'_housing','box',pos='-.012 .051 -.011',size='.032 .019 .026',material='ivory')
    link_type,tip_type,other_link,other_tip=(16,8,32,64) if s=='left' else (32,64,16,8)
    collision=dict(contype=link_type,conaffinity=7|other_link|other_tip)
    collider(hand,s+'_housing_contact','box',pos='-.012 .051 -.011',size='.031 .018 .025',**collision)
    collider(hand,s+'_bridge_contact','box',pos='-.012 .040 .024',size='.037 .008 .013',**collision)
    for j,(x,y,z) in enumerate(PIVOTS):
        name=s+f'_f{j}';link=tag(hand,'body',name=name,pos=[x,y,z])
        tag(link,'joint',name=name+'_hinge',axis='0 1 0',range='-.88 .88',damping=.018,armature='.00006')
        inertia(link,.016,(.000008,.000008,.000003),pos=(0,-.017,.033))
        visual(link,name+'_link','box',pos='0 -.014 .026',euler='.49 0 0',size='.010 .0065 .034',material='ivory')
        collider(link,name+'_shaft','capsule',fromto='0 0 0 0 -.028 .052',size='.0075',**collision)
        visual(link,name+'_bolt','ellipsoid',pos='0 -.0225 .020',size='.0048 .0036 .0048',material='steel')
        pad=tag(link,'body',name=name+'_tip',pos='0 -.036 .063',euler='.27 0 0')
        geom(pad,name+'_pad','box',size='.009 .007 .011',rgba='.08 .58 .78 1',friction='1.35 .004 .00015',contype=tip_type,conaffinity=7|tip_type|other_link|other_tip,condim=4)
        visual(pad,name+'_face','box',pos='0 -.0055 -.004',euler='.35 0 0',size='.0092 .0022 .0117',material='padprint')
        for a in [-.004,.003]:
            for b in [-.005,.001,.007]:
                visual(pad,name+f'_dimple{a}_{b}','ellipsoid',pos=[a,-.0071,b],size='.0017 .0005 .0016',rgba='.055 .26 .34 1')
        tag(act,'position',name=name+'_command',joint=name+'_hinge',kp=2.4,kv=.04,ctrlrange='-.88 .88',forcerange='-.28 .28')
    # Apply the metric depth fitted from the training imagery about the camera centre.
    for node in hand.iter():
        if node is hand or node.tag not in {'body','geom','inertial'}:continue
        for key in ('pos','size','fromto'):
            if key in node.attrib:node.set(key,fmt([float(x)*scale for x in node.get(key).split()]))
    return hand

def puzzle(w,a):
    g=json.loads((ASSETS/'board_geometry.json').read_text());dx,dy=g['pitch']
    sx=dx*5.19;sy=dy*2.21
    tag(a,'mesh',name='printmesh',file='board_face.obj',scale=[sx,sy,.001])
    b=tag(w,'body',name='board',pos='0 0 .0045');tag(b,'freejoint',name='board_free');inertia(b,.13,(.00027,.00066,.00091))
    geom(b,'board_solid','box',size=[sx/2,sy/2,.004],material='ply',contype=2,conaffinity=15)
    visual(b,'number_print','mesh',mesh='printmesh',pos='0 0 .00415',material='print')
    for i in range(10):
        x=(i%5-2)*dx;y=(.5-i//5)*dy
        tag(b,'site',name=f'mark{i}',pos=[x,y,.0042],size=.001,group=4)
        bdy=tag(w,'body',name=f'digit{i}',pos=[x+(.014 if i%2 else -.012),y+(.135 if i<5 else -.135),.005])
        tag(bdy,'freejoint',name=f'digit{i}_free');inertia(bdy,.006,(.0000011,.00000065,.0000015))
        rgba=[int(COLORS[i][k:k+2],16)/255 for k in (0,2,4)]+[1];scale=[dx*(.57 if i==1 else .78),dy*.78,.008]
        tag(a,'mesh',name=f'glyph{i}',file=f'digit{i}.obj',scale=scale)
        visual(bdy,f'digit{i}_color','mesh',mesh=f'glyph{i}',rgba=rgba)
        for file in sorted(ASSETS.glob(f'collision{i}_*.obj')):
            tag(a,'mesh',name=file.stem,file=file.name,scale=scale)
            collider(bdy,file.stem,'mesh',mesh=file.stem,contype=4,conaffinity=15)

def bottle(w,a,eq):
    for name in ['pet','label','ridge']:tag(a,'mesh',name=name,file=name+'.obj')
    def exterior(b,pre):
        visual(b,pre+'shell','mesh',mesh='pet',material='plastic')
        visual(b,pre+'wrap','mesh',mesh='label',material='labelmat')
        for j,z in enumerate([.012,.021,.031,.041,.051,.136,.146,.157]):
            if z<.152:visual(b,pre+f'ring{j}','mesh',mesh='ridge',pos=[0,0,z],material='rib')
        visual(b,pre+'neck','cylinder',pos='0 0 .189',size='.0125 .005',material='plastic')
    b=tag(w,'body',name='bottle',pos='0 0 .001');tag(b,'freejoint',name='bottle_free')
    tag(eq,'weld',name='test_fixture',body1='bottle',active='false',solref='.004 1')
    inertia(b,.058,(.00019,.00019,.000036),pos=(0,0,.080))
    exterior(b,'main_')
    collider(b,'body_contact','cylinder',pos='0 0 .067',size='.031 .066',contype=2,conaffinity=15)
    for j,(z,r,h) in enumerate([(.143,.030,.011),(.161,.026,.008),(.173,.021,.006),(.180,.015,.004)]):
        collider(b,f'shoulder{j}','cylinder',pos=[0,0,z],size=[r,h],contype=2,conaffinity=15)
    for j in range(12):
        t=j*math.tau/12
        collider(b,f'neck{j}','capsule',fromto=[.0105*math.cos(t),.0105*math.sin(t),.183,.0105*math.cos(t),.0105*math.sin(t),.195],size=.002,contype=2,conaffinity=13)
    guide=tag(b,'body',name='thread_guide',pos='0 0 .197')
    inertia(guide,.004,(.000001,.000001,.000001))
    tag(guide,'joint',name='rise',type='slide',axis='0 0 1',damping=.06)
    tag(guide,'joint',name='turn',type='hinge',axis='0 0 1',armature=.00002,damping=.00008,frictionloss=.00045,range=[-.04,19])
    tag(eq,'joint',name='thread_pitch',joint1='rise',joint2='turn',polycoef='0 .000477465 0 0 0',solref='.003 1')
    c=tag(w,'body',name='cap',pos='0 0 .198');tag(c,'joint',type='free',name='cap_free',damping=.00008)
    inertia(c,.0025,(.00000018,.00000018,.00000029))
    visual(c,'cap_lid','cylinder',size='.0146 .0067',material='lid')
    for j in range(40):
        t=j*math.tau/40
        visual(c,f'knurl{j}','capsule',fromto=[.0145*math.cos(t),.0145*math.sin(t),-.005,.0145*math.cos(t),.0145*math.sin(t),.005],size=.00043,material='lid')
    collider(c,'cap_top','cylinder',pos='0 0 .0055',size='.0145 .0015',contype=4,conaffinity=15)
    for j in range(16):
        t=j*math.tau/16
        collider(c,f'cap_wall{j}','capsule',fromto=[.0138*math.cos(t),.0138*math.sin(t),-.005,.0138*math.cos(t),.0138*math.sin(t),.004],size=.00095,contype=4,conaffinity=15)
    tag(eq,'weld',name='cap_engaged',body1='thread_guide',body2='cap',solref='.004 1',torquescale='1')
    for i,(x,y) in enumerate([(.22,.15),(-.18,.26)]):
        dec=tag(w,'body',name=f'spare{i}',pos=[x,y,.001]);exterior(dec,f'spare{i}_')
        geom(dec,f'spare{i}_cap','cylinder',size='.0146 .007',pos='0 0 .197',material='lid')
        collider(dec,f'spare{i}_collision','cylinder',size='.032 .097',pos='0 0 .097',contype=1,conaffinity=15)

def build(task):
    m=ET.Element('mujoco',model=task);tag(m,'compiler',angle='radian',meshdir='../assets',texturedir='../assets')
    tag(m,'option',timestep=.002,integrator='implicitfast',iterations=65,cone='elliptic')
    d=tag(m,'default');tag(d,'geom',solref='.006 1',solimp='.9 .98 .001',friction='.85 .003 .0001',condim=4)
    v=tag(m,'visual');tag(v,'map',znear=.001,zfar=8);tag(v,'global',offwidth=720,offheight=540);tag(v,'headlight',ambient='.30 .30 .30',diffuse='.38 .38 .38')
    a=tag(m,'asset')
    for name,color,spec in [('ivory','.91 .92 .90 1',.26),('steel','.47 .52 .51 1',.8),('ply','.79 .66 .45 1',.1),('lid','.91 .94 .94 1',.35),('plastic','.70 .86 .90 .23',.9),('rib','.78 .85 .84 .30',.67)]:
        tag(a,'material',name=name,rgba=color,specular=spec,shininess=.65)
    tag(a,'texture',name='roomlight',type='skybox',builtin='gradient',rgb1='.84 .86 .85',rgb2='.56 .57 .55',width=128,height=768)
    for n,file in [('desk',task+'_table.png'),('padprint','pad.png')]+([('print','board.png')] if task=='pick_and_place' else [('labelmat','bottle_label.png')]):
        tag(a,'texture',name=n+'tex',type='2d',file=file)
        tag(a,'material',name=n,texture=n+'tex',texrepeat='3 2' if n=='desk' else '1 1',texuniform='false',specular=.13)
    w=tag(m,'worldbody');tag(w,'light',pos='-.6 -.45 1.5',dir='.3 .25 -1',diffuse='.43 .43 .41',castshadow='true')
    tag(w,'light',pos='.55 .35 1.1',dir='-.3 -.3 -1',diffuse='.20 .20 .21',castshadow='false')
    geom(w,'table','box',pos='0 0 -.025',size='.62 .44 .025',material='desk',contype=1,conaffinity=15)
    geom(w,'floor','plane',pos='0 0 -.74',size='2 2 .05',rgba='.40 .41 .41 1')
    visual(w,'back_wall','box',pos='0 .50 .40',size='1 .019 .80',rgba='.89 .89 .86 1')
    if task=='bottle_opening':
        visual(w,'monitor','box',pos='-.06 .376 .21',size='.26 .011 .151',rgba='.055 .062 .06 1')
        visual(w,'keyboard','box',pos='-.03 .294 .011',size='.19 .056 .01',rgba='.09 .09 .09 1')
        visual(w,'mouse','ellipsoid',pos='.225 .23 .016',size='.027 .044 .015',rgba='.08 .09 .09 1')
    tag(w,'camera',name='overview',pos='.31 -.51 .44',xyaxes='.86 .51 0 -.27 .45 .85')
    eq=tag(m,'equality');act=tag(m,'actuator')
    if task=='pick_and_place':puzzle(w,a)
    else:
        bottle(w,a,eq)
        # The helical spring supplies axial stiffness in metres even when the
        # constraint's two scalar joints have very different inertial weights.
        rest=tag(tag(m,'tendon'),'fixed',name='thread_compliance',stiffness=1600,damping=1.5,springlength=0)
        tag(rest,'joint',joint='rise',coef=1);tag(rest,'joint',joint='turn',coef=-.000477465)
    for side,x in [('left',-.14),('right',.14)]:hand(w,eq,act,side,[x,-.075,.25],HAND_SCALE[task][side])
    path=BASE/'scenes'/(task+'.xml');path.parent.mkdir(exist_ok=True);ET.indent(m,space='  ');ET.ElementTree(m).write(path,encoding='utf-8',xml_declaration=True)
    return path

def load_model(task):
    import mujoco
    path=BASE/'scenes'/(task+'.xml')
    xml=path.read_text(encoding='utf-8')
    names={node.attrib['file'] for node in ET.fromstring(xml).find('asset') if 'file' in node.attrib}
    return mujoco.MjModel.from_xml_string(xml,assets={n:(ASSETS/n).read_bytes() for n in names})

if __name__=='__main__':
    import mujoco
    for task in ('pick_and_place','bottle_opening'):
        build(task);m=load_model(task);print(task,m.nbody,m.ngeom,m.nmesh)

