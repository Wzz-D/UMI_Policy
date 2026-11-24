"""Build editable tabletop assets from the two training sessions."""
import argparse
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from shapely.geometry import Polygon, MultiPolygon
from shapely import constrained_delaunay_triangles
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties

BASE=Path(__file__).resolve().parent
ASSETS=BASE/'assets'
COLORS=['de5856','f79f50','f9b356','efdf61','90ca39','f59bb8','976384','2e9c9e','6cd1cc','77b749']
UV=[(340,391),(395,411),(442,434),(517,460),(607,501),(245,411),(300,437),(360,462),(431,502),(519,550)]

def source(p,rec,i,side):
    return np.array(Image.open(p/f'{rec}_001'/f'{i:04d}_{side}.jpg').convert('RGB'))

def obj(name,vertices,faces,uv=None):
    with (ASSETS/(name+'.obj')).open('w') as f:
        for xyz in vertices:f.write('v '+' '.join(f'{n:.7f}' for n in xyz)+'\n')
        if uv is not None:
            for u,v in uv:f.write(f'vt {u:.7f} {v:.7f}\n')
        for tri in faces:f.write('f '+' '.join(str(i+1) if uv is None else f'{i+1}/{i+1}' for i in tri)+'\n')

def digit(n):
    # A rounded polygonal solid with a real through-hole and convex collision prisms.
    glyphs=TextPath((0,0),str(n),size=1,prop=FontProperties(family='DejaVu Sans',weight='bold')).to_polygons()
    p=Polygon()
    for path in glyphs:p=p.symmetric_difference(Polygon(path))
    p=p.buffer(.025,quad_segs=3).buffer(-.020,quad_segs=3).simplify(.009,preserve_topology=True)
    x0,y0,x1,y1=p.bounds
    from shapely import affinity
    p=affinity.scale(affinity.translate(p,-(x0+x1)/2,-(y0+y1)/2),1/(x1-x0),1/(y1-y0),origin=(0,0))
    tris=[list(g.exterior.coords)[:3] for g in constrained_delaunay_triangles(p).geoms]
    loops=[p.exterior,*p.interiors]
    vertices=[];faces=[]
    def tri(pts):
        j=len(vertices);vertices.extend(pts);faces.append((j,j+1,j+2))
    for t in tris:
        a,b,c=np.array(t)
        if np.linalg.det([b-a,c-a])<0:t=list(reversed(t))
        for z,cs in [(.5,t),(-.5,list(reversed(t)))]:tri([(*pt,z) for pt in cs])
    from shapely.geometry.polygon import orient
    p=orient(p,1);loops=[p.exterior,*p.interiors]
    for l in loops:
        for a,b in zip(l.coords,list(l.coords)[1:]):
            tri([(*a,-.5),(*b,-.5),(*b,.5)]);tri([(*a,-.5),(*b,.5),(*a,.5)])
    obj(f'digit{n}',vertices,faces)
    # Merge neighbouring triangles only if their union is convex.
    cells=[Polygon(t) for t in tris]
    while True:
        found=False
        for i,a in enumerate(cells):
            for j in range(i+1,len(cells)):
                b=cells[j];u=a.union(b)
                if u.geom_type=='Polygon' and abs(u.convex_hull.area-u.area)<1e-8:
                    cells[i]=u;cells.pop(j);found=True;break
            if found:break
        if not found:break
    for i,g in enumerate(cells):
        pts=list(orient(g,1).exterior.coords)[:-1];L=len(pts)
        verts=[(*pt,z) for z in [-.5,.5] for pt in pts]
        ff=[(0,j+1,j) for j in range(1,L-1)]+[(L,L+j,L+j+1) for j in range(1,L-1)]
        for j in range(L):
            k=(j+1)%L;ff.extend([(j,k,k+L),(j,k+L,j+L)])
        obj(f'collision{n}_{i:02}',verts,ff)

def surfaces(cap):
    target=np.float32([(85+142*(i%5),78+145*(i//5)) for i in range(10)])
    M,_=cv2.findHomography(np.float32(UV),target)
    board=cv2.warpPerspective(source(cap,'pick_and_place',4,'right'),M,(738,320))
    Image.fromarray(board).save(ASSETS/'board.png')
    # Desk patch from a free section of the wooden work surface, mirrored to tile.
    for rec,i,s,box in [('pick_and_place',480,'left',(170,365,515,535)),('bottle_opening',576,'left',(420,125,1070,455))]:
        x,y,u,v=box;im=source(cap,rec,i,s)[y:v,x:u];im=np.concatenate((im,im[:,::-1]),axis=1);im=np.concatenate((im,im[::-1]),axis=0)
        Image.fromarray(im).resize((768,512)).save(ASSETS/(rec+'_table.png'),quality=90)
    # Cylindrical strips sampled from the front-facing label at different spins.
    strips=[]
    for i,x,y,w,h,slope in [(84,176,99,70,84,-.17),(244,191,114,76,82,-.12),(432,180,75,81,97,.02),(512,182,71,82,98,-.07)]:
        xx,yy=np.meshgrid(np.linspace(-1,1,192),np.linspace(0,1,192))
        px=x+np.sin(xx*.83)*w/2
        py=y+yy*h+(px-x)*slope-6*xx**2
        im=cv2.remap(source(cap,'bottle_opening',i,'left'),np.float32(px*1600/384),np.float32(py*1200/288),cv2.INTER_CUBIC)
        strips.append(im)
    Image.fromarray(np.concatenate(strips,axis=1)).save(ASSETS/'bottle_label.png',quality=95)
    pts=np.float32([(135,192),(149,187),(155,215),(123,224)])*(1600/480)
    matrix=cv2.getPerspectiveTransform(pts,np.float32([(0,0),(95,0),(95,120),(0,120)]))
    Image.fromarray(cv2.warpPerspective(source(cap,'pick_and_place',4,'left'),matrix,(96,121))).save(ASSETS/'pad.png')

def lathe(name,profile,ribs=0):
    vs=[];uv=[];ff=[];N=80
    for j,(z,r) in enumerate(profile):
        for i in range(N+1):
            t=i*2*np.pi/N;rr=r*(1+ribs*np.cos(10*t));vs.append((rr*np.cos(t),rr*np.sin(t),z));uv.append((i/N,(z-profile[0][0])/(profile[-1][0]-profile[0][0])))
            if j and i:
                b=j*(N+1)+i;a=b-N-1;ff.extend([(a-1,a,b),(a-1,b,b-1)])
    obj(name,vs,ff,uv)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('capture',type=Path);p=parser.parse_args()
    ASSETS.mkdir(exist_ok=True);surfaces(p.capture)
    for i in range(10):digit(i)
    lathe('pet',[(0,.025),(.003,.030),(.009,.032),(.016,.031),(.023,.032),(.030,.030),(.036,.032),(.044,.030),(.050,.031),(.065,.030),(.074,.032),(.127,.032),(.132,.033),(.140,.032),(.146,.0305),(.15,.031),(.156,.030),(.161,.029),(.169,.026),(.177,.020),(.183,.014),(.186,.0125)],.009)
    lathe('label',[(.071,.0322),(.075,.0325),(.121,.0327),(.129,.0324)])
    lathe('ridge',[(t,r) for t,r in [(-.00045,.0319),(0,.0325),(.00045,.0319)]])
    obj('board_face',[(-.5,-.5,0),(.5,-.5,0),(.5,.5,0),(-.5,.5,0),(0,0,-.01)],[(0,1,2),(0,2,3),(1,0,4),(2,1,4),(3,2,4),(0,3,4)],[(0,0),(1,0),(1,1),(0,1),(.5,.5)])

