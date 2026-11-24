"""Register the common drink bottle to the supporting hand and score held-out wrist views."""
import csv
import json
from pathlib import Path
import argparse
import cv2
import numpy as np
from scipy.optimize import least_squares
from calibrate import SIDES,camera_points,frames,project

# Approximate click inside the engaged blue cap, in the 192 x 144 audit images.
# Train 007/008, held-out 005. Visible bounding boxes exclude cropped top edges.
CLICKS={
    'UMI007':{'right':[(38,98,78),(50,97,74),(55,96,77),(60,96,78),(64,96,81)]},
    'UMI008':{'right':[(16,65,27),(21,74,23),(24,87,56),(28,93,82),(32,93,82),(38,99,78)]},
    'UMI005':{'right':[(16,85,56),(21,97,80),(24,99,84),(28,99,88),(32,95,80),(38,97,84)],
              'left':[(16,94,10),(21,92,7),(24,92,8),(28,93,8),(32,92,9),(38,92,8)]}}

def cap_mask(image,x,y):
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(98,62,19),(135,255,255))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,ctr=cv2.connectedComponentsWithStats(mask)
    choices=[i for i in range(1,n) if 8<=stats[i,4]<=1300 and
             stats[i,0]-7<=x<=stats[i,0]+stats[i,2]+7 and stats[i,1]-7<=y<=stats[i,1]+stats[i,3]+7]
    if not choices:return None
    i=min(choices,key=lambda j:np.linalg.norm(ctr[j]-[x,y]))
    return labels==i

def main(samples,calib,output,asset_dir):
    c=json.loads(calib.read_bytes());obs=[]
    for folder in sorted(samples.glob('*/*')):
        dev=folder.parent.name
        if dev not in CLICKS:continue
        fs=[{r[0]:r for r in frames(folder,s,h)} for h,s in enumerate(SIDES)]
        times=json.loads((folder/'thumbnails.json').read_bytes())
        for h,side in enumerate(SIDES):
            for i,x,y in CLICKS[dev].get(side,[]):
                if i not in fs[h]:continue
                j=int(np.argmin(abs(np.array(times[0])-times[h][i])))
                if j not in fs[0] or abs(times[0][j]-times[h][i])>125e6:continue
                image=fs[h][i][1]
                mask=cap_mask(image,x,y)
                if mask is None:continue
                ys,xs=np.where(mask)
                tl=fs[0][j][2];tc=fs[h][i][2]@np.array(c['hands'][side]['tracker_from_camera'])
                obs.append((dev,side,i,np.linalg.inv(tl)@tc,mask,np.array([xs.mean(),ys.mean()]),image))
    train=[r for r in obs if r[0]!='UMI005']
    assert len(train)>=4 and any(r[0]=='UMI005' and r[1]=='right' for r in obs)
    def residual(p,rows):
        return np.array([project(camera_points(r[3],p[None]))[0]-r[5] for r in rows]).ravel()
    # The circular cap has known nominal radius here. The left images constrain lateral position.
    left_cam=np.array(c['hands']['left']['tracker_from_camera'])
    for folder in sorted(samples.glob('*/*')):
        if folder.parent.name in ('UMI007','UMI008'):
            for row in frames(folder,'left',0):
                if row[0] not in (28,32,38):continue
                mask=cap_mask(row[1],94,4)
                if mask is not None:
                    y,x=np.where(mask)
                    train.append((folder.parent.name,'left',row[0],left_cam,mask,np.array([x.mean(),y.mean()]),row[1]))
    p0=left_cam[:3,3]+left_cam[:3,:3]@np.array([0.,-.12,.16])
    fit=least_squares(lambda p:residual(p,train),p0,loss='soft_l1',f_scale=3,max_nfev=400)
    records=[];panels=[]
    for dev,side,i,T,mask,uv,im in obs:
        v=camera_points(T,fit.x[None])[0];xy=project(v[None])[0]
        radius=92*.0146/max(.02,np.linalg.norm(v))
        predicted=np.zeros(mask.shape,np.uint8)
        if v[2]>0 and max(abs(xy))<10000:cv2.circle(predicted,tuple(np.rint(xy).astype(int)),int(round(radius)),1,-1)
        intersection=np.count_nonzero(mask & predicted.astype(bool));union=np.count_nonzero(mask|predicted.astype(bool))
        records.append(dict(device=dev,side=side,frame=i,split='validation' if dev=='UMI005' else 'train',
             cap_center_error_px=float(np.linalg.norm(xy-uv)),cap_visible_silhouette_iou=intersection/union))
        canvas=im.copy()
        for region,col in [(mask,(60,240,65)),(predicted,(0,140,255))]:
            cnt,_=cv2.findContours(region.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas,cnt,-1,col,1)
        panels.append(canvas)
    w=4
    while len(panels)%w:panels.append(np.zeros_like(panels[0]))
    cv2.imwrite(str(output/'cap_projection.jpg'),np.vstack([np.hstack(panels[i:i+w]) for i in range(0,len(panels),w)]))
    with (output/'cap_projection.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=records[0]);wr.writeheader();wr.writerows(records)
    # Same captured appearance on both cameras, using only one training-session crop per texture.
    g=next(samples.glob('UMI008/*'))
    label=cv2.imread(str(g/'frames/left_00038.jpg'))[35:84,74:112]
    table=cv2.imread(str(g/'frames/right_00008.jpg'))[52:74,125:159]
    asset_dir.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(asset_dir/'label.png'),np.tile(cv2.resize(label,(85,128)),(1,3,1)))
    cv2.imwrite(str(asset_dir/'table.png'),cv2.resize(np.vstack([np.hstack([table,table[:,::-1]]),
        np.hstack([table[::-1],table[::-1,::-1]])]),(192,128)))
    summary={'nominal_radius_m':.0146,'center_in_left_tracker_m':fit.x.tolist(),'views':len(obs),
             'held_median_center_px':float(np.median([r['cap_center_error_px'] for r in records if r['split']=='validation'])),
             'held_median_iou':float(np.median([r['cap_visible_silhouette_iou'] for r in records if r['split']=='validation'])),
             'metric':'visible blue-cap mask vs projected circular envelope; engaged cap used as mouth proxy'}
    (output/'bottle_fit.json').write_text(json.dumps(summary,indent=2))
    print(summary)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('samples','calib','output','asset_dir'):p.add_argument(k,type=Path)
    args=p.parse_args();main(args.samples,args.calib,args.output,args.asset_dir)
