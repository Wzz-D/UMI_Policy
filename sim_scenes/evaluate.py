"""Score preselected held-out image pairs against visible, manually localized targets."""
import csv,json
import cv2,numpy as np
from PIL import Image,ImageDraw
from replay import ROOT,OUT,SELECTED,TASKS
from runtime import Scene,SIDES

# At 320 x 240: visible digit identity, landmark, half-width and half-height of the local colour ROI.
DIGITS={
 '008':{
 'left':[(0,192,86,16,8),(3,158,122,12,27),(3,168,102,25,25),(3,159,130,34,29)],
 'right':[(3,160,122,25,28),(3,157,122,25,29),(3,119,116,22,15),(3,176,101,12,8)]},
 '009':{
 'left':[(4,158,134,34,30),(6,168,127,20,12),(5,157,121,10,23),(6,146,161,18,12)],
 'right':[(4,227,106,13,9),(5,168,75,11,7),(5,144,121,23,25),(5,156,133,34,34)]},
 '010':{
 'left':[(0,161,89,27,20),(0,142,79,31,24),(0,154,78,32,25),(0,187,44,16,11)],
 'right':[(4,141,83,27,28),(4,144,101,26,22),(4,166,85,11,25),(4,149,93,4,24)]}}
# Bounds of the bottle wrap, top and bottom edge sampled at both sides and centre.
BANDS=[(105,202,51,57,47,118,121,113),(92,204,79,85,74,146,163,147),
 (91,204,78,83,75,146,162,146),(92,204,78,83,75,146,162,146),
 (87,209,79,91,78,141,160,144),(89,204,73,76,67,137,156,136),
 (89,205,73,82,69,140,157,139),(88,204,74,82,71,140,157,140),
 (90,205,70,78,68,133,152,133),(91,205,72,78,68,137,152,133),
 (91,207,71,78,66,136,151,132),(91,205,68,74,65,134,146,129)]
# Apparent cap centre and half-width, upper edge, lid landmark y, lower edge.
CAPS=[(161,15,118,127,149),(163,16,129,138,158),(161,15,119,129,148),
 (161,18,111,122,149),(160,16,116,126,150),(143,8,110,116,128),
 (160,15,119,127,149),(159,18,127,139,160),(161,16,126,136,157),
 (160,16,125,134,156),(161,16,126,136,157),(161,15,123,133,154)]

def digit_mask(im,info):
    dig,x,y,rx,ry=info
    hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV);h,s,v=cv2.split(hsv)
    if dig==0:color=((h<12)|(h>170))&(s>58)
    elif dig==3:color=(h>16)&(h<40)&(s>64)&(v>103)
    elif dig==4:color=(h>32)&(h<85)&(s>68)
    elif dig==5:color=(h>149)&(h<180)&(s>48)
    else:color=((h>125)|(h<7))&(s>33)&(v<196)
    yy,xx=np.indices(color.shape);roi=((xx-x)/rx)**2+((yy-y)/ry)**2<1.20
    mask=np.uint8(color&roi)
    return mask,(x,y),f'digit{dig}'

def annotation(seq,hand,n,im):
    if seq!='002':return digit_mask(im,DIGITS[seq][hand][n])
    if hand=='left':
        l,r,a,b,c,d,e,f=BANDS[n];mid=int((l+r)/2);inset=int(.10*(r-l))
        p=[(l,a),(mid,b),(r,c),(r-inset,f),(mid,e),(l+inset,d)]
        k=(mid,e);obj='label'
    else:
        x,w,t,cy,b=CAPS[n]
        p=[(x-w+2,t+3),(x-5,t),(x+5,t),(x+w-1,t+4),(x+w,cy+2),(x+w-2,b-3),
           (x+4,b),(x-5,b),(x-w+2,b-3),(x-w,cy+2)]
        k=(x,cy);obj='cap'
    mask=np.zeros(im.shape[:2],np.uint8);cv2.fillPoly(mask,[np.array(p,np.int32)],1)
    return mask,k,obj

def calc():
    rows=[];worst={}
    for record in TASKS:
        seq=record[-3:];task=record.rsplit('_',1)[0];m=Scene(task).m;folder=OUT/record/'samples'
        frames=json.loads((OUT/record/'motion.json').read_text())['frames']
        for n,j in enumerate(SELECTED[seq]):
            if seq=='002' and j==221:continue  # target identity ambiguous among nearby bottles
            for hand in SIDES:
                key=f'{j:03}_{hand}';im=np.array(Image.open(folder/(key+'_real.jpg')).resize((320,240)))
                ref,k,obj=annotation(seq,hand,n,im)
                if not ref.any():raise ValueError(f'Empty reference: {record}/{key}')
                realnames={'cap':['cap_lid']+[f'knurl{i}' for i in range(40)],'label':['main_wrap']}
                ids=[m.geom(z).id+1 for z in realnames.get(obj,[obj+'_color'])]
                ids_image=np.array(Image.open(folder/(key+'_id.png')).resize((320,240),Image.Resampling.NEAREST))
                est=np.isin(ids_image,ids)
                iou=(est&ref).sum()/(est|ref).sum()
                kp=json.loads((folder/(key+'_keypoints.json')).read_text())[obj]
                err=None if kp is None else np.linalg.norm(np.array(kp)/1.5-k)/400
                rows.append(dict(record=record,frame=frames[j]['i'],time_s=(frames[j]['t']-frames[0]['t'])/1e9,hand=hand,
                    target=obj,ref_pixels=int(ref.sum()),sim_pixels=int(est.sum()),IoU=float(iou),
                    landmark_error_diagonal=err,landmark_behind_camera=kp is None))
                for mask,color in [(ref,(96,250,82)),(est,(255,54,172))]:
                    contours,_=cv2.findContours(np.uint8(mask),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(im,contours,-1,color,2)
                cv2.drawMarker(im,k,(96,250,82),cv2.MARKER_CROSS,9,2)
                if kp is not None:
                    xy=(np.array(kp)/1.5).astype(int)
                    if np.max(np.abs(xy))<10000:cv2.drawMarker(im,tuple(xy),(255,54,172),cv2.MARKER_CROSS,9,2)
                Image.fromarray(im).save(folder/(key+'_overlay.jpg'),quality=91)
                worst.setdefault(task,[]).append((iou,im,record,frames[j]['i'],hand,obj))
    with (OUT/'visual_scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summary={}
    for task,lst in worst.items():
        subset=[r for r in rows if r['record'].startswith(task)];a=np.array([r['IoU'] for r in subset])
        # A landmark behind the camera counts as a failure at the threshold.
        b=np.array([np.inf if r['landmark_error_diagonal'] is None else r['landmark_error_diagonal'] for r in subset])
        summary[task]=dict(views=len(a),pairs=len(a)//2,median_iou=float(np.median(a)),
                     median_keypoint_percent_diagonal=float(100*np.median(b)),visible_keypoints=int(np.isfinite(b).sum()),
                     passed=bool(np.median(a)>=.75 and np.median(b)<=.02))
        out=Image.new('RGB',(640,270));draw=ImageDraw.Draw(out)
        for col,(val,im,rec,frame,hand,obj) in enumerate([max(lst,key=lambda v:v[0]),min(lst,key=lambda v:v[0])]):
            out.paste(Image.fromarray(im),(320*col,0));draw.text((320*col+4,245),f'{rec[-3:]} #{frame} {hand} {obj}  IoU {val:.2f}')
        out.save(OUT/(task+'_overlays.jpg'),quality=94)
    (OUT/'visual_summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':calc()

