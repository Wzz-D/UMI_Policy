"""Render source-time paired preview frames and grid validity around requested events."""
import argparse,bisect,json
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import cv2
from PIL import Image,ImageDraw
from bimanual import load
def render(data,audit,review):
    cv2.setNumThreads(1)
    records={r['record']:load(data/(r['record']+'.json')) for r in load(data/'index.json')}
    points=load(review/'visual_points.json'); chunks={c['id']:c for c in load(audit/'chunks.json')}
    def strip(event):
        rec=records[event['record']]; t=event['after'][0]
        if event['kind']=='tracking_reacquired':t=next((a for a,b in rec['runs'] if a>=t),t)
        times=[f['t'] for f in rec['frames']]
        im=Image.new('RGB',(500,155),'white');dr=ImageDraw.Draw(im)
        dr.text((1,1),f"{event['record']} {event['kind']} {event.get('side','')} {t}",fill='black')
        for i,dt in enumerate((-1.5,-.5,0,.5,1.5)):
            tick=t+int(dt*1e9)
            for j,side in enumerate(('left','right')):
                matches=[]
                for cid in rec['hashes']:
                    v=chunks[cid]['videos']['/'+side+'/camera/video']
                    ix=bisect.bisect_right(v['frame_source_ns'],tick)-1
                    if ix>=0:matches.append((v['frame_source_ns'][ix],cid,v['file'],ix))
                if matches:
                    stamp,cid,name,ix=max(matches)
                    if tick-stamp<=700_000_000:
                        cap=cv2.VideoCapture(str(audit/'chunks'/cid/name));cap.set(cv2.CAP_PROP_POS_FRAMES,ix);ok,f=cap.read();cap.release()
                        if ok:im.paste(Image.fromarray(cv2.cvtColor(cv2.resize(f,(98,49)),cv2.COLOR_BGR2RGB)),(i*100,16+j*50))
            k=bisect.bisect_right(times,tick)-1
            if k>=0 and tick-times[k]<100_000_000:
                s=rec['frames'][k]['sides'];dr.text((100*i,117),f"L{int(s[0]['q'][0])} R{int(s[1]['q'][0])}",fill='black')
            else:dr.text((100*i,117),'grid withheld',fill='red')
            dr.text((100*i,133),str(dt)+'s',fill='black')
        return im
    with ThreadPoolExecutor(4) as ex:
        ims=list(ex.map(strip,points))
    for i in range(0,len(ims),12):
        imgs=ims[i:i+12];page=Image.new('RGB',(1000,155*((len(imgs)+1)//2)),'white')
        for j,img in enumerate(imgs):page.paste(img,((j%2)*500,(j//2)*155))
        page.save(review/f'events_{i:03}.jpg')
if __name__=='__main__':
    import sys;render(*map(Path,sys.argv[1:4]))
