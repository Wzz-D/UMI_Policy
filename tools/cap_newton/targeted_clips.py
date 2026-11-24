"""Create 24 synchronized wrist-view replays with prediction and demonstration traces."""
import argparse
import csv
import io
from pathlib import Path
import shutil
import subprocess
import zipfile

import numpy as np
from PIL import Image, ImageDraw


def graph(draw,box,series,step,label):
    x,y,w,h = box
    lo,hi = min(v.min() for v in series),max(v.max() for v in series)
    span = max(hi-lo,.01)
    draw.text((x+2,y),f'{label} [{lo:.1f}, {hi:.1f}]',fill='white')
    for vals,col in zip(series,('#62d3ed','#ffad66','#ce9aff')):
        pts = [(x+j*w/16,y+17+(hi-v)*(h-21)/span) for j,v in enumerate(vals)]
        draw.line(pts,fill=col,width=2)
    xx = x+max(0,step)*w/16
    draw.line((xx,y+15,xx,y+h),fill='silver')


def build(folder,cache,comparison=None):
    output = folder/'clips'
    output.mkdir(exist_ok=True)
    with (folder/'clips.csv').open() as f:
        chosen = list(csv.DictReader(f))
    with np.load(folder/'diagnostic.npz') as z:
        curves = {k:z[k] for k in ('gt','pred','hold')}
        if comparison:
            with np.load(comparison) as earlier:
                for k in ('record','anchor_ns','gt','hold'):
                    np.testing.assert_array_equal(z[k],earlier[k])
                curves['earlier']=earlier['pred']
    bands=[]
    for row in chosen:
        j = int(row['index'])
        name = row['session']
        with np.load(cache/'numeric'/(name+'.npz')) as z:
            i = int(np.searchsorted(z['grid'],int(row['anchor_ns'])))
            ts = z['refs'][i-1:i+17]
            assert int(z['grid'][i]) == int(row['anchor_ns'])
        movie = output/(row['clip'].zfill(2)+'.mp4')
        ff = subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-vcodec','rawvideo',
                  '-pix_fmt','rgb24','-s','800x452','-r','10','-i','-','-an','-threads','2','-c:v','libx264',
                  '-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)],stdin=subprocess.PIPE) if shutil.which('ffmpeg') else None
        mjpeg = None if ff else movie.with_suffix('.mjpg').open('wb')
        thumbs=[]
        with zipfile.ZipFile(cache/'rgb'/(name+'.zip')) as archive:
            for k,refs in enumerate(ts):
                step = k-1
                frame = Image.new('RGB',(800,452),'#171a1d')
                d = ImageDraw.Draw(frame)
                legend='cyan: demonstration   orange: prediction' + ('   purple: old 5k' if comparison else '')
                d.text((8,3),f"{row['clip']}  {name}   {step/10:+.1f} s   {row['phase']}   {legend}",fill='white')
                for h,s in enumerate(('left','right')):
                    im = Image.open(io.BytesIO(archive.read(f'{s}/{refs[h]}'))).convert('RGB')
                    w,hh = im.size
                    size = min(w,hh)
                    box = ((w-size)//2,(hh-size)//2)
                    draw = ImageDraw.Draw(im)
                    draw.rectangle((*box,box[0]+size-1,box[1]+size-1),outline='#4adc69',width=2)
                    im.thumbnail((396,225))
                    frame.paste(im,(h*400+(400-im.width)//2,23))
                    d.text((h*400+5,24),s.upper(),fill='white',stroke_fill='black',stroke_width=1)
                def signal(data, col):
                    if col=='position':
                        return np.r_[0.,np.linalg.norm(data[j,:,1,:3],axis=-1)*1000]
                    return np.r_[curves['hold'][j,0,1,col],data[j,:,1,col]]
                for n,(col,label) in enumerate([('position','Right wrist travel (mm)'),(9,'Right q0 (deg)'),
                                  (10,'Right q1 (deg)'),(11,'Right F0 (N)'),(12,'Right F1 (N)')]):
                    graph(d,(5+n%3*266,249+n//3*100,254,93),
                          [signal(curves[key],col) for key in (('gt','pred','earlier') if comparison else ('gt','pred'))],step,label)
                if k in (1,3,5,9):
                    im = frame.crop((0,23,800,248))
                    im.thumbnail((300,85))
                    thumbs.append(im)
                if ff:
                    ff.stdin.write(frame.tobytes())
                else:
                    frame.save(mjpeg,format='JPEG',quality=93)
        if ff:
            ff.stdin.close()
            if ff.wait()!=0:
                raise RuntimeError('Video encoder failed')
        else:
            mjpeg.close()
        band = Image.new('RGB',(1200,107),'#15191b')
        d=ImageDraw.Draw(band)
        d.text((3,2),f"{row['clip']}  {name}  {row['phase']}        paired left/right at 0, +0.2, +0.4, +0.8 s (green = policy crop)",fill='white')
        for n,im in enumerate(thumbs):
            band.paste(im,(300*n,20))
        bands.append(band)
    for s in range(0,len(bands),4):
        sheet = Image.new('RGB',(1200,428))
        for n,im in enumerate(bands[s:s+4]):
            sheet.paste(im,(0,n*107))
        sheet.save(output/f'panel-{s//4+1}.jpg',quality=92)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('--comparison',type=Path)
    a=p.parse_args()
    build(a.folder,a.cache,a.comparison)
