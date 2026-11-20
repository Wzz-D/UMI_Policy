"""Replay generated futures beside recorded wrist images in the anchor frame."""
import argparse
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
import numpy as np
from PIL import Image, ImageDraw
from wzz_dp.data import Dataset, SIDES, archive

STYLES = {'hold':('Hold','#707070','--'),'target':('Demo','#187074','-'),
          'prediction':('DP','#cc501d','-')}


def panel(z,i,folder,track=False,styles=None):
    t = np.arange(1,17)/10
    styles = STYLES if styles is None else styles
    fig = plt.figure(figsize=(15,5.4),dpi=105,layout='constrained')
    traces=[]
    for k,side in enumerate(SIDES):
        axes = [fig.add_subplot(2,6,k*6+j+1,projection='3d' if j==0 else None) for j in range(6)]
        for name,(label,color,ls) in styles.items():
            vals=z[name][i]
            if vals.ndim==3:
                vals=vals[0]
            v=vals.reshape(16,2,13)[:,k]
            xyz=np.vstack([np.zeros(3),v[:,:3]])*1000
            axes[0].plot(*xyz.T,c=color,ls=ls,marker='.',markersize=2)
            axes[0].scatter(*xyz[-1],c=color,s=12)
            if track:
                traces.append((axes[0],xyz[1:],color))
            a,b=v[:,3:6],v[:,6:9]
            a=a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
            b=b-a*(a*b).sum(-1,keepdims=True)
            b=b/np.maximum(np.linalg.norm(b,axis=-1,keepdims=True),1e-9)
            trace=a[:,0]+b[:,1]+np.cross(a,b)[:,2]
            angle=np.degrees(np.arccos(np.clip((trace-1)/2,-1,1)))
            for ax,y in zip(axes[1:],[angle,*v[:,9:].T]):
                ax.plot(t,y,c=color,ls=ls,lw=1.6)
                if track:
                    traces.append((ax,np.stack([t,y],axis=1),color))
        axes[0].set(xlabel='x',ylabel='y',zlabel='z',title=side.capitalize()+' path (mm)')
        lim=[getattr(axes[0],'get_'+s+'lim')() for s in 'xyz']
        radius=max(max(v)-min(v) for v in lim)/2
        for axis,extent in zip('xyz',lim):
            middle=np.mean(extent)
            getattr(axes[0],'set_'+axis+'lim')(middle-radius,middle+radius)
        for ax,title in zip(axes[1:],['Angle from anchor (deg)','Joint 0 (deg)','Joint 1 (deg)',
                                       'Finger 0 (counts)','Finger 1 (counts)']):
            ax.set(xlabel='Future (s)',title=title)
            ax.grid(alpha=.18)
    handles=[plt.Line2D([],[],color=c,ls=ls,label=label) for label,c,ls in styles.values()]
    fig.legend(handles=handles,loc='outside upper right',ncol=len(handles),fontsize=9)
    fig.suptitle(f"{z['record'][i]}  |  anchor {z['anchor_ns'][i]}",x=.025,ha='left',fontsize=12)
    out=folder/f'{i:04d}.png'
    fig.savefig(out)
    markers=[[] for _ in t]
    height=fig.canvas.get_width_height()[1]
    for ax,points,color in traces:
        if points.shape[1]==3:
            x,y,_=proj3d.proj_transform(*points.T,ax.get_proj())
            points=np.stack([x,y],axis=1)
        for n,(x,y) in enumerate(ax.transData.transform(points)):
            markers[n].append((x,height-y,color))
    plt.close(fig)
    return out,markers


def contact_sheet(dataset,record,out):
    k=dataset.names.index(record)
    d=dataset.records[k]
    offset=dataset.ends[k-1] if k else 0
    times=d['grid'][d['anchor']]
    idx=np.unique(np.searchsorted(times,np.arange(times[0],times[-1],1_500_000_000))).tolist()
    canvas=Image.new('RGB',(6*240,((len(idx)+5)//6)*110),'white')
    draw=ImageDraw.Draw(canvas)
    for n,j in enumerate(idx):
        s=dataset[offset+j]
        x,y=n%6*240,n//6*110
        for side in range(2):
            im=Image.fromarray(s['rgb'][2+side])
            im.thumbnail((120,85))
            canvas.paste(im,(x+120*side,y))
        draw.text((x+3,y+85),f'idx {offset+j}   {(times[j]-times[0])/1e9:.1f}s',fill='black')
    canvas.save(out)


def frames(dataset,z,i,chart,markers,out,error_label='DP'):
    k=dataset.names.index(str(z['record'][i]))
    d=dataset.records[k]
    anchor=int(np.searchsorted(d['grid'],z['anchor_ns'][i]))
    assert d['grid'][anchor]==z['anchor_ns'][i]
    out.mkdir(parents=True,exist_ok=True)
    chart=Image.open(chart).convert('RGB')
    original=chart.size
    chart.thumbnail((1400,550))
    for n in range(17):
        canvas=Image.new('RGB',(1400,840),'white')
        for s,side in enumerate(SIDES):
            cid,f=d['refs'][anchor+n,s]
            key=dataset.cache/'rgb-v1'/(d['hashes'][cid]+'.zip')
            with Image.open(io.BytesIO(archive(key).read(f'{side}/{f}'))) as im:
                im=im.resize((360,270))
                canvas.paste(im,(310+420*s,0))
        canvas.paste(chart,((1400-chart.width)//2,290))
        draw=ImageDraw.Draw(canvas)
        draw.text((330,274),f'Left wrist                         Recorded future +{n/10:.1f} s',fill='black')
        draw.text((750,274),'Right wrist',fill='black')
        # Display instantaneous pose error at this point on the recorded future.
        if n:
            e=z['prediction'][i,0,n-1].reshape(2,13)[:,:3]-z['target'][i,n-1].reshape(2,13)[:,:3]
            l,r=np.linalg.norm(e,axis=1)*1000
            for x,y,color in markers[n-1]:
                x=x*chart.width/original[0]+(1400-chart.width)//2
                y=y*chart.height/original[1]+290
                draw.ellipse((x-3,y-3,x+3,y+3),fill=color,outline='white')
            draw.text((410,810),f'{error_label} position error at +{n/10:.1f} s: left {l:.1f} mm  /  right {r:.1f} mm',
                      fill='black')
        canvas.save(out/f'{n:02d}.jpg',quality=90)


def challenge_window(z, metrics, ds):
    def score(group):
        e=group['errors']
        return sum(sum(e['prediction']['mean_16'][s][m] for s in SIDES)/
                   sum(e['hold']['mean_16'][s][m] for s in SIDES)
                   for m in ('position_mm','rotation_deg'))/2
    name=max(metrics['sessions'],key=lambda k:score(metrics['sessions'][k]))
    ids=np.flatnonzero(z['record']==name)
    gt=z['target'][ids].reshape(-1,16,2,13)[...,:3]
    pred=z['prediction'][ids,0].reshape(-1,16,2,13)[...,:3]
    gap=(np.linalg.norm(pred-gt,axis=-1)-np.linalg.norm(gt,axis=-1)).mean((1,2))*1000
    desired=np.quantile(gap,.9)
    d=ds.records[ds.names.index(name)]
    for j in np.argsort(np.abs(gap-desired)):
        i=int(ids[j])
        anchor=int(np.searchsorted(d['grid'],z['anchor_ns'][i]))
        if all(f'{side}/{n}' in archive(ds.cache/'rgb-v1'/(d['hashes'][cid]+'.zip')).NameToInfo
               for frame in d['refs'][anchor:anchor+17] for side,(cid,n) in zip(SIDES,frame)):
            return dict(index=i,record=name,anchor_ns=int(z['anchor_ns'][i]),regret_mm=float(gap[j]),
                        target_p90_mm=float(desired))
    raise ValueError('No replayable challenge window')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--indices',nargs='+',type=int)
    p.add_argument('--sheet',help='Make a time-indexed validation contact sheet')
    p.add_argument('--video-frames',action='store_true')
    p.add_argument('--challenge',action='store_true',help='Worst validation session, near p90 excess position error')
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    if a.sheet:
        contact_sheet(Dataset('pick_and_place','validation'),a.sheet,a.output/(a.sheet+'.jpg'))
    else:
        with np.load(a.samples) as f:
            z={k:f[k] for k in f.files}
        ds=Dataset('pick_and_place','validation') if a.video_frames or a.challenge else None
        if a.challenge:
            selected=challenge_window(z,json.loads(a.samples.with_name('metrics.json').read_text()),ds)
            (a.output/'challenge.json').write_text(json.dumps(selected,indent=2))
            a.indices=[selected['index']]
        for i in a.indices or range(len(z['index'])):
            chart,markers=panel(z,i,a.output,track=a.video_frames)
            if ds is not None:
                frames(ds,z,i,chart,markers,a.output/f'frames-{i:04d}')
