"""CPU-only paired analyses of frozen EMA samples, in physical coordinates."""
import argparse
import gzip
import csv
import shutil
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from wzz_dp.action_targets import CHANNELS, COMBINED, components
from wzz_dp.data import Dataset
from wzz_dp.experiments.sweep.sweep_phases import phase_masks, phase_rows
from wzz_dp.experiments.sweep.sweep_results import FIELDS, detail_rows, dump, loss_records
from wzz_dp.experiments.sweep.sweep_score import FINAL_SEEDS, ROOT, SESSIONS, HANDS, checked_score, read, score, write
from wzz_dp.experiments.targets.target_ablation import CHAMPION, MODES, OUT, SEEDS, STEPS, folder
from wzz_dp.experiments.trajectory.trajectory_replay import STYLES, frames, panel

DEST=OUT/'delivery'
COMBINED_DEST=OUT/'delivery-combined'
GROUPS=('absolute',*MODES)
METRICS=('total','pose','joint','adc','joint_first')
COLORS=('#48505a','#096f78','#c65b20','#77449d')
IDENTITY=('index','record','anchor_ns','target','hold')


def values(path,step,seeds):
    r=read(path/'metrics.json')
    s=checked_score(path/'metrics.json',step,seeds)
    first=0.
    for rec,(w,_) in SESSIONS.items():
        e=r['sessions'][rec]['errors']
        first+=w*mean(e['prediction']['0.1s'][side][m]/e['hold']['0.1s'][side][m]
                      for side in HANDS for m in FIELDS[2:4])
    return r,dict(total=s['total'],pose=s['pose'],joint=s['joint'],adc=s['adc'],joint_first=first)


def check_identity(z,ref):
    for k in IDENTITY:
        np.testing.assert_array_equal(z[k],ref[k],err_msg=k)


def bins(z,mode,seed):
    cols=CHANNELS['joint_delta']
    y=z['target'][:,0,cols]
    delta=np.abs(y-z['hold'][:,0,cols])
    err=np.abs(z['prediction'][:,:,0,:][:,:,cols]-y[:,None]).mean(1)
    for rec in ('all',*SESSIONS):
        keep=np.ones(len(y),bool) if rec=='all' else z['record']==rec
        for j,channel in enumerate(('Lq0','Lq1','Rq0','Rq1')):
            for name,mask in [('<=1',delta[:,j]<=1),('(1,3]',(delta[:,j]>1)&(delta[:,j]<=3)),('>3',delta[:,j]>3)]:
                select=keep&mask
                n=int(select.sum())
                yield dict(mode=mode,seed=seed,session=rec,channel=channel,change_deg=name,n=n,
                           mae_deg=err[select,j].mean() if n else '',hold_deg=delta[select,j].mean() if n else '')


def contact_timing(z,masks,mode,seed):
    # A sustained change relative to this window's observed fingertip reading.
    for rec in ('pick_and_place_008','pick_and_place_009'):
        keep,ph=masks[rec]
        cols=CHANNELS['adc_delta']
        anchor=z['hold'][keep,0,:][:,cols][:,None,:]
        y=z['target'][keep][...,cols]-anchor
        pred=z['prediction'][keep][...,cols]-anchor[:,None]
        valid=(np.abs(y[:,:-1])>=30)&(y[:,:-1]*np.sign(y[:,1:])>=30)&(np.abs(y[:,1:])>=30)
        first=valid.argmax(1)
        sign=np.sign(np.take_along_axis(y,first[:,None,:],axis=1)[:,0])
        crosses=pred*sign[:,None,None,:]>=30
        persistent=crosses[:,:,:-1]&crosses[:,:,1:]
        detected=persistent.any(2)
        lag=(persistent.argmax(2)-first[:,None,:])*100
        for phase in ('grasp','release'):
            for j,ch in enumerate(('L0','L1','R0','R1')):
                take=valid[:,:,j].any(1)&(ph[np.arange(len(ph)),first[:,j]]==phase)
                hits=detected[take,:,j]
                delays=lag[take,:,j][hits]
                yield dict(mode=mode,seed=seed,session=rec[-3:],phase=phase,channel=ch,
                           windows=int(take.sum()),forecasts=hits.size,missed=int(hits.size-hits.sum()),
                           matched=int(hits.sum()),sum_lag_ms=int(delays.sum()),
                           mean_signed_lag_ms=float(delays.mean()) if delays.size else '')


def bounds(z,masks,path,mode,seed):
    ck=torch.load(path/'step-30000.pt',weights_only=False,mmap=True,map_location='cpu')
    assert ck['config'].get('action_target','absolute')==mode
    center=np.array(ck['stats']['action']['center'])[-2:]
    scale=np.array(ck['stats']['action']['scale'])[-2:]
    keep,ph=masks['pick_and_place_010']
    y=z['target'][keep,:,-2:]
    anchor=z['hold'][keep,:,-2:] if 'adc_delta' in components(mode) else 0.
    lo,hi=anchor+center-scale,anchor+center+scale
    floor=np.abs(y-np.clip(y,lo,hi))
    real=np.abs(z['prediction'][keep,:,:,-2:]-y[:,None]).mean(1)
    for label,mask in [('all',np.ones(ph.shape,bool)),('upright',ph=='upright')]:
        for k in range(2):
            yield dict(mode=mode,seed=seed,session='010',phase=label,channel=f'R{k}',points=int(mask.sum()),
                       target_space_lo=center[k]-scale[k],target_space_hi=center[k]+scale[k],
                       out_of_range_fraction=(floor[mask,k]>0).mean(),floor_counts=floor[mask,k].mean(),
                       actual_mae_counts=real[mask,k].mean(),hold_counts=np.abs(y-z['hold'][keep,:,-2:])[mask,k].mean())


def charts(history,loss,groups,dest):
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
    for ax,key in zip(axes.flat,('total','joint_first','adc','pose','joint','loss')):
        for mode,color in zip(groups,COLORS):
            for n,seed in enumerate(SEEDS):
                if key=='loss':
                    hist=loss[mode,seed]
                    x=np.array([k for k,_ in hist])/1000
                    y=np.array([v[1] for _,v in hist])
                    ax.plot(x[24:],np.convolve(y,np.ones(25)/25,'valid'),color=color,alpha=.65,
                            lw=1,label=mode if n==0 else None)
                else:
                    obs=[r for r in history if r['mode']==mode and r['seed']==seed]
                    ax.plot([r['step']/1000 for r in obs],[r[key] for r in obs],'.-',color=color,
                            alpha=.65,lw=1.2,label=mode if n==0 else None)
        if key=='loss':
            ax.set_yscale('log')
        else:
            ax.axhline(1,color='.5',ls=':',label='Hold')
        ax.set_title({'total':'Composite validation','joint_first':'First-step joints','adc':'Fingertip ADC',
                      'pose':'Wrist pose','joint':'Joint score','loss':'Training MSE in each target space'}[key])
        ax.set(xlabel='Updates (k)',ylabel='Normalized MSE' if key=='loss' else 'Error / hold')
        ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8)
    fig.savefig(dest/'curves.png',dpi=155)
    plt.close(fig)


def channel_charts(rows,dest):
    titles=('Wrist position (mm)','Wrist rotation (deg)','q0 (deg)','q1 (deg)',
            'Finger 0 (counts)','Finger 1 (counts)')
    groups=(*GROUPS,COMBINED)
    labels=('Absolute','Joint delta','ADC delta','Joint + ADC delta')
    fig,axes=plt.subplots(2,6,figsize=(16,6.2),layout='constrained')
    for side,axis_row in zip(HANDS,axes):
        for field,title,ax in zip(FIELDS,titles,axis_row):
            data=[r for r in rows if r['hand']==side and r['channel']==field]
            ax.axhline(data[0]['hold'],color='.5',ls=':',label='Hold')
            for mode,label,color in zip(groups,labels,COLORS):
                values=np.array([[r['mae'] for r in data if r['step']==step and r['mode']==mode]
                                 for step in STEPS])
                assert values.shape==(len(STEPS),len(SEEDS))
                x=np.array(STEPS)/1000
                ax.plot(x,values.mean(1),'.-',color=color,lw=1.7,label=label)
                if mode==COMBINED:
                    ax.fill_between(x,values.min(1),values.max(1),color=color,alpha=.12)
            ax.set_title(f'{side.title()} {title}')
            ax.set(xlabel='Updates (k)',ylabel='Mean error' if field==FIELDS[0] else '')
            ax.grid(alpha=.15)
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=5,loc='outside lower center')
    fig.savefig(dest/'channel_curves.png',dpi=150)
    plt.close(fig)


def collect(combined=False):
    dest=COMBINED_DEST if combined else DEST
    groups=(*GROUPS,COMBINED) if combined else GROUPS
    dest.mkdir(exist_ok=True,parents=True)
    raw=CHAMPION/'seed-42/final-30000/samples.npz'
    with np.load(raw) as z:
        ref={k:z[k] for k in IDENTITY}
    masks=phase_masks(ref)
    replay=dict(ref)
    history,final,details,strata,phases,floors,timing=[],[],[],[],[],[],[]
    session_scores=[]
    channel_history=[]
    loss={}
    for mode in groups:
        for seed in SEEDS:
            p=CHAMPION/f'seed-{seed}' if mode=='absolute' else folder(mode,seed)
            loss[mode,seed]=[(k,v) for k,v in loss_records(p/'train.log') if k<=30000]
            for step in STEPS:
                ev=p/f'eval-{step}'
                with np.load(ev/'samples.npz') as z:
                    check_identity(z,ref)
                milestone,v=values(ev,step,(42,))
                history.append(dict(mode=mode,seed=seed,step=step,**v))
                if combined:
                    for side in HANDS:
                        for field in FIELDS:
                            horizon='0.1s' if field in FIELDS[2:4] else 'mean_16'
                            errors=milestone['all']
                            channel_history.append(dict(mode=mode,seed=seed,step=step,hand=side,
                                channel=field,horizon=horizon,mae=errors['prediction'][horizon][side][field],
                                hold=errors['hold'][horizon][side][field]))
            ev=p/'final-30000'
            report,v=values(ev,30000,FINAL_SEEDS)
            with np.load(ev/'samples.npz') as source:
                z={k:source[k] for k in source.files}
            check_identity(z,ref)
            assert np.isfinite(z['prediction']).all() and z['prediction'].shape==(2749,3,16,26)
            final.append(dict(mode=mode,seed=seed,**v))
            if combined:
                session_scores.extend(dict(mode=mode,seed=seed,session=rec,**s)
                                      for rec,s in score(report)['sessions'].items())
            details.extend(detail_rows(mode,seed,report))
            strata.extend(bins(z,mode,seed))
            phases.extend(phase_rows(report,z,masks,mode,seed))
            timing.extend(contact_timing(z,masks,mode,seed))
            floors.extend(bounds(z,masks,p,mode,seed))
            if seed==42:
                replay['prediction' if mode=='absolute' else mode]=z['prediction'][:,1:2]
    controls={r['seed']:r.copy() for r in final if r['mode']=='absolute'}
    for r in final:
        r.update({f'delta_{k}':r[k]-controls[r['seed']][k] for k in METRICS})
    summary=[]
    for mode in groups:
        rows=[r for r in final if r['mode']==mode]
        for k in METRICS:
            diff=[r[f'delta_{k}'] for r in rows]
            summary.append(dict(mode=mode,metric=k,mean=mean(r[k] for r in rows),sd=stdev(r[k] for r in rows),
                                mean_paired_delta=mean(diff),sd_paired_delta=stdev(diff),
                                seeds_improved=sum(d<0 for d in diff)))
    for filename,rows in [('paired_seeds',final),('summary',summary),('validation_history',history),
                          ('physical_errors',details),('joint_change_bins',strata),('phase_errors',phases),('adc_range',floors),
                          ('contact_timing',timing)]:
        dump(dest/(filename+'.csv'),rows)
    if combined:
        comparisons=[]
        for mode in GROUPS:
            for seed in SEEDS:
                candidate=next(r for r in final if r['mode']==COMBINED and r['seed']==seed)
                control=next(r for r in final if r['mode']==mode and r['seed']==seed)
                comparisons.append(dict(control=mode,seed=seed,**{k:candidate[k]-control[k] for k in METRICS}))
        dump(dest/'combined_vs_controls.csv',comparisons)
        dump(dest/'session_scores.csv',session_scores)
        dump(dest/'channel_history.csv',channel_history)
        channel_charts(channel_history,dest)
    with gzip.open(dest/'training.csv.gz','wt',newline='') as f:
        w=csv.writer(f)
        w.writerow(['mode','seed','step','raw_mse','weighted_mse','vision_lr','policy_lr'])
        for (mode,seed),rows in loss.items():
            w.writerows((mode,seed,k,*v) for k,v in rows)
    charts(history,loss,groups,dest)
    manifest=read(ROOT/'delivery/replays.json')
    ds=Dataset('pick_and_place','validation')
    styles={'hold':STYLES['hold'],'target':STYLES['target'],'prediction':('Champion','#50547d','-.'),
            'joint_delta':('Joint delta','#c65b20','-'),'adc_delta':('ADC delta','#38936f','--')}
    if combined:
        replay['absolute']=replay['prediction']
        replay['prediction']=replay[COMBINED]
        styles={'hold':styles['hold'],'target':styles['target'],'absolute':styles['prediction'],
                'joint_delta':styles['joint_delta'],'adc_delta':styles['adc_delta'],
                'prediction':('Joint + ADC delta',COLORS[-1],'-')}
    work=OUT/('replay_work-combined' if combined else 'replay_work')
    work.mkdir(exist_ok=True)
    for clip in manifest:
        i=clip['index']
        assert int(ref['anchor_ns'][i])==clip['anchor_ns'] and ref['record'][i].endswith(clip['session'])
        chart,markers=panel(replay,i,work,track=True,styles=styles)
        name=clip['clip']
        shutil.copyfile(chart,dest/f'{name}.png')
        frames(ds,replay,i,chart,markers,work/name,error_label='Joint + ADC delta' if combined else 'Champion')
    write(dest/'replays.json',manifest)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--combined',action='store_true')
    collect(parser.parse_args().combined)

