"""Generate sweep leaderboards, learning curves and final physical validation metrics."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from wzz_dp.experiments.sweep.sweep_score import (FINAL_SEEDS, GROUPS, HANDS, LONG, OLD, ROOT, SCREEN, SESSIONS,
                         checked_score, grid, metric_path, read, run_dir, score, write)

FIELDS=tuple(m for pair in GROUPS.values() for m in pair)
TITLES=('Translation (mm)','Rotation (deg)','Joint 0 (deg)','Joint 1 (deg)','Finger 0 (counts)','Finger 1 (counts)')
OLD_ID='legacy-20k'
CONTROL='b12-lr2-q1'
PALETTE=['#00796b','#c44b21','#705da2','#ae7111','#26719d','#a0527a','#5b7833','#686764']


def dump(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def scalar_row(name,seed,step,noise,s):
    return dict(config=name,training_seed=seed,step=step,ddim_seeds='/'.join(map(str,noise)),
                **{k:s[k] for k in ('total',*GROUPS)},
                **{r[-3:]:m['total'] for r,m in s['sessions'].items()})


def loss_records(path):
    values={}
    if path.exists():
        with path.open(errors='replace') as f:
            for line in f:
                if line.startswith('{"step":'):
                    try:
                        r=json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if 'action_mse' in r:
                        values[r['step']]=(r['action_mse'],r.get('weighted_mse',r['action_mse']),*r['lr'])
    return sorted(values.items())


def style(name,promoted,finalists):
    if name==OLD_ID:
        return dict(color='#121d2e',ls='--',lw=2.1,alpha=.9,zorder=8,label='Previous 20k run')
    if name in finalists:
        j=list(finalists).index(name)
        return dict(color=['#087e73','#c84d29'][j],lw=2.8,zorder=7,label=name)
    if name==CONTROL:
        return dict(color='#446caa',lw=1.7,zorder=5,label=name+' (control)')
    if name in promoted:
        return dict(color='#788da2',alpha=.65,lw=1,zorder=3)
    return dict(color='#a5adb2',alpha=.38,lw=.9,zorder=1)


def curves(out,tracks,losses,promoted,finalists,initial):
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for name,history in losses.items():
        if len(history)<25:
            continue
        x=np.array([k for k,_ in history])/1000
        yy=np.array([v for _,v in history])
        for ax,col in zip(axes,[1,0]):
            smooth=np.convolve(yy[:,col],np.ones(25)/25,mode='valid')
            ax.plot(x[24:],smooth,**style(name,promoted,finalists))
    for ax,title in zip(axes,['Training objective (with joint weight)','Unweighted normalized action MSE']):
        ax.set(title=title,xlabel='Optimizer updates (thousands)',yscale='log',ylabel='250-update moving mean')
        ax.grid(axis='y',alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(out/'training_curves.png',dpi=145)
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(11.4,7),layout='constrained')
    for ax,key,title in zip(axes.flat,['total',*GROUPS],['Selection score','Wrist pose','Two joints on each hand','Four fingertip ADCs']):
        for name,reports in tracks.items():
            if reports:
                ax.plot([s/1000 for s,_ in reports],[r[key] for _,r in reports],
                        marker='.',**style(name,promoted,finalists))
        ax.axhline(1,color='#5c6265',ls=':',label='Hold')
        ax.set(title=title,xlabel='Optimizer updates (thousands)',ylabel='Error / hold (lower is better)')
        ax.grid(axis='y',alpha=.18)
    axes[0,0].legend(fontsize=8)
    if initial:
        fig.suptitle(f"Validation from 1k updates | Seed 42, before training: composite score {initial['total']:.2f}")
    fig.savefig(out/'validation_scores.png',dpi=145)
    plt.close(fig)


def channel_curves(out,promoted,finalists):
    for rec in SESSIONS:
        fig,axes=plt.subplots(2,6,figsize=(18,6),layout='constrained')
        for index,name in enumerate([*promoted,OLD_ID]):
            if name==OLD_ID:
                folder,steps=OLD,[2000,5000,10000,20000]
                st=dict(color='#222936',ls='--',lw=2.2,zorder=7)
            else:
                folder=ROOT/'runs'/name/'seed-42'
                steps=[step for step in (*SCREEN,*LONG) if metric_path(folder,step).is_file()]
                st=dict(color=PALETTE[index],lw=2.5 if name in finalists else 1.2,
                        alpha=1 if name in finalists else .74,zorder=6 if name in finalists else 2)
            if not steps:
                continue
            reports=[read(metric_path(folder,s))['sessions'][rec]['errors'] for s in steps]
            for i,hand in enumerate(HANDS):
                for j,field in enumerate(FIELDS):
                    ax=axes[i,j]
                    ax.plot(np.array(steps)/1000,[r['prediction']['mean_16'][hand][field] for r in reports],
                            marker='.',label=name,**st)
                    if name==OLD_ID:
                        ax.axhline(reports[0]['hold']['mean_16'][hand][field],color='#545a5d',ls=':',label='Hold')
                    ax.set_title(hand.capitalize()+' '+TITLES[j],fontsize=10)
                    ax.grid(alpha=.15)
                    if i==1:
                        ax.set_xlabel('Updates (k)')
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=5,fontsize=8)
        fig.savefig(out/f'channels_{rec[-3:]}.png',dpi=125)
        plt.close(fig)


def detail_rows(name,seed,r):
    groups={'all':r['all'],**{rec:g['errors'] for rec,g in r['sessions'].items()}}
    for rec,e in groups.items():
        for model,table in e.items():
            for horizon,sides in table.items():
                for side,metrics in sides.items():
                    yield dict(config=name,training_seed=seed,step=r['step'],
                               ddim_seeds='/'.join(map(str,r['seeds'])),session=rec,
                               windows=r['n'] if rec=='all' else r['sessions'][rec]['n'],
                               estimator=model,horizon=horizon,hand=side,**metrics)


def collect(progress):
    selection=read(ROOT/'selection.json') if (ROOT/'selection.json').exists() else {}
    if not progress and not selection:
        raise ValueError('Final selection pending')
    out=ROOT/('progress' if progress else 'delivery')
    out.mkdir(parents=True,exist_ok=True)
    configs=grid()
    promoted=read(ROOT/'promoted.json') if (ROOT/'promoted.json').exists() else []
    finalists=read(ROOT/'finalists.json') if (ROOT/'finalists.json').exists() else {}
    tracks,losses,leaders,scores,equal,details={},{},[],[],[],[]
    old_scores=[(i,checked_score(metric_path(OLD,i),i)) for i in (2000,5000,10000,20000)]
    tracks[OLD_ID]=old_scores
    losses[OLD_ID]=loss_records(OLD/'train.log')
    scores.extend(scalar_row(OLD_ID,42,k,[42],s) for k,s in old_scores)
    old20=old_scores[-1][1]['total']
    initial=read(ROOT/'initial/score.json') if (ROOT/'initial/score.json').exists() else None
    if initial:
        scores.append(scalar_row('shared-initial',42,0,[42],initial))
    for cfg in configs:
        name=cfg['id']
        folder=run_dir(cfg,42)
        losses[name]=loss_records(folder/'train.log')
        points=[]
        for k in (*SCREEN,*LONG):
            path=metric_path(folder,k)
            if path.is_file():
                s=checked_score(path,k)
                points.append((k,s))
                scores.append(scalar_row(name,42,k,[42],s))
                if cfg['batch']*k==96000:
                    equal.append(dict(samples=96000,**scalar_row(name,42,k,[42],s)))
        tracks[name]=points
        if not points:
            continue
        k,best=min(points,key=lambda t:(t[1]['total'],t[0]))
        last=points[-1][0]
        screening=dict(points).get(12000,{})
        best_file=folder/f'step-{k}.pt'
        if not progress:
            if not best_file.is_file() or not (folder/'resume.pt').is_file():
                raise FileNotFoundError(f'Missing EMA or resume checkpoint in {folder}')
            pending=folder/'best.pt.pending'
            if pending.is_symlink():
                pending.unlink()
            pending.symlink_to(best_file.name)
            pending.replace(folder/'best.pt')
            write(folder/'best_score.json',dict(step=k,ddim_seed=42,checkpoint=best_file.name,**best))
        leaders.append(dict(**cfg,training_seed=42,trained_through=last,draws=last*cfg['batch'],
                            promoted=name in promoted,finalist=name in finalists,screen_12k=screening.get('total',''),
                            screen_pose=screening.get('pose',''),screen_joint=screening.get('joint',''),
                            screen_adc=screening.get('adc',''),
                            best_step=k,best_step_draws=k*cfg['batch'],best_checkpoint=str(best_file.relative_to(ROOT)),
                            weighted_score=best['total'],
                            pose=best['pose'],joint=best['joint'],adc=best['adc'],
                            delta_vs_old_20k=best['total']-old20,pct_vs_old_20k=100*(best['total']/old20-1),
                            beats_hold=best['total']<1))
    if not progress:
        if len(leaders)!=36 or len(equal)!=36 or len(promoted)!=8 or len(finalists)!=2:
            raise ValueError('Incomplete sweep index')
        if any(len(tracks[c['id']])!=(8 if c['id'] in promoted else 5) for c in configs):
            raise ValueError('Missing milestone')
    leaders.sort(key=lambda r:(r['weighted_score'],r['best_step'],r['id']))
    at_12k=sorted((r for r in leaders if r['screen_12k']!=''),key=lambda r:(r['screen_12k'],r['id']))
    screen_order={r['id']:i for i,r in enumerate(at_12k,1)}
    confirmed={f['id']:(i,f) for i,f in enumerate(selection.get('finalists',[]),1)}
    for rank,r in enumerate(leaders,1):
        r['rank_seed42']=rank
        r['rank_12k']=screen_order.get(r['id'],'')
        final_rank,result=confirmed.get(r['id'],('',{}))
        r.update(rank_three_training_seeds=final_rank,three_seed_mean=result.get('mean',''),
                 three_seed_sd=result.get('sd',''),selected=selection.get('winner')==r['id'])
    if leaders:
        dump(out/'leaderboard.csv',leaders)
    if equal:
        dump(out/'equal_96000.csv',sorted(equal,key=lambda r:r['total']))
    if not progress:
        finalrows=[]
        for f in selection['finalists']:
            name=f['id']
            for seed in (42,73,101):
                folder=ROOT/'runs'/name/f'seed-{seed}'
                r=read(folder/f"final-{f['step']}"/'metrics.json')
                details.extend(detail_rows(name,seed,r))
                finalrows.append(dict(**scalar_row(name,seed,f['step'],FINAL_SEEDS,score(r)),
                                      configuration_mean=f['mean'],configuration_sd=f['sd']))
                if seed!=42:
                    for k in (*SCREEN,*LONG):
                        scores.append(scalar_row(name,seed,k,[42],checked_score(metric_path(folder,k),k)))
        legacy=read(ROOT/'legacy-three-seeds/metrics.json')
        details.extend(detail_rows(OLD_ID,42,legacy))
        finalrows.append(dict(**scalar_row(OLD_ID,42,20000,FINAL_SEEDS,score(legacy)),
                              configuration_mean=score(legacy)['total'],configuration_sd=''))
        dump(out/'finalists.csv',finalrows)
        dump(out/'final_errors.csv',details)
        write(out/'selection.json',selection)
    dump(out/'checkpoint_scores.csv',scores)
    with gzip.open(out/'training_losses.csv.gz','wt',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(['config','seed','step','action_mse','weighted_mse','vision_lr','policy_lr'])
        for name,hist in losses.items():
            writer.writerows((name,42,k,*v) for k,v in hist)
        if not progress:
            for name in finalists:
                for seed in (73,101):
                    hist=loss_records(ROOT/'runs'/name/f'seed-{seed}'/'train.log')
                    writer.writerows((name,seed,k,*v) for k,v in hist)
    curves(out,tracks,losses,promoted,finalists,initial)
    if promoted:
        channel_curves(out,promoted,finalists)
    return out,selection,leaders


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--progress',action='store_true',help='Export available curves while the sweep is active')
    args=p.parse_args()
    out,selected,leaders=collect(args.progress)
    print(out,'configurations with validation:',len(leaders),'winner:',selected.get('winner'))

