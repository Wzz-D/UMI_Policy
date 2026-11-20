"""Physical phase errors and paired replays for the old and newly selected checkpoint."""
import argparse
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from wzz_dp.experiments.sweep.sweep_results import FIELDS, dump
from wzz_dp.experiments.sweep.sweep_score import HANDS, OLD, ROOT, SESSIONS, read, write
from wzz_dp.experiments.trajectory.trajectory_eval import error_arrays
from wzz_dp.experiments.trajectory.trajectory_replay import Dataset, STYLES, archive, frames, panel

HORIZONS={'mean_16':None,'0.1s':0,'0.8s':7,'1.6s':15}


def phase_intervals(record, annotations):
    if record in annotations['special']:
        return annotations['special'][record]
    blocks = []
    for approach, lift, placement, released in annotations['standard'][record]:
        blocks.extend([(approach, lift, 'grasp'), (lift, placement, 'carry'),
                       (placement, released, 'release')])
    blocks.extend(annotations['additional'][record])
    # Reviewed handoff labels take precedence where two intervals overlap.
    blocks.extend((a, b, 'handoff') for a, b in annotations['handoffs'][record])
    return blocks


def phase_masks(reference):
    annotations = read(Path(__file__).with_name('phase_labels.json'))
    masks={}
    for rec in SESSIONS:
        mask=reference['record']==rec
        times=reference['anchor_ns'][mask]
        ticks,rem=np.divmod(times-times[0],100_000_000)
        if rem.any():
            raise ValueError('Misaligned validation timestamps')
        future = (ticks[:,None]+np.arange(1,17))/10
        labels = np.full(future.shape, 'other', dtype='<U16')
        for start, end, name in phase_intervals(rec[-3:], annotations):
            labels[(future >= start) & (future < end)] = name
        masks[rec]=mask,labels
    return masks


def load(path):
    with np.load(path/'samples.npz') as f:
        return {k:f[k] for k in f.files}


def phase_rows(report,arrays,masks,name,seed):
    rows=[]
    for policy,e in error_arrays(arrays).items():
        e=e.mean(axis=1)  # average absolute/geodesic error across inference seeds
        for rec,(mask,labels) in masks.items():
            err=e[mask]
            for ph in np.unique(labels):
                for horizon,j in HORIZONS.items():
                    select=labels==ph
                    values=err[select] if j is None else err[select[:,j],j]
                    if not len(values):
                        continue
                    for side,hand in enumerate(HANDS):
                        rows.append(dict(config=name,training_seed=seed,step=report['step'],
                                         ddim_seeds='/'.join(map(str,report['seeds'])),session=rec[-3:],
                                         phase=ph,horizon=horizon,estimator=policy,hand=hand,forecast_points=len(values),
                                         **dict(zip(FIELDS,values[:,side].mean(0).tolist()))))
    return rows


def focus(rows,champ):
    models=[('Hold','legacy-20k','hold'),('Previous 20k','legacy-20k','prediction'),('Selected',champ,'prediction')]
    results=[]
    fig,axes=plt.subplots(1,3,figsize=(14,4.3),layout='constrained',
                          gridspec_kw={'width_ratios':[1.3,1.2,1]})
    def row(name,est,rec,ph,h,hand):
        return next(r for r in rows if (r['config'],r['training_seed'],r['estimator'],r['session'],r['phase'],
                    r['horizon'],r['hand'])==(name,42,est,rec,ph,h,hand))
    for i,(label,name,est) in enumerate(models):
        grasp=[np.mean([row(name,est,r,'grasp','0.1s',side)[m] for r in ('008','009')])
               for side in HANDS for m in FIELDS[2:4]]
        handoff=[]
        for metrics in [(FIELDS[0],),(FIELDS[1],),FIELDS[2:4],FIELDS[4:6]]:
            handoff.append(np.mean([row(name,est,r,'handoff','mean_16',side)[m]/
                                    row(name,'hold',r,'handoff','mean_16',side)[m]
                                    for r in ('008','009') for side in HANDS for m in metrics]))
        upright=[row(name,est,'010','upright','mean_16','right')[m] for m in FIELDS[4:]]
        for ax,values in zip(axes,(grasp,handoff,upright)):
            ax.bar(np.arange(len(values))+(i-1)*.24,values,.24,label=label,
                   color=('#a1a3a4','#715da8','#137f78')[i])
        results.append(dict(model=label,grasp_q_deg=np.mean(grasp),handoff_position_ratio=handoff[0],
                            handoff_rotation_ratio=handoff[1],upright_right_adc0=upright[0],upright_right_adc1=upright[1]))
    for ax,(title,labels,ylabel) in zip(axes,[
            ('008 / 009  |  Grasp at +0.1 s',['L q0','L q1','R q0','R q1'],'Joint MAE (deg)'),
            ('008 / 009  |  Handoff, 16-step mean',['Position','Rotation','Joints','Fingers'],'Error / hold'),
            ('010  |  Board held upright',['R finger 0','R finger 1'],'ADC MAE (counts)')]):
        ax.set(title=title,xticks=np.arange(len(labels)),xticklabels=labels,ylabel=ylabel)
        ax.grid(axis='y',alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncol=3)
    return results,fig


def rendered_index(ds,z,rec,seconds):
    ids=np.flatnonzero(z['record']==rec)
    t=z['anchor_ns'][ids]
    d=ds.records[ds.names.index(rec)]
    for j in np.argsort(np.abs((t-t[0])/1e9-seconds)):
        if abs((t[j]-t[0])/1e9-seconds)>1:
            break
        anchor=int(np.searchsorted(d['grid'],t[j]))
        if all(f'{side}/{frame}' in archive(ds.cache/'rgb-v1'/(d['hashes'][cid]+'.zip')).NameToInfo
               for pair in d['refs'][anchor:anchor+17] for side,(cid,frame) in zip(HANDS,pair)):
            return int(ids[j]),float((t[j]-t[0])/1e9)
    raise ValueError(f'No complete camera window for {rec} at {seconds}s')


def process(out,old,selected,preview=None):
    root=ROOT/'preflight/replay-preview' if preview else ROOT/'replay_work'
    root.mkdir(exist_ok=True,parents=True)
    zold=load(old)
    masks=phase_masks(zold)
    inputs=[('legacy-20k',42,old)]
    if preview:
        champion='preview'
        inputs.append((champion,42,preview))
    else:
        champion=selected['winner']
        for f in selected['finalists']:
            for seed in (42,73,101):
                inputs.append((f['id'],seed,ROOT/'runs'/f['id']/f'seed-{seed}'/f"final-{f['step']}"))
    rows=[]
    for name,seed,folder in inputs:
        z=load(folder)
        for k in ('record','index','anchor_ns','target','hold'):
            np.testing.assert_array_equal(z[k],zold[k])
        r=read(folder/'metrics.json')
        rows.extend(phase_rows(r,z,masks,name,seed))
        if name==champion and seed==42:
            idx=r['seeds'].index(42)
            replay=dict(z,prediction=z['prediction'][:,idx:idx+1])
    idx=read(old/'metrics.json')['seeds'].index(42)
    replay['legacy']=zold['prediction'][:,idx:idx+1]
    dump(out/'phase_errors.csv',rows)
    summary,fig=focus(rows,champion)
    dump(out/'phase_focus.csv',summary)
    fig.savefig(out/'phase_focus.png',dpi=145)
    plt.close(fig)
    ds=Dataset('pick_and_place','validation')
    manifest=[]
    styles={k:STYLES[k] for k in ('hold','target')}
    styles.update(legacy=('Previous 20k','#715da8','-.'),prediction=('Selected','#cc501d','-'))
    for slug,rec,t in [('grasp','009',0.),('handoff','008',33.),('upright','010',14.)]:
        i,actual=rendered_index(ds,replay,'pick_and_place_'+rec,t)
        chart,markers=panel(replay,i,root,track=True,styles=styles)
        shutil.copyfile(chart,out/f'{slug}_traces.png')
        frames(ds,replay,i,chart,markers,root/slug)
        manifest.append(dict(clip=slug,session=rec,anchor_s=actual,index=i,
                             anchor_ns=int(replay['anchor_ns'][i]),training_seed=42,ddim_seed=42))
    write(out/'replays.json',manifest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',type=Path,help='Check rendering on an already evaluated candidate')
    a=p.parse_args()
    out=ROOT/('preflight/visual_qa' if a.preview else 'delivery')
    out.mkdir(parents=True,exist_ok=True)
    process(out,OLD/'eval-20000' if a.preview else ROOT/'legacy-three-seeds',
            {} if a.preview else read(ROOT/'selection.json'),a.preview)

