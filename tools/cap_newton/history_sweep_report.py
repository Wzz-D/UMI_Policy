"""Build the exposure-matched cap-opening report from validated checkpoint metrics."""
import argparse
import json
import os
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from history_sweep_eval import CHANNELS, emit, table


FINAL_DRAWS = 240_000
MEANS = ('all_mm', 'all_deg', 'active_mm', 'active_deg')


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def rate(row, method, metric):
    return next(v['rate'] for v in row['rates']
                if (v['method'],v['pool'],v['metric'])==(method,'full',metric))


def phase(config):
    if config.endswith('-nostatic'):
        return 'remove_static'
    return 'batch_lr' if config.endswith('-h1_0') else 'history'


def factor_curves(out, rows, finalists, static_parent):
    """Plot each seed-42 validation arm against its own experimental control."""
    data={}
    for r in rows:
        if r['seed']==42 and r['split']=='validation':
            data.setdefault(r['config'],[]).append(r)
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained',sharex=True)
    panels=axes.ravel()
    def plot(ax,name,label,**style):
        series=sorted(data[name],key=lambda r:r['draws'])
        ax.plot([r['draws']/1000 for r in series],[r['score'] for r in series],
                marker='o',ms=3,label=label,**style)
    colors={12:'#245b99',64:'#8e4b16',128:'#17836c',192:'#8a5591'}
    for name in sorted(data,key=lambda n:(data[n][0]['batch'],n)):
        if phase(name)=='batch_lr':
            b=data[name][0]['batch']
            high='-lr4-' in name
            plot(panels[0],name,f"batch {b} / {4 if high else 2}e-4",
                 color=colors[b],linestyle='--' if high else '-')
    panels[0].set_title('Effective batch and policy learning rate')
    for i,parent in enumerate(finalists,1):
        prefix=parent.split('-h')[0]
        for name in sorted(data):
            if name.startswith(prefix+'-h') and phase(name)!='remove_static':
                lags=data[name][0]['obs_lags']
                plot(panels[i],name,'['+', '.join(f'{-lag/10:g}' if lag else '0' for lag in lags)+'] s')
        panels[i].set_title(f'Observation times | batch {data[parent][0]["batch"]}, LR {prefix.split("-lr")[1]}e-4')
    plot(panels[3],static_parent,'All common anchors',color='#245b99')
    plot(panels[3],static_parent+'-nostatic','Stationary draws replaced',color='#ae5127',linestyle='--')
    panels[3].set_title('Stationary-window comparison')
    h=next(iter(data.values()))[0]['h20_score']
    for ax in panels:
        ax.axhline(h,color='#4c4c4c',ls=':',lw=1.1,label='H20k')
        ax.set(xlabel='Windows sampled (thousands)',ylabel='Largest mean pose error / target')
        ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2)
    fig.suptitle('Right-wrist first-step validation across the 17 configurations | lower is better')
    fig.savefig(out/'sweep_curves.png',dpi=155)
    plt.close(fig)


def metadata(row):
    return {key:row[key] for key in ('config','seed','split','step','draws','batch')}


def overview(row):
    return dict(**metadata(row),stage=phase(row['config']),obs_lags=','.join(map(str,row['obs_lags'])),
                score=row['score'],**dict(zip(MEANS,row['means'])),stall=rate(row,'candidate','stall'),
                false_move=rate(row,'candidate','false_move'),qualifies=row['qualifies'],
                beats_H20=row['beats_H20'],beats_active_CV=row['cv_active_both'],goal=row['reaches_goal'],
                windows=row['counts']['all'],common=row['common'],cold_force=row['cold_force'],
                active=row['counts']['active'],quiet=row['counts']['quiet'])


def training_rows(root, settings):
    rows=[]
    for config,seed,batch in sorted(settings):
        by_step={}
        path=root/'jobs'/config/f's{seed}'/'train.log'
        with path.open(encoding='utf8',errors='replace') as f:
            for line in f:
                if not line.startswith('{'):
                    continue
                try:
                    item=json.loads(line)
                except json.JSONDecodeError:
                    continue
                if 'weighted_mse' not in item:
                    continue
                step=item['step']
                assert int(item['draws'])==step*batch
                elapsed=item['elapsed_training_seconds']
                rate=item['draws_per_second']
                start=round(step-elapsed*rate/batch)
                assert 0<=start<step and elapsed>0
                by_step[step]=dict(config=config,seed=seed,step=step,draws=step*batch,
                                   micro_batch=item['micro_batch'],micro_batches=item['micro_batches'],
                                   stage_start_step=start,stage_elapsed_s=elapsed,stage_draws_per_s=rate,
                                   stage_peak_allocated_bytes=item['peak_allocated_bytes'],
                                   stage_peak_reserved_bytes=item['peak_reserved_bytes'],
                                   action_mse=item['action_mse'],weighted_mse=item['weighted_mse'])
        if not by_step:
            raise ValueError(f'No training losses found in {path}')
        # A resumed stage's elapsed timer restarts at zero. Attach it to the
        # committed optimizer step it resumed, excluding preflight and evaluation.
        time_at={0:0.}
        alloc_at={0:0}
        reserve_at={0:0}
        for step in sorted(by_step):
            r=by_step[step]
            start=r['stage_start_step']
            time_at[step]=time_at[start]+r['stage_elapsed_s']
            alloc_at[step]=max(alloc_at[start],r['stage_peak_allocated_bytes'])
            reserve_at[step]=max(reserve_at[start],r['stage_peak_reserved_bytes'])
            r.update(training_seconds=time_at[step],draws_per_second=r['draws']/time_at[step],
                     peak_allocated_bytes=alloc_at[step],peak_reserved_bytes=reserve_at[step])
            rows.append(r)
    return rows


def loss_plot(out, rows, configs):
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for cfg,seed in configs:
        tr=[r for r in rows if r['config']==cfg and r['seed']==seed]
        # Use exposure bins of equal width across effective batch sizes.
        bins={}
        for r in tr:
            bins.setdefault((r['draws']-1)//6000,[]).append(r)
        ordered=[bins[b] for b in sorted(bins)]
        x=[np.mean([r['draws'] for r in bucket])/1000 for bucket in ordered]
        for ax,ch in zip(axes,('weighted_mse','action_mse')):
            ax.plot(x,[np.mean([r[ch] for r in bucket]) for bucket in ordered],label=f'{cfg} s{seed}')
    for ax,title in zip(axes,('Optimized training objective','Unweighted normalized action MSE')):
        ax.set(title=title,xlabel='Training windows sampled (thousands)',yscale='log')
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=7)
    fig.savefig(out/'training.png',dpi=150)
    plt.close(fig)


def validation_plot(out,metrics,configs):
    fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
    baselines=(('H20','--'),('CV',':'),('hold','-.'))
    for cfg,seed in configs:
        rr=sorted((r for r in metrics if (r['config'],r['seed'],r['split'])==(cfg,seed,'validation')),key=lambda r:r['draws'])
        x=[r['draws']/1000 for r in rr]
        for ax,sub,ch in zip(axes.flat[:4],('all','all','active','active'),CHANNELS[:2]*2):
            def value(r,method):
                return next(v[ch] for v in r['rows'] if (v['method'],v['pool'],v['stratum'],v['stat'])==(method,'full',sub,'mean'))
            ax.plot(x,[value(r,'candidate') for r in rr],'-o',ms=3,label=f'{cfg} s{seed}')
            if (cfg,seed)==configs[0]:
                for method,style in baselines:
                    ax.axhline(value(rr[0],method),ls=style,color={'H20':'#03588c','CV':'#91380c','hold':'#555555'}[method],label=method)
            ax.set_title(f"{'All' if sub=='all' else 'Loaded rotation'} | {'position (mm)' if ch==CHANNELS[0] else 'rotation (deg)'}")
        for ax,key,title in zip(axes.flat[4:],('stall','false_move'),('Stall in loaded rotation (%)','False move in quiet windows (%)')):
            ax.plot(x,[100*rate(r,'candidate',key) for r in rr],'-o',ms=3)
            if (cfg,seed)==configs[0]:
                for method,style in baselines:
                    ax.axhline(100*rate(rr[0],method,key),ls=style,color={'H20':'#03588c','CV':'#91380c','hold':'#555555'}[method])
            ax.set_title(title)
    for ax in axes.flat:
        ax.set_xlabel('Training windows sampled (thousands)')
        ax.grid(alpha=.2)
    axes.flat[0].legend(fontsize=6,ncol=2)
    fig.suptitle('First predicted right-hand action (+0.1 s) | validation')
    fig.savefig(out/'validation.png',dpi=150)
    plt.close(fig)


def report(root):
    out=root/'report'
    out.mkdir(exist_ok=True)
    rows=[load(p) for p in sorted((root/'metrics').glob('*/*.json'))]
    frozen=load(root/'frozen.json')
    decision=load(root/'confirmed.json')
    finalist=load(root/'batch-finalists.json')['configs']
    arch=load(root/'architecture.json')['backbone']
    for split in {r['split'] for r in rows}:
        rr=[r for r in rows if r['split']==split]
        for key in ('identity','mask_sha256','index_sha256'):
            assert len({r[key] for r in rr})==1,(split,key)
    ranks=sorted((r for r in rows if (r['draws'],r['seed'],r['split'])==(FINAL_DRAWS,42,'validation')),
                 key=lambda r:(r['score'],r['config']))
    assert len(ranks)==17
    eligible=[r for r in ranks if r['qualifies']]
    chosen=eligible[0]['config'] if eligible else None
    assert frozen['candidate']==decision['candidate']==chosen and frozen['best']==ranks[0]['config']
    assert len(eligible)==frozen['eligible']
    assert [r['config'] for r in ranks if phase(r['config'])=='batch_lr'][:2]==finalist
    repeat=[r for r in rows if (r['draws'],r['seed'],r['split'])==(FINAL_DRAWS,73,'validation')]
    assert [r['config'] for r in repeat]==([chosen] if chosen else [])
    assert bool(repeat and repeat[0]['qualifies'])==decision['replicated']
    test=[r for r in rows if r['split']=='test']
    assert len(test)==int(decision['replicated'])
    if test:
        assert (test[0]['config'],test[0]['seed'],test[0]['draws'])==(chosen,42,FINAL_DRAWS)
        assert test[0]['qualifies']==decision['test_qualifies']
    references=[]
    for path in sorted((root/'reference').glob('*.json')):
        r=load(path)
        if not {'rows','rates','score','config'}.issubset(r):
            continue
        assert r['split']=='validation' and r['seed']==42
        for key in ('identity','mask_sha256','index_sha256'):
            assert r[key]==ranks[0][key]
        references.append(r)
    if references:
        table(out/'previous_reference.csv',[{**overview(r),'stage':'previous_weights'} for r in references])
        table(out/'previous_reference_errors.csv',[dict(**metadata(r),**v) for r in references
                                                   for v in r['rows'] if v['method']=='candidate'])
    train=training_rows(root,{(r['config'],r['seed'],r['batch']) for r in rows})
    at_step={(r['config'],r['seed'],r['step']):r for r in train}
    def resource_summary(r):
        t=at_step[r['config'],r['seed'],r['step']]
        return {k:t[k] for k in ('micro_batch','micro_batches','draws_per_second','training_seconds',
                                  'peak_allocated_bytes','peak_reserved_bytes')}
    def summary(r):
        return dict(**overview(r),**resource_summary(r))
    table(out/'ranking_240k.csv',[dict(rank=i,**summary(r)) for i,r in enumerate(ranks,1)])
    table(out/'checkpoints.csv',[summary(r) for r in rows])
    for key,filename in [('rows','physical_errors.csv'),('rates','movement_rates.csv')]:
        table(out/filename,[dict(**metadata(r),**m) for r in rows for m in r[key]])
    table(out/'training.csv',train)
    first_thousand=sorted((r for r in rows if r['step']==1000 and r['seed']==42 and r['split']=='validation'
                           and phase(r['config'])=='batch_lr'),key=lambda r:r['config'])
    assert len(first_thousand)==8
    table(out/'equal_1000_updates.csv',[summary(r) for r in first_thousand])
    coverage=load(root/'history_sweep_coverage.json')
    assert {r['index_sha256'] for r in rows}=={coverage['sha256']}
    table(out/'dataset_coverage.csv',[dict(dataset=key,**v) for key,v in sorted(coverage['splits'].items())])
    parent=frozen['static_parent']
    pair=[next(r for r in ranks if r['config']==name) for name in (parent,parent+'-nostatic')]
    audit=[load(root/'jobs'/r['config']/'s42/sampling.json') for r in pair]
    for key in ('draws','stationary_draws_in_control','shared_nonstatic_draws',
                'shared_nonstatic_draws_sha256','control_draws_sha256'):
        assert audit[0][key]==audit[1][key],key
    assert audit[0]['draws']==FINAL_DRAWS and audit[0]['replaced_draws']==0
    assert audit[1]['replaced_draws']==audit[0]['stationary_draws_in_control']
    assert audit[1]['shared_nonstatic_draws']+audit[1]['replaced_draws']==FINAL_DRAWS
    emit(out/'stationary_sampling.json',{r['config']:a for r,a in zip(pair,audit)})
    selected=list(dict.fromkeys([(chosen or ranks[0]['config'],42),*((n,42) for n in finalist),
                                  *((r['config'],73) for r in repeat)]))
    loss_plot(out,train,selected)
    validation_plot(out,rows,selected)
    factor_curves(out,rows,finalist,frozen['static_parent'])
    fig,ax=plt.subplots(figsize=(8,7),layout='constrained')
    ax.barh([r['config'] for r in ranks],[r['score'] for r in ranks],
            color=['#167459' if r['qualifies'] else '#52708a' for r in ranks])
    ax.invert_yaxis()
    ax.axvline(ranks[0]['h20_score'],ls='--',color='#282828',label='H seed 42 @ 20k')
    ax.set(xlabel='Largest normalized mean pose error (lower is better)',title='Opening the cap | identical exposure, 240,000 sampled windows')
    ax.legend()
    fig.savefig(out/'ranking.png',dpi=150)
    plt.close(fig)
    best=ranks[0]
    s=['# Cap opening: right-hand first-step prediction','',
       f"All 17 configurations used the {arch} backbone. The 240,000-sample validation ranking uses the same 3,266 anchors, including 391 loaded rotation windows. {best['common']:,} anchors have the complete common 0.6 s history; the remaining {3266-best['common']:,} use boundary padding.",'',
       f"On {best['cold_force']} validation anchor(s) with no in-episode force reading, inference received a zero force history. All comparators and ground truth use the same original measured references. Errors for these anchors are broken out under `cold_force` in the CSVs.",'',
       f"The lowest score was {best['score']:.4f} for **{best['config']}** at {best['step']:,} updates. {len(eligible)} configurations passed both relative gates.",
       '']
    if chosen:
        s.append(f"**{chosen}** was frozen at 240,000 sampled windows. Its seed-73 replication {'passed' if decision['replicated'] else 'missed'} the same two validation gates.")
        repeat_audit=load(root/'jobs'/chosen/'s73/sampling.json')
        first_audit=load(root/'jobs'/chosen/'s42/sampling.json')
        assert repeat_audit['window_stream']['training_seed']==73 and first_audit['window_stream']['training_seed']==42
        assert repeat_audit['control_draws_sha256']!=first_audit['control_draws_sha256']
        s.append('In this sweep seed 73 samples windows from an independent Philox stream. The earlier A/B validation used the historical block-seeding rule: seed 73 restarted the seed-42 window stream 372 draws ahead.')
    else:
        s.append('The sweep ended after seed 42 because all candidates missed at least one relative gate.')
    if test:
        s.append(f"The frozen seed-42 weights were evaluated once on {test[0]['counts']['all']:,} historical test anchors. The relative test gate {'passed' if test[0]['qualifies'] else 'failed'}.")
    s+=['','| Model | Split | Seed | Windows sampled | All mm / deg | Loaded mm / deg | Score |',
        '|---|---|---:|---:|---:|---:|---:|']
    def line(name,split,seed,draws,m,score):
        return f"| {name} | {split} | {seed} | {draws} | {m[0]:.3f} / {m[1]:.3f} | {m[2]:.3f} / {m[3]:.3f} | {score:.3f} |"
    for method,mean in [('H20',best['h20_means']),('CV',best['cv_means'])]:
        s.append(line(method,'validation',42 if method=='H20' else '–','–',mean,max(np.asarray(mean)/[2,.5,2,.5])))
    hold=[r for r in best['rows'] if (r['method'],r['pool'],r['stat'])==('hold','full','mean')]
    hold=[next(r[key] for r in hold if r['stratum']==sub) for sub in ('all','active') for key in CHANNELS[:2]]
    s.append(line('Hold','validation','–','–',hold,max(np.asarray(hold)/[2,.5,2,.5])))
    pick=[best]+([eligible[0]] if eligible and eligible[0]!=best else [])+repeat+test
    for r in pick:s.append(line(r['config'],r['split'],r['seed'],r['draws'],r['means'],r['score']))
    if references:
        s+=['','### Previous weights with the same observation boundaries','',
            'These frozen weights were replayed on the new episode-safe observations with identical inference noise. The selection gates use H20 and constant velocity. The earlier A checkpoint has its own row for direct comparison.','',
            '| Weights | Seed | Updates | Full mm / deg | Loaded mm / deg | Score | Stall (%) | False move (%) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in references+[eligible[0] if eligible else best]:
            v=r['means']
            s.append(f"| {r['config']} | {r['seed']} | {r['step']:,} | {v[0]:.3f} / {v[1]:.3f} | {v[2]:.3f} / {v[3]:.3f} | {r['score']:.3f} | {100*rate(r,'candidate','stall'):.2f} | {100*rate(r,'candidate','false_move'):.2f} |")
        s+=['','[Previous checkpoints on matched observations](previous_reference.csv) · [Six-channel means and P90](previous_reference_errors.csv)','']
    s+=['','### Validation ranking at 240,000 sampled windows','',
        '| Rank | Configuration (s42) | Batch / micro | Updates | Draws | Score | Relative pass | Windows/s | Peak allocated / reserved (GiB) |',
        '|---:|---|---:|---:|---:|---:|:---:|---:|---:|']
    for i,r in enumerate(ranks,1):
        t=resource_summary(r)
        s.append(f"| {i} | {r['config']} | {r['batch']} / {t['micro_batch']} | {r['step']:,} | {r['draws']:,} | {r['score']:.3f} | {'Y' if r['qualifies'] else 'N'} | {t['draws_per_second']:.1f} | {t['peak_allocated_bytes']/2**30:.2f} / {t['peak_reserved_bytes']/2**30:.2f} |")
    s+=['','### Equal optimizer-update comparison','',
        'The original eight batch/LR configurations are also compared at precisely 1,000 optimizer updates. The number of sampled windows differs by effective batch. Throughput covers training and data loading across committed stages. Checkpoint writes, validation and preflight are excluded. Peak memory is the maximum CUDA training allocation or reservation across those stages.','',
        '| Configuration | Batch / micro | Draws @ 1,000 | Score | Windows/s | Peak allocated / reserved (GiB) |',
        '|---|---:|---:|---:|---:|---:|']
    for r in first_thousand:
        t=resource_summary(r)
        s.append(f"| {r['config']} | {r['batch']} / {t['micro_batch']} | {r['draws']:,} | {r['score']:.3f} | {t['draws_per_second']:.1f} | {t['peak_allocated_bytes']/2**30:.2f} / {t['peak_reserved_bytes']/2**30:.2f} |")
    s+=['','### Available histories and stationary windows','',
        '| Pool | Total | Complete 0.6 s history | Stationary (all) | Stationary in complete history |',
        '|---|---:|---:|---:|---:|']
    for key,v in sorted(coverage['splits'].items()):
        s.append(f"| {key} | {v['windows']:,} | {v['complete']:,} | {v['stationary']:,} | {v['complete_stationary']:,} |")
    s+=['','A training window counts as stationary when both wrists stay within 2 mm and 0.5 deg, every joint within 1 deg and each force within 0.2 N of its anchor through all first four future steps. The removal trial excludes only these complete core training windows. The expanded training pool was audited separately. The one-step quiet subset used for false-move scoring has a different definition.','']
    removed=audit[1]['replaced_draws']
    s+=['### Paired stationary-window removal','',
        f"The two seed-42 runs shared the same nonstationary draws in the same order. Removing stationary draws substituted {removed:,} of {FINAL_DRAWS:,} training positions ({100*removed/FINAL_DRAWS:.3f}%). The score went from {pair[0]['score']:.3f} for {parent} to {pair[1]['score']:.3f} after removal.",
        '', '[Draw counts and paired stream hashes](stationary_sampling.json)','']
    reference=eligible[0] if eligible else best
    s+=['',f"### First-step error versus demonstration: {reference['config']}, validation seed 42",'',
        '| Windows | Statistic | Wrist mm | Wrist deg | q0 deg | q1 deg | F0 N | F1 N |','|---|---|---:|---:|---:|---:|---:|---:|']
    for r in reference['rows']:
        if r['method']=='candidate' and r['pool']=='full' and r['stratum'] in ('all','active'):
            s.append('| '+' | '.join([f"{r['stratum']} ({r['n']})",r['stat'],*(f'{r[k]:.3f}' for k in CHANNELS)])+' |')
    s+=['','### Reading the comparisons','',
        'Each prediction starts from inference seed 42. Position uses Euclidean distance and rotation uses geodesic angle. Joint angles and fingertip forces use absolute error. The score is the largest ratio to 2 mm or 0.5 deg across the full set and the loaded-rotation subset. A relative pass requires a strictly lower score than the matched H 20k and lower loaded-rotation errors than constant velocity on both pose measures. A score of 1 or below meets the two absolute mean-error targets on both subsets. Task success requires a separate closed-loop evaluation.','',
        'Loaded rotation requires at least 1 N in absolute value on a current right fingertip and a demonstrated turn of at least 4.2583575 deg. Stall measures the fraction of those anchors with a predicted turn of at most 0.5 deg. Quiet windows have demonstrated travel at most 2 mm and turn at most 0.5 deg; false move measures the fraction exceeding either limit in the prediction. All thresholds refer to the next 0.1 s.','',
        'The common subset uses exactly the same anchors with complete 0.6 s history for every observation spacing. Padded results are shown separately in the CSVs. The matched 240,000-window comparison uses each batch size’s corresponding update count. Validation curves also include the 1,000-update reading for each batch size. Training plots average logged losses in 6,000-draw bins.','',
        '[240k ranking](ranking_240k.csv) · [1,000 equal updates](equal_1000_updates.csv) · [Dataset coverage](dataset_coverage.csv) · [All checkpoints](checkpoints.csv) · [Physical means and P90](physical_errors.csv) · [Stall and false-move counts](movement_rates.csv)','',
        '[All 17 validation curves by experiment](sweep_curves.png) · [Physical error and movement curves](validation.png) · [Training curves](training.png) · [Logged training losses](training.csv) · [Full ranking plot](ranking.png)','']
    (out/'REPORT.md').write_text('\n'.join(s),encoding='utf8')
    emit(out/'decision.json',dict(architecture=arch,frozen=frozen,confirmation=decision,heldout=test[0]['means'] if test else None))
    tmp=root/f'history-report.{os.getpid()}.tmp'
    with tarfile.open(tmp,'w:gz') as archive:
        for path in sorted(out.iterdir()):
            if path.is_file():archive.add(path,arcname=path.name)
    tmp.replace(root/'history-report.tgz')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    report(parser.parse_args().root.resolve())
