"""Summarize paired collection-block errors and stability traces from a completed run."""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from score import WEIGHTS
from stability_spec import LATE, RATES

W = np.array(list(WEIGHTS.values()))
COLORS = {'control':'#a34f28','medium':'#16767a','low':'#425fa4','epsilon':'#8c5092'}
HORIZONS = {'first4':slice(0,4),'first':slice(0,1),'0.4s':slice(3,4),
            '0.8s':slice(7,8),'1.6s':slice(15,16),'mean16':slice(0,16)}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_rows(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def block_array(doc):
    return np.stack([doc['blocks'][g] for g in sorted(doc['blocks'])])


def first4(blocks):
    values = blocks[..., :4,:,:].mean(-3)
    return ((values/values[..., -1:,:,:])*W).sum(-1).mean(-1)


def boot_scores(doc, repeats=2000):
    blocks=block_array(doc)
    draws=np.random.default_rng(376).multinomial(len(blocks),np.ones(len(blocks))/len(blocks),size=repeats)
    # Average the four timestamps before reducing over bootstrap draws.
    compact=blocks[:,:,:4].mean(2)
    sums=np.tensordot(draws,compact,axes=(1,0))
    return ((sums/sums[:,-1:])*W).sum(-1).mean(-1)


def logged(folder):
    by_step={}
    path=folder/'train.log' if folder.is_dir() else folder
    for line in path.read_text(encoding='utf-8',errors='replace').splitlines():
        if line.startswith('{"step"'):
            row=json.loads(line)
            by_step[row['step']]=row
    return [by_step[k] for k in sorted(by_step)]


def target_results(root):
    status=root/'targets/state.json'
    if not status.exists():return []
    state=read(status)
    if state['status']=='insufficient_stability':
        return ['','## 扩散目标对照','','两种子观测响应未达到预设的连续性标准，保留条件失效诊断结果。']
    if state['status']!='complete':return []
    rate=state['rate'];rows=[];channels=[]
    lines=['','## 固定学习率的扩散目标对照','',
           '使用相同初始化、抽样与训练预算，分别比较还原后的动作。后期均值覆盖 8k、10k、12k。','',
           '| 训练种子 | x₀ 前四步分数 | ε 前四步分数 | ε 减 x₀ | 配对 95% 区间 |',
           '|---:|---:|---:|---:|---|']
    for seed in (42,73):
        job=f'{rate}-{seed}'
        scores={}; draws={}
        for target,folder in [('x0',root/job),('epsilon',root/'targets'/job)]:
            docs=[read(folder/f'full-{s}.json') for s in LATE]
            scores[target]=np.mean([d['first4'][0] for d in docs])
            draws[target]=np.mean([boot_scores(d)[:,0] for d in docs],axis=0)
            assert all(d['prediction_type']==('sample' if target=='x0' else 'epsilon') for d in docs)
            for s in (5000,*LATE):
                d=read(folder/f'full-{s}.json'); probe=read(folder/f'probe-{s}.json')
                rows.append(dict(target=target,seed=seed,step=s,correct=d['first4'][0],
                                 original=d['original'][0],gap=probe['first4'][1]-probe['first4'][0]))
                values=block_array(d).sum(0)/d['windows']
                for label,sl in HORIZONS.items():
                    for h,v in zip(('left','right'),values[0,sl].mean(0)):
                        channels.append(dict(target=target,seed=seed,step=s,horizon=label,hand=h,**dict(zip(WEIGHTS,v))))
        lo,hi=np.quantile(draws['epsilon']-draws['x0'],[.025,.975])
        lines.append(f"| {seed} | {scores['x0']:.4f} | {scores['epsilon']:.4f} | {scores['epsilon']-scores['x0']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    write_rows(root/'target_comparison.csv',rows)
    write_rows(root/'target_physical_errors.csv',channels)
    fig,ax=plt.subplots(figsize=(8.3,4.4),layout='constrained')
    for target,color in [('x0','#16767a'),('epsilon','#925082')]:
        for seed,ls in [(42,'-'),(73,'--')]:
            part=[r for r in rows if r['seed']==seed and r['target']==target]
            ax.plot([r['step'] for r in part],[r['correct'] for r in part],
                    marker='o',ls=ls,color=color,label=f'{target} · seed {seed}')
    ax.axhline(1,color='#555',lw=1,label='Hold')
    ax.set_title('Training-target comparison · full core validation')
    ax.set_ylabel('First-four physical error relative to hold');style(ax);ax.legend(ncol=3,fontsize=9)
    fig.savefig(root/'target_validation.png',dpi=155);plt.close(fig)
    lines+=['','[扩散目标验证曲线](target_validation.png) · [扩散目标逐手物理误差](target_physical_errors.csv)']
    return lines


def phase_results(root):
    phases=root/'phases'
    if not (phases/'state.json').exists() or read(phases/'state.json')['status']!='complete':
        return []
    state=read(phases/'state.json')
    baseline=read(phases/'core_only/full-5200.json')
    ref=boot_scores(baseline)[:,0]
    core_draws=read(phases/'core_only/exposure.json')['core_indices_sha256']
    rows=[]
    lines=['','## 扩展窗口分阶段短训','',
           f"共同起点为 {state['parent']} 的 5k 完整状态。每组继续 200 次更新，使用相同的 2,400 个核心窗口抽样、相同的核心归一化和推理噪声。各阶段组每步再取两个该阶段的窗口，额外损失占 25%。",
           '时间区间按审核记录划分，拧动候选包含自动识别样本。跨边界的窗口另列。此处只检验短期训练变化。','',
           '| 辅助阶段 | 实际不同窗口数 | 前四步分数 | 相对核心对照差 | 配对 95% 区间 |',
           '|---|---:|---:|---:|---|']
    for folder in sorted(p.parent for p in phases.glob('*/complete')):
        doc=read(folder/'full-5200.json'); exposure=read(folder/'exposure.json')
        assert doc['counts']==baseline['counts'] and exposure['core_indices_sha256']==core_draws
        lo,hi=np.quantile(boot_scores(doc)[:,0]-ref,[.025,.975])
        diff=doc['first4'][0]-baseline['first4'][0]
        lines.append(f"| {folder.name} | {exposure.get('unique_draws',0)} | {doc['first4'][0]:.4f} | {diff:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
        means=block_array(doc).sum(0)/doc['windows']
        for h,values in zip(('left','right'),means[0,:4].mean(0)):
            rows.append(dict(phase=folder.name,hand=h,score=doc['first4'][0],
                             max_aux_channel_outside_range=max(exposure['clipped_fraction']),**dict(zip(WEIGHTS,values))))
    release=read(phases/'release_or_retract/exposure.json')
    max_release=max(release['clipped_fraction'])
    lines+=['',f"撤手或释放分支的 400 次抽样来自 {release['unique_draws']} 个不同窗口。在越界最多的通道，有 {max_release:.1%} 的辅助标签超出冻结核心归一化对应的 DDIM 输出范围。数据阶段与可表示范围都可能影响结果，短训只在核心成功操作上验证。"]
    write_rows(root/'phase_physical_errors.csv',rows)
    lines+=['','[各阶段训练窗口与独立尝试数量](phases/phase_support.csv) · [短训逐手误差与归一化范围核对](phase_physical_errors.csv)']
    return lines


def style(ax, xlabel='Optimizer updates'):
    ax.set_xlabel(xlabel)
    ax.grid(alpha=.2)
    ax.spines[['top','right']].set_visible(False)


def plot(root, jobs, docs):
    fig,(loss,grad,zoom)=plt.subplots(3,1,figsize=(9,8.4),layout='constrained')
    fig2,(levels,obs)=plt.subplots(2,1,sharex=True,figsize=(9,6.4),layout='constrained')
    fig3,physical=plt.subplots(figsize=(9,4.6),layout='constrained')
    for job in jobs:
        rate,seed=job.split('-')
        color=COLORS[rate]
        ls='-' if seed=='42' else '--'
        rows=logged(root/job)
        if not rows:
            continue
        label=f"{RATES.get(rate,rate)} · seed {seed}"
        regular=[r for r in rows if r['step']%10==0 and 'grad_norm_preclip' in r]
        if regular:
            x=np.array([r['step'] for r in regular])
            y=np.array([r['weighted_mse'] for r in regular])
            gn=np.array([r['grad_norm_preclip'] for r in regular])
            kernel=np.ones(20)/20
            loss.plot(x[19:],np.convolve(y,kernel,'valid'),c=color,ls=ls,label=label)
            grad.plot(x[19:],np.convolve(gn,kernel,'valid'),c=color,ls=ls)
        dense=[r for r in rows if 5000<=r['step']<=5500]
        zoom.plot([r['step'] for r in dense],[r['weighted_mse'] for r in dense],
                  c=color,ls=ls,lw=.8,alpha=.85)
        probes=sorted((s,d) for (j,m,s),d in docs.items() if j==job and m=='probe')
        if probes:
            levels.plot([s for s,d in probes],[d['first4'][0] for s,d in probes],c=color,ls=ls)
            levels.plot([s for s,d in probes],[d['first4'][1] for s,d in probes],c=color,ls=':',
                        marker='x' if seed=='73' else None,lw=1)
            obs.plot([s for s,d in probes],[d['first4'][1]-d['first4'][0] for s,d in probes],
                     c=color,ls=ls,marker='.',label=label)
        vals=sorted((s,d['first4'][0]) for (j,m,s),d in docs.items() if j==job and m=='full')
        if vals:
            x,y=zip(*vals)
            physical.plot(x,y,c=color,ls=ls,marker='o',label=label)
    loss.set_title('Training objective and gradient before clipping')
    loss.set_ylabel('Normalized MSE · 200-update mean');loss.set_yscale('log')
    grad.set_ylabel('Gradient norm · 200-update mean');grad.set_yscale('log')
    zoom.set_ylabel('MSE at each update'); zoom.set_yscale('log')
    zoom.axvline(5160,color='#555',ls=':',lw=1)
    zoom.set_title('Original instability interval · dotted marker at update 5,160',fontsize=10)
    levels.set_title('Matched observation test · 480 fixed windows')
    levels.set_ylabel('First-four error relative to hold')
    levels.text(.015,.96,'Dotted lines: shuffled observations',transform=levels.transAxes,va='top',fontsize=9)
    obs.set_ylabel('Shuffled score minus correct score')
    obs.axhline(0,color='#444',lw=.8)
    physical.set_title('Four-step motion prediction · full core validation')
    physical.set_ylabel('Physical error relative to hold')
    physical.axhline(1,color='#444',lw=1,label='Hold')
    physical.axhline(docs['reference','full',5000]['first4'][0],color='#777',ls=':',label='Original 5k')
    for ax in (loss,grad,zoom,levels,obs,physical): style(ax)
    for ax in (loss,obs,physical): ax.legend(fontsize=8,ncol=3)
    for fig_,f in [(fig,'training.png'),(fig2,'conditioning.png'),(fig3,'first4.png')]:
        fig_.savefig(root/f,dpi=155)
        plt.close(fig_)


def main(root, original_log=None):
    jobs=sorted(p.parent.name for p in root.glob('*/complete') if p.parent.name!='reference')
    docs={}
    metrics=[];channels=[];contrasts=[];bands=[];training=[]
    for job in ['reference',*jobs]:
        if job!='reference':
            for r in logged(root/job):
                if 'channel_mse' not in r: continue
                lane=np.asarray(r['channel_mse']).reshape(2,13)
                training.append(dict(job=job,step=r['step'],loss=r['weighted_mse'],
                                     gradient=r['grad_norm_preclip'],policy_lr=r['lr_used'][1],
                                     translation=lane[:,:3].mean(),rotation=lane[:,3:9].mean(),
                                     joints=lane[:,9:11].mean(),force=lane[:,11:13].mean()))
        for mode in ('full','probe'):
            for path in sorted((root/job).glob(mode+'-*.json')):
                d=read(path);s=d['step'];docs[job,mode,s]=d
                scores=boot_scores(d)
                correct=scores[:,0]
                lo,hi=np.quantile(correct,[.025,.975])
                row=dict(job=job,mode=mode,step=s,windows=d['windows'],blocks=len(d['blocks']),
                         first4=d['first4'][0],ci_lo=lo,ci_hi=hi,original=d['original'][0],
                         shuffled_first4='',gap='',gap_ci_lo='',gap_ci_hi='')
                if mode=='probe':
                    gap=scores[:,1]-correct
                    row.update(shuffled_first4=d['first4'][1],gap=d['first4'][1]-d['first4'][0],
                               gap_ci_lo=np.quantile(gap,.025),gap_ci_hi=np.quantile(gap,.975))
                    for method,value in zip(d['methods'],d['first4']):
                        contrasts.append(dict(job=job,step=s,method=method,first4=value))
                else:
                    means=block_array(d).sum(0)/d['windows']
                    for window,sl in HORIZONS.items():
                        for method,vals in zip(d['methods'],means):
                            for hand,values in zip(('left','right'),vals[sl].mean(0)):
                                channels.append(dict(job=job,step=s,horizon=window,hand=hand,method=method,
                                                     **dict(zip(WEIGHTS,values))))
                metrics.append(row)
    for job in jobs:
        ref='control-'+job.split('-')[1]
        ds=[docs[job,'full',s] for s in LATE]
        if (ref,'full',LATE[0]) not in docs:continue
        pairs=[docs[ref,'full',s] for s in LATE]
        for a,b in zip(ds,pairs):
            assert a['counts']==b['counts']==docs['reference','full',5000]['counts']
        boot=np.mean([boot_scores(d)[:,0] for d in ds],axis=0)
        mean=np.mean([d['first4'][0] for d in ds])
        for name,other,val in [(ref,np.mean([boot_scores(d)[:,0] for d in pairs],axis=0),
                                 np.mean([d['first4'][0] for d in pairs])),
                                ('original-5k',boot_scores(docs['reference','full',5000])[:,0],
                                 docs['reference','full',5000]['first4'][0])]:
            low,high=np.quantile(boot-other,[.025,.975])
            bands.append(dict(job=job,reference=name,delta=mean-val,ci_lo=low,ci_hi=high))
    for name,rows in [('validation.csv',metrics),('channel_errors.csv',channels),('paired.csv',bands),
                      ('condition_changes.csv',contrasts),('training.csv',training)]:
        write_rows(root/name,rows)
    plot(root,jobs,docs)
    lines=['# 开盖核心集训练稳定性','',
           '验证集共有 3,266 个窗口、13 个连续采集组。主指标是未来 0.1–0.4 秒四步平均的相对保持误差，越低越好。条件打乱实验使用固定的 480 个窗口、推理种子 42、同一噪声和原样本的解码参考点。','',
           '| 学习率 | 种子 | 5k | 8k | 10k | 12k | 后三个时刻均值 | 三次打乱观测分别增加的误差 |',
           '|---|---:|---:|---:|---:|---:|---:|---|']
    for job in jobs:
        vals=[docs[job,'full',s]['first4'][0] for s in (5000,*LATE)]
        gaps=[docs[job,'probe',s]['first4'][1]-docs[job,'probe',s]['first4'][0] for s in LATE]
        rate,seed=job.split('-')
        lines.append('| '+ ' | '.join([RATES.get(rate,rate),seed,*[f'{v:.4f}' for v in vals],
                     f'{np.mean(vals[1:]):.4f}',', '.join(f'{v:.4f}' for v in gaps)])+' |')
    chosen=read(root/'selection.json').get('repeat')
    if chosen:
        lines+=['',f'初筛进入配对复验的策略学习率为 {RATES[chosen]}。']
        for seed in (42,73):
            name=f'{chosen}-{seed}'
            if name not in jobs: continue
            diff=next(x['delta'] for x in bands if x['job']==name and x['reference']==f'control-{seed}')
            lines.append(f'种子 {seed} 相较同种子原学习率，8k、10k、12k 平均前四步分数变化 {diff:+.4f}。')
    lines+=['','历史 5k、10k 权重重新得到前四步分数 '+', '.join(f"{docs['reference','full',s]['first4'][0]:.4f}" for s in (5000,10000))+
            '。本轮将连续三个评估点打乱后分数均增加超过 0.02 作为有实际幅度的观测响应。','',
            '按连续采集组配对重采样 2,000 次。负差值代表该配置在同一批验证窗口上的误差更低。','',
            '| 配置 | 对照 | 后期平均分差 | 95% 区间 |','|---|---|---:|---|']
    for row in bands:
        if row['job']!=row['reference']:
            lines.append('| {job} | {reference} | {delta:.4f} | [{ci_lo:.4f}, {ci_hi:.4f}] |'.format(**row))
    if chosen:
        original=docs['reference','full',5000]
        def physical(doc,idx=0):
            return (block_array(doc).sum(0)[idx,:4]/doc['windows']).mean(0)
        by_hand={'保持':physical(original,-1),'旧 5k':physical(original)}
        for seed in (42,73):
            name=f'{chosen}-{seed}'
            if name in jobs:
                by_hand[f'{RATES[chosen]} 种子 {seed} 后期平均']=np.mean(
                    [physical(docs[name,'full',s]) for s in LATE],0)
        lines+=['','## 前四步逐手物理误差','',
                '| 模型 | 手 | 平移 mm | 旋转 ° | q0 ° | q1 ° | 指尖 0 N | 指尖 1 N |',
                '|---|---|---:|---:|---:|---:|---:|---:|']
        for label,values in by_hand.items():
            for hand,row in zip(('左','右'),values):
                lines.append('| '+' | '.join([label,hand,*[f'{v:.3f}' for v in row]])+' |')
    if original_log is not None:
        old={r['step']:r['weighted_mse'] for r in logged(original_log)}
        control=logged(root/'control-42')
        paired=[(r['step'],abs(r['weighted_mse']-old[r['step']])) for r in control if r['step'] in old]
        match=sum(diff==0 for _,diff in paired)
        lines+=['','## 原配置复现','',
                f'旧日志与新对照共有 {len(paired)} 个可配对步数，{match} 个记录的 loss 完全一致。最大绝对差 {max(v for _,v in paired):.6g}。','',
                '| 配置 | 5,000–5,500 步中 loss 最高的步数 | 峰值 loss | 当步裁剪前梯度范数 |',
                '|---|---:|---:|---:|']
        for job in jobs:
            peak=max((r for r in logged(root/job) if 5000<=r['step']<=5500),key=lambda r:r['weighted_mse'])
            lines.append(f"| {job} | {peak['step']} | {peak['weighted_mse']:.5f} | {peak['grad_norm_preclip']:.3f} |")
    replay_rows=[]
    for trace in sorted(root.glob('replay-*/trace.json')):
        for row in read(trace):
            i=int(np.argmax(row['sample_mse']))
            replay_rows.append(dict(job=trace.parent.name.removeprefix('replay-'),step=row['step'],
                               loss=row['loss'],top_sample_fraction=row['sample_mse'][i]/sum(row['sample_mse']),
                               top_diffusion_time=row['diffusion_time'][i],top_record=row['record'][i],
                               top_anchor_ns=row['anchor_ns'][i],**row['gradient_by_module']))
    if replay_rows:
        write_rows(root/'spike_replay.csv',replay_rows)
        lines+=['','## 5,160 步回放','',
                '从各自 5k 的完整状态重新执行 161 次更新。回放程序核对了六个步数的损失与裁剪前梯度范数。下表的贡献是单个窗口占该批次损失的比例。','',
                '| 配置 | 最大单窗贡献 | 该窗扩散时刻（0–49） | U-Net 梯度范数 | 视觉主干梯度范数 |',
                '|---|---:|---:|---:|---:|']
        for row in replay_rows:
            if row['step']==5160:
                lines.append('| {job} | {top_sample_fraction:.1%} | {top_diffusion_time} | {unet:.3f} | {vision:.3f} |'.format(**row))
    lines+=target_results(root)
    lines+=phase_results(root)
    if (root/'phases/state.json').is_file() and read(root/'phases/state.json')['status']=='complete':
        target='ε' if read(root/'phases/state.json')['parent'].startswith('targets/') else 'x₀'
        blurb=f'阶段短训采用复验后的策略学习率 {RATES[chosen]}、视觉学习率 1e-5、batch 12 和 {target} 目标。'
        if all(next(b['delta'] for b in bands if b['job']==f'{chosen}-{s}' and b['reference']==f'control-{s}')<0 for s in (42,73)):
            blurb+='降低学习率在两个种子上都改善了后期平均前四步误差。'
        lines[2:2]=[blurb+'旧 5k 权重继续作为基准。','']
    lines+=['','[训练损失及梯度](training.png) · [观测打乱对照](conditioning.png) · [前四步误差](first4.png) · [左右手逐通道误差](channel_errors.csv) · [验证得分与区间](validation.csv)']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path)
    p.add_argument('--original-log',type=Path)
    p.add_argument('--wait',action='store_true',help='Wait for the tmux dispatcher to finish')
    p.add_argument('--wait-all', action='store_true',help='Include gated target and phase comparisons')
    args=p.parse_args()
    while args.wait or args.wait_all:
        state=read(args.root/'state.json')
        if state['status']=='complete':
            phase_state=args.root/'phases/state.json'
            if not args.wait_all or (phase_state.exists() and read(phase_state)['status'] in ('complete','deferred_until_stable')):
                break
            for branch in ('targets','phases'):
                marker=args.root/branch/'state.json'
                if marker.exists():
                    run=read(marker)
                    if not run.get('active') and any(n>=2 for n in run.get('failures',{}).values()):
                        raise SystemExit(f'{branch} stopped; inspect its worker log.')
        if not state.get('active') and any(n>=2 for n in state.get('failures',{}).values()):
            raise SystemExit('Dispatcher stopped; inspect the failing worker log.')
        time.sleep(30)
    main(args.root,args.original_log)

