"""Build the open-task leaderboard, ground-truth tables, learning curves and local delivery."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from sweep40_spec import CONFIGS, STEPS, NOISE, METRICS, LEFT_LIMITS, RIGHT_LIMITS, CONTACT_LIMIT_N, load
from sweep40_select import confirm_dir
from targeted_metrics import write_csv


def draws(k,step):
    return dict(core_draws=step*CONFIGS[k].batch,auxiliary_draws=400 if k=='D' and step>=5200 else 0)


def collect(root,frozen):
    histories={};validation=[]
    runs=[(k,42) for k in CONFIGS]+[(p['config'],73) for p in frozen['finalists']]
    for k,s in runs:
        for step in STEPS:
            v=load(root/f'{k}{s}'/f'eval-{step}.json')
            histories[k,s,step]=v
            c=CONFIGS[k]
            validation.append(dict(config=k,train_seed=s,step=step,noise_seed=42,batch=c.batch,
                                   policy_lr=c.lr,vision_lr=c.vision_lr,first4_loss_weight=c.first4,
                                   **draws(k,step),score=v['score'],**v['component_scores']))
    return histories,validation,runs


def physical_tables(root,out,histories,frozen,release):
    physical=[];phase=[];hold_added=set()
    def add(v,k,s,step,split,stage):
        methods=[(k,v['mean'],v['p90'])]
        if split not in hold_added:
            methods.append(('hold',v['hold_mean'],v['hold_p90']))
            hold_added.add(split)
        for name,mean,p90 in methods:
            for t in mean:
                for h,side in enumerate(('left','right')):
                    for stat,arr in [('mean',mean[t]),('p90',p90[t])]:
                        physical.append(dict(split=split,run_stage=stage,config=name,
                            train_seed=s if name!='hold' else '',noise_seed=v['noise'] if name!='hold' else '',
                            step=step if name!='hold' else '',horizon=t,hand=side,stat=stat,**dict(zip(METRICS,arr[h]))))
        for stage_name,vals in v['phase'].items():
            for h,side in enumerate(('left','right')):
                phase.append(dict(split=split,run_stage=stage,config=k,train_seed=s,step=step,noise_seed=v['noise'],
                             phase=stage_name,n=vals['n'],hand=side,**dict(zip(METRICS,vals['mean'][h])),
                             held_F0_N=vals['hold'][h][4],held_F1_N=vals['hold'][h][5]))
    for (k,s,step),v in histories.items():add(v,k,s,step,'validation','milestone')
    for r in frozen['finalists']:
        for s in (42,73):
            for n in NOISE:
                v=load(confirm_dir(root,r['config'],s,r['step'])/f'n{n}.json')
                add(v,r['config'],s,r['step'],'validation','confirmation')
    for n in NOISE:add(load(confirm_dir(root,'old',42,5000)/f'n{n}.json'),'old5k',42,5000,'validation','confirmation')
    if 'historical_test' in release:
        for k in ('winner','old'):
            v=load(root/'test'/f'{k}.json');add(v,k,42,v['step'],'test','frozen')
    write_csv(out/'physical_errors.csv',physical);write_csv(out/'phase_errors.csv',phase)


def training(root,runs,out):
    stability=root.parent/'open_stability_v1'
    all_rows=[]
    for k,s in runs:
        old={'A':'control','B':'medium','C':'low','D':'medium'}.get(k)
        sources=[]
        if k=='A' and s==42:sources.append((root.parent/'open-core/train.log',30000))
        elif old:sources.append((stability/f'{old}-{s}'/'train.log',5000 if k=='D' else 12000))
        if k=='D':
            hist=stability/'phases/approach_or_grasp/worker.log' if s==42 else root/f'D{s}/phase/train.log'
            sources.append((hist,5200))
        sources.append((root/f'{k}{s}'/'train.log',40000))
        per_step={}
        for path,limit in sources:
            if not path.is_file():continue
            with path.open(encoding='utf8') as f:
                for line in f:
                    if not line.startswith('{"step":'):continue
                    r=json.loads(line)
                    if 'action_mse' not in r or r['step']>limit or r['step']%10:continue
                    per_step[r['step']]=dict(config=k,train_seed=s,step=r['step'],action_mse=r['action_mse'],
                                             weighted_mse=r['weighted_mse'],policy_lr=r['lr'][1],vision_lr=r['lr'][0])
        assert max(per_step)==40000
        all_rows.extend(per_step[n] for n in sorted(per_step))
    write_csv(out/'training.csv',all_rows)
    fig,axes=plt.subplots(2,1,figsize=(10,6.8),sharex=True,layout='constrained')
    for i,k in enumerate(CONFIGS):
        rows=[r for r in all_rows if r['config']==k and r['train_seed']==42]
        for key,ax in zip(('action_mse','weighted_mse'),axes):
            bins={}
            for r in rows:bins.setdefault((r['step']-1)//500,[]).append(r[key])
            x=sorted(bins)
            ax.plot([(n+.5)*500 for n in x],[np.mean(bins[n]) for n in x],label=k,color=f'C{i}')
    for ax,title in zip(axes,('Unweighted normalized action MSE','Optimized training loss')):
        ax.set_yscale('log');ax.grid(alpha=.2);ax.set_ylabel(title)
    axes[0].legend(ncol=8,fontsize=8);axes[1].set_xlabel('Optimizer step')
    fig.suptitle('Open-cap training | seed 42 | 500-step bins')
    fig.savefig(out/'training.png',dpi=150);plt.close(fig)


def validation_plot(out,histories,runs,old):
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for k,s in runs:
        y=[histories[k,s,t]['score'] for t in STEPS]
        x=np.array(STEPS)/1000
        ax=axes[1 if s==73 else 0]
        ax.plot(x,y,'o-',markersize=3,label=k,color=f'C{list(CONFIGS).index(k)}')
    for ax,s in zip(axes,(42,73)):
        ax.axhline(old,color='black',ls=':',label='Original 5k')
        ax.axhline(1,color='#777',ls='--',label='Hold')
        ax.set_title(f'Training seed {s}');ax.set_xlabel('Optimizer steps (thousands)')
        ax.set_ylabel('First-four hold-relative score');ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
    fig.savefig(out/'validation.png',dpi=150);plt.close(fig)


def horizon_plot(root,out,w,fixed):
    sources=[('Original 5k',root/'A42/eval-5000.npz'),(f"Confirmed {w['config']} @ {w['step']}",root/f"{w['config']}42"/f"eval-{w['step']}.npz"),
             (f"40k {fixed['config']}",root/f"{fixed['config']}42"/'eval-40000.npz')]
    fig,axes=plt.subplots(2,6,figsize=(16,5.8),sharex=True,layout='constrained')
    units=['mm','deg','deg','deg','N','N']
    for i,(label,p) in enumerate(sources):
        with np.load(p) as z:
            val=z['pred_error'].mean(0,dtype=np.float64)
            if i==0:held=z['hold_error'].mean(0,dtype=np.float64)
        for h in (0,1):
            for c in range(6):
                ax=axes[h,c]
                ax.plot(np.arange(1,17)/10,val[:,h,c],label=label,color=('black','#c97729','#347da0')[i],lw=1.6,
                        ls=('-','-','-.')[i])
                if i==0:
                    ax.plot(np.arange(1,17)/10,held[:,h,c],label='Hold',color='#888',ls='--',lw=1.2)
                    ax.set_title(('Left','Right')[h]+' '+('translation','rotation','q0','q1','F0','F1')[c])
                    ax.set_ylabel(units[c]);ax.axvspan(.1,.4,alpha=.09,color='#479e91');ax.grid(alpha=.2)
                    if h==1:ax.set_xlabel('Future time (s)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.suptitle('Error against demonstration | evaluation seed 42')
    axes[0,0].legend(handles,labels,fontsize=6)
    fig.savefig(out/'horizon_errors.png',dpi=145);plt.close(fig)


def window_table(path,out):
    with np.load(path) as z, gzip.open(out,'wt',newline='',encoding='utf8') as f:
        rec,anchors,gt,pred,err=(z[k] for k in ('record','anchor_ns','gt','pred','pred_error'))
        writer=csv.writer(f)
        cols=('x_m','y_m','z_m',*(f'rot6d_{i}' for i in range(6)),'q0_deg','q1_deg','F0_N','F1_N')
        writer.writerow(['record','anchor_ns','future_s','hand',*('error_'+c for c in METRICS),
                         *('gt_'+c for c in cols),*('pred_'+c for c in cols)])
        for i,record in enumerate(rec):
            for t in range(16):
                for h,side in enumerate(('left','right')):
                    vals=(*err[i,t,h],*gt[i,t,h],*pred[i,t,h])
                    writer.writerow([record,anchors[i],(t+1)/10,side,*(f'{v:.6f}' for v in vals)])


def report(root):
    frozen=load(root/'finalists.json');decision=load(root/'decision.json');out=root/'delivery';release=load(out/'weights.json')
    w=decision['winner'];fixed=decision['fixed40k']
    hist,validation,runs=collect(root,frozen)
    write_csv(out/'validation.csv',validation)
    ranks=[]
    fixed_order=sorted(CONFIGS,key=lambda k:(hist[k,42,40000]['score'],k))
    for i,r in enumerate(frozen['ranking'],1):
        k=r['config'];v=hist[k,42,r['step']];end=hist[k,42,40000];cfg=CONFIGS[k]
        ranks.append(dict(rank=i,config=k,batch=cfg.batch,policy_lr=cfg.lr,vision_lr=cfg.vision_lr,
                          first4_loss_weight=cfg.first4,best_step=r['step'],**draws(k,r['step']),best_score=v['score'],
                          **v['component_scores'],fixed40k_rank=fixed_order.index(k)+1,fixed40k_score=end['score'],
                          old5k_delta=v['score']-hist['A',42,5000]['score']))
    write_csv(out/'leaderboard.csv',ranks)
    exposure=[r for r in validation if r['train_seed']==42 and r['core_draws']==240000]
    assert len(exposure)==8
    write_csv(out/'equal_exposure.csv',sorted(exposure,key=lambda x:x['score']))
    paired=[]
    for item in frozen['finalists']:
        for s in (42,73):
            for n in NOISE:
                v=load(confirm_dir(root,item['config'],s,item['step'])/f'n{n}.json')
                paired.append(dict(config=item['config'],step=item['step'],train_seed=s,noise_seed=n,score=v['score'],
                                   **v['component_scores']))
    for n in NOISE:
        v=load(confirm_dir(root,'old',42,5000)/f'n{n}.json')
        paired.append(dict(config='old5k',step=5000,train_seed=42,noise_seed=n,score=v['score'],**v['component_scores']))
    write_csv(out/'confirmation.csv',paired)
    physical_tables(root,out,hist,frozen,release);training(root,runs,out)
    validation_plot(out,hist,runs,hist['A',42,5000]['score']);horizon_plot(root,out,w,fixed)
    source=root/f"{w['config']}42"/f"eval-{w['step']}.npz"
    window_table(source,out/'winner_window_errors.csv.gz')
    for file in ('protocol.json','finalists.json','parents.json','decision.json','batch24.json'):
        shutil.copyfile(root/file,out/file)
    shutil.copyfile(root/'preflight/passed.json',out/'preflight.json')
    summary=['# 开盖策略 40k 长训与双种子复验','',
        f"复验入选 {w['config']} 组第 {w['step']:,} 步，两个训练种子及三个推理种子的平均综合分为 **{w['score']:.4f}**。原 5k 权重相同推理种子的平均分为 **{decision['incumbent_score']:.4f}**。固定 40k 的初筛第一名为 {fixed['config']}，种子 42 得分 **{fixed['score']:.4f}**。保持当前状态的得分为 1，分数越低越好。",'',
        ('推荐权重仍为[原 5k](../cap_newton_20261121/champions/cap_open_newton_core_ema_5000_seed42.pt)。' if release['recommended']=='original_5k' else f"推荐采用[复验入选配置的种子 42 权重]({release['confirmed']['file']})。"),
        '每个配置用种子 42 跑满 40k，前两套各用种子 73 跑满 40k。训练数据共有 27,426 个核心窗口。D 仅在 5,001–5,200 步加过 400 次接近或抓握辅助抽样。配置相同且计划和随机状态一致时复用已有训练。','',
        '以往配对实验中，预测干净动作 x₀ 在两个种子上都优于预测噪声。把右手通道的损失权重加大后，右手两关节平均误差升高约 0.5%，两指力平均误差下降约 0.8%。额外直连当前绝对力后，持续受力误差平均升高 2.4%。本轮沿用 x₀、原左右手权重和 32 点绝对力历史。关节和力的输出仍是相对当前观测的增量，评估时还原为角度和牛顿。 [稳定性实验](../cap_open_stability/REPORT.md) · [左右手权重实验](../cap_open_targeted/REPORT.md) · [当前力输入实验](../cap_open_current_force/REPORT.md)','',
        '## 种子 42 的两张排行榜','','前四步均值按通道分别除以保持误差，左右手等权，位姿、关节、力各占 40%、40%、20%。验证覆盖 3,266 个核心成功窗口。','',
        '| 配置 | batch | 策略 LR | 视觉 LR | 最佳步数 | 最佳分 | 固定 40k 分 | 40k 排名 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for v in ranks:
        summary.append(f"| {v['config']} | {v['batch']} | {v['policy_lr']:.0e} | {v['vision_lr']:.0e} | {v['best_step']:,} | {v['best_score']:.4f} | {v['fixed40k_score']:.4f} | {v['fixed40k_rank']} |")
    at_early=sum(v['best_step']<=5200 for v in ranks)
    at_end=sum(v['best_step']==40000 for v in ranks)
    best=ranks[0]
    summary+=['',f"8 个配置中，有 {at_early} 个在 5,000 或 5,200 步取得该组最低验证分，{at_end} 个在 40k 取得最低分。初筛最佳配置 {best['config']} 从最佳步数到 40k 的分数变化为 {best['fixed40k_score']-best['best_score']:+.4f}。"]
    summary+=['','A 延续旧高学习率，B 为稳定核心基准，C 降低策略学习率，D 延续 5,200 步阶段候选，E 增大 batch，F 采用较小 batch 与学习率，G 减慢视觉微调，H 将前四步的训练损失占比提高到一半。','',
        '[完整排行榜及分项分数](leaderboard.csv) · [等 24 万次核心抽样对照](equal_exposure.csv) · [验证曲线](validation.png) · [训练曲线](training.png)','',
        '## 冻结步数后的复验','','训练种子为 42、73，每个种子固定步数后用推理种子 17、42、97 复评。各训练种子的分数先对推理噪声取平均。与旧 5k 的分差为负代表改善。区间按 13 个连续采集组配对重采样 2,000 次，描述已选候选在当前验证集上的不确定性。','',
        '| 配置 | 步数 | 种子 42 | 种子 73 | 平均分 ± 种子样本标准差 | 差值及 95% 区间 | 持续受力 / 接触上升 MAE 变化 (N) | 物理门槛 |',
        '|---|---:|---:|---:|---:|---|---|---|']
    for v in decision['candidates']:
        q=v['delta_ci95'];s=v['train_seed_means'];phase=v['contact_delta_N']
        summary.append(f"| {v['config']} | {v['step']:,} | {s[0]:.4f} | {s[1]:.4f} | {v['score']:.4f} ± {v['train_seed_sample_sd']:.4f} | {v['delta_vs_old']:+.4f} [{q[0]:+.4f}, {q[1]:+.4f}] | {phase['loaded']:+.3f} / {phase['rise']:+.3f} | {'通过' if v['guard_pass'] else '超出'} |")
    for v in decision['candidates']:
        if v['guard_pass']:continue
        over=[]
        for h,limits in enumerate((LEFT_LIMITS,RIGHT_LIMITS)):
            for metric,value,limit in zip(METRICS,v['physical_delta'][h],limits):
                if value>limit:
                    over.append(f"{('左','右')[h]} {metric} +{value:.3f}（容许 +{limit}）")
        for stage,label in [('loaded','持续受力'),('rise','接触上升')]:
            if v['contact_delta_N'][stage]>CONTACT_LIMIT_N:
                over.append(f"右指{label} +{v['contact_delta_N'][stage]:.3f} N（容许 +{CONTACT_LIMIT_N} N）")
        summary+=['',f"{v['config']} 组超出门槛的分量为"+'、'.join(over)+'。']
    summary+=['','两个种子等权。分数最低且通过物理门槛的候选可进入历史测试。若均未达标，依然报告复验均分最低者，并保留旧 5k 推荐。左手腕部平移/旋转和两个关节/两指力分别容许增加 0.5 mm、0.3°、0.15°、0.15°、0.05 N、0.05 N。右手腕部上限为 1 mm、0.3°，每个关节 0.3°。右手持续受力及接触上升阶段的两指平均 MAE 各最多增加 0.05 N。','',
        '## 与示教的前四步物理误差','','同一批窗口、相同推理种子 42。平移为三维距离，旋转为姿态夹角，其余为逐通道绝对误差。实际下发一步时可查看 CSV 中 first 行，连续下发四步时查看 first4 和 fourth 行。','',
        '| 权重 | 手 | 平移 mm | 旋转 ° | q0 ° | q1 ° | F0 N | F1 N |','|---|---|---:|---:|---:|---:|---:|---:|']
    values=[('原 5k',hist['A',42,5000]['mean']),('复验入选',hist[w['config'],42,w['step']]['mean']),
            ('固定 40k 第一',hist[fixed['config'],42,40000]['mean']),('保持',hist['A',42,5000]['hold_mean'])]
    for name,v in values:
        for side,row in zip(('左','右'),v['first4']):summary.append('| '+' | '.join([name,side,*[f'{n:.3f}' for n in row]])+' |')
    if w['step']!=40000:
        v0=hist[w['config'],42,w['step']];v1=hist[w['config'],42,40000]
        summary+=['',f"同一 {w['config']} 配置从入选步数到 40k，位姿分 {v0['component_scores']['pose']:.3f} → {v1['component_scores']['pose']:.3f}，关节分 {v0['component_scores']['joints']:.3f} → {v1['component_scores']['joints']:.3f}，力分 {v0['component_scores']['force']:.3f} → {v1['component_scores']['force']:.3f}。"]
        for h,label in enumerate(('左','右')):
            j0,j1=(np.mean(v['mean']['first4'][h][2:4]) for v in (v0,v1))
            f0,f1=(np.mean(v['mean']['first4'][h][4:6]) for v in (v0,v1))
            summary+=['',f"{label}手两个关节平均 MAE 从 {j0:.3f}° 到 {j1:.3f}°，两指平均 MAE 从 {f0:.3f} N 到 {f1:.3f} N。"]
    if 'historical_test' in release:
        summary+=['','## 一次冻结测试','',f"在相同的 3,430 个历史测试窗口上，原 5k 综合分为 {release['historical_test']['old_score']:.4f}，候选为 {release['historical_test']['winner_score']:.4f}。评估噪声固定为 42。这份测试集曾用于原版本。"]
        summary+=['','| 权重 | 时距 | 手 | 平移 mm | 旋转 ° | q0 ° | q1 ° | F0 N | F1 N |',
                  '|---|---|---|---:|---:|---:|---:|---:|---:|']
        new,old=(load(root/'test'/f'{name}.json') for name in ('winner','old'))
        for label,metrics in [('入选权重',new['mean']),('原 5k',old['mean']),('保持',old['hold_mean'])]:
            for title,horizon in [('+0.1 s','first'),('前四步','first4')]:
                for side,row in zip(('左','右'),metrics[horizon]):
                    summary.append('| '+' | '.join([label,title,side,*[f'{n:.3f}' for n in row]])+' |')
    else:summary+=['','本次复验未达到替换条件，测试集未重新评估。']
    summary+=['','P90 按窗口计算。每个窗口先取指定时距内的平均误差，再在所有窗口上取第 90 百分位。逐窗文件同时保留双腕相对位移（m）、6D 旋转表示、各关节角和各指尖力的示教值与预测值。','',
        '[逐手各时距均值及 P90](physical_errors.csv) · [接触阶段误差](phase_errors.csv) · [逐窗示教、预测及误差](winner_window_errors.csv.gz) · [全时距误差曲线](horizon_errors.png)','',
        '[同窗接触上升回放](clips/05.mp4) · [持续夹持回放](clips/07.mp4) · [低载回放](clips/14.mp4) · [过渡回放](clips/16.mp4)。青色为示教，橙色为复验入选，紫色为旧 5k。','',
        '## 权重及推理验收','','导出的 EMA 权重均已通过正常 predict 入口，只输入双腕 RGB、本体状态与四指牛顿力历史，得到有限的 16×26 轨迹。[文件名、SHA-256 与推荐记录](weights.json)。',
        f"[复验入选权重]({release['confirmed']['file']}) · [固定 40k 验证第一的权重]({release['fixed40k']['file']})",
        '服务器以 tmux 会话 wzz-cap-open-40k 调度。此结果衡量离线示教复现能力，真机开盖成功率需通过闭环试验测量。']
    (out/'REPORT.md').write_text('\n'.join(summary)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    report(p.parse_args().root)
