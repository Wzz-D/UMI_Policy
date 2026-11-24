"""Evaluate the single current-force ablation against the exact paired validation replays."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from targeted_metrics import METRICS, TIMES, phases, write_csv


def previous_run(root,report_name,server_name):
    path=root.parent/report_name
    return path if path.is_dir() else root.parent/server_name


def paired_replays(root, test):
    if test:
        return {n:root/(n+'.npz') for n in ('old_test','control42_test','direct42_test')}
    previous=previous_run(root,'cap_open_targeted','open_targeted_v1')
    return {**{f'control{s}':previous/f'control{s}.npz' for s in (42,73)},
            **{n:root/(n+'.npz') for n in ('direct42','direct73','disabled42')}}


def analyze(root,test):
    paths=paired_replays(root,test)
    first=next(iter(paths.values()))
    with np.load(first) as z:
        anchor,record,gt,hold=(z[k] for k in ('anchor_ns','record','gt','hold'))
        hold_errors=z['hold_error']
    stage=phases(gt,hold)
    n=len(gt)
    assert n==(3430 if test else 3266)
    tag='test_' if test else ''
    errors={}; preds={}
    for name,path in paths.items():
        with np.load(path) as z:
            for k,a in [('anchor_ns',anchor),('record',record),('gt',gt),('hold',hold)]:
                np.testing.assert_array_equal(z[k],a)
            assert np.isfinite(z['pred']).all()
            errors[name]=z['pred_error']
            preds[name]=z['pred']
    errors['hold']=hold_errors
    physical=[]; stage_rows=[]; means={}
    for name,err in errors.items():
        for label,sl in TIMES.items():
            x=err[:,sl].mean(1,dtype=np.float64)
            for side,h in [('left',0),('right',1)]:
                for stat,agg in [('mean',x[:,h].mean(0)),('p90',np.percentile(x[:,h],90,axis=0))]:
                    physical.append(dict(model=name,horizon=label,hand=side,stat=stat,**dict(zip(METRICS,agg))))
        x=err[:,:4].mean(1,dtype=np.float64)
        for s in ('all','rise','loaded','unloaded','other'):
            mask=np.ones(n,bool) if s=='all' else stage==s
            means[name,s]=x[mask].mean(0)
            y=means[name,s][1]
            f=hold if name=='hold' else preds[name]
            level=f[mask,:4,1,11:13].mean((0,1),dtype=np.float64)
            target=gt[mask,:4,1,11:13].mean((0,1),dtype=np.float64)
            stage_rows.append(dict(model=name,phase=s,windows=int(mask.sum()),sessions=len(set(record[mask])),
                              **dict(zip(METRICS,y)),pooled_finger_MAE_N=y[4:].mean(),
                              demonstration_F0_N=target[0],demonstration_F1_N=target[1],
                              predicted_F0_N=level[0],predicted_F1_N=level[1]))
    write_csv(root/(tag+'physical_errors.csv'),physical)
    write_csv(root/(tag+'phase_errors.csv'),stage_rows)
    if test:
        return

    protocol=json.loads((root/'protocol.json').read_text())
    result={}; improvements=[]; guards=[]
    for seed in (42,73):
        a,b=f'control{seed}',f'direct{seed}'
        c=means[a,'loaded'][1,4:].mean()
        d=means[b,'loaded'][1,4:].mean()
        diff=means[b,'all']-means[a,'all']
        rise_delta=means[b,'rise'][1,4:].mean()-means[a,'rise'][1,4:].mean()
        ok=(max(rise_delta,diff[1,4:].mean())<=protocol['max_rise_and_all_right_force_increase_N']
            and np.all(diff[0]<=protocol['max_left_full_population_increase_mm_deg_deg_deg_N_N'])
            and np.all(diff[1,:4]<=protocol['max_right_pose_and_joints_full_population_increase_mm_deg_deg_deg']))
        delta=1-d/c
        result[str(seed)]=dict(control_N=c,direct_N=d,fraction_improved=delta,rise_delta_N=rise_delta,
                               all_right_force_delta_N=diff[1,4:].mean(),guard_pass=bool(ok),
                               overall_right_metric_deltas=dict(zip(METRICS,diff[1])),
                               overall_left_metric_deltas=dict(zip(METRICS,diff[0])))
        improvements.append(delta);guards.append(ok)
    result['mean_fraction_improved']=np.mean(improvements)
    result['test_eligible']=bool(all(guards) and min(improvements)>0 and np.mean(improvements)>=protocol['min_average_reduction'])
    result['direct_path_ablation_seed42_N']={s:float(means['disabled42',s][1,4:].mean()-means['direct42',s][1,4:].mean())
                                             for s in ('loaded','rise','all')}
    result['loaded_windows']=int((stage=='loaded').sum())
    result['rise_windows']=int((stage=='rise').sum())
    (root/'decision.json').write_text(json.dumps(result,indent=2))

    colors={'control42':'#315e8c','direct42':'#d77528'}
    fig,axs=plt.subplots(2,2,figsize=(10,6.4),sharex=True,layout='constrained')
    for j,s in enumerate(('loaded','rise')):
        m=stage==s
        for idx,ch in enumerate((11,12)):
            ax=axs[j,idx]
            for label,curve,color in [('Demonstration',gt,'#1d2328'),('Control',preds['control42'],colors['control42']),
                                      ('Current force',preds['direct42'],colors['direct42']),('Hold',hold,'#859198')]:
                avg=np.r_[hold[m,0,1,ch].mean(),curve[m,:,1,ch].mean(0)]
                ax.plot(np.arange(17)/10,avg,color=color,label=label,ls='--' if label=='Hold' else '-')
            ax.axvspan(0,.4,color='#67a9ac',alpha=.1);ax.set_title(f'{s.capitalize()} | right F{idx} | {m.sum()} windows')
            ax.set_ylabel('Mean signed force (N)');ax.grid(alpha=.2)
            if j==1:ax.set_xlabel('Future time (s)')
    axs[0,0].legend(fontsize=8)
    fig.suptitle('Current-force input vs demonstration | training seed 42')
    fig.savefig(root/'force_profiles.png',dpi=150);plt.close(fig)
    with (previous_run(root,'cap_open_targeted','open_targeted_v1')/'clips.csv').open() as f:
        selected=[r for r in csv.DictReader(f) if r['clip'] in ('5','7')]
    fig,axs=plt.subplots(2,2,figsize=(10,6),sharex=True,layout='constrained')
    for j,r in enumerate(selected):
        i=int(r['index'])
        assert record[i]==r['session'] and anchor[i]==int(r['anchor_ns'])
        for k,ch in enumerate((11,12)):
            ax=axs[j,k]
            for label,v,color in [('Demonstration',gt,'#1d2328'),('Control',preds['control42'],colors['control42']),
                                   ('Current force',preds['direct42'],colors['direct42'])]:
                ax.plot(np.arange(17)/10,np.r_[hold[i,0,1,ch],v[i,:,1,ch]],label=label,color=color)
            ax.set_title(f"Clip {int(r['clip']):02}: {r['phase']} | right F{k}");ax.set_ylabel('Force (N)');ax.grid(alpha=.2)
            if j==1:ax.set_xlabel('Future time (s)')
    axs[0,0].legend(fontsize=8)
    fig.savefig(root/'same_window.png',dpi=150);plt.close(fig)
    return result


def finish(root):
    result=json.loads((root/'decision.json').read_text())
    with (root/'phase_errors.csv').open() as f:
        stages=list(csv.DictReader(f))
    with (root/'physical_errors.csv').open() as f:
        physical=list(csv.DictReader(f))
    def logs(path):
        with path.open(encoding='utf8') as f:
            return [json.loads(line) for line in f if line.startswith('{"step"')]
    checks={}
    fig,ax=plt.subplots(1,2,figsize=(10,3.7),sharey=True,layout='constrained')
    loss_rows=[]
    for a,seed in zip(ax,(42,73)):
        ref=logs(previous_run(root,'cap_open_stability','open_stability_v1')/f'medium-{seed}'/'train.log')
        direct=logs(root/f'direct{seed}.log')
        assert direct[0]['step']==5001 and direct[-1]['step']==8000
        assert len(set(x['step'] for x in direct))==len(direct)
        first=next(x for x in ref if x['step']==5001)
        np.testing.assert_allclose(first['channel_mse'],direct[0]['channel_mse'],rtol=1e-6,atol=1e-8)
        checks[str(seed)]=dict(first_update_MSE=direct[0]['action_mse'],max_first_batch_channel_difference=float(
            np.abs(np.array(first['channel_mse'])-direct[0]['channel_mse']).max()),new_steps=3000)
        for name,rows in [('Control',ref),('Current force',direct)]:
            for r in rows:
                if 5000<r['step']<=8000:
                    loss_rows.append(dict(seed=seed,model=name,step=r['step'],normalized_action_mse=r['action_mse']))
            edges=np.arange(5000,8000,100)
            vals=[np.mean([r['action_mse'] for r in rows if lo<r['step']<=lo+100]) for lo in edges]
            a.plot(edges+50,vals,label=name)
        a.set_title(f'Training seed {seed}');a.set_xlabel('Optimizer step');a.grid(alpha=.2)
    ax[0].set_ylabel('Normalized action MSE');ax[0].legend()
    fig.savefig(root/'training.png',dpi=145);plt.close(fig)
    write_csv(root/'training.csv',loss_rows)
    prediction_path=root/'predict.json'
    if not prediction_path.is_file():
        prediction_path=root/'predict-check'/'predict.json'
    prediction=json.loads(prediction_path.read_text())
    traj=np.array(prediction['prediction'])
    assert traj.shape==(16,26) and np.isfinite(traj).all() and prediction['step']==8000
    checks['observation_only_predict_shape']=list(traj.shape)
    (root/'pairing_check.json').write_text(json.dumps(checks,indent=2))
    lines=['# 开盖策略的当前力输入实验','',f"两种子持续受力主指标的平均降幅为 {100*result['mean_fraction_improved']:+.2f}%（正值为改善）。"+
           ('通过验证门槛。' if result['test_eligible'] else '未达到晋级条件，保留原开盖 5k 权重，本轮止于验证集。'),'',
           '| 种子 | 原配置 MAE (N) | 当前力直连 MAE (N) | 降幅 | 接触上升时 MAE 变化 (N) |',
           '|---|---:|---:|---:|---:|']
    for s in ('42','73'):
        v=result[s]
        lines.append(f"| {s} | {v['control_N']:.4f} | {v['direct_N']:.4f} | {100*v['fraction_improved']:+.2f}% | {v['rise_delta_N']:+.4f} |")
    lines+=['','主指标在 734 个持续受力窗口取右手两指前四步的平均绝对误差。接触上升组含 638 个窗口。验证集共有 36 个会话、3,266 个成功开盖窗口，时间相邻的窗口可能重叠。判据为两个种子都改善、平均降幅至少 5%，并通过预设的力、关节和手腕退化门槛。[预设规则](protocol.json)','',
            '## 与真实示教对照','','下表为 734 个持续受力窗口的右手结果。示教与预测列给出有符号力的平均值，两列 MAE 逐窗逐时刻计算。','',
            '| 模型 | 示教 F0/F1 (N) | 预测 F0/F1 (N) | F0 MAE (N) | F1 MAE (N) |','|---|---:|---:|---:|---:|']
    for r in stages:
        if r['phase']=='loaded':
            lines.append(f"| {r['model']} | {float(r['demonstration_F0_N']):.2f} / {float(r['demonstration_F1_N']):.2f} | {float(r['predicted_F0_N']):.2f} / {float(r['predicted_F1_N']):.2f} | {float(r['F0_N']):.3f} | {float(r['F1_N']):.3f} |")
    lines+=['','以下为全验证集前四步平均物理误差。','',
            '| 模型 | 手 | 平移 mm | 旋转 ° | q0 ° | q1 ° | F0 N | F1 N |','|---|---|---:|---:|---:|---:|---:|---:|']
    for r in physical:
        if r['horizon']=='first4' and r['stat']=='mean' and r['model']!='disabled42':
            lines+=['| '+' | '.join([r['model'],r['hand'],*[f'{float(r[k]):.3f}' for k in METRICS]])+' |']
    ab=result['direct_path_ablation_seed42_N']
    lines+=['','## 输入与配对检查','',
            '从各自稳定的 5k 完整状态继续，用原损失、batch 12、策略学习率 2e-4、视觉学习率 1e-5、原 40k 学习率计划和训练归一化。每种子仅更新 3,000 次。取四指各自 32 点历史的最后一个读数，按原训练集的各指输入尺度归一化，通过零初始化的 4×256 无偏置线性层加到融合特征，直接供扩散网络使用。原触觉历史、参考锚点、动作目标和 16 步 DDIM 保持一致。新增 1,024 个参数。',
            '逐条核对会话、锚点、示教和保持基线。两种子首次更新的 26 个通道损失均与同种子原对照一致。正常推理入口只读真实观测，输出有限的 16×26 动作。[配对检查](pairing_check.json)','',
            f"对种子 42 的同一 8k 模型，推理时关闭直连，保留历史和解码锚点。相对启用直连，持续受力、接触上升、全体的两指 MAE 改变分别为 {ab['loaded']:+.4f}、{ab['rise']:+.4f}、{ab['all']:+.4f} N。这个比较反映训练后模型对支路的依赖，原对照与新版的配对结果用来判断训练收益。",'',
            '[分阶段分指误差及示教幅值](phase_errors.csv) · [首步、前四步和第四步的均值与 P90](physical_errors.csv) · [力曲线](force_profiles.png) · [相同窗口的示教和预测](same_window.png) · [训练曲线](training.png)']
    if result['test_eligible'] and (root/'test_phase_errors.csv').exists():
        lines+=['','## 冻结后测试','','测试使用 3,430 个历史测试窗口，固定种子 42 的 8k 候选。']
        with (root/'test_phase_errors.csv').open() as f:
            for r in csv.DictReader(f):
                if r['phase']=='loaded':
                    lines.append(f"- {r['model']} 持续受力两指 MAE 为 {float(r['pooled_finger_MAE_N']):.3f} N（{r['windows']} 个窗口）。")
        lines+=['','[测试集逐通道物理误差](test_physical_errors.csv) · [测试集接触阶段结果](test_phase_errors.csv)']
    if all(result[s]['fraction_improved']<=0 for s in ('42','73')):
        lines+=['','本轮的两个种子在持续受力阶段均未改善。加入直接输入后，预测的平均夹持力仍低于示教。训练后的模型会用到直连信号，但这条支路带来的误差变化很小。此前的左右手损失加权和本轮的直接输入都未达到预设门槛，实验在此结束。']
    lines+=['','这些数值描述离线示教复现。真机开盖成功率仍待闭环试验。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--test',action='store_true')
    p.add_argument('--finish',action='store_true')
    a=p.parse_args()
    if a.finish:
        finish(a.folder)
    else:
        print(analyze(a.folder,a.test))
