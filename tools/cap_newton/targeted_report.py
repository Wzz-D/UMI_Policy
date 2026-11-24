"""Render the paired physical-unit tables, learning curves and contact examples."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from targeted_metrics import METRICS, phases, write_csv


def read_csv(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def get_loss(path):
    rows=[json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.startswith('{"step"')]
    return sorted((r['step'],r['action_mse'],r['weighted_mse']) for r in rows if 5000<r['step']<=8000)


def report(root):
    decision=json.loads((root/'decision.json').read_text())
    ref=root.parent/'cap_open_stability'
    checks={}
    w=np.ones(26)
    w[9:13]=.4
    w[22:26]=1.6
    for seed in (42,73):
        def first_update(path):
            with path.open() as f:
                return next(json.loads(s) for s in f if s.startswith('{"step": 5001,'))
        old=first_update(ref/f'medium-{seed}'/'train.log')
        new=first_update(root/f'weighted{seed}.log')
        np.testing.assert_allclose(old['channel_mse'],new['channel_mse'],atol=1e-8,rtol=1e-6)
        np.testing.assert_allclose(np.average(new['channel_mse'],weights=w),new['weighted_mse'],atol=1e-8)
        steps=[s for s,*_ in get_loss(root/f'weighted{seed}.log')]
        assert min(steps)==5001 and max(steps)==8000 and len(set(steps))==len(steps)
        with np.load(root/f'control{seed}.npz') as d:
            replay=d['pred_error'].mean(0,dtype=np.float64)
        prev=json.loads((ref/f'medium-{seed}'/'full-8000.json').read_bytes())
        old_errors=sum(np.array(x)[0] for x in prev['blocks'].values())/prev['windows']
        gap=float(np.abs(replay-old_errors).max())
        assert gap<1e-5
        checks[str(seed)]=dict(first_update_raw_MSE=new['action_mse'],first_update_weighted_MSE=new['weighted_mse'],
                               control_replay_max_absolute_difference=gap,start=5000,end=8000)
    (root/'pairing_check.json').write_text(json.dumps(checks,indent=2))
    colors={'control':'#3b6484','weighted':'#d07622','hold':'#859198'}
    fig,axes=plt.subplots(2,2,figsize=(10,6),sharex=True,layout='constrained')
    for j,seed in enumerate((42,73)):
        for k,path in [('control',ref/f'medium-{seed}'/'train.log'),('weighted',root/f'weighted{seed}.log')]:
            arr=np.array(get_loss(path))
            for n in range(2):
                # The logger records every step until 5.5k, then every tenth. Use equal step bins.
                bins=arr[:,0].astype(int)//100
                x,y=zip(*[(arr[bins==b,0].mean(),arr[bins==b,n+1].mean()) for b in np.unique(bins) if (bins==b).sum()>1])
                axes[n,j].plot(x,y,color=colors[k],label=k)
                axes[n,j].grid(alpha=.18)
        axes[0,j].set_title(f'Training seed {seed}')
        axes[1,j].set_xlabel('Optimizer step')
    axes[0,0].set_ylabel('Unweighted normalized MSE')
    axes[1,0].set_ylabel('Optimized training loss')
    axes[0,1].legend()
    fig.savefig(root/'training.png',dpi=150)
    plt.close(fig)
    csv_rows=read_csv(root/'physical_errors.csv')
    def table(rows):
        header=['模型','时距','手','统计','平移 mm','旋转 °','q0 °','q1 °','F0 N','F1 N']
        return ['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+[
            '| '+' | '.join([r['model'],r['time'],r['hand'],r['stat'],*[f'{float(r[v]):.3f}' for v in METRICS]])+' |' for r in rows]
    stages=[]
    fig,ax=plt.subplots(2,3,figsize=(11,5.8),sharex=True,layout='constrained')
    units=['mm','deg','deg','deg','N','N']
    names=['Wrist translation','Wrist rotation','Joint q0','Joint q1','Fingertip F0','Fingertip F1']
    for kind in ('control','weighted'):
        profiles=[]
        for seed in [42,73]:
            with np.load(root/f'{kind}{seed}.npz') as z:
                e=z['pred_error']
                profiles.append(e.mean(0,dtype=np.float64)[:,1])
                s=phases(z['gt'],z['hold'])
                for phase in ['rise','unloaded','loaded','other']:
                    v=e[s==phase,:4,1].mean((0,1),dtype=np.float64)
                    stages.append(dict(model=f'{kind}{seed}',phase=phase,windows=int((s==phase).sum()),**dict(zip(METRICS,v))))
        for k,a in enumerate(ax.flat):
            a.plot(np.arange(1,17)/10,np.mean(profiles,0)[:,k],color=colors[kind],label=kind)
    with np.load(root/'diagnostic.npz') as z:
        hold=z['hold_error'].mean(0)[:,1]
        gt,pred,kept=z['gt'],z['pred'],z['hold']
        phases_obs=phases(gt,kept)
        amplitude=[]
        for phase in ('unloaded','rise','loaded','other'):
            use=phases_obs==phase
            for source,trace in [('anchor',kept),('demonstration',gt),('prediction',pred)]:
                avg=trace[use,:4,1,11:13].mean((0,1),dtype=np.float64)
                amplitude.append(dict(phase=phase,source=source,windows=int(use.sum()),mean_F0_N=avg[0],mean_F1_N=avg[1]))
        write_csv(root/'contact_amplitudes.csv',amplitude)
    for k,a in enumerate(ax.flat):
        a.plot(np.arange(1,17)/10,hold[:,k],ls='--',color=colors['hold'],label='hold')
        a.set_title(names[k]);a.set_ylabel(units[k]);a.grid(alpha=.2);a.axvspan(.1,.4,color='#8ac7cb',alpha=.13)
        if k>=3:a.set_xlabel('Future time (s)')
    ax[0,0].legend(fontsize=8)
    fig.suptitle('Right hand error against demonstration | two training seeds')
    fig.savefig(root/'physical_horizon.png',dpi=150);plt.close(fig)
    write_csv(root/'paired_phase_errors.csv',stages)
    cases=[r for r in read_csv(root/'clips.csv') if r['clip'] in ('5','7')]
    fig,axs=plt.subplots(2,4,figsize=(13,5.5),layout='constrained',sharex=True)
    for row,axes in zip(cases,axs):
        i=int(row['index'])
        for nm in ['control42','weighted42']:
            with np.load(root/f'{nm}.npz') as z:
                for k,c in enumerate([9,10,11,12]):
                    a=axes[k]
                    if nm=='control42':
                        a.plot(np.arange(17)/10,np.r_[z['hold'][i,0,1,c],z['gt'][i,:,1,c]],label='Demonstration',color='black',lw=2)
                    a.plot(np.arange(17)/10,np.r_[z['hold'][i,0,1,c],z['pred'][i,:,1,c]],label=nm,
                           color=colors[nm[:-2]],linestyle='--' if nm.startswith('control') else '-')
                    a.set_title(f"{row['phase']} | {names[k+2]}");a.set_ylabel(units[k+2]);a.grid(alpha=.2)
                    a.set_xlabel('Future time (s)')
    axs[0,0].legend(fontsize=8)
    fig.savefig(root/'examples.png',dpi=145);plt.close(fig)
    diag=json.loads((root/'diagnosis.json').read_text())
    lines=['# 开盖策略与真实示教的配对复验','',
           ('两种子达到约定的验证门槛。' if decision['promote_to_test'] else '本轮保留原开盖 5k 基准权重。'),
           '两组各从 5,000 步续训至 8,000 步，合计新增 6,000 个优化步。验证集为 36 个会话中的 3,266 个成功开盖窗口。窗口重叠，不能把它们当成同等数量的独立尝试。','',
           '## 两个训练种子的结果','','下表是右手前四步相对各自 8k 对照的 MAE 降幅。正值表示改善。','',
           '| 训练种子 | 两关节 | 两指牛顿力 |','|---|---:|---:|']
    for seed,v in zip([42,73,'平均'],[*decision['right_joint_force_fraction_improved'],decision['mean_fraction']]):
        lines.append(f'| {seed} | {v[0]*100:+.2f}% | {v[1]*100:+.2f}% |')
    lines.extend(['','主判据要求两种子的两项指标均同向改善，且至少一项平均改善 5%。左手和腕部的预设退化限值记在 [gate.json](gate.json)。',
          '左手和腕部均通过预设门槛。两种子平均后，左手前四步 q0/q1 误差各增加约 0.023°/0.015°，两指各增加约 0.018/0.014 N。两种子在第一次更新时的 26 个未加权通道误差与原训练完全一致，重新采样的对照也复现此前的物理误差。[配对核对](pairing_check.json)',
          '每个模型以相同观测和推理随机种子 42 完成 16 个 DDIM 去噪步骤。腕部平移为三维欧氏距离，旋转为姿态夹角。其余列为逐通道绝对误差。前四步先在每个窗口内平均，再计算跨窗口均值或 P90。','',
          '## 与示教的物理误差','','下表列出种子 42。CSV 另含种子 73、冻结诊断候选和保持基线。',''])
    lines.extend(table([r for r in csv_rows if r['model'] in ['control42','weighted42']]))
    lines.extend(['','[完整均值和 P90](physical_errors.csv) · [各阶段分项结果](paired_phase_errors.csv) · [误差随预测时距变化](physical_horizon.png) · [训练曲线](training.png)','',
          '## 定位结果','',
          '- 标签采用同一锚点的角度与牛顿力。24 个不同会话的抽查逐项回溯审核窗口，力历史、当前关节、当前力、未来 16 步标签均一致。原始时间参考也一致。',
          '- 右腕观测帧距锚点的中位数为 15.1 ms，P90 为 31.7 ms。只有 72 个窗口超过或等于 33.4 ms。按接触阶段及示教位移三分位拆开后，最旧图像组数量少，无法可靠归因到帧龄。',
          '- 接触分组依据两指中最大的力绝对值。当前低于 0.5 N 且未来四步内连续两次达到 1 N 记为上升，当前及未来四步都达到 1 N 记为持续受力。这是受力事件的定义。其他窗口独立列出。相机画面不足以给出触点时刻或夹紧力的精确真值。',
          '- 638 个上升窗口中，609 个预测在未来 1.6 s 内跨过阈值，96 个更早，289 个同一采样步，224 个更晚。检测到的窗口中位时差是 0 ms，采样分辨率是 100 ms。持续受力阶段的误差还包含明显的幅值偏低。',
          '- 在 734 个持续受力窗口的前四步，示教两指平均 3.48、3.57 N，冻结的 5,200 步诊断候选输出 2.22、2.24 N。其 MAE 为 1.36、1.43 N，保持当前读数为 0.78、0.86 N。仅换掉力历史后该阶段 MAE 反而降至 1.15、1.22 N；在力上升阶段则从 1.27、1.27 N 升至 1.90、1.91 N。当前触觉确实影响输出，效果随阶段变化。',
          '- 全体验证窗口的正确观测使两关节误差为 8.03°、8.33°。只交换跨会话 RGB 后为 11.91°、13.11°。只交换力历史后为 10.74°、10.85°。姿态状态、解码锚点、采样噪声均固定。这项干预不能直接测量每个输入的独立因果贡献。',
          f"- 在力上升和持续受力阶段，输出裁剪的最低误差占对应实测关节或力 MAE 的最高比例为 {diag['max_contact_floor_fraction']:.2g}；数值在浮点往返精度内。",
          '- 每个阶段取 6 个不同会话，在冻结模型的典型误差和高误差附近交替选择。检查了 24 个回放在锚点、+0.2、+0.4、+0.8 s 的双腕图像与裁剪框。右腕画面可见瓶口或瓶盖，但手指遮挡接触面，且盖子外观相近时力已经发生明显变化。片段由分层选取，不能推算整批遮挡率。','',
          '[分阶段打乱及裁剪对照](phase_errors.csv) · [示教与预测的力幅值](contact_amplitudes.csv) · [动作幅度与帧龄分组](frame_age.csv) · [原始窗口核对](window_check.json) · [24 个片段的时间索引](clips.csv) · [力上升回放](clips/05.mp4) · [持续受力回放](clips/07.mp4) · [低载回放](clips/14.mp4) · [同一窗口的示教与两种模型轨迹](examples.png)','',
          '## 实验设置与交付','','策略学习率 2e-4、视觉学习率 1e-5、batch 12、x₀ 目标、40k 学习率计划。继承各自的模型、EMA、优化器、调度器、随机状态与训练归一化。仅将四对关节与指力通道的损失权重调整为左 0.4、右 1.6，每对合计 2。左右手的腕部和各预测时距权重沿用对照配置。','',
          '逐窗 NPZ 内含相同时间戳的 gt、pred、hold、各通道物理误差、会话、锚点与双腕帧龄。diagnostic.npz 另含打乱观测和裁剪下限。训练服务器 tmux 会话为 wzz-cap-open-targeted，容器内运行目录为 /runs/open_targeted_v1。'])
    if decision['promote_to_test'] and (root/'test_physical_errors.csv').exists():
        lines.extend(['','## 冻结后测试','','种子 42 的 8k 加权版本与旧 5k 已发布版本在相同的 3,430 个历史测试窗口上复评。[完整测试表](test_physical_errors.csv)',''])
        lines.extend(table([r for r in read_csv(root/'test_physical_errors.csv') if r['time']=='first4' and r['stat']=='mean']))
    elif not decision['promote_to_test']:
        lines.extend(['','本轮未达到主要改善门槛，按约定在验证集收尾。单独改变左右手损失权重，对已建立接触后的力幅值低估改善有限。后续若做新的设计实验，建议优先验证把当前绝对牛顿力直接接入策略条件是否有助于持续受力预测。现有 32 点力历史已含该读数，直接输入改变的是信息传递路径。此方向在本轮仍是待检验的假设。真机开盖成功率仍须通过闭环试验测量。'])
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    report(p.parse_args().folder)
