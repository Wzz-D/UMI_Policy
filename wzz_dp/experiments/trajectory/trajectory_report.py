"""Select the formal checkpoint and export all session- and horizon-level metrics."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean

STEPS = (2000,5000,10000,20000)
METRICS = ('position_mm','rotation_deg','joint0_deg','joint1_deg','finger0_counts','finger1_counts')


def read(path):
    return json.loads(path.read_text())


def hand_mean(table, metric):
    return mean(table[s][metric] for s in ('left','right'))


def validation_figure(reports,best,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    fig,(trajectory,components)=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    steps=[r['step'] for r in reports]
    for session in best['sessions']:
        scores=[]
        for r in reports:
            group=r['sessions'][session]['errors']
            scores.append(mean(hand_mean(group['prediction']['mean_16'],m)/
                               hand_mean(group['hold']['mean_16'],m) for m in METRICS[:2]))
        trajectory.plot(steps,scores,'o-',label=session.rsplit('_',1)[1])
    trajectory.plot(steps,[r['session_equal_score'] for r in reports],'.-',color='#24282b',
                    lw=2.5,label='Equal-session mean')
    trajectory.set(xlabel='Optimizer updates',ylabel='Pose error / hold',title='Held-out recording scores',
                   xticks=steps,xticklabels=['2k','5k','10k','20k'])
    trajectory.legend(frameon=False,fontsize=9)
    for sign,side,color in [(-1,'left','#187074'),(1,'right','#cc501d')]:
        dp=best['all']['prediction']['mean_16'][side]
        hold=best['all']['hold']['mean_16'][side]
        components.bar(np.arange(6)+sign*.19,[dp[m]/hold[m] for m in METRICS],width=.38,
                       color=color,label=side.capitalize())
    components.set(xticks=np.arange(6),xticklabels=['Position','Rotation','Joint 0','Joint 1','ADC 0','ADC 1'],
                   ylabel='Mean error / hold',title=f"Best checkpoint at {best['step']:,} updates")
    components.legend(frameon=False,fontsize=9)
    for ax in (trajectory,components):
        ax.axhline(1,ls='--',color='gray',lw=1)
        ax.grid(axis='y',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(path,dpi=150)
    plt.close(fig)


def select(root):
    full = root/'full_x0'
    gates = [read(root/f'overfit_x0/eval-{n}/metrics.json')['gate'] for n in (500,1000,2000)]
    if not gates[-1]['passed']:
        raise ValueError('Trajectory reproduction gate failed')
    reports=[]
    for n in STEPS:
        r=read(full/f'eval-{n}/metrics.json')
        if r['step']!=n or r['n']!=2749 or len(r['sessions'])!=3 or r['prediction_type']!='sample':
            raise ValueError(f'Incomplete experiment at step {n}')
        reports.append(r)
    best=min(reports,key=lambda r:(r['session_equal_score'],r['step']))
    output=root/'delivery'
    output.mkdir(exist_ok=True)
    validation_figure(reports,best,output/'validation.png')
    ratios = {}
    with (output/'validation.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(['step','record','n_windows','estimator','horizon','hand',*METRICS])
        for r in reports:
            for record,group in [('all',dict(n=r['n'],errors=r['all'])),*r['sessions'].items()]:
                for estimator,table in group['errors'].items():
                    for h,sides in table.items():
                        for side,values in sides.items():
                            writer.writerow([r['step'],record,group['n'],estimator,h,side,
                                             *[values[m] for m in METRICS]])
    for name,g in best['sessions'].items():
        table=g['errors']
        ratios[name]=[hand_mean(table['prediction']['mean_16'],m)/hand_mean(table['hold']['mean_16'],m)
                      for m in METRICS[:2]]
    ck=full/f"step-{best['step']}.pt"
    if not ck.is_file():
        raise ValueError(f'Missing winning checkpoint {ck}')
    link=full/'best.pt'
    if link.exists() and not link.is_symlink():
        raise FileExistsError(link)
    temp=full/'best.pending'
    temp.unlink(missing_ok=True)
    temp.symlink_to(ck.name)
    os.replace(temp,link)
    selection=dict(step=best['step'],checkpoint=str(ck),weights='ema',prediction_type='sample',
                   scores={r['step']:r['session_equal_score'] for r in reports},
                   per_session_position_rotation_ratio=ratios,
                   all_sessions_improve_both=all(v<1 for row in ratios.values() for v in row))
    (output/'selection.json').write_text(json.dumps(selection,indent=2))
    lines=['# Pick and place 双手轨迹实验','',
           f"12 个训练 session，14,045 个窗口。独立的 3 个验证 session 共 2,749 个窗口。正式训练完成 20,000 步，batch 12。按验证 session 等权的位姿误差比选中第 **{best['step']:,} 步** EMA。保持基线的综合分数为 1，分数越低越好。",'',
           '## 64 个窗口的轨迹复现','',
           '每个训练窗口从三个固定的随机种子生成 16 步未来动作。打乱条件与正确条件配对使用相同初始噪声。平移误差单位为 mm，旋转误差单位为度。','',
           '| 训练目标与权重 | 步数 | 正确条件：平移 / 旋转 | 打乱条件：平移 / 旋转 | 达标 |',
           '|---|---:|---:|---:|---|']
    for folder,label in [('overfit','ε 预测'),('overfit_x0','x₀ 预测')]:
        variants=[(f'eval-{s}',s,'EMA') for s in (500,1000,2000)]
        if folder=='overfit': variants.append(('raw-2000',2000,'普通权重'))
        for sub,n,weights in variants:
            gate=read(root/folder/sub/'metrics.json')['gate']
            p,s=gate['prediction'],gate['shuffled']
            lines.append(f"| {label} {weights} | {n} | {p[0]:.2f} / {p[1]:.2f} | {s[0]:.2f} / {s[1]:.2f} | {'是' if gate['passed'] else '否'} |")
    lines += ['',f"保持基线为 {gates[-1]['hold'][0]:.2f} mm / {gates[-1]['hold'][1]:.2f}°。门槛为两项误差都降至基线的一半以内，且正确条件的两项误差都优于打乱条件。",'',
              '原 ε 版本的精确噪声回放和动作编解码通过。高噪声下由估计的 ε 还原干净动作误差较大。对照组使用相同 64 个窗口、预训练视觉权重、初始化种子、增强设置、学习率和 16 步 DDIM，将训练目标与采样器参数化切换为 x₀。正式模型采用通过门槛的 x₀ 版本，从预训练 CLIP 与新初始化的其余参数开始训练。','',
              '## 正式训练检查点','',
              '| 步数 | 三个 session 等权得分 | 左右手平均平移 mm | 左右手平均旋转 ° |',
              '|---:|---:|---:|---:|']
    for r in reports:
        h=r['all']['prediction']['mean_16']
        lines.append(f"| {r['step']} | {r['session_equal_score']:.4f} | {hand_mean(h,METRICS[0]):.2f} | {hand_mean(h,METRICS[1]):.2f} |")
    lines += ['','每个 session 先分别求两手、16 步、全部窗口的平均平移与平均旋转误差，与该 session 的保持误差相比。选择分数对两项比值及三个 session 取算术平均。正式评估使用固定采样种子 42。','',
              '![验证记录得分和最佳检查点分项误差](validation.png)','',
              '## 最佳检查点的验证误差','',
              '| 手 / 策略 | 时刻 | 平移 mm | 旋转 ° | 关节0 ° | 关节1 ° | 指0 counts | 指1 counts |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for h in ('mean_16','0.1s','0.8s','1.6s'):
        for side in ('left','right'):
            for estimator in ('prediction','hold'):
                v=best['all'][estimator][h][side]
                lines.append(f"| {side} / {estimator} | {h} | "+' | '.join(f'{v[m]:.2f}' for m in METRICS)+' |')
    lines += ['','| 验证记录 | 窗口 | 平移误差 / 保持 | 旋转误差 / 保持 |','|---|---:|---:|---:|']
    for name,r in ratios.items():
        lines.append(f"| {name} | {best['sessions'][name]['n']} | {r[0]:.3f} | {r[1]:.3f} |")
    lines += ['','### 分量与适用范围','']
    for side,cn in [('left','左手'),('right','右手')]:
        dp=best['all']['prediction']['mean_16'][side]
        hold=best['all']['hold']['mean_16'][side]
        labels=('平移','旋转','关节0','关节1','指尖0 ADC','指尖1 ADC')
        down=[l for l,key in zip(labels,METRICS) if dp[key]<hold[key]]
        up=[l for l,key in zip(labels,METRICS) if dp[key]>=hold[key]]
        lines.append(f"- {cn}的 16 步平均误差：低于保持基线的分量为{'、'.join(down) or '无'}；其余分量为{'、'.join(up) or '无'}。")
    exceptions=[k for k,values in ratios.items() if max(values)>=1]
    if exceptions:
        lines.append(f"- {'、'.join(exceptions)} 至少一项位姿误差仍高于或等于保持。此检查点属于首个离线基线，跨三条留出记录的稳定位姿改善条件尚未通过。")
    else:
        lines.append('- 三条验证记录的平均平移、旋转误差均低于保持，符合本轮离线位姿改善条件。')
    lines += ['','同目录 validation.csv 包含每个检查点、每条验证记录、左右手和各预测时刻的完整结果。','',
              '## 回放与实机状态','',
              '验证记录 009 的三个示教片段，依据双腕画面的接近夹取、持物搬运和松开阶段选取。回放展示记录画面和该锚点一次开环预测的未来轨迹。橙色为 DP，蓝绿色为示教，灰色虚线为保持。','',
              '[抓取](01_grasp.mp4) · [搬运](02_transport.mp4) · [释放](03_release.mp4) · [困难片段](04_challenge.mp4)','',
              '困难片段来自位姿得分最差的留出记录，按窗口平均平移误差相对保持的增量筛选，取最接近该记录第 90 百分位且视频完整的窗口。该片段用于诊断。','',
              f"服务器检查点位于 `{ck}`。数据中的 floor / 追踪刚体坐标和编码器读数已有记录；机器人基座外参、手部工具变换和两个执行关节的零位/方向映射仍需实测确认。闭环实机试验次数为 0，成功率待测。"]
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(selection),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    select(p.parse_args().root)
