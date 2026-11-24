"""Create right-hand first-step physical-error comparison plots and tables."""
import argparse
import csv
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from right_first_eval_data import load,save
from right_first_eval import CHANNELS,table


def rows(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))


def report(root):
    out=root/'report';out.mkdir(exist_ok=True)
    frozen=load(root/'frozen.json')
    mode='confirm' if (root/'confirm-errors.csv').is_file() else 'freeze'
    allrows=rows(root/(mode+'-errors.csv'))
    if (root/'test-errors.csv').is_file():allrows+=rows(root/'test-errors.csv')
    table(out/'physical_errors.csv',allrows)
    ranking=load(root/(mode+'-ranking.json'))
    ranks=sorted((r for r in ranking if r['candidate'] in ('A','B')),key=lambda r:(r['seed'],-r['qualifies'],r['score']))
    tab=[]
    for r in ranks:
        tab.append(dict(config=r['candidate'],seed=r['seed'],step=r['step'],score=r['score'],
                all_mm=r['means'][0],all_deg=r['means'][1],active_mm=r['means'][2],active_deg=r['means'][3],
                beats_H20=r['improves_H20'],beats_CV_active_both=r['beats_CV_active_both'],within_goal=r['reaches_physical_goal']))
    table(out/'ranking.csv',tab)
    def select(k,step,seed=42,split='validation',stat='mean',pool='full',subset='all'):
        return next(r for r in allrows if (r['config'],int(r['step']),int(r['seed']),r['split'],r['stat'],r['pool'],r['stratum'])
                                ==(k,step,seed,split,stat,pool,subset))
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for j,sub in enumerate(('all','active')):
        for i,ch in enumerate(CHANNELS[:2]):
            ax=axes[j,i]
            for k in ('A','B'):
                steps=(5000,10000,20000)
                ax.plot(np.array(steps)/1000,[float(select(k,t,subset=sub)[ch]) for t in steps],'-o',label=k)
            for k,step,col,style in [('H',20000,'#286e46','--'),('CV',0,'#93583a',':'),('hold',0,'#545454','-.')]:
                ax.axhline(float(select(k,step,subset=sub)[ch]),color=col,ls=style,label=k if k!='H' else 'H 20k')
            ax.axhline([2.,.5][i],color='#7d616e',ls=':',alpha=.65,label='Goal')
            ax.set_ylabel(('Position error (mm)','Rotation error (deg)')[i]);ax.set_xlabel('New run step (thousands)')
            ax.set_title(('All 3,266 windows','Frozen 391 loaded rotation windows')[j]);ax.grid(alpha=.15)
    axes[0,1].legend(fontsize=8,ncol=2)
    fig.suptitle('Right hand at +0.1 s | validation MAE | seed 42')
    fig.savefig(out/'validation.png',dpi=160);plt.close(fig)
    traces=[]
    for k,seed in sorted({(r['candidate'],r['seed']) for r in ranks}):
        path=root/f'{k}{seed}'/'train.log'
        if not path.exists():continue
        for l in path.open():
            try:v=json.loads(l)
            except (ValueError,TypeError):continue
            if isinstance(v,dict) and 'step' in v and 'weighted_mse' in v:
                traces.append(dict(config=k,seed=seed,step=int(v['step']),training_objective=v['weighted_mse'],unweighted=v['action_mse']))
    if traces:
        table(out/'training.csv',traces)
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for k,s in sorted({(v['config'],v['seed']) for v in traces}):
            for ax,ch in zip(axes,['training_objective','unweighted']):
                b={}
                for v in traces:
                    if (v['config'],v['seed'])==(k,s):b.setdefault((v['step']-1)//250,[]).append(v[ch])
                x=sorted(b);ax.plot([(i+.5)*250 for i in x],[np.mean(b[i]) for i in x],label=f'{k} seed {s}')
                ax.set_xlabel('Optimizer step');ax.set_yscale('log');ax.grid(alpha=.2)
        axes[0].set_ylabel('Optimized loss');axes[1].set_ylabel('Normalized action MSE');axes[1].legend()
        fig.savefig(out/'training.png',dpi=155);plt.close(fig)
    s=['# 开盖策略右手下一步诊断与定向优化','', '目标是右手 +0.1 秒的平移平均误差 ≤2 mm、旋转平均误差 ≤0.5°。全验证集与受力且明显转腕子集分别考核两项。综合分取四项误差除以各自目标后的最大值。','',
       '验证集有 3,266 个窗口。391 个窗口在锚点右手至少一指绝对力 ≥1 N，随后右腕相对转角 ≥4.2583575°。这项筛选使用示教，描述有载转腕，瓶盖是否一同转动需要独立观测。','',
       '| 策略 | 种子 | 步数 | 全部 mm / ° | 有载转腕 mm / ° | 最大比值 | 双项胜过有载匀速 |','|---|---:|---:|---:|---:|---:|---|']
    for r in [r for r in ranking if r['seed']==42 and r['candidate'] in ('hold','CV','H')]+ranks:
        x=r['means'];s.append(f"| {r['candidate']} | {r['seed']} | {r['step']} | {x[0]:.3f} / {x[1]:.3f} | {x[2]:.3f} / {x[3]:.3f} | {r['score']:.3f} | {'是' if r['beats_CV_active_both'] else '否'} |")
    s+=['','A 从最近四帧姿态构造三次历史增量，B 加入首步右腕物理误差损失。两者均从相同训练种子的预训练视觉初始化开始，使用相同的四帧有效训练窗口。所有版本在完整验证集评估，同时按同一有效历史掩码复算。','']
    a=load(root/'validation-audit.json');v=a['stats']
    s += [f"由缓存标签重构双腕所有未来时刻，最大误差为 {v['roundtrip_mm']['maximum']:.3g} mm、{v['roundtrip_deg']['maximum']:.3g}°。H 的目标通过真实归一化、输出范围裁剪和反归一化后，右腕首步裁剪误差最大为 {v['first_right_clip_mm']['maximum']:.3g} mm、{v['first_right_clip_deg']['maximum']:.3g}°。",'',
          '| 设备 | 原生追踪间隔 P50 ms | 锚点追踪年龄 P90 ms | 原生目标时距 P50 / P90 ms | 右相机年龄 P90 ms | 近静止窗口数 | 近静止内步长 P50 mm / ° |','|---|---:|---:|---:|---:|---:|---:|']
    for dev,d in sorted(a['by_device'].items()):
        q=d['actual_target_interval_ms'];i=d.get('near_static_session_mm',{});j=d.get('near_static_session_deg',{})
        noise=f"{i['p50']:.3f} / {j['p50']:.3f}" if i.get('n') else '—'
        s.append(f"| {dev} | {d['native_interval_ms']['p50']:.2f} | {d['anchor_pose_age_ms']['p90']:.2f} | {q['p50']:.2f} / {q['p90']:.2f} | {d['right_image_age_ms']['p90']:.2f} | {i.get('n',0)} | {noise} |")
    s+=['','网格标签严格相距 100 ms，随后分别取两个时刻最新的已到达追踪消息。时间统计使用 MCAP 记录时钟。近静止在相同验证会话的全段有效网格中，以 0.5 秒两端移动 ≤2 mm、转动 ≤0.5°、期间关节变化 ≤1° 筛选，再测中间 0.1 秒步长。该数值兼含真实微动与观测抖动，不能解释为纯传感器噪声。','',
        '接触上升与持续受力沿用上一轮右手四步阈值。急停要求之前移动 ≥2 mm 或转动 ≥0.5°，随后一步 ≤1 mm 且 ≤0.25°。反向要求相邻两步平移均 ≥2 mm 或转角均 ≥0.5°，对应向量点积为负。分层可重叠。','']
    if frozen['candidate'] is None:s+=['全部六个里程碑均未同时满足两个晋级条件。保留 H 20k 作为右手首步比较基准，实验在验证集结束。']
    else:
        cf=load(root/'confirmed.json')
        s.append(f"冻结 {frozen['candidate']} 的 {frozen['step']} 步，种子 73 在相同步数复验，{'通过' if cf['replicated'] else '未通过'}相对 H 与匀速的门槛。")
        if cf['test']:
            r=next(v for v in load(root/'test-ranking.json') if v['candidate']==frozen['candidate'])
            y=r['means'];s.append(f"历史测试冻结评估得到全部 {y[0]:.3f} mm / {y[1]:.3f}°，有载转腕 {y[2]:.3f} mm / {y[3]:.3f}°。按同一相对门槛判断为{'通过' if r['qualifies'] else '未通过'}，绝对目标为{'达到' if r['reaches_physical_goal'] else '未达到'}。")
            approved=bool(cf['replicated'] and r['qualifies'])
            s.append('此候选可以进入后续仿真对照。' if approved else '保留 H 20k 右手首步基准。')
            save(out/'decision.json',dict(candidate=frozen['candidate'],step=frozen['step'],replicated=cf['replicated'],
                   heldout_relative_gate=r['qualifies'],hits_absolute_targets=r['reaches_physical_goal'],sim_candidate=approved))
        else:s.append('第二个种子未满足晋级条件。保留 H 20k 作为右手首步比较基准。')
    if frozen['candidate'] is None:
        save(out/'decision.json',dict(candidate=None,sim_candidate=False,reason='No seed-42 candidate passed validation gates'))
    s+=['','[完整逐通道平均与 P90](physical_errors.csv) · [A/B 排名](ranking.csv) · [验证曲线](validation.png)','']
    if traces:s+=['[训练曲线](training.png) · [训练日志指标](training.csv)','']
    (out/'REPORT.md').write_text('\n'.join(s),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);report(p.parse_args().root.resolve())
