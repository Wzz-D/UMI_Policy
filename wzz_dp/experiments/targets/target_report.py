"""Publish the paired 30k results and contact/motion diagnostics."""
import argparse
import csv
from statistics import mean, stdev
import numpy as np
from wzz_dp.action_targets import COMBINED
from wzz_dp.experiments.targets.target_results import COMBINED_DEST, DEST, GROUPS
from wzz_dp.experiments.targets.target_ablation import OUT
from wzz_dp.experiments.sweep.sweep_score import SESSIONS

NAMES={'absolute':'绝对值冠军','joint_delta':'关节增量','adc_delta':'ADC 增量',COMBINED:'关节＋ADC 增量'}


def read_rows(dest,file):
    with (dest/(file+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main(combined=False):
    dest=COMBINED_DEST if combined else DEST
    groups=(*GROUPS,COMBINED) if combined else GROUPS
    def rows(file):
        return read_rows(dest,file)
    summary={(r['mode'],r['metric']):r for r in rows('summary')}
    final=rows('paired_seeds')
    strata=rows('joint_change_bins')
    phases=rows('phase_errors')
    floors=rows('adc_range')
    def avg(mode,metric):
        return float(summary[mode,metric]['mean'])
    def first_bin(mode,key,metric,channel=None):
        chosen=[r for r in strata if r['mode']==mode and r['session']=='all' and r['change_deg']==key
                and (channel is None or r['channel']==channel) and int(r['n'])]
        return np.average([float(r[metric]) for r in chosen],weights=[int(r['n']) for r in chosen])
    def phase(mode,session,ph,side,field,est='prediction'):
        selected=[float(r[field]) for r in phases if r['config']==mode and r['session']==session and
                  r['phase']==ph and r['hand']==side and r['horizon']=='mean_16' and r['estimator']==est]
        assert len(selected)==3,(session,ph,field)
        return mean(selected)
    def contact(mode,ph,est='prediction'):
        return mean(phase(mode,rec,ph,side,c,est) for rec in ('008','009') for side in ('left','right')
                    for c in ('finger0_counts','finger1_counts'))
    title='关节与 ADC 同时使用增量的配对实验' if combined else '关节增量与 ADC 增量实验'
    lines=['# '+title,'','固定 30k EMA，训练种子为 42、73、101。每个检查点用推理种子 17、42、97 在相同的 2,749 个窗口复评。低分表示误差小，保持基线为 1。','',
           '| 版本 | 综合 | 位姿 | 关节 | ADC | 首步关节 |','|---|---:|---:|---:|---:|---:|']
    for m in groups:
        lines.append('| '+NAMES[m]+' | '+' | '.join(f'{avg(m,k):.4f}' for k in ('total','pose','joint','adc','joint_first'))+' |')
    lines+=['','## 预定主指标','',
            '| 新版 | 训练种子 42 差值 | 73 | 101 | 配对均值 ± 样本标准差 | 改善种子数 | 判定 |',
            '|---|---:|---:|---:|---:|---:|---|']
    metrics=[('joint_delta','joint_first'),('adc_delta','adc')]
    if combined:
        metrics.extend([(COMBINED,'joint_first'),(COMBINED,'adc')])
    for m,k in metrics:
        sr=summary[m,k]
        diff=[float(r['delta_'+k]) for r in final if r['mode']==m]
        wins=int(sr['seeds_improved'])
        good=mean(diff)<0 and wins>=2
        label=NAMES[m]+(' · 首步关节' if k=='joint_first' else ' · 四指 ADC')
        lines.append('| '+label+' | '+' | '.join(f'{d:+.4f}' for d in diff)+
                     f' | {mean(diff):+.4f} ± {stdev(diff):.4f} | {wins}/3 | '+('有正向证据' if good else '未达预定标准')+' |')
    if combined:
        paired=rows('combined_vs_controls')
        lines+=['','### 联合版相对三个对照的变化','','每格是联合版减同种子对照的平均差值 ± 样本标准差。负值表示联合版误差较低。','',
                '| 对照 | 综合 | 位姿 | 关节 | ADC | 首步关节 |','|---|---:|---:|---:|---:|---:|']
        for control in GROUPS:
            cells=[]
            for metric in ('total','pose','joint','adc','joint_first'):
                d=[float(r[metric]) for r in paired if r['control']==control]
                cells.append(f'{mean(d):+.4f} ± {stdev(d):.4f}')
            lines.append('| '+NAMES[control]+' | '+' | '.join(cells)+' |')
        retained=[]
        for single,metric in (('joint_delta','joint_first'),('adc_delta','adc')):
            original=avg('absolute',metric)
            retained.append((original-avg(COMBINED,metric))/(original-avg(single,metric)))
        lines+=['',f'以绝对值冠军为起点，联合版在首步关节上取得了单独改关节收益的 {retained[0]:.1%}，在四指 ADC 上取得了单独改 ADC 收益的 {retained[1]:.1%}。百分比以三个训练种子的平均分计算，100% 对应单项版自身的改善幅度。',
                '','[分种子查看联合版相对各对照的变化](combined_vs_controls.csv)',
                '','### 各验证记录的综合分','','| 版本 | 008 | 009 | 010 |','|---|---:|---:|---:|']
        per_session=rows('session_scores')
        for m in groups:
            vals=[mean(float(r['total']) for r in per_session if r['mode']==m and r['session']==rec)
                  for rec in SESSIONS]
            lines.append('| '+NAMES[m]+' | '+' | '.join(f'{v:.4f}' for v in vals)+' |')
        lines+=['','[每个种子、每段记录的位姿、关节和 ADC 分](session_scores.csv)',
                '','### 原始单位下的左右手误差曲线','',
                '每条线取三个训练种子的均值，浅紫区域覆盖联合版三个种子的范围。关节画首步 MAE，手腕和指尖画 16 步平均误差，全部按验证窗口等权计算。虚线为保持基线，逐通道的物理单位标于各子图。',
                '','![双手逐通道物理误差](channel_curves.png)','','[曲线数据](channel_history.csv)']
    lines+=['','首步关节分取未来 0.1 秒的四关节相对保持误差。ADC 分沿用四指和两个时距的原评分公式。综合分的场景、动作分量和时距权重与上一轮相同。','',
            '![三个训练种子的训练与验证曲线](curves.png)','',
            '各版本训练 MSE 使用各自的训练集归一化。曲线中的验证点使用推理种子 42，表中 30k 结果使用 17、42、97。','',
            '## 执行首步时四关节的误差','',
            '按示教首步实际变化分档，汇总全部窗口、四个关节及三个训练种子的 MAE（度），以观测数量加权。逐手 q0/q1 和逐场记录见 CSV。','',
            '| 版本 | ≤1° | (1°, 3°] | >3° |','|---|---:|---:|---:|']
    bins=('<=1','(1,3]','>3')
    for m in (*groups,'hold'):
        vals=[first_bin('absolute' if m=='hold' else m,g,'hold_deg' if m=='hold' else 'mae_deg') for g in bins]
        lines.append('| '+NAMES.get(m,'保持')+' | '+' | '.join(f'{v:.3f}' for v in vals)+' |')
    compared=('absolute','joint_delta',COMBINED) if combined else ('absolute','joint_delta')
    lines+=['','逐通道对照，每格依次是'+' / '.join(NAMES[m] for m in compared)+'。','',
            '| 首步变化 | 左 q0 ° | 左 q1 ° | 右 q0 ° | 右 q1 ° |','|---|---:|---:|---:|---:|']
    for g in bins:
        cells=[' / '.join(f'{first_bin(m,g,"mae_deg",ch):.2f}' for m in compared)
               for ch in ('Lq0','Lq1','Rq0','Rq1')]
        lines.append('| '+g+' | '+' | '.join(cells)+' |')
    lines+=['','## 接触、释放与持续夹持','',
            '抓取和释放列按 008/009、左右手和四指等权汇总 16 步 ADC MAE。竖持列仅取 010 右手。单位为原始 counts。','',
            '| 版本 | 抓取 | 释放 | 竖持右指 0 | 竖持右指 1 |','|---|---:|---:|---:|---:|']
    for name in (*groups,'hold'):
        m='absolute' if name=='hold' else name
        e='hold' if name=='hold' else 'prediction'
        vals=[contact(m,p,e) for p in ('grasp','release')]
        vals.extend(phase(m,'010','upright','right',f'finger{i}_counts',e) for i in range(2))
        lines.append('| '+NAMES.get(name,'保持')+' | '+' | '.join(f'{v:.2f}' for v in vals)+' |')
    timing=rows('contact_timing')
    lines+=['','按逐指读数相对锚点同向变化至少 30 counts 且连续两个预测时刻达到阈值，取首次越阈所在示教阶段。此指标描述有明显读数变化的窗口，重叠窗口可包含同一物理事件。下表列出方向匹配的预测平均延迟（正值为晚，单位 ms）和 1.6 秒内漏检率。两列一起判断，以免漏检使延迟看似更短。','',
            '| 版本 | 抓取延迟 / 漏检率 | 释放延迟 / 漏检率 |','|---|---:|---:|']
    for m in groups:
        cells=[]
        for ph in ('grasp','release'):
            data=[r for r in timing if r['mode']==m and r['phase']==ph]
            n=sum(int(r['forecasts']) for r in data)
            hits=sum(int(r['matched']) for r in data)
            lag=sum(int(r['sum_lag_ms']) for r in data)
            delay=f'{lag/hits:+.1f} ms' if hits else '无匹配'
            cells.append(f'{delay} / {1-hits/n:.1%}' if n else '无有效窗口')
        lines.append('| '+NAMES[m]+' | '+' | '.join(cells)+' |')
    lines+=['','[逐指越阈时间与覆盖数量](contact_timing.csv)','',
            '### 表示范围所允许的最低误差','',
            '将每个真实值投到对应窗口的可输出区间，所得 MAE 是已知真实未来时的理论下界。ADC 增量版的区间为当前读数加训练集增量范围。实际误差与下界的差距反映该模型在可达区间内仍有的预测误差。','',
            '| 表示 | 010 全段右指 0 / 1 下界 | 竖持右指 0 / 1 下界 |','|---|---:|---:|']
    for m in (('absolute','adc_delta',COMBINED) if combined else ('absolute','adc_delta')):
        cells=[]
        for ph in ('all','upright'):
            vals=[mean(float(r['floor_counts']) for r in floors if r['mode']==m and r['phase']==ph and r['channel']==f'R{i}') for i in (0,1)]
            cells.append(' / '.join(f'{v:.2f}' for v in vals))
        lines.append('| '+NAMES[m]+' | '+' | '.join(cells)+' |')
    lines+=['','## 交付','',
            '[配对种子、分项差值](paired_seeds.csv) · [各指标均值与标准差](summary.csv) · [各组物理误差](physical_errors.csv) · [首步变化分档](joint_change_bins.csv) · [逐阶段误差](phase_errors.csv) · [ADC 范围与下界](adc_range.csv)','',
            '[训练记录](training.csv.gz) · [验证里程碑](validation_history.csv) · [抓取回放](grasp.mp4) · [交接回放](handoff.mp4) · [竖持回放](upright.mp4)','',
            f'实验的 EMA、续训点与逐窗口预测保存在服务器 `{OUT}/<模式>/seed-<种子>/`。模型配置保存在检查点。回放使用同一窗口、训练种子 42 和推理种子 42。上述对照衡量原三个验证 session 上的表现，真机成功率待测。']
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--combined',action='store_true')
    main(parser.parse_args().combined)

