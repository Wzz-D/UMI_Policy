"""Create the local report and figures from completed paired MuJoCo trials."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

def read(path):
    with path.open(encoding='utf8') as f:return list(csv.DictReader(f))

def label(name):
    return {'registered-H20':'H20','registered-H30':'H30',
            'registered-right_first_A20000':'A20',
            'registered-history_candidate':'History candidate'}.get(name,name)

def hold_plot(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=read(root/'grasp_hold_force.csv')
    modes=(('maintain_servo_preload','Keep preload setpoint','#257773'),
           ('hold_measured_angle','Hold measured angle','#bb573d'))
    fig,axes=plt.subplots(1,2,figsize=(9.1,3.2),layout='constrained',sharey=True)
    times=np.array(sorted({float(r['time_s']) for r in rows}));seeds=sorted({r['seed'] for r in rows})
    for ch,ax in zip(('R0_N','R1_N'),axes):
        for mode,label,color in modes:
            look={(r['seed'],float(r['time_s'])):float(r[ch]) for r in rows if r['command']==mode}
            v=np.array([[look[s,t] for t in times] for s in seeds])
            ax.fill_between(times,v.min(0),v.max(0),color=color,alpha=.2)
            ax.plot(times,v.mean(0),label=label,color=color,lw=2,marker='o',ms=2.6)
        ax.set_title(f'Right fingertip {ch[1]}');ax.set_xlabel('Time (s)');ax.set_xlim(0,2);ax.grid(alpha=.18)
    axes[0].set_ylabel('Measured normal force (N)');axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle('Grip force under identical wrist commands    |    Four registered resets',fontsize=12,weight='bold')
    fig.savefig(root/'grasp_hold_force.png',dpi=170);plt.close(fig)

def plots(names,root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for tier in ('contact','approach'):
        fig,axes=plt.subplots(len(names),3,figsize=(12.5,2.5*len(names)),squeeze=False,layout='constrained')
        for row,name in enumerate(names):
            with np.load(root/'replays'/name/f'{tier}-1100.npz') as d:
                t=d['control_step']/10
                axes[row,0].plot(t,np.rad2deg(d['turn_rad']-d['turn_rad'][0]),c='#287a79',lw=1)
                axes[row,1].plot(t,d['actual_force'][:,1,0],c='#164d73',lw=1,label='F0 measured')
                axes[row,1].plot(t,d['predicted_force'][:,1,0],c='#bd5b39',lw=.8,label='F0 predicted',alpha=.8)
                axes[row,2].plot(t,d['ik_pos_mm'][:,1],c='#33658a',lw=1,label='Right')
                axes[row,2].plot(t,d['ik_pos_mm'][:,0],c='#b87526',lw=.75,label='Left',alpha=.85)
            axes[row,0].set_ylabel(label(name))
            if row==0:
                for ax,title in zip(axes[row],('Cap rotation from start (deg)','Right fingertip force (N)','Wrist target error (mm)')):ax.set_title(title)
                for ax in axes[row,1:]:ax.legend(fontsize=8)
            for ax in axes[row]:ax.set_xlabel('Time (s)');ax.grid(alpha=.18)
        fig.suptitle(f'Paired {tier} reset    |    Seed 1100    |    Thread release at 450°',fontsize=14)
        fig.savefig(root/f'{tier}_tracking.png',dpi=145);plt.close(fig)

def main(root):
    rows=read(root/'success_by_tier.csv');names=list(dict.fromkeys(r['policy'] for r in rows))
    official=all(n.startswith('registered-') for n in names)
    plots(names,root)
    tiers={'contact':'已夹住瓶盖','approach':'从瓶盖上方接近'}
    report=['# 开盖策略 MuJoCo 配对闭环试验','',
        '每个策略使用相同的40个初态，每个最多运行90秒。每档的20个种子改变瓶子在桌面的位置（两个方向均为±8 mm）和采样噪声，瓶型及螺纹参数相同。策略以10 Hz重新观察并预测未来16步，只执行第1步。腕部命令由机器人自身的双臂逆运动学控制器执行，四个独立指关节执行角度命令。',
        '', '## 任务结果','',
        '| 权重 | 初始右手 | 成功 | 95% Wilson区间 | 解锁次数 | 曾接触盖 | 最大正向转角中位数 |','|---|---|---:|---:|---:|---:|---:|']
    if official and all(int(r['successes'])==0 for r in rows):
        count=sum(int(r['trials']) for r in rows)
        summary='、'.join(label(name) for name in names)
        report[6:6]=[f'{summary} 在两档初态中均未完整开盖，共 {count} 次正式试验。按闭环任务成功率，这一批试验无法选出优胜权重。','']
    for r in rows:
        report.append(f"| {label(r['policy'])} | {tiers[r['tier']]} | {r['successes']}/{r['trials']} | "
            f"{100*float(r['wilson95_low']):.1f}–{100*float(r['wilson95_high']):.1f}% | {r['unlocked']} | "
            f"{r['right_contact_trials']} | {float(r['median_peak_turn_deg']):.2f}° |")
    outcomes={(r['policy'],r['tier']):r for r in rows}
    if ('registered-right_first_A20000','approach') in outcomes:
        approach=outcomes['registered-right_first_A20000','approach']
        hold=outcomes['registered-H30','contact']
        report+=['',f"A20 从上方接近时有 {approach['right_contact_trials']}/{approach['trials']} 次碰到瓶盖，"
                 f"平均仅在 {float(approach['mean_right_contact_fraction']):.2%} 的控制时刻保持触盖。"
                 f"H30 从已夹盖开始时，转角最大的试次达到 {float(hold['max_peak_turn_deg']):.1f}°，"
                 f"该档的中位数为 {float(hold['median_peak_turn_deg']):.1f}°。"]
    turn_file=root/'turn_support.csv'
    if turn_file.is_file():
        turns=read(turn_file)
        if {r['policy'] for r in turns}!=set(names):raise ValueError('Turn diagnostics cover different policies')
        row=max((r for r in turns if r['policy']=='registered-H30' and r['tier']=='contact'),
                key=lambda r:float(r['peak_sampled_forward_deg']))
        loaded=sum(int(r['bilateral_loaded_ticks']) for r in turns)
        contact='正在触盖' if row['right_cap_at_peak']=='True' else '已离开瓶盖'
        report+=['',f"H30 的最大转角出现在种子 {row['seed']} 的 {float(row['peak_time_s']):.1f} 秒，"
                 f"此时瓶身倾斜 {float(row['tilt_at_peak_deg']):.1f}°，右手{contact}，"
                 f"两指中较大的力为 {float(row['max_right_force_at_peak_N']):.2f} N。"
                 f"逐个检查 {len(turns)} 次试验每次执行命令后的 10 Hz 记录，同时出现左手触瓶、右手触盖、两手各至少一指达到 1 N 的时刻共有 {loaded} 个。"
                 "这些记录能区分倒瓶时的转动和有夹持力时的拧盖。[逐例接触与转角核对](turn_support.csv)"]
    report+=['','H20、H30 分别取开盖长训 H 组种子42在20k、30k的 EMA 权重。A20 取右腕首步优化实验 A 组种子42在20k的 EMA 权重。[权重路径和部署命令](../../sim_scenes/cap_policy/registered_lane.sh)',
             '', '成功要求瓶盖正转450°并脱开，右手夹持瓶盖向上移离瓶口至少40 mm，左手保持持瓶且瓶倾角低于30°，连续满足0.5秒。表中的最大转角覆盖全程，可能包含脱离接触后的转动。物体状态用于计分。策略只接收双腕RGB、腕部姿态、关节角和四指力历史。',
             '', '## 控制跟踪','',
             '| 权重 | 右手初态 | 左手持瓶时间 | 右手触盖时间 | 左/右腕平移误差 mm | 左/右腕旋转误差 ° |',
             '|---|---|---:|---:|---:|---:|']
    ind={(r['policy'],r['tier'],r['hand'],r['channel']):float(r['episode_mean_MAE']) for r in read(root/'tracking_by_tier.csv')}
    for r in rows:
        def val(channel):return ' / '.join(f"{ind[r['policy'],r['tier'],s,channel]:.2f}" for s in ('left','right'))
        report.append(f"| {label(r['policy'])} | {tiers[r['tier']]} | {float(r['mean_left_contact_fraction']):.2%} | {float(r['mean_right_contact_fraction']):.2%} | {val('translation_mm')} | {val('rotation_deg')} |")
    if (names[0],'contact','right','q0_deg') in ind:
        report+=['','| 权重 | 右手初态 | 右 q0 / q1 目标与实测 ° | 右 F0 / F1 预测与实测 N |',
                 '|---|---|---:|---:|']
        for r in rows:
            def right(channel):return ind[r['policy'],r['tier'],'right',channel]
            report.append(f"| {label(r['policy'])} | {tiers[r['tier']]} | {right('q0_deg'):.2f} / {right('q1_deg'):.2f} | {right('F0_N'):.2f} / {right('F1_N'):.2f} |")
    report+=['','跟踪误差按每个0.1秒末的请求和实测比较，再对各试次等权汇总。表中q0/q1按标定后的示教编码器角度计，CSV另外保留URDF转动副的机械角度。力按训练通道报告，比较预测值和下一步实测接触力，执行器控制关节角。',
             '', '[腕部、双指关节与四指牛顿力跟踪](tracking_by_tier.csv) · [逐试次分项与P90](tracking_by_trial.csv) · [各次成败和诊断](trials.csv) · [配对试次差值](paired_outcomes.csv)',
             '', '## 与训练初态的差距','']
    if (root/'grasp_hold_force.csv').is_file():hold_plot(root)
    source=root/'support'/'reset_support.json'
    if source.exists():
        support=json.loads(source.read_bytes())
        report+=['最近邻来自开盖核心训练集，从左腕坐标系比较右腕相对位置与旋转。接触取两手分别至少一指绝对力达到1 N，接近取左手达到1 N且右手两指绝对力都不超过0.5 N。距离以30 mm、15°分别归一再取欧氏范数。真实参照为每会话最多抽4个同档锚点，在其他训练会话中寻找最近邻。',
                 '', '| 初态 | 训练锚点 | 会话 | 仿真最近邻平移/旋转中位数 | 仿真距离中位数 | 真实跨会话距离 P50/P90 |','|---|---:|---:|---:|---:|---:|']
        for tier,r in support.items():
            report.append(f"| {tiers[tier]} | {r['anchors']:,} | {r['sessions']} | {r['sim_nearest_mm_median']:.1f} mm / {r['sim_nearest_deg_median']:.1f}° | {r['sim_nearest_score_median']:.2f} | {r['real_cross_session_score_median']:.2f} / {r['real_cross_session_score_p90']:.2f} |")
    if official:
        report+=['','独立验收先于正式评测，40个复位全部满足机械关节限位、双臂IK、两侧预期接触状态、初始力范围、右相机盖中心可见及瓶轴偏离画面向下不超过15°。每个正式试次的初始双腕状态和四指力历史指纹均与对应验收记录匹配。与单条标定示教的双腕相对位置仍相差约83 mm。',
                 '', '[40个复位的独立验收](registered/acceptance.csv) · [同档最近邻明细](support/reset_neighbors.csv)']
    report+=['','在原域偏移对照中，与冻结实录接触参考帧相比，初始左右腕位置各差约58 mm，绝对姿态分别差51°和159°。示教和策略使用同一换轴约定。图像拟合外参、每指编码器零点和增益、瓶盖摩擦与螺纹行程均影响迁移。真实机器人的成功率需另行测量。',
             '', '[真实与仿真初态画面](paired_reset_views.jpg) · [夹爪与相机拟合](contact_calibration.json) · [两档初态清单](cases.json)',
             '', '## 物理正负对照','',
             '在正式注册工况中，脚本经同一双臂控制器反复松开、回转、重抓后开盖，正向转角峰值7.857 rad，抬升51.0 mm。保持、反拧和直接上提均未解锁。原域偏移工况的脚本也成功开盖，抬升56.3 mm。新架构使用0.6、0.1、0秒三帧历史并额外输入四帧稠密右腕姿态，已用一步训练的检查点完成两次采样和执行。',
             '', '[正负控与传感器读数](commissioning.json) · [注册工况正控三视角视频](scripted_open.mp4)', '', '## 同一初态的回放','',
             '[接触工况曲线](contact_tracking.png) · [接近工况曲线](approach_tracking.png)','']
    for name in names:
        links=[]
        for tier,title in (('contact','接触'),('approach','接近')):
            path=Path('verified-replays')/name/f'{tier}-1100.mp4'
            if (root/path).is_file() and (root/path.with_suffix('.json')).is_file():
                links.append(f"[{title}三视角]({path.as_posix()})（[重放核对]({path.with_suffix('.json').as_posix()})）")
            else:
                links.append(f"[{title}双腕录像](replays/{name}/{tier}-1100.mp4)")
        report.append(f"- {label(name)} · " + ' · '.join(links))
    if (root/'verified-replays').is_dir():
        report+=['','三视角回放并列展示外部相机与双腕相机。重放使用记录的双腕目标和四个夹爪关节命令逐步重新执行，核对两只手腕的变换矩阵、全部手指角度、瓶盖转角和轴向抬升。链接中的核对文件列出每项最大偏差。']
    if (root/'registered'/'success_by_tier.csv').is_file():
        reg=read(root/'registered'/'success_by_tier.csv')
        report+=['','## 双腕姿态注册与预选种子','',
                 '使用冻结训练参考帧求解双腕姿态。12个偏航角中有3个能在实际关节范围内同时维持两侧接触，按预定顺序取最小的270°。双腕静态姿态误差各低于0.2°，两手相对位置仍差约83 mm。脚本在该初态抬盖51.0 mm，三个负对照均未解锁。H20和H30用相同的1100、1101种子各试两档，共8次。' +
                 ('这8次包含在正式试验中，每个初态仅计分一次。' if official else ''),'',
                 '| 权重 | 右手初态 | 成功 | 曾触盖 | 转角中位数 |','|---|---|---:|---:|---:|']
        for r in reg:report.append(f"| {label(r['policy'])} | {tiers[r['tier']]} | {r['successes']}/{r['trials']} | {r['right_contact_trials']} | {float(r['median_peak_turn_deg']):.2f}° |")
        source=root/'registered'/'support'/'reset_support.json'
        if source.is_file():
            for tier,r in json.loads(source.read_bytes()).items():
                report+=['',f"注册后{tiers[tier]}一档与同档训练锚点最近邻的误差中位数为{r['sim_nearest_mm_median']:.1f} mm / {r['sim_nearest_deg_median']:.1f}°。"]
        report+=['','右腕图像的瓶轴用盖中心指向瓶身中心线表示，画面正下方为0°。6张实录中的方向在 −3.65° 到 +1.17° 之间。原域偏移接触及接近工况为 −177.85°、−174.63°，注册后为 −1.74°、+2.04°。右腕仿真图的盖中心均通过分割和射线检查。左腕盖中心位于画面上方之外。实录点由人工标注，仿真点来自相机投影。',
                 '', '[实录标注图](axis_recordings.jpg) · [两双腕视角与瓶轴投影](axis_simulation.jpg) · [像素坐标与方向](bottle_axis.csv)']
        report+=['','[双腕姿态可达性](registered_reset_feasibility.json) · [独立对照明细](registered/trials.csv)']
    if official and (root/'domain_shift'/'success_by_tier.csv').exists():
        report+=['','## 原视觉域偏移工况','',
                 '| 权重 | 右手初态 | 成功 | 解锁 | 最大转角中位数 |','|---|---|---:|---:|---:|']
        for r in read(root/'domain_shift'/'success_by_tier.csv'):
            report.append(f"| {r['policy']} | {tiers[r['tier']]} | {r['successes']}/{r['trials']} | {r['unlocked']} | {float(r['median_peak_turn_deg']):.2f}° |")
        report+=['','该组80例单独统计，保留初始视觉和双腕姿态偏移对任务的影响。',
                 '', '[域偏移试次](domain_shift/trials.csv) · [同档训练分布对照](domain_shift/support/reset_neighbors.csv)']
    if (root/'GRIP_HOLD.md').is_file():
        report+=['','## 保持关节角时的接触力','',
            '4个注册接触初态下，腕部命令逐步相同。各指保持原伺服预载时，右手两指在0.1秒的实测力为4.39 / 4.46 N。每步仅把最新实测角作为目标时，读数在0.1秒降到0.18 / 0.17 N。这项对照单独揭示了角度伺服对持续受力的影响，未参与策略评分。',
            '', '[四个初态、控制器源码与完整说明](GRIP_HOLD.md) · [右手力时间曲线](grasp_hold_force.png) · [逐步读数](grasp_hold_force.csv)']
    if (root/'first_step.csv').exists():
        report+=['','在右手已抓盖的20个正式初态中，策略第一次执行后的读数如下。','',
                 '| 权重 | 0.1秒后仍触盖 | 预测右指 F0/F1 N | 实测右指 F0/F1 N | 请求 q0/q1 变化 ° |',
                 '|---|---:|---:|---:|---:|']
        for r in read(root/'first_step.csv'):
            if r['tier']!='contact':continue
            def pair(a,b):return f"{float(r[a+'_mean']):.2f} / {float(r[b+'_mean']):.2f}"
            report.append(f"| {label(r['policy'])} | {r['first_tick_right_contacts']}/{r['trials']} | "+
                f"{pair('right_first_predicted_F0_N','right_first_predicted_F1_N')} | "+
                f"{pair('right_first_measured_F0_N','right_first_measured_F1_N')} | "+
                f"{pair('right_q0_first_requested_change_deg','right_q1_first_requested_change_deg')} |")
        report+=['','[首步腕部、关节角和力明细](first_step.csv)']
    (root/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);main(p.parse_args().root)
