"""Summarize completed 36-way screening, three-seed finalists and paired phase comparisons."""
import csv
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from wzz_dp.experiments.sweep.sweep_results import FIELDS
from wzz_dp.experiments.sweep.sweep_score import (GROUPS, HANDS, LONG, ROOT, SCREEN, SESSIONS,
                         checked_score, grid, read, score)

OUT=ROOT/'delivery'


def csvrows(name):
    with (OUT/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def screening_figure(leaders):
    equal={r['config']:float(r['total']) for r in csvrows('equal_96000.csv')}
    snapshots=[{r['id']:float(r['screen_12k']) for r in leaders},equal]
    low=min(min(s.values()) for s in snapshots)
    high=max(max(s.values()) for s in snapshots)
    fig,axes=plt.subplots(2,3,figsize=(12,6.2),layout='constrained')
    for i,points in enumerate(snapshots):
        for j,b in enumerate((8,12,24)):
            ax=axes[i,j]
            values=np.array([[points[f'b{b:02}-lr{lr}-q{q}'] for q in (1,2,4,8)] for lr in (1,2,4)])
            im=ax.imshow(values,cmap='viridis_r',vmin=low,vmax=high,aspect='auto')
            for index in np.ndindex(values.shape):
                v=values[index]
                rgb=im.cmap(im.norm(v))[:3]
                color='white' if np.dot(rgb,[.299,.587,.114])<.55 else '#172128'
                ax.text(index[1],index[0],f'{v:.3f}',ha='center',va='center',color=color)
            ax.set(title=f"Batch {b}  |  "+('12k updates' if i==0 else '96k windows drawn'),
                   xticks=range(4),xticklabels=['1','2','4','8'],yticks=range(3),yticklabels=['1e-4','2e-4','4e-4'],
                   xlabel='Joint loss weight')
            if j==0:
                ax.set_ylabel('Policy learning rate')
    fig.colorbar(im,ax=axes,label='Composite error / hold')
    fig.savefig(OUT/'parameter_grid.png',dpi=145)
    plt.close(fig)


def confirmation_figure(sel):
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for ax,f in zip(axes,sel['finalists']):
        for color,seed in zip(['#087e73','#d06728','#6854a0'],[42,73,101]):
            folder=ROOT/'runs'/f['id']/f'seed-{seed}'
            scores=[checked_score(folder/f'eval-{k}/metrics.json',k)['total'] for k in (*SCREEN,*LONG)]
            ax.plot(np.array((*SCREEN,*LONG))/1000,scores,'o-',color=color,label=f'Training seed {seed}')
        ax.axvline(f['step']/1000,color='.4',ls=':',label='Frozen update')
        ax.axhline(1,color='gray',ls='--',label='Hold')
        ax.set(title=f['id'],xlabel='Optimizer updates (thousands)',ylabel='Composite validation score')
        ax.grid(axis='y',alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncol=5,fontsize=8)
    fig.savefig(OUT/'confirmation.png',dpi=145)
    plt.close(fig)


def main():
    sel=read(ROOT/'selection.json')
    leaders=csvrows('leaderboard.csv')
    cfg=next(c for c in grid() if c['id']==sel['winner'])
    champion,runner=sel['finalists']
    frozen=sel['step']
    legacy=read(ROOT/'legacy-three-seeds/metrics.json')
    deployed=read(ROOT/'runs'/cfg['id']/'seed-42'/f'final-{frozen}'/'metrics.json')
    previous=score(legacy)
    winner=champion['seeds']['42']
    cut=min(leaders,key=lambda row:int(row['rank_12k']))
    equal=min(csvrows('equal_96000.csv'),key=lambda row:float(row['total']))
    control=next(row for row in leaders if row['id']=='b12-lr2-q1')
    pred=read(OUT/'inference.json')
    values=np.asarray(pred['prediction'])
    if pred['step']!=frozen or values.shape!=(16,26) or not np.isfinite(values).all():
        raise ValueError('Normal inference acceptance failed')
    screening_figure(leaders)
    confirmation_figure(sel)
    hold_comparison='低于' if champion['mean']<1 else '高于' if champion['mean']>1 else '等于'
    counts={}
    for row in leaders:
        if row['promoted']=='True':
            k=int(row['best_step'])
            counts[k]=counts.get(k,0)+1
    def groups_line(label,s):
        return '| '+label+' | '+' | '.join(f"{s[k]:.4f}" for k in ('total','pose','joint','adc'))+' |'
    lines=[
        '# Pick and place 并行实验结果','',
        f"36 组完成 12,000 步初筛，8 组训练到 40,000 步，两组按冻结的检查点用三个训练种子复验。冠军为 **{cfg['id']}，第 {frozen:,} 步**。该版本的有效 batch 为 {cfg['batch']}，策略学习率 {cfg['policy_lr']:g}，视觉学习率 {cfg['vision_lr']:g}，关节权重 {cfg['joint_loss_weight']} 倍。",'',
        f"冠军三次训练的综合分均值 **{champion['mean']:.4f}**，样本标准差 **{champion['sd']:.4f}**，{hold_comparison}保持基线 1.0000 的幅度为 {abs(champion['mean']-1)*100:.2f}%。部署权重使用预先指定的训练种子 42，得分 {winner['total']:.4f}。旧版使用相同三组推理噪声的得分为 {previous['total']:.4f}，两版训练种子 42 的相对变化为 {(winner['total']/previous['total']-1)*100:+.2f}%。",'',
        '## 冻结步数后的复验','',
        '| 参数版本 | 步数 | 训练种子 42 | 73 | 101 | 均值 | 标准差 |','|---|---:|---:|---:|---:|---:|---:|']
    for f in sel['finalists']:
        lines.append('| '+f['id']+f" | {f['step']:,} | "+' | '.join(f"{f['seeds'][s]['total']:.4f}" for s in ('42','73','101'))+f" | {f['mean']:.4f} | {f['sd']:.4f} |")
    lines+=['','每次训练的冻结权重都用 DDIM 种子 17、42、97 在原 2,749 个验证窗口上采样。先对每一条预测计算误差，再跨推理种子汇总。旧版只有一个历史训练种子。两个候选的步数均在新训练种子开始前固定。','',
            '| 模型 | 综合 | 位姿 | 四关节 | 四指 ADC |','|---|---:|---:|---:|---:|',
            groups_line('旧版 20k · 种子 42',previous),groups_line('冠军 · 种子 42',winner),
            groups_line('冠军 · 三次训练均值',{k:mean(s[k] for s in champion['seeds'].values()) for k in ('total',*GROUPS)}),
            '| 保持当前观测 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |','',
            '各项先除以相同 session、手、通道和时距的保持误差。全 16 步和首步分别占 75%、25%，位姿、关节、ADC 分别占 40%、40%、20%，三条验证记录 008、009、010 分别占 40%、40%、20%。',
            '', '| 记录 | 冠军综合 | 旧版综合 | 冠军位姿 | 冠军关节 | 冠军 ADC |','|---|---:|---:|---:|---:|---:|']
    for rec in SESSIONS:
        s=winner['sessions'][rec]
        lines.append('| '+rec[-3:]+f" | {s['total']:.4f} | {previous['sessions'][rec]['total']:.4f} | "+
                     ' | '.join(f"{s[k]:.4f}" for k in GROUPS)+' |')
    lines+=['','![三个训练种子的验证曲线](confirmation.png)','',
            '## 36 组初筛与训练曲线','',
            '第一行固定训练 12k 步，第二行固定抽取 96,000 个窗口。图格内数值为综合分，越低越好。相同步数下，大 batch 会看更多样本。','',
            f"固定 12k 步，{cut['id']} 的分数最低，为 {float(cut['screen_12k']):.4f}。同轮对照 b12-lr2-q1 为 {float(control['screen_12k']):.4f}。固定 96,000 次抽样，最低分为 {float(equal['total']):.4f}，对应 {equal['config']} 的第 {int(equal['step']):,} 步。",'',
            '![36 组配置的比较](parameter_grid.png)','',
            f"共享的未训练模型得分为 {read(ROOT/'initial/score.json')['total']:.4f}。初筛按 12k 综合分晋级。下表另列出晋级组在八个已验证步数中的最好结果。",'',
            '| 参数版本 | 12k 分数 | 最好步数 | 最好分数 | 位姿 | 关节 | ADC |','|---|---:|---:|---:|---:|---:|---:|']
    for r in leaders:
        if r['promoted']=='True':
            lines.append(f"| {r['id']} | {float(r['screen_12k']):.4f} | {int(r['best_step']):,} | "+
                         ' | '.join(f"{float(r[k]):.4f}" for k in ('weighted_score','pose','joint','adc'))+' |')
    lines+=['','八个长训配置的最佳步数分布为'+'、'.join(f'{k//1000}k 有 {n} 组' for k,n in sorted(counts.items()))+'。']
    lines+=['','![加权与未加权训练损失](training_curves.png)','','![验证综合分与三个动作分组](validation_scores.png)','',
            '[全部 36 组参数与排名](leaderboard.csv) · [等抽样量对照](equal_96000.csv) · [里程碑得分](checkpoint_scores.csv) · [原始训练损失](training_losses.csv.gz)','',
            '## 部署权重的分项误差','',
            '以下是种子 42 的冠军与旧版在三组共同推理噪声上的对照。每格依次为「冠军 / 旧版 / 保持」。关节为两个转动副的编码器角，指尖为原始 ADC counts。']
    for h in ('mean_16','0.1s'):
        lines+=['','### '+('全 16 步平均' if h=='mean_16' else '未来第一步（0.1 秒）'),'',
                '| 记录 | 手 | 平移 mm | 旋转 ° | q0 ° | q1 ° | 指0 counts | 指1 counts |',
                '|---|---|---:|---:|---:|---:|---:|---:|']
        for rec in SESSIONS:
            old=legacy['sessions'][rec]['errors']
            new=deployed['sessions'][rec]['errors']
            for hand in HANDS:
                cells=[' / '.join(f'{v:.2f}' for v in (new['prediction'][h][hand][k],old['prediction'][h][hand][k],
                                                       old['hold'][h][hand][k])) for k in FIELDS]
                lines.append('| '+rec[-3:]+' | '+('左' if hand=='left' else '右')+' | '+' | '.join(cells)+' |')
    lines+=['','[008 双手分项曲线](channels_008.png) · [009 双手分项曲线](channels_009.png) · [010 双手分项曲线](channels_010.png) · [全部时距和最终候选的物理误差](final_errors.csv)','',
            '## 抓取首步、交接与竖持板','',
            '| 模型 | 抓取首步四关节 MAE ° | 交接平移 / 保持 | 交接旋转 / 保持 | 竖持板右指0 counts | 竖持板右指1 counts |',
            '|---|---:|---:|---:|---:|---:|']
    for r in csvrows('phase_focus.csv'):
        cn={'Selected':'冠军','Previous 20k':'旧版 20k','Hold':'保持'}[r['model']]
        lines.append('| '+cn+' | '+' | '.join(f"{float(r[k]):.2f}" for k in
                     ('grasp_q_deg','handoff_position_ratio','handoff_rotation_ratio','upright_right_adc0','upright_right_adc1'))+' |')
    lines+=['','抓取与交接对 008 和 009 等权，竖持板取 010 的右手。各预测点沿用上一轮人工核对的示教目标时刻标签。回放锁定相同观测、实录双腕画面与 DDIM 种子 42，同时叠加示教、保持、旧版和冠军四条轨迹。',
            '','![抓取、交接与接触阶段](phase_focus.png)','',
            '[抓取首步回放](grasp.mp4) · [交接回放](handoff.mp4) · [竖持板回放](upright.mp4) · [逐阶段物理误差](phase_errors.csv)','',
            '## 检查点与验收','',
            f"服务器权重为 `{ROOT}/best.pt`。普通 predict 入口已加载该文件，输出 16 × 26 个有限值。检查点 SHA-256 见 best.sha256。",
            '','这些结果来自固定的三个留出 session。模型选择反复使用了这组验证数据。真机闭环试验次数为 0，任务成功率待测。',
            '','[种子 42 冠军权重](best.pt) · [检查点校验值](best.sha256) · [实际推理输出](inference.json) · [冻结步数与各训练种子结果](finalists.csv) · [冠军三组推理噪声的预测与示教](best_predictions.npz)']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    main()

