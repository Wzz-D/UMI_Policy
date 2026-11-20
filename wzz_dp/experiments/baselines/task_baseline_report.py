"""Export the offline evaluation and a recorded replay for a single-task run."""
import argparse
import hashlib
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from wzz_dp.action_targets import fit_targets
from wzz_dp.data import Dataset, SIDES, archive
from wzz_dp.experiments.sweep.sweep_results import FIELDS, TITLES, detail_rows, dump, loss_records
from wzz_dp.experiments.sweep.sweep_score import FINAL_SEEDS, checked_score, read, write
from wzz_dp.experiments.trajectory.trajectory_replay import frames, panel


def plots(out, losses, history, reports):
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    x = np.array([k for k,_ in losses])/1000
    y = np.array([v[0] for _,v in losses])
    width = min(25,len(y))
    axes[0].plot(x[width-1:],np.convolve(y,np.ones(width)/width,'valid'))
    axes[0].set(title='Training loss',ylabel='Normalized action MSE',yscale='log')
    for key,label in [('total','Composite'),('pose','Wrist pose'),('joint','Joints'),('adc','Fingertip ADC')]:
        axes[1].plot([r['step']/1000 for r in history],[r[key] for r in history],'.-',label=label)
    axes[1].axhline(1,ls=':',color='gray',label='Hold')
    axes[1].set(title='Held-out validation',ylabel='Error / hold')
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel('Updates (k)')
        ax.grid(alpha=.2)
    fig.savefig(out/'curves.png',dpi=155)
    plt.close(fig)
    fig, axes = plt.subplots(2,6,figsize=(17,6),layout='constrained')
    for side,row in zip(SIDES,axes):
        for field,title,ax in zip(FIELDS,TITLES,row):
            for horizon,color,label in [('mean_16','#28728c','16-step mean'),('0.1s','#b65336','First step')]:
                vals=[r['all']['prediction'][horizon][side][field] for r in reports]
                ax.plot([r['step']/1000 for r in reports],vals,'.-',color=color,label=label)
                ax.axhline(reports[0]['all']['hold'][horizon][side][field],ls=':',color=color,label=label+' hold')
            ax.set(title=f'{side.title()} {title}',xlabel='Updates (k)')
            ax.grid(alpha=.15)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=4)
    fig.savefig(out/'channels.png',dpi=148)
    plt.close(fig)


def replay(run, dest, ds, arrays):
    # Choose by demonstrated motion only, so the clip is independent of model performance.
    xyz=arrays['target'].reshape(-1,16,2,13)[...,:3]
    displacement=np.linalg.norm(xyz,axis=-1).mean(axis=(1,2))*1000
    median=np.median(displacement)
    for index in np.argsort(abs(displacement-median),kind='stable'):
        i=int(index)
        rec=str(arrays['record'][i])
        d=ds.records[ds.names.index(rec)]
        anchor=np.searchsorted(d['grid'],arrays['anchor_ns'][i])
        if all(f'{side}/{n}' in archive(ds.cache/'rgb-v1'/(d['hashes'][cid]+'.zip')).NameToInfo
               for pair in d['refs'][anchor:anchor+17] for side,(cid,n) in zip(SIDES,pair)):
            sample=dict(arrays,prediction=arrays['prediction'][:,1:2])
            chart,markers=panel(sample,i,run,track=True)
            shutil.copyfile(chart,dest/'replay.png')
            frames(ds,sample,i,chart,markers,run/'replay_frames')
            write(dest/'replay.json',dict(record=rec,index=i,anchor_ns=int(arrays['anchor_ns'][i]),
                                          inference_seed=42,mean_displacement_mm=float(displacement[i]),
                                          validation_median_mm=float(median)))
            return
    raise ValueError('No validation window has complete replay RGB')


def process(run):
    cfg=read(run/'parameters.json')
    split=read(run/'split.json')
    task,seed=cfg['task'],cfg['seed']
    counts=split['validation']
    sessions={rec:(1/len(counts),n) for rec,n in counts.items()}
    stop=cfg['stop_after']
    ck_path=run/f'step-{stop}.pt'
    ck=torch.load(ck_path,map_location='cpu',mmap=True,weights_only=False)
    assert ck['step']==stop and all(ck['config'][k]==cfg[k] for k in
        ('task','seed','steps','batch','policy_lr','vision_lr','joint_loss_weight','prediction_type','action_target'))
    assert ck['stats']==fit_targets(Dataset(task,'train'),cfg['action_target'])
    assert ck['config']['data_version']==split['data_version'] and 'ema' in ck
    del ck
    dest=run/'delivery'
    dest.mkdir(exist_ok=True)
    ds=Dataset(task,'validation')
    targets=np.concatenate([d['action'] for d in ds.records])
    anchors=np.concatenate([d['grid'][d['anchor']] for d in ds.records])
    records=np.concatenate([np.repeat(name,len(d['anchor'])) for name,d in zip(ds.names,ds.records)])
    history,reports,physical=[],[],[]
    for step in cfg['milestones']:
        ev=run/f'eval-{step}'
        report=read(ev/'metrics.json')
        assert report['task']==task
        values=checked_score(ev/'metrics.json',step,sessions=sessions)
        with np.load(ev/'samples.npz') as z:
            for k,v in [('index',np.arange(len(ds))),('target',targets),('anchor_ns',anchors),('record',records)]:
                np.testing.assert_array_equal(z[k],v)
        history.append(dict(step=step,**{k:values[k] for k in ('total','pose','joint','adc')}))
        physical.extend(detail_rows(task,seed,report))
        reports.append(report)
    ev=run/'final'
    final=read(ev/'metrics.json')
    scores=checked_score(ev/'metrics.json',stop,FINAL_SEEDS,sessions)
    assert final['task']==task
    with np.load(ev/'samples.npz') as f:
        z={k:f[k] for k in f.files}
    with np.load(run/f'eval-{stop}/samples.npz') as single:
        for k in ('record','anchor_ns','index','target','hold'):
            np.testing.assert_array_equal(z[k],single[k])
        np.testing.assert_array_equal(z['prediction'][:,1],single['prediction'][:,0])
    assert np.isfinite(z['prediction']).all() and z['prediction'].shape==(len(ds),3,16,26)
    losses=loss_records(run/'train.log')
    assert losses[-1][0]==stop
    dump(dest/'physical_errors.csv',list(detail_rows(task,seed,final)))
    dump(dest/'channel_history.csv',physical)
    dump(dest/'validation_history.csv',history)
    dump(dest/'training_history.csv',[dict(step=k,raw_mse=v[0],weighted_mse=v[1],vision_lr=v[2],policy_lr=v[3])
                                      for k,v in losses])
    plots(dest,losses,history,reports)
    replay(run,dest,ds,z)
    for filename in ('parameters.json','split.json'):
        shutil.copyfile(run/filename,dest/filename)
    with ck_path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    name=f'{task}_{cfg["action_target"]}_ema_{stop//1000}k_seed{seed}.pt'
    result=dict(task=task,**scores,training_seed=seed,ddim_seeds=list(FINAL_SEEDS),
                checkpoint=name,sha256=digest,bytes=ck_path.stat().st_size)
    write(dest/'result.json',result)
    nt,nv=sum(split['train'].values()),sum(counts.values())
    lines=[f'# {task} · 联合增量模型','',
           f'从预训练 CLIP 开始训练，训练种子 {seed}。训练集有 {len(split["train"])} 段独立采集、{nt:,} 个有效窗口，验证集有 {len(counts)} 段独立采集、{nv:,} 个有效窗口。验证记录为 '+', '.join(counts)+'。',
           '',f'固定评估 {stop:,} 步 EMA。batch 为 {cfg["batch"]}，策略和视觉峰值学习率分别为 {cfg["policy_lr"]:g} 和 {cfg["vision_lr"]:g}。学习率按 {cfg["steps"]:,} 步规划。训练累计抽取 {stop*cfg["batch"]:,} 个窗口，约为训练窗口数的 {stop*cfg["batch"]/nt:.1f} 倍。关节角与 ADC 使用各自当前观测为锚点，按本任务训练集拟合增量范围。',
           '','## 最终离线误差','','使用相同的验证窗口和推理种子 17、42、97，从噪声生成完整轨迹。位姿、关节、ADC 分别占综合分的 40%、40%、20%。每个通道先除以该手对应时距的保持误差，16 步均值与首步权重为 75% 和 25%。验证记录等权，保持基线为 1。','',
           '| 综合 | 位姿 | 关节 | ADC |','|---:|---:|---:|---:|',
           '| '+' | '.join(f'{scores[k]:.4f}' for k in ('total','pose','joint','adc'))+' |','',
           '| 时距 | 手 | 来源 | 平移 mm | 旋转 ° | q0 ° | q1 ° | 指 0 counts | 指 1 counts |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for horizon in ('mean_16','0.1s'):
        for side in SIDES:
            for estimator in ('prediction','hold'):
                values=final['all'][estimator][horizon][side]
                label={'mean_16':'16 步均值','0.1s':'0.1 s'}[horizon]
                lines.append('| '+' | '.join([label,{'left':'左','right':'右'}[side],
                    {'prediction':'模型','hold':'保持'}[estimator],*(f'{values[k]:.2f}' for k in FIELDS)])+' |')
    lines+=['','[各手各时距物理误差](physical_errors.csv) · [训练记录](training_history.csv) · [验证记录](validation_history.csv)',
            '','![训练损失和验证分数](curves.png)','','![各手原单位误差](channels.png)','',
            '曲线使用推理种子 42。回放选取示教中双腕平均位移最接近验证集中位数且图像完整的一个窗口，展示真实双腕画面、示教、保持和模型预测。',
            '','[真实窗口预测回放](replay.mp4) · [轨迹静态图](replay.png)','',
            f'检查点文件为 `{name}`，SHA-256 为 `{digest}`。已通过仅凭观测生成有限 16 × 26 动作的检查。真机成功率待测。']
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    process(parser.parse_args().run)
