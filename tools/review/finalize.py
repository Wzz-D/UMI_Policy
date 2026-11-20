"""Build conservative final gates and portable human-readable tables from completed audits."""
import argparse,csv,json,collections,gzip,shutil
from pathlib import Path
from audit import dump,sha

def finalize(out):
    rows=json.loads((out/'chunks.json').read_text());cs=json.loads((out/'candidates.json').read_text());byid={r['id']:r for r in rows}
    for r in rows:
        r['flags']=[f for f in r['flags'] if f['kind']!='missing_required_topic']
        dest=out/'chunks'/r['id'];cp=dest/'curves.json'
        if not cp.exists():continue
        curves=json.loads(cp.read_text());signals=None
        for side in ['left','right']:
            for topic in ['/tracking/poses','/'+side+'/sensors','/'+side+'/camera/video']:
                if topic not in r.get('topic_stats',{}):r['flags'].append({'kind':'missing_required_topic','time_ns':r.get('start_ns'),'side':side,'detail':topic})
            if not curves['sides'].get(side):
                if signals is None:
                    with gzip.open(dest/'signals.json.gz','rt',encoding='utf-8') as f:signals=json.load(f)
                points=[]
                for row in signals.get('/'+side+'/sensors',[]):
                    t=row['log_time_ns'];d=row['data']
                    if not points or t-points[-1]['ns']>=50_000_000:points.append({'ns':t,'t':(t-r['start_ns'])/1e9,'p':None,'q':d.get('encodersDeg'),'adc':d.get('loads'),'valid':False})
                curves['sides'][side]=points
            r.setdefault('static_review_windows',{})[side]=[[a+.5,b-.5] for a,b in r.get('static_candidates',{}).get(side,[]) if b-a>=2]
        dump(cp,curves);dump(dest/'audit.json',r)
    for c in cs:
        for cid in c['source_chunks']:
            r=byid[cid];side=c['side']
            essential=['/tracking/poses','/'+side+'/sensors','/'+side+'/camera/video']
            if any(r.get('topic_stats',{}).get(t,{}).get('nonincreasing',0) for t in essential):c['status']='blocked_nonmonotonic_timestamps'
            if r['errors']:c['status']='blocked_parse_error'
            if r.get('clock_checks',{}).get(side,{}).get('hardware_nonincreasing_ns'):c['status']='needs_hardware_clock_review'
            if r.get('videos',{}).get('/'+side+'/camera/video',{}).get('timing_verified') is False:c['status']='needs_video_timing_review'
            for flag in r['flags']:
                if flag['kind'] in ['sensor_identity_or_zero_state_changed','device_mapping_changed','encoder_jump_candidate','pose_jump_candidate'] and flag['side'] in [None,side] and c['start_s']<flag['time_ns']/1e9<c['end_s']:
                    c['status']='needs_discontinuity_boundary_review'
    dump(out/'candidates.json',cs)
    with (out/'review_template.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['candidate_id','session','side','task','start_s','end_s','success','approved','status'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(cs)
    totals=collections.defaultdict(lambda:{'candidate_count':0,'candidate_seconds':0})
    for c in cs:
        if c['status']=='needs_semantic_review':
            k=(c['task'] or 'unknown')+'/'+c['side'];totals[k]['candidate_count']+=1;totals[k]['candidate_seconds']+=c['duration_s']
    s=json.loads((out/'summary.json').read_text());s['candidate_totals']=totals;s['candidate_status_counts']=dict(collections.Counter(c['status'] for c in cs));s['flags']=dict(collections.Counter(f['kind'] for r in rows for f in r['flags']));s['source_hash_validation']='see source-integrity.json'
    s['finalizer_sha256']=sha(Path(__file__));s['video_streams']=sum(len(r['videos']) for r in rows);s['verified_video_timing_streams']=sum(v.get('timing_verified',False) for r in rows for v in r['videos'].values());s['raw_tf_checks']=sum(t['tf_checks'] for r in rows for t in r['tracking'].values());s['raw_tf_mismatches']=sum(t['tf_mismatches'] for r in rows for t in r['tracking'].values());s['static_windows']=sum(len(x) for r in rows for x in r['static_candidates'].values())
    s['timestamp_nonincreasing_by_topic']=dict(collections.Counter({k:sum(r['topic_stats'].get(k,{}).get('nonincreasing',0) for r in rows) for k in {k for r in rows for k,v in r['topic_stats'].items() if v['nonincreasing']}}))
    dump(out/'summary.json',s);dump(out/'chunks.json',rows)
    dump(out/'devices.json',[{'source':r['source'],'app':r['info'].get('app'),'sensors':r['sensors'],'statistics':r.get('device_statistics',{}),'clock_checks':r.get('clock_checks',{}),'maps':r['device_maps']} for r in rows])
    sessions=collections.defaultdict(list)
    for r in rows:sessions[r['session']].append({'id':r['id'],'start_ns':str(r['start_ns']),'end_ns':str(r['end_ns'])})
    dump(out/'session_timeline.json',[{'id':sid,'start_ns':str(min(int(x['start_ns']) for x in chunks)),'end_ns':str(max(int(x['end_ns']) for x in chunks)),'chunks':sorted(chunks,key=lambda x:int(x['start_ns']))} for sid,chunks in sessions.items()])
    for name in ['index.html','review.html']:
        template=Path(__file__).parent/'web'/name
        if template.exists():shutil.copyfile(template,out/name)
    contract=Path(__file__).resolve().parents[2]/'docs/data-contract.md'
    if contract.exists():shutil.copyfile(contract,out/'DATA_CONTRACT.md')
    base=Path(__file__).resolve().parents[2]
    dump(out/'code_provenance.json',{str(p.relative_to(base)):sha(p) for pattern in ['tools/review/*.py','docs/*.md','tools/review/web/*.html','tests/*.py'] for p in base.glob(pattern)})
    with (out/'chunk_inventory.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['source','session','task','duration_s','left_pose_valid_fraction','right_pose_valid_fraction','parse_errors','video_errors','flag_count','source_sha256'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:
            d={k:r.get(k) for k in ['source','session','task','source_sha256']};d.update(duration_s=(r.get('end_ns',0)-r.get('start_ns',0))/1e9,parse_errors='; '.join(r['errors']),video_errors=sum(not v['ok'] for v in r.get('videos',{}).values()),flag_count=len(r['flags']))
            for side in ['left','right']:
                tr=r.get('tracking',{}).get(side,{});d[side+'_pose_valid_fraction']=tr.get('valid',0)/tr.get('messages',1) if tr.get('messages') else 0
            w.writerow(d)
    lines=['# 2DoF UMI 全量审计结果','',f"主分片：{len(rows)}；session：{s['sessions']}；备份分片：{s['backup_files']}。",f"解析错误分片：{s['parse_error_chunks']}；视频解码失败流：{s['video_decode_errors']}。",'','## 可用于下一步人工确认的区间','', '| 任务/侧 | 候选数 | 候选分钟 |','|---|---:|---:|']
    for k,v in sorted(totals.items()):lines.append(f"| {k} | {v['candidate_count']} | {v['candidate_seconds']/60:.2f} |")
    lines+=['','左右侧时长可能重叠，不能相加解释为唯一录制时长。候选数量不是成功示范数量。当前人工批准训练 episode 为0；任务、成功状态和精确边界未确认的条目明确保留unknown。','', '## 异常统计（数量是事件，不是被删除的帧）','', '| 标记 | 数量 |','|---|---:|']
    lines += [f'| {k} | {v} |' for k,v in sorted(s['flags'].items())]
    lines += ['', '## 验证与边界', '', f"视频源时间映射验证：{s['verified_video_timing_streams']}/{s['video_streams']} 路。raw/TF逐消息配对：{s['raw_tf_checks']}；不匹配：{s['raw_tf_mismatches']}。",f"候选状态：{s['candidate_status_counts']}。静止窗口：{s['static_windows']}（阈值敏感，零窗口不代表没有保持动作）。",f"非递增时间戳按topic：{s['timestamp_nonincreasing_by_topic']}。",'','原始ADC、编码器和时间轴未改动。代理视频每15个解码帧选1帧，2fps播放，每个显示帧均保留对应的MCAP源时间；播放秒数不是物理秒数。源时间映射不能证明设备的物理延迟已经标定。训练应从源消息重新解码。完整报告入口为index.html。','', 'ADC跳变只是接触或噪声候选，不能解释为坏帧数量。device_statistics为每分片每UID的分位数，不进行跨设备自动校准。缺失pose保留为其他研究数据；人工批准训练episode仍为0。','', '尚未确认：多数旧session的任务与成功状态；编码器到两个可控关节映射；机器人控制参考点与可执行范围。牛顿标定不是首版观测输入的必需条件。']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();finalize(a.output)
