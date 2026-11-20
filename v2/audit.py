import argparse, base64, bisect, collections, concurrent.futures, csv, ctypes, ctypes.util
import gzip, hashlib, html, io, json, math, os, statistics, struct, subprocess, time, zlib
from pathlib import Path

VERSION='1.0.0'
RULES={'max_gap_s':.1,'video_age_s':.1,'sensor_age_s':.05,'min_candidate_s':1.,'position_jump_m':.1,'rotation_jump_deg':45.,'encoder_jump_deg':45.,'static_position_speed':.005,'static_rotation_deg_s':2.,'static_joint_deg_s':2.,'static_adc_counts_s':50.,'static_min_s':1.,'static_transition_guard_s':.5,'static_weight':.25,'source_time_policy':'use existing MCAP timestamps; no retime reapplied','static_policy':'flag only; no automatic deletion or weighting applied','split_policy':'sha256(session-group), 80/10/10 proposal; review task balance before training'}

def previous(ts,t):
    i=bisect.bisect_right(ts,t)-1
    return i if i>=0 else None

def runs(samples,gap,minimum):
    out=[];start=last=None
    for t,ok in samples:
        if not ok or (last is not None and t-last>gap):
            if start is not None and last-start>=minimum:out.append([start,last])
            start=last=None
        if ok:
            if start is None:start=t
            last=t
    if start is not None and last-start>=minimum:out.append([start,last])
    return out

def group_split(group):
    n=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%100
    return 'train' if n<80 else 'validation' if n<90 else 'test'

def pose_transform(d):
    q=d['q'];return [d['z'],-d['x'],d['y']],[-q[3],q[1],-q[2],q[0]]

def rotation_distance(a,b):
    na=math.sqrt(sum(x*x for x in a));nb=math.sqrt(sum(x*x for x in b))
    if na*nb==0:return float('inf')
    return math.degrees(2*math.acos(min(1,abs(sum(x*y for x,y in zip(a,b)))/(na*nb))))

def finite(xs):return all(isinstance(x,(int,float)) and math.isfinite(x) for x in xs)
def dump(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def string(f):
    n=struct.unpack('<I',f.read(4))[0];return f.read(n).decode('utf-8')

def protobuf(data):
    def vi(pos):
        v=s=0
        while True:
            b=data[pos];pos+=1;v|=(b&127)<<s
            if b<128:return v,pos
            s+=7
            if s>70:raise ValueError('invalid varint')
    pos=0;out=collections.defaultdict(list)
    while pos<len(data):
        tag,pos=vi(pos);field=tag>>3;wire=tag&7
        if wire==0:v,pos=vi(pos)
        elif wire==1:v=data[pos:pos+8];pos+=8
        elif wire==2:n,pos=vi(pos);v=data[pos:pos+n];pos+=n
        elif wire==5:v=data[pos:pos+4];pos+=4
        else:raise ValueError('unsupported protobuf wire')
        out[field].append(v)
    return out

def mcap(path):
    z=ctypes.CDLL(ctypes.util.find_library('zstd'));z.ZSTD_decompress.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t];z.ZSTD_decompress.restype=ctypes.c_size_t
    channels={}
    def records(f,limit=None):
        while limit is None or f.tell()<limit:
            h=f.read(9)
            if not h:return
            if len(h)!=9:raise ValueError('truncated record')
            op,n=struct.unpack('<BQ',h)
            if n>512<<20:raise ValueError('record too large')
            b=f.read(n)
            if len(b)!=n:raise ValueError('truncated payload')
            q=io.BytesIO(b)
            if op==4:
                cid,sid=struct.unpack('<HH',q.read(4));channels[cid]=(string(q),string(q))
            elif op==5:
                cid,seq,lt,pt=struct.unpack('<HIQQ',q.read(22));topic,enc=channels[cid]
                yield topic,enc,lt,pt,q.read()
            elif op==6:
                _,_,size,crc=struct.unpack('<QQQI',q.read(28));comp=string(q);length=struct.unpack('<Q',q.read(8))[0];data=q.read(length)
                if size>512<<20:raise ValueError('chunk too large')
                if comp=='zstd':
                    dst=ctypes.create_string_buffer(size);n=z.ZSTD_decompress(dst,size,data,len(data))
                    if n!=size:raise ValueError('zstd length mismatch')
                    data=dst.raw
                elif comp:raise ValueError('unsupported compression '+comp)
                if crc and zlib.crc32(data)!=crc:raise ValueError('chunk CRC mismatch')
                yield from records(io.BytesIO(data))
    with path.open('rb') as f:
        magic=b'\x89MCAP0\r\n'
        if f.read(8)!=magic:raise ValueError('bad start magic')
        f.seek(-8,2)
        if f.read(8)!=magic:raise ValueError('bad end magic')
        end=f.tell()-8;f.seek(8);yield from records(f,end)

def tf_decode(data):
    out={}
    for b in protobuf(data).get(1,[]):
        d=protobuf(b);child=d[3][0].decode();parent=d[2][0].decode()
        def vec(blob,n):
            p=protobuf(blob);return [struct.unpack('<d',p.get(i,[b'\0'*8])[0])[0] for i in range(1,n+1)]
        out[child]={'frame':parent,'p':vec(d[4][0],3),'q':vec(d[5][0],4)}
    return out

def audit_one(args):
    path,root,out=args;rel=path.parent.relative_to(root).as_posix();cid=rel.replace('/','__');dest=out/'chunks'/cid;dest.mkdir(parents=True,exist_ok=True)
    result={'id':cid,'source':rel,'session':str(path.parent.parent.relative_to(root)),'errors':[],'flags':[],'candidates':[],'static_candidates':{},'version':VERSION}
    issues=result['flags']
    def issue(kind,t,side=None,detail=None):issues.append({'kind':kind,'time_ns':t,'side':side,'detail':detail})
    raw=collections.defaultdict(list);times=collections.defaultdict(list);publish=collections.Counter();video=collections.defaultdict(list);video_times=collections.defaultdict(list);pose=[];tfs={};info=[];mapping=[]
    try:
        manifest=json.loads(path.with_name('manifest.json').read_text());result['manifest']=manifest;result['source_sha256']=sha(path);result['source_bytes']=path.stat().st_size
        rp=path.with_name('retime.json');result['retime']=json.loads(rp.read_text()) if rp.exists() else None
        for topic,enc,lt,pt,data in mcap(path):
            times[topic].append(lt);publish[topic]+=lt!=pt
            if enc=='json':
                d=json.loads(data);raw[topic].append({'log_time_ns':lt,'publish_time_ns':pt,'data':d})
                if topic=='/tracking/poses':pose.append((lt,d))
                if topic=='/session/info':info.append(d)
                if topic=='/gripper/sides':mapping.append((lt,d))
            elif topic=='/tf':tfs[lt]=tf_decode(data)
            elif '/video' in topic:
                p=protobuf(data);fmt=p.get(4,[b''])[0].decode()
                if fmt not in ['h265','h264']:issue('unsupported_video_codec',lt,topic,fmt);continue
                video[topic].append(p[3][0]);video_times[topic].append(lt)
                if 1 in p:
                    stamp=protobuf(p[1][0]);nt=stamp.get(1,[0])[0]*10**9+stamp.get(2,[0])[0]
                    if abs(nt-lt)>10**6:issue('video_internal_timestamp_mismatch',lt,topic,nt-lt)
        result['info']=info[0] if info else {};result['task']=result['info'].get('sop',{}).get('task_title');result['events']=raw.get('/session/events',[])
        result['device_maps']=mapping;result['topic_stats']={}
        for topic,ts in times.items():
            delta=[(b-a)/1e9 for a,b in zip(ts,ts[1:])];positive=[d for d in delta if d>0];med=statistics.median(positive) if positive else None
            result['topic_stats'][topic]={'messages':len(ts),'first_ns':ts[0],'last_ns':ts[-1],'median_dt_s':med,'median_hz':1/med if med else None,'max_gap_s':max(positive) if positive else None,'nonincreasing':sum(d<=0 for d in delta),'publish_diff_count':publish[topic]}
            for i,d in enumerate(delta):
                if d<=0:issue('timestamp_nonincreasing',ts[i+1],topic,d)
                elif med and d>max(.1,5*med):issue('long_topic_gap',ts[i+1],topic,d)
            expected=manifest.get('topics',{}).get(topic,{}).get('messages')
            if expected is not None and expected!=len(ts):issue('manifest_message_count_mismatch',ts[0],topic,[expected,len(ts)])
        result['start_ns']=min(v[0] for v in times.values());result['end_ns']=max(v[-1] for v in times.values())
        for t,mp in mapping[1:]:
            if mp!=mapping[0][1]:issue('device_mapping_changed',t)
        curves={'start_ns':result['start_ns'],'sides':{}}
        for side in ['left','right']:
            topic='/'+side+'/sensors';samples=raw.get(topic,[]);sensor_ts=[x['log_time_ns'] for x in samples];vts=video_times.get('/'+side+'/camera/video',[])
            good=[];stable=[];curve=[];last=None;load_values=[[],[]];uids=set();nulls=0;bad=0;pose_valid=0;checks=0;tf_bad=0
            sensor_bad_times=set()
            for row in samples:
                t=row['log_time_ns'];d=row['data'];q=d.get('encodersDeg',[]);adc=d.get('loads',[]);uids.add(d.get('board'))
                ok=len(q)==2 and finite(q) and all(v==0 for v in d.get('encoderStatus',[1])) and len(adc)==2 and finite(adc)
                if not ok:issue('invalid_sensor_sample',t,side);sensor_bad_times.add(t);bad+=1
                if any(v is None for v in q):nulls+=1
                if len(adc)==2 and finite(adc):
                    for j in range(2):load_values[j].append(adc[j])
                if last and ok:
                    prev=last['data'];dt=(t-last['log_time_ns'])/1e9
                    if len(prev.get('encodersDeg',[]))==2 and finite(prev['encodersDeg']) and max(abs(a-b) for a,b in zip(q,prev['encodersDeg']))>RULES['encoder_jump_deg']:issue('encoder_jump_candidate',t,side);sensor_bad_times.add(t)
                    if d.get('board')!=prev.get('board') or d.get('loadsNulled')!=prev.get('loadsNulled'):issue('sensor_identity_or_zero_state_changed',t,side);sensor_bad_times.add(t)
                last=row
            for j,v in enumerate(load_values):
                if v and max(v)==min(v):issue('adc_flat_entire_chunk',samples[0]['log_time_ns'],side,{'channel':j,'value':v[0]})
                if len(v)>2:
                    diffs=[abs(b-a) for a,b in zip(v,v[1:])];threshold=max(50,20*statistics.median(diffs))
                    for i,diff in enumerate(diffs):
                        if diff>threshold:issue('adc_step_candidate',samples[min(i+1,len(samples)-1)]['log_time_ns'],side,{'channel':j,'delta':diff,'threshold':threshold,'interpretation':'contact or artifact; not auto-rejected'})
            prev_pose=None;prev_values=None;points=[]
            for t,d in pose:
                v=d.get(side,{});q=v.get('q',[]);ok=bool(v.get('locked')) and finite([v.get(k) for k in ['x','y','z']]) and len(q)==4 and finite(q) and abs(sum(x*x for x in q)-1)<.01
                pose_valid+=ok;si=previous(sensor_ts,t);vi=previous(vts,t)
                sok=si is not None and t-sensor_ts[si]<=RULES['sensor_age_s']*1e9 and sensor_ts[si] not in sensor_bad_times
                vok=vi is not None and t-vts[vi]<=RULES['video_age_s']*1e9
                sd=samples[si]['data'] if si is not None else {};sq=sd.get('encodersDeg');adc=sd.get('loads')
                p,r=pose_transform(v) if ok else (None,None)
                tf=tfs.get(t,{}).get(side+'_controller')
                if ok and tf:
                    checks+=1
                    if math.dist(p,tf['p'])>1e-5 or rotation_distance(r,tf['q'])>.01:tf_bad+=1;issue('raw_tf_mismatch',t,side);ok=False
                if ok and prev_pose:
                    if math.dist(p,prev_pose[1])>RULES['position_jump_m'] or rotation_distance(r,prev_pose[2])>RULES['rotation_jump_deg']:issue('pose_jump_candidate',t,side);ok=False
                allok=ok and sok and vok
                good.append((t/1e9,allok));isstatic=False
                if allok and prev_values:
                    lt,lp,lr,lq,la=prev_values;dt=(t-lt)/1e9
                    if 0<dt<=.1:
                        isstatic=math.dist(p,lp)/dt<RULES['static_position_speed'] and rotation_distance(r,lr)/dt<RULES['static_rotation_deg_s'] and max(abs(a-b) for a,b in zip(sq,lq))/dt<RULES['static_joint_deg_s'] and max(abs(a-b) for a,b in zip(adc,la))/dt<RULES['static_adc_counts_s']
                stable.append((t/1e9,isstatic));prev_values=(t,p,r,sq,adc) if allok else None;prev_pose=(t,p,r) if ok else None
                if allok:points.append({'t':t/1e9,'p':p,'q':r,'joints':sq,'board':sd.get('board'),'frame':d.get('frame_id')})
                if not curve or t-curve[-1]['ns']>=50_000_000:curve.append({'ns':t,'t':(t-result['start_ns'])/1e9,'p':p,'q':sq,'adc':adc,'valid':allok})
            intervals=runs(good,RULES['max_gap_s'],RULES['min_candidate_s'])
            map_times=[t/1e9 for t,mp in mapping[1:] if mp!=mapping[0][1]]
            for a,b in intervals:
                cuts=[a]+[t for t in map_times if a<t<b]+[b]
                for x,y in zip(cuts,cuts[1:]):
                    if y-x<1:continue
                    pp=[p for p in points if x<=p['t']<=y]
                    result['candidates'].append({'side':side,'start_s':x,'end_s':y,'duration_s':y-x,'first':pp[0],'last':pp[-1],'status':'needs_semantic_review'})
            result['static_candidates'][side]=runs(stable,.1,RULES['static_min_s'])
            result.setdefault('sensors',{})[side]={'boards':sorted(x for x in uids if x),'messages':len(samples),'invalid':bad,'null_encoder_messages':nulls,'adc_ranges':[[min(v),max(v)] if v else None for v in load_values]}
            result.setdefault('tracking',{})[side]={'messages':len(pose),'valid':pose_valid,'tf_checks':checks,'tf_mismatches':tf_bad}
            curves['sides'][side]=curve
        result['videos']={}
        for topic,parts in video.items():
            name=topic.strip('/').replace('/','_')+'.mp4';target=dest/name
            cmd=['ffmpeg','-v','error','-xerror','-threads','1','-f','hevc','-i','pipe:0','-vf','fps=2,scale=320:-2','-c:v','libx264','-preset','ultrafast','-crf','30','-threads','1','-movflags','+faststart','-y',str(target)]
            proc=subprocess.run(cmd,input=b''.join(parts),capture_output=True,timeout=180)
            result['videos'][topic]={'file':name if proc.returncode==0 else None,'ok':proc.returncode==0,'error':proc.stderr.decode(errors='replace')[-1500:],'message_count':len(parts),'first_ns':video_times[topic][0],'last_ns':video_times[topic][-1],'timing':'display preview uses decoder PTS; approximate alignment; source timestamps retained'}
            if proc.returncode:issue('video_decode_failed',video_times[topic][0],topic)
        for c in result['candidates']:
            if not result['videos'].get('/'+c['side']+'/camera/video',{}).get('ok'):c['status']='blocked_video_decode'
        with gzip.open(dest/'signals.json.gz','wt',encoding='utf-8') as f:json.dump(raw,f,ensure_ascii=False,allow_nan=False)
        dump(dest/'curves.json',curves)
    except Exception as e:result['errors'].append(type(e).__name__+': '+str(e));result['candidates']=[]
    dump(dest/'audit.json',result)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--workers',type=int,default=8);ap.add_argument('--limit',type=int);a=ap.parse_args()
    root=a.source.resolve();out=a.output.resolve()
    if root==out or root in out.parents or out in root.parents:raise ValueError('source and output must be disjoint')
    out.mkdir(parents=True,exist_ok=True);dump(out/'rules.json',RULES)
    paths=sorted(root.glob('UMI*/*/*/data.mcap'));inventory=[]
    for p in sorted(root.rglob('data.mcap')):
        m=json.loads(p.with_name('manifest.json').read_text());rel=p.parent.relative_to(root).as_posix();inventory.append({'source':rel,'bytes':p.stat().st_size,'backup':rel.startswith('bkup/'),'session':str(p.parent.parent.relative_to(root)),'lineage':{k:m[k] for k in ['backfill','postprocess'] if k in m}})
    dump(out/'inventory.json',inventory)
    if a.limit:paths=paths[:a.limit]
    rows=[];start=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(audit_one,[(p,root,out) for p in paths]):
            rows.append(r);print(json.dumps({'done':len(rows),'total':len(paths),'errors':len(r['errors']),'seconds':round(time.monotonic()-start)}),flush=True)
    sessions={};candidates=[]
    for r in rows:
        s=sessions.setdefault(r['session'],{'id':r['session'],'chunks':[],'task':None,'success':'unknown','side':'unknown','split_proposal':group_split(r['session'])});s['chunks'].append(r['id']);s['task']=s['task'] or r.get('task')
        for c in r['candidates']:c.update({'source_chunks':[r['id']],'session':r['session'],'task':r.get('task'),'split_proposal':s['split_proposal']});candidates.append(c)
    merged=[]
    for c in sorted(candidates,key=lambda c:(c['session'],c['side'],c['start_s'])):
        p=merged[-1] if merged else None
        if p and (p['session'],p['side'],p['status'])==(c['session'],c['side'],c['status']) and 0<=c['start_s']-p['end_s']<=.1 and p['last']['board']==c['first']['board'] and p['last']['frame']==c['first']['frame'] and math.dist(p['last']['p'],c['first']['p'])<.1 and rotation_distance(p['last']['q'],c['first']['q'])<45 and max(abs(x-y) for x,y in zip(p['last']['joints'],c['first']['joints']))<45:
            p['end_s']=c['end_s'];p['duration_s']=p['end_s']-p['start_s'];p['last']=c['last'];p['source_chunks']+=c['source_chunks']
        else:merged.append(dict(c))
    for i,c in enumerate(merged):c['candidate_id']=f'candidate_{i:05d}';c['success']='unknown';c['approved']=False
    dump(out/'chunks.json',rows);dump(out/'sessions.json',list(sessions.values()));dump(out/'candidates.json',merged)
    totals=collections.defaultdict(lambda: {'candidate_count':0,'candidate_seconds':0})
    for c in merged:
        if c['status']=='needs_semantic_review':
            k=(c['task'] or 'unknown')+'/'+c['side'];totals[k]['candidate_count']+=1;totals[k]['candidate_seconds']+=c['duration_s']
    summary={'version':VERSION,'source':str(root),'source_files':len(paths),'sessions':len(sessions),'backup_files':sum(x['backup'] for x in inventory),'parse_error_chunks':sum(bool(r['errors']) for r in rows),'video_decode_errors':sum(not v['ok'] for r in rows for v in r.get('videos',{}).values()),'flags':dict(collections.Counter(f['kind'] for r in rows for f in r['flags'])),'candidate_totals':totals,'approved_training_episodes':0,'note':'candidate seconds are per side; do not sum as unique recording duration','code_sha256':sha(Path(__file__))}
    dump(out/'summary.json',summary)
    with (out/'review_template.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['candidate_id','session','side','task','start_s','end_s','success','approved','status'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(merged)
    dump(out/'schema.json',{'version':VERSION,'source_times':'integer nanoseconds, original MCAP log/publish preserved','pose':'raw and explicit TF mapping verified; policy reference is tracked rigid body, not calibrated TCP','rotation':'canonical xyzw, neural representation candidate rotation6d','joint_observation':'two encoder degrees; actuator mapping unconfirmed; no unwrap','contact_observation':'two ADC counts per side, not Newtons','images':'source H265 timestamps; previews not training images','action_proposal':'pose9+two executable joint targets per controlled side; not yet exported','training_gate':'human-approved episodes, confirmed actuation/frame conventions, no leakage across session lineage','normalization':'fit train only; no force calibration assumed'})
    (out/'index.html').write_text(REPORT,encoding='utf-8');(out/'review.html').write_text(REVIEW,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)

REPORT='''<!doctype html><meta charset="utf-8"><title>2DoF UMI 数据审计</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto;background:#f4f6f8;color:#172332}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{width:100%}pre{white-space:pre-wrap}a{color:#065fa6}</style><h1>2DoF UMI 数据审计</h1><p>候选区间不是已标注示范。ADC 保留原始单位。原始数据未修改。所有通过质量筛选的区间仍需确认任务与成功状态。</p><pre id="summary"></pre><input id="filter" placeholder="筛选设备、session、任务"><table><thead><tr><th>Session</th><th>任务</th><th>分片</th><th>检查 / 同步预览</th></tr></thead><tbody id="rows"></tbody></table><p><a href="review_template.csv">下载待审核候选清单</a> · <a href="schema.json">DP 数据接口</a> · <a href="rules.json">规则与阈值</a> · <a href="candidates.json">全部候选区间</a></p><script>let sessions=[];const esc=x=>String(x??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;');function render(){rows.innerHTML=sessions.filter(s=>JSON.stringify(s).toLowerCase().includes(filter.value.toLowerCase())).map(s=>`<tr><td>${esc(s.id)}</td><td>${esc(s.task||'未知，需审核')}</td><td>${s.chunks.length}</td><td>${s.chunks.map((c,i)=>`<a href="review.html?id=${encodeURIComponent(c)}">${i+1}</a>`).join(' · ')}</td></tr>`).join('')}fetch('summary.json').then(r=>r.json()).then(x=>summary.textContent=JSON.stringify(x,null,2));fetch('sessions.json').then(r=>r.json()).then(x=>{sessions=x;render()});filter.oninput=render;</script>'''
REVIEW='''<!doctype html><meta charset="utf-8"><title>同步检查</title><style>body{font:15px system-ui;max-width:1200px;margin:30px auto}video{width:45%;background:#111}canvas{width:100%;height:240px;border:1px solid #ccc}pre{max-height:350px;overflow:auto}input{margin:5px}</style><a href="index.html">返回总账</a><h1 id="title"></h1><p>视频为低分辨率显示代理；用消息时间范围近似映射播放时间，完整原始时间保存在 signals.json.gz，不能用代理作为训练输入。</p><video id="left" controls></video><video id="right" controls></video><p>统一时间 <input type="range" id="time" min="0" step=".05" style="width:70%"><span id="stamp"></span></p><canvas id="plot" width="1100" height="240"></canvas><pre id="values"></pre><p>任务<input id="task">成功状态<select id="success"><option>unknown</option><option>success</option><option>failure</option></select>备注<input id="notes"><button id="export">导出审核记录</button></p><details><summary>异常和候选区间</summary><pre id="details"></pre></details><script>const id=new URLSearchParams(location.search).get('id');let a,c;const vids={left:document.getElementById('left'),right:document.getElementById('right')};const slider=document.getElementById('time');Promise.all(['audit.json','curves.json'].map(f=>fetch('chunks/'+encodeURIComponent(id)+'/'+f).then(r=>r.json()))).then(x=>{[a,c]=x;title.textContent=a.source;task.value=a.task||'';slider.max=(a.end_ns-a.start_ns)/1e9;for(const side of ['left','right']){const v=a.videos?.['/'+side+'/camera/video'];if(v?.file)vids[side].src='chunks/'+encodeURIComponent(id)+'/'+v.file}details.textContent=JSON.stringify({errors:a.errors,flags:a.flags,candidates:a.candidates,static_candidates:a.static_candidates},null,2);draw(0)});function draw(t){stamp.textContent=t.toFixed(2)+' s';let ctx=plot.getContext('2d');ctx.clearRect(0,0,1100,240);let picked={};for(const [si,side] of ['left','right'].entries()){let rows=c.sides[side]||[];picked[side]=rows.filter(r=>r.t<=t).at(-1)||null;for(const [j,key]of ['q','adc','p'].entries()){for(let ch=0;ch<(key==='p'?3:2);ch++){let valid=rows.filter(r=>Number.isFinite(r[key]?.[ch]));if(!valid.length)continue;let lo=Math.min(...valid.map(r=>r[key][ch])),hi=Math.max(...valid.map(r=>r[key][ch]));ctx.strokeStyle=['#1671b8','#dd7130'][si];ctx.setLineDash(ch?[4,3]:[]);ctx.beginPath();let started=false;for(const r of rows){if(!Number.isFinite(r[key]?.[ch])){started=false;continue}let x=r.t/Number(slider.max)*1100,y=j*80+65-(r[key][ch]-lo)/(hi-lo||1)*50;if(!started){ctx.moveTo(x,y);started=true}else ctx.lineTo(x,y)}ctx.stroke()}ctx.fillText(key+'（各通道独立显示缩放）',5,j*80+12)}}ctx.setLineDash([]);ctx.strokeStyle='#d12';ctx.beginPath();ctx.moveTo(t/Number(slider.max)*1100,0);ctx.lineTo(t/Number(slider.max)*1100,240);ctx.stroke();values.textContent=JSON.stringify(picked,null,2)}slider.oninput=()=>{let t=Number(slider.value);for(const side of ['left','right']){let v=a.videos?.['/'+side+'/camera/video'],el=vids[side];if(v&&Number.isFinite(el.duration)){let start=(v.first_ns-a.start_ns)/1e9,span=(v.last_ns-v.first_ns)/1e9;el.currentTime=Math.max(0,Math.min(el.duration,(t-start)/span*el.duration))}}draw(t)};vids.left.ontimeupdate=()=>{let v=a.videos?.['/left/camera/video'],el=vids.left;if(v&&!el.paused&&el.duration){let t=(v.first_ns-a.start_ns)/1e9+el.currentTime/el.duration*(v.last_ns-v.first_ns)/1e9;slider.value=t;draw(t)}};document.getElementById('export').onclick=()=>{let b=new Blob([JSON.stringify({chunk:id,task:task.value||null,success:success.value,notes:notes.value,reviewed_at:new Date().toISOString()},null,2)],{type:'application/json'});let l=document.createElement('a');l.href=URL.createObjectURL(b);l.download=id+'_review.json';l.click()};</script>'''

if __name__=='__main__':main()
