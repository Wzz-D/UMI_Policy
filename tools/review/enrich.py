"""Verify video-frame provenance and add clock/device/lineage evidence (no source writes)."""
import argparse,bisect,collections,concurrent.futures,gzip,json,math,re,statistics,subprocess
from pathlib import Path
from audit import mcap,protobuf,dump,sha,group_split,finite,runs

def packet_index(offsets,pos):
    i=bisect.bisect_right(offsets,pos)-1
    if not 0<=i<len(offsets)-1 or pos>=offsets[i+1]:raise ValueError('decoded frame outside source packet')
    return i

def robust_quantiles(v):
    v=sorted(v)
    return {str(p):v[round((len(v)-1)*p)] for p in [0,.01,.5,.99,1]} if v else {}

def one(args):
    source,out,row=args;dest=out/'chunks'/row['id'];videos=collections.defaultdict(list);stamps=collections.defaultdict(list)
    for topic,encoding,lt,pt,data in mcap(source/row['source']/'data.mcap'):
        if topic in row['videos']:
            videos[topic].append(protobuf(data)[3][0]);stamps[topic].append(lt)
    for topic,parts in videos.items():
        offsets=[0]
        for part in parts:offsets.append(offsets[-1]+len(part))
        target=dest/row['videos'][topic]['file'];temp=target.with_name('timed_'+target.name)
        cmd=['ffmpeg','-hide_banner','-v','info','-xerror','-threads','1','-f','hevc','-i','pipe:0','-vf',"showinfo,select=not(mod(n\\,15)),setpts=N/(2*TB),scale=320:-2",'-r','2','-vsync','0','-c:v','libx264','-preset','ultrafast','-crf','30','-threads','1','-movflags','+faststart','-y',str(temp)]
        p=subprocess.run(cmd,input=b''.join(parts),capture_output=True,timeout=180)
        log=p.stderr.decode(errors='replace');frames=[(int(n),int(pos)) for n,pos in re.findall(r' n:\s*(\d+).*? pos:\s*(\d+)',log)]
        try:
            indices=[packet_index(offsets,pos) for n,pos in frames]
            if p.returncode or len(indices)!=len(parts) or sorted(indices)!=list(range(len(parts))):raise ValueError('not a verified one-frame-per-message stream')
            selected=[stamps[topic][idx] for (n,pos),idx in zip(frames,indices) if n%15==0]
            if any(b<=a for a,b in zip(selected,selected[1:])):raise ValueError('nonincreasing decoded-frame source times')
            temp.replace(target)
            v=row['videos'][topic];v.update(preview_fps=2,frame_source_ns=selected,frame_relative_s=[(t-row['start_ns'])/1e9 for t in selected],decoded_frames=len(frames),timing_verified=True,timing='Decoded packet byte offsets matched one-to-one to MCAP video messages. Preview selects every 15th decoded frame; playback rate is display-only.')
        except Exception as e:
            row['videos'][topic].update(timing_verified=False,timing_error=str(e),timing_log=log[-1500:])
    with gzip.open(dest/'signals.json.gz','rt',encoding='utf-8') as f:signals=json.load(f)
    row['clock_checks']={};row['device_statistics']={};row['invalid_pose_intervals']={}
    for side in ['left','right']:
        invalid=[]
        for sample in signals.get('/tracking/poses',[]):
            d=sample['data'].get(side,{});q=d.get('q',[])
            valid=bool(d.get('locked')) and finite([d.get(k) for k in ['x','y','z']]) and len(q)==4 and finite(q) and abs(sum(x*x for x in q)-1)<.01
            invalid.append((sample['log_time_ns']/1e9,not valid))
        row['invalid_pose_intervals'][side]=runs(invalid,.1,0)
        samples=signals.get('/'+side+'/sensors',[]);deltas=[];ratios=[];reset=[];prev=None;groups=collections.defaultdict(list)
        for sample in samples:
            d=sample['data'];groups[str(d.get('board'))].append(sample)
            if prev:
                a=prev['data'];hz=d.get('timerHz');ticks=d.get('masterTimeTicks');old=a.get('masterTimeTicks')
                if hz and hz==a.get('timerHz') and ticks is not None and old is not None and d.get('board')==a.get('board'):
                    dt=(sample['log_time_ns']-prev['log_time_ns'])/1e9;hw=(ticks-old)/hz
                    if hw<=0:reset.append(sample['log_time_ns'])
                    elif 0<dt<.1 and hw<.1:deltas.append((dt-hw)*1000);ratios.append((dt/hw-1)*1e6)
            prev=sample
        row['clock_checks'][side]={'paired_intervals':len(deltas),'mcap_minus_hardware_interval_ms':robust_quantiles(deltas),'hardware_nonincreasing_ns':reset,'note':'interval consistency only; absolute clock offset is not re-estimated'}
        row['device_statistics'][side]={}
        for uid,group in groups.items():
            stats={'messages':len(group),'loadsNulled_states':sorted({str(s['data'].get('loadsNulled')) for s in group}),'adc':[],'encodersDeg':[]}
            for key,outkey in [('loads','adc'),('encodersDeg','encodersDeg')]:
                for ch in range(2):stats[outkey].append(robust_quantiles([s['data'][key][ch] for s in group if len(s['data'].get(key,[]))==2 and isinstance(s['data'][key][ch],(float,int)) and math.isfinite(s['data'][key][ch])]))
            row['device_statistics'][side][uid]=stats
    dump(dest/'audit.json',row)
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=16);p.add_argument('--limit',type=int);a=p.parse_args()
    if a.source.resolve()==a.output.resolve() or a.source.resolve() in a.output.resolve().parents:raise ValueError('output must be separate from raw source')
    rows=json.loads((a.output/'chunks.json').read_text());selected=rows[:a.limit] if a.limit else rows
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        done=[]
        for r in pool.map(one,[(a.source,a.output,r) for r in selected]):
            done.append(r);print(json.dumps({'enriched':len(done),'total':len(selected),'timing_errors':sum(not v.get('timing_verified') for v in r['videos'].values())}),flush=True)
    byid={r['id']:r for r in done};rows=[byid.get(r['id'],r) for r in rows];dump(a.output/'chunks.json',rows)
    inventory=json.loads((a.output/'inventory.json').read_text());groups=collections.defaultdict(list)
    for item in inventory:
        match=re.search(r'(UMI\d+/[^/]+/[^/]+)$',item['source']);canonical=match.group(1) if match else item['source'];group='/'.join(canonical.split('/')[:2])
        item.update(canonical_chunk=canonical,lineage_group=group,split_proposal=group_split(group),eligible_source=not item['backup'])
        groups[canonical].append(item['source'])
    dump(a.output/'inventory.json',inventory);dump(a.output/'lineage.json',dict(groups))
    dump(a.output/'events.json',[{'session':r['session'],'chunk':r['id'],'events':r['events'],'sop':r['info'].get('sop')} for r in rows if r['events'] or r['info'].get('sop')])
    dump(a.output/'enrichment.json',{'code_sha256':sha(Path(__file__)),'video_streams':sum(len(r['videos']) for r in rows),'verified_video_streams':sum(v.get('timing_verified',False) for r in rows for v in r['videos'].values()),'lineage_groups':len(groups),'backup_policy':'alternate versions share main session split; backups excluded','clock_policy':'diagnose interval residuals; no retime or zero subtraction'})

if __name__=='__main__':main()
