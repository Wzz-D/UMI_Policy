"""Generate a portable R55 boundary editor beside the original review video files."""
import json
from pathlib import Path
from bimanual import load
base=Path(__file__).resolve().parents[2]/'reports/v1'; out=base/'bimanual_review'
rows=load(base/'r55_selected.json'); dec=load(Path(__file__).with_name('bimanual_boundaries.json')); data=[]
for row in rows:
    start=int(row['start_ns']);chunks=[]
    for cid in row['source_chunks']:
        d=load(base/'chunks'/cid/'audit.json')
        chunks.append({side:dict(url='../chunks/'+cid+'/'+v['file'],times=[(n-start)/1e9 for n in v['frame_source_ns']]) for side in ('left','right') if (v:=d['videos'].get('/'+side+'/camera/video',{})).get('timing_verified')})
    data.append(dict(id=row['record_id'],start=str(start),duration=row['duration_seconds'],chunks=chunks))
html="""<!doctype html><meta charset=utf-8><title>R55 双臂工作段复核</title><style>body{font:16px system-ui;max-width:1080px;margin:2rem auto;background:#f4f6f5}video{width:49%}button,input,select{font:inherit;padding:.4rem;margin:.2rem}#t{width:75%}pre{white-space:pre-wrap}</style>
<h1>双臂工作段复核</h1><select id="rec"></select><button id="next">下一条</button><p id="note"></p><video muted id="left"></video> <video muted id="right"></video><p><button id="play">播放 / 暂停</button><input id="t" type="range" min="0" step=".1"><output id="time"></output></p><p>保留区间（相对秒，每行一组起止值）</p><textarea id="spans" rows="4" cols="54"></textarea><p><button id="confirm">确认并保存到本机</button><button id="skip">暂缓并排除</button><button id="download">导出修订 JSON</button></p><pre id="msg"></pre>
<script>const rows=ROWS, initial=DEC, el=id=>document.getElementById(id),menu=el('rec'), bar=el('t'),key='umi-r55-work-segments-v1', saved=JSON.parse(localStorage.getItem(key)||'{}'), decisions={...initial,...saved};let timer;
for(const r of rows)menu.add(new Option(r.id,r.id));
function row(){return rows[menu.selectedIndex]}
function draw(){const r=row(),sec=Number(bar.value);el('time').value=sec.toFixed(1)+' s';for(const side of ['left','right']){const v=el(side);let best=null,idx=-1;for(const c of r.chunks){const s=c[side];if(!s)continue;let j=s.times.findLastIndex(x=>x<=sec);if(j>=0&&(!best||s.times[j]>best.times[idx])){best=s;idx=j}}if(!best||sec-best.times[idx]>1){v.style.visibility='hidden';continue}v.style.visibility='visible';const seek=()=>{v.currentTime=idx/2};if(v.getAttribute('src')!==best.url){v.onloadedmetadata=seek;v.src=best.url}else if(v.readyState)seek()}}
function stop(){clearInterval(timer);timer=null}
function select(){stop();const r=row();bar.max=r.duration;bar.value=0;el('spans').value=(decisions[r.id]||[]).map(ab=>ab.map(x=>(Number(BigInt(x)-BigInt(r.start))/1e9).toFixed(6)).join(' ')).join('\n');el('note').textContent=r.id==='pick_and_place_016'?'蓝色工装与其他抓放样本不同，请确认标签后再纳入。':r.id==='paper_rubbing_007'?'10–130 秒内出现挪动设备和重新就位，默认暂缓该范围。':'按连续工作段保留。';draw()}
menu.onchange=select;bar.oninput=draw;el('play').onclick=()=>{if(timer){stop();return}timer=setInterval(()=>{bar.value=+bar.value+.5;draw();if(+bar.value>=+bar.max)stop()},500)};el('next').onclick=()=>{menu.selectedIndex=(menu.selectedIndex+1)%rows.length;select()};
function store(a){saved[row().id]=decisions[row().id]=a;localStorage.setItem(key,JSON.stringify(saved));el('msg').textContent='已保存 '+row().id;select()}
el('skip').onclick=()=>store([]);el('confirm').onclick=()=>{try{const r=row();let last=0;const a=el('spans').value.trim().split(/\n/).filter(Boolean).map(line=>{const parts=line.trim().split(/\\s+/).map(Number);if(parts.length!==2||!parts.every(Number.isFinite)||parts[0]<last||parts[0]>=parts[1]||parts[1]>r.duration+.000001)throw Error('范围无效或重叠');last=parts[1];return parts.map(v=>String(BigInt(r.start)+BigInt(Math.min(Math.round(r.duration*1e9),Math.round(v*1e9))))) });store(a)}catch(e){el('msg').textContent=e.message}};
el('download').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(decisions,null,2)]));a.download='bimanual_boundaries.reviewed.json';a.click()};menu.value='pick_and_place_016';select()</script>"""
# Escape JavaScript newlines embedded in the Python multiline string.
html=html.replace(".join('\n')",".join('\\n')").replace(".split(/\n/)",".split(/\\n/)")
(out/'index.html').write_text(html.replace('ROWS',json.dumps(data)).replace('DEC',json.dumps(dec)),encoding='utf8')
