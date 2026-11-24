"""Decode paired HEVC streams once per session, indexed by native MCAP timestamp."""
import argparse,bisect,collections,csv,gzip,json,re,sys,subprocess,tempfile,zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import partial

def extract(key, audit, cache):
    sys.path.insert(0,str(audit))
    from audit import mcap,protobuf
    name=key.replace('/','_');dest=cache/(name+'.zip')
    if dest.is_file():return
    grid=json.loads(gzip.decompress((audit/'sessions'/key/'grid.json.gz').read_bytes()))
    sides=('left','right')
    needed=[{r['hands'][h]['video_ns'] for r in grid if r['ok']} for h in range(2)]
    with tempfile.TemporaryDirectory(dir=cache) as td:
        p=Path(td);streams=[(p/s).open('wb') for s in sides]
        positions=[[],[]];times=[[],[]]
        try:
            for chunk in sorted((audit.parent/'raw'/key).glob('*/data.mcap')):
                for topic,_,t,_,payload in mcap(chunk):
                    if topic not in ('/left/camera/video','/right/camera/video'):continue
                    h=int(topic.startswith('/right'));out=streams[h];positions[h].append(out.tell());times[h].append(t);out.write(protobuf(payload)[3][0])
        finally:
            for out in streams:out.close()
        with zipfile.ZipFile(p/'images.zip','w') as archive:
            for h,s in enumerate(sides):
                sub=p/(s+'_jpg');sub.mkdir()
                ff=subprocess.run(['ffmpeg','-nostdin','-hide_banner','-xerror','-threads','2','-i',str(p/s),'-filter_threads','1','-vf','showinfo,scale=-2:224','-vsync','0','-threads','1','-q:v','3','-start_number','0',str(sub/'%06d.jpg')],stderr=subprocess.PIPE,check=True)
                pos=[int(v) for v in re.findall(rb'Parsed_showinfo[^\n]*?\bn:\s*\d+[^\n]*?\bpos:\s*(-?\d+)',ff.stderr)]
                indices=[bisect.bisect_right(positions[h],b)-1 for b in pos]
                assert sorted(indices)==list(range(len(times[h])))
                found=set()
                for j,idx in enumerate(indices):
                    t=times[h][idx]
                    if t in needed[h]:
                        archive.write(sub/('%06d.jpg'%j),f'{s}/{t}');found.add(t)
                assert found==needed[h],key
        (p/'images.zip').replace(dest)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('audit',type=Path);p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=8);p.add_argument('--reverse',action='store_true');a=p.parse_args()
    a.audit=a.audit.resolve()
    cache=a.output/'rgb';cache.mkdir(parents=True,exist_ok=True)
    with gzip.open(a.audit/'delivery-v2-reviewed/expanded_newton_windows.csv.gz','rt',encoding='utf-8-sig') as f:
        keys=sorted({r['device']+'/'+r['session'] for r in csv.DictReader(f)})
    if a.reverse:keys.reverse()
    with ProcessPoolExecutor(a.workers) as pool:
        for n,_ in enumerate(pool.map(partial(extract,audit=a.audit,cache=cache),keys),1):
            if n%10==0 or n==len(keys):print(n,len(keys),flush=True)
