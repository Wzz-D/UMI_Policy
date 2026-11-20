"""Map-style DP dataset. Use split='train' or 'validation'; RGB is uint8 [2,2,H,W,3]."""
import bisect
import functools
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path
from bimanual import load, relative, rotation, SIDES
from audit import mcap, protobuf

@functools.lru_cache(4)
def record(path):
    return load(path)

def action(d,anchor,offset):
    f=d['frames']
    return [x for source,target in zip(f[anchor]['sides'],f[anchor+offset]['sides'])
            for x in relative(source,target)+target['q']]

def observation(side):
    rot=rotation(side['r'])
    return side['p']+[rot[i][j] for j in range(2) for i in range(3)]+side['q']+side['adc']

def frame_cache(src,side,cache):
    """Map presentation-order pixels to the original MCAP message using packet byte offsets."""
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        temp=Path(tmp);stream=temp/'video.hevc';offsets=[]
        with stream.open('wb') as writer:
            for topic,_,_,_,data in mcap(src):
                if topic=='/'+side+'/camera/video':
                    offsets.append(writer.tell());writer.write(protobuf(data)[3][0])
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-threads','1','-show_frames','-show_entries','frame=pkt_pos','-of','json',str(stream)]))
        indices=[bisect.bisect_right(offsets,int(f['pkt_pos']))-1 for f in info['frames']]
        if sorted(indices)!=list(range(len(offsets))):raise ValueError('frame provenance mismatch')
        rgb=temp/'frames.rgb'
        subprocess.run(['ffmpeg','-v','error','-xerror','-threads','1','-i',str(stream),'-vf','scale=224:168','-vsync','0','-threads','1','-pix_fmt','rgb24','-f','rawvideo',str(rgb)],check=True)
        size=224*168*3
        if rgb.stat().st_size!=size*len(indices):raise ValueError('pixel count mismatch')
        with rgb.open('rb') as f,zipfile.ZipFile(temp/'cache.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for i in indices:z.writestr(str(i),f.read(size))
        return temp.joinpath('cache.zip').read_bytes()

@functools.lru_cache(8)
def images(source_dir,cid,side,digest,cache):
    import io
    key=cache/(digest+'_'+side+'_224x168.zip')
    if not key.exists():
        cache.mkdir(exist_ok=True,parents=True); data=frame_cache(Path(source_dir)/cid.split('__')[-1]/'data.mcap',side,cache)
        with tempfile.NamedTemporaryFile(dir=cache,delete=False) as f:f.write(data);name=f.name
        os.replace(name,key)
    return zipfile.ZipFile(key)

class BimanualDataset:
    def __init__(self,root,split,cache=None):
        if split not in ('train','validation'):raise ValueError('invalid split')
        self.root=Path(root);self.cache=Path(cache) if cache else self.root.parent/'rgb_cache'
        self.samples=[]
        for r in load(self.root/'index.json'):
            if r['split']==split:
                path=self.root/(r['record']+'.json')
                self.samples.extend((path,i,e) for i,e in record(path)['windows'] if e>=0)
    def __len__(self):return len(self.samples)
    def __getitem__(self,index):
        path,i,e=self.samples[index]; d=record(path)
        states=[];rgb=[]
        for frame in d['frames'][i-1:i+1]:
            states.append([v for s in frame['sides'] for v in observation(s)]+frame['inter_hand'])
            pair=[]
            for side,s in zip(SIDES,frame['sides']):
                cid,n=s['image']
                pair.append(images(d['source_dir'],cid,side,d['hashes'][cid],self.cache).read(str(n)))
            rgb.append(pair)
        targets=[action(d,i,offset) for offset in range(1,17)]
        try:import numpy as np
        except ImportError:return dict(rgb=rgb,state=states,action=targets,task=d['task'],record=d['record'],anchor_ns=d['frames'][i]['t'])
        return dict(rgb=np.array([[np.frombuffer(b,dtype='uint8').reshape(168,224,3) for b in pair] for pair in rgb]),
                    state=np.asarray(states,dtype='float32'),action=np.asarray(targets,dtype='float32'),
                    task=d['task'],record=d['record'],anchor_ns=d['frames'][i]['t'])
