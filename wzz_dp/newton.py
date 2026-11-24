"""Window adapter for the reviewed, 10 Hz bottle-cap Newton release."""
import bisect
import hashlib
import io
import json
import numpy as np
from PIL import Image
from wzz_dp.data import SCHEMA,archive

TASKS=('cap_open_newton','cap_close_newton')
SCHEMA_N={**SCHEMA,'version':2,'force_unit':'N','tactile':'[left0,left1,right0,right1] x oldest_to_newest_32_N',
          'action_per_side':SCHEMA['action_per_side'][:-2]+['force0_N','force1_N']}
class NewtonDataset:
    def __init__(self,task,variant,split,root):
        self.cache=root;payload=(root/'index.json').read_bytes();idx=json.loads(payload)
        self.version=idx['version']+':'+hashlib.sha256(payload).hexdigest()+':'+variant
        self.records=[];self.names=[];self.ends=[]
        phase={'cap_open_newton':'open','cap_close_newton':'close'}[task]
        self.variant=f'{phase}-{variant}'
        for key,ids in sorted(idx['tables'][f'{phase}-{variant}/{split}'].items()):
            if not ids:continue
            name=key.replace('/','_')
            with np.load(root/'numeric'/(name+'.npz')) as z:
                anchor=np.asarray(sorted(ids));order=np.searchsorted(z['anchor'],anchor)
                np.testing.assert_array_equal(z['anchor'][order],anchor)
                d={k:z[k] for k in ('grid','state','refs')}
                d.update(anchor=anchor,hist=z['hist'][order],action=z['action'][order])
            self.records.append(d);self.names.append(name);self.ends.append(len(ids)+(self.ends[-1] if self.ends else 0))
        if not self.ends:raise ValueError('Empty Newton split')
    def __len__(self):return self.ends[-1]
    def __getitem__(self,index):
        k=bisect.bisect_right(self.ends,index);j=index-(self.ends[k-1] if k else 0);d=self.records[k];i=d['anchor'][j]
        z=archive(self.cache/'rgb'/(self.names[k]+'.zip'));images=[]
        times=d['rgb_times'][j] if 'rgb_times' in d else d['refs'][i-1:i+1]
        if 'state_ticks' in d:
            pose_ticks=d['state_ticks'][j]
            states=d['state'][pose_ticks.clip(min=0)]
            absent=pose_ticks<0
            if absent.any():
                # Zero position and identity rotation, including the relative inter-hand pose.
                states[absent]=0
                states[np.ix_(absent,[3,7,14,18,25,29])]=1
            for h,cols in enumerate((slice(9,11),slice(20,22))):
                joint_ticks=d['joint_ticks'][j,:,h]
                if not np.array_equal(joint_ticks,pose_ticks) or absent.any():
                    states[:,cols]=d['state'][joint_ticks.clip(min=0),cols]
                    states[joint_ticks<0,cols]=0
        else:
            states=d['state'][i-1:i+1]
        for ts in times:
            for side,t in zip(('left','right'),ts):
                if t<0:
                    images.append(None)
                else:
                    with Image.open(io.BytesIO(z.read(f'{side}/{t}'))) as im:
                        images.append(np.asarray(im.convert('RGB')))
        if any(im is None for im in images):
            shape=next((im.shape for im in images if im is not None),None)
            if shape is None:
                # Read dimensions only. No pixels from another episode enter this observation.
                with Image.open(io.BytesIO(z.read(z.namelist()[0]))) as reference:
                    shape=(reference.height,reference.width,3)
            images=[np.full(shape,128,dtype=np.uint8) if im is None else im for im in images]
        hist=d['hist'][j]
        if 'force_lengths' in d and (d['force_lengths'][j]<32).any():
            hist=hist.copy()
            for side,n in enumerate(d['force_lengths'][j]):
                pair=hist[2*side:2*side+2]
                if n==0:
                    pair.fill(0)
                elif n<32:
                    pair[:,:32-int(n)]=pair[:,32-int(n):33-int(n)]
        sample=dict(rgb=np.stack(images),state=states,hist=hist,action=d['action'][j],anchor_ns=d['grid'][i],record=self.names[k])
        if 'motion' in d:sample['right_motion']=d['motion'][j]
        return sample
