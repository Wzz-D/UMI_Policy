import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "review"))
import json,tempfile,unittest
from unittest.mock import patch
from bimanual import process,STEP

class BoundaryTests(unittest.TestCase):
 def build(self,mode):
    d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup);path=Path(d.name)
    ids=['u__s__a','u__s__b'];source={'/left/camera/video':{'timing_verified':True,'message_count':20},'/right/camera/video':{'timing_verified':True,'message_count':20}}
    if mode=='drop':source['/right/camera/video']['message_count']=20
    def stream(p):
        start=0 if p.parent.name=='a' else 20
        mapping={'boards':{s:{'side':s,'camera':s} for s in ('left','right')}}
        if mode=='map' and start:mapping['boards']['left']['camera']='other'
        def event(topic,t,v):return topic,'json',t,t,json.dumps(v).encode()
        yield event('/gripper/sides',start*STEP,mapping)
        for j in range(start,start+20):
            t=j*STEP
            for side in ('left','right'):
                for k in (0,1):
                    # Equal to last tick only at the start of the second chunk.
                    tick=j*2+k-(1 if mode=='reset' and j==20 and k==0 else 0)
                    yield event('/'+side+'/sensors',t+k*STEP//2,dict(encodersDeg=[1,2],loads=[3,4],encoderStatus=[0,0],board=side,masterTimeTicks=tick))
                video_t=t+STEP//2 if mode=='drop' and j==20 and side=='right' else t
                yield event('/'+side+'/camera/video',video_t,{})
            pose=dict(q=[1,0,0,0],x=0,y=0,z=0,locked=True)
            yield event('/tracking/poses',t,dict(left=pose,right=pose,frame_id='floor'))
            if mode=='unlock' and j==19:yield event('/tracking/poses',t+STEP//2,dict(left=dict(pose,locked=False),right=pose,frame_id='floor'))
    row=dict(session='u/s',task='x',record_id='x',source_chunks=ids,source_session_path='/',source_sha256={c:'x' for c in ids},start_ns=0,end_ns=40*STEP,quality_seconds={'both_sides_simultaneous':4},quality_intervals_ns={'both_sides_simultaneous':[[0,40*STEP]]})
    with patch('bimanual.mcap',stream),patch('bimanual.sha',return_value='x'):
        process((row,path,{c:{'videos':source} for c in ids},{'x':[[0,40*STEP]]},'train'))
    obj=json.loads((path/'x.json').read_text());return [obj['frames'][i]['t'] for i,e in obj['windows'] if e>=0]
 def test_continuous_and_broken_chunk_seams(self):
    self.assertIn(15*STEP,self.build('ok'))
    for mode in ('unlock','reset','map','drop'):
        anchors=self.build(mode);self.assertNotIn(15*STEP,anchors);self.assertTrue(anchors)
if __name__=='__main__':unittest.main()
