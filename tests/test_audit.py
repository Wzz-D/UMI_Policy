import unittest
import sys
import tempfile,struct,json,ctypes.util
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "review"))
from audit import runs, previous, pose_transform, rotation_distance, group_split,mcap
from enrich import packet_index
from validate import validate_review

class AuditTests(unittest.TestCase):
    def test_decoded_packet_provenance(self):
        self.assertEqual(packet_index([0,100,150],1),0)
        self.assertEqual(packet_index([0,100,150],101),1)
        with self.assertRaises(ValueError):packet_index([0,100,150],150)
    def test_gap_splits(self):
        self.assertEqual(runs([(0,True),(0.01,True),(0.5,True),(0.51,True)],.1,0), [[0,.01],[.5,.51]])
    def test_invalid_splits(self):
        self.assertEqual(runs([(0,True),(.01,False),(.02,True)],.1,0),[[0,0],[.02,.02]])
    def test_no_future(self):
        self.assertIsNone(previous([2,3],1))
        self.assertEqual(previous([2,3],2.5),0)
    def test_pose_mapping(self):
        p,q=pose_transform({'x':1,'y':2,'z':3,'q':[1,0,0,0]})
        self.assertEqual(p,[3,-1,2]);self.assertEqual(q,[0,0,0,1])
    def test_quaternion_sign(self):
        self.assertAlmostEqual(rotation_distance([0,0,0,1],[0,0,0,-1]),0)
    def test_split_identity(self):
        self.assertEqual(group_split('UMI001/session'),group_split('UMI001/session'))

    def test_cross_chunk_review_provenance(self):
        timeline=[{'id':'s','start_ns':'100','end_ns':'300','chunks':[{'id':'a','start_ns':'100','end_ns':'200'},{'id':'b','start_ns':'200','end_ns':'300'}]}]
        record={'session':'s','source_chunks':['a','b'],'start_ns':'150','end_ns':'250','task':None,'side':'left','success':'unknown','approved_for_training':False}
        self.assertEqual(validate_review(record,timeline)['status'],'pending_semantic_and_action_review')
        with self.assertRaises(ValueError):validate_review({**record,'source_chunks':['a']},timeline)
        with self.assertRaises(ValueError):validate_review({**record,'approved_for_training':True},timeline)
        with self.assertRaises(ValueError):validate_review({**record,'end_ns':'301'},timeline)

    @unittest.skipUnless(ctypes.util.find_library('zstd'),'system libzstd required')
    def test_mcap_roundtrip_and_truncation(self):
        def text(s):b=s.encode();return struct.pack('<I',len(b))+b
        def rec(op,b):return struct.pack('<BQ',op,len(b))+b
        magic=b'\x89MCAP0\r\n'
        channel=rec(4,struct.pack('<HH',1,0)+text('/test')+text('json')+struct.pack('<I',0))
        message=rec(5,struct.pack('<HIQQ',1,0,1234,1200)+b'{"value":2}')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.mcap';p.write_bytes(magic+channel+message+magic)
            rows=list(mcap(p));self.assertEqual(rows[0][:4],('/test','json',1234,1200));self.assertEqual(json.loads(rows[0][4]),{'value':2})
            p.write_bytes(p.read_bytes()[:-2])
            with self.assertRaises(ValueError):list(mcap(p))

if __name__=='__main__':unittest.main()
