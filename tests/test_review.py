import json,tempfile,unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "tools" / "review"))
from review_server import Store

class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        (self.root/'session_timeline.json').write_text(json.dumps([{'id':'s','start_ns':'100','end_ns':'1000','chunks':[]}]))
        self.store=Store(self.root);self.record=dict(session='s',decision='usable',task='open',side='left',success='success',reason='',notes='',spans=[])
    def tearDown(self):self.tmp.cleanup()
    def test_persistence_revision_and_no_training_approval(self):
        self.store.save(self.record,0);reloaded=Store(self.root).read()
        self.assertEqual(reloaded['records']['s']['task'],'open');self.assertFalse(reloaded['records']['s']['approved_for_training'])
        with self.assertRaises(RuntimeError):self.store.save(self.record,0)
        self.assertEqual(self.store.read()['revision'],1)
        self.assertTrue((self.root/'review_history/revision_000001.json').exists())
    def test_range_bounds_overlap_and_missing_task(self):
        span=dict(start_ns='150',end_ns='500',task='open',side='left',success='success')
        r={**self.record,'decision':'partial','spans':[span]};self.store.save(r,0)
        for bad in [[span,span],[{**span,'end_ns':'1001'}],[{**span,'task':''}]]:
            with self.assertRaises(ValueError):self.store.save({**r,'spans':bad},1)
        with self.assertRaises(ValueError):self.store.save({**self.record,'task':''},1)

if __name__=='__main__':unittest.main()
