import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "tools" / "review"))
from pose_forensics import decode_frame

class DecoderEvidenceTest(unittest.TestCase):
    def test_recorded_packet_matches_independent_json(self):
        # Literal values from the MCAP /right/sensors record, not this decoder.
        raw=bytes.fromhex('a55320daf102003f000000017497dc8a4a158082381a8020081c080301b91000000000e5')
        self.assertEqual(decode_frame(raw)['verified_fields'],{
            'seq':192986,'masterTimeTicks':274283852801,
            'encodersDeg':[-120.47435760498047,-65.0167465209961], 'loads':[2080,2076]})

    def test_unknown_and_truncated_packets_not_promoted_to_sensor(self):
        for raw in [b'',b'\xa5',bytes.fromhex('a5532000'),bytes.fromhex('a5580000')]:
            self.assertNotIn('verified_fields',decode_frame(raw))

    def test_other_packet_fields_remain_unclassified(self):
        raw=bytes.fromhex('a54d101c00000084c9030029ca030000000000a7')
        d=decode_frame(raw)
        self.assertEqual(d['layout'],'M_20')
        self.assertNotIn('verified_fields',d)
        self.assertIn('unclassified',d['semantic_status'])

if __name__=='__main__': unittest.main()
