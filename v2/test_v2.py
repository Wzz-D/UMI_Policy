import unittest
from clock_quality import gate_clock,MS
from test_bimanual import BoundaryTests

class ClockTests(unittest.TestCase):
    def gate(self,mode):
        clocks={};cams={};meta={'c':{'retimed':True,'topics':{}}}
        for side in ('left','right'):
            samples=[];cams[side]=[]
            for i in range(800):
                t=i*10*MS; tick=i*10
                if mode=='repeat' and side=='left' and i==400:tick-=10
                if mode in ('reset','recover') and side=='left' and i>=400 and (i<550 or mode=='reset'):tick-=3000
                if mode=='drift' and side=='left' and i>=400:tick+=i-400
                samples.append((t,tick,1000,i,side,'c'))
                if i%3==0:cams[side].append((t,['c',i//3]))
            clocks[side]=samples
            meta['c']['topics']['/'+side+'/camera/video']=dict(latencyMs=25,messages=len(cams[side]),framesOnOneTrigger=0)
            meta['c']['topics']['/'+side+'/sensors']=dict(lines=[dict(offsetMs=0.,buckets=8,ppm=0.)])
        return gate_clock(clocks,cams,meta,[],0,8*10**9)
    def test_repeat_and_recovery(self):
        intervals,_,events,_=self.gate('repeat')
        self.assertIn('repeated_tick_advancing_seq',[e['kind'] for e in events])
        self.assertTrue(any(a<2e9<b for a,b in intervals));self.assertFalse(any(a<=4e9<=b for a,b in intervals));self.assertTrue(any(a<6e9<b for a,b in intervals))
    def test_persistent_epoch_and_drift(self):
        for mode in ('reset','drift'):
            runs,bad,_,_=self.gate(mode)
            self.assertFalse(any(a<=6e9<=b for a,b in runs));self.assertTrue(bad)
    def test_evidence_restored(self):
        runs,_,_,_=self.gate('recover')
        self.assertFalse(any(a<=5e9<=b for a,b in runs));self.assertTrue(any(a<7e9<b for a,b in runs))
if __name__=='__main__':unittest.main()
