"""Verify epoch coverage, cross-boundary sampling, and the learning-rate endpoints."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from wzz_dp.history_sweep import EpochWindows
from wzz_dp.newton import NewtonDataset
from wzz_dp.history_sweep import attach

def check(root):
    ds=NewtonDataset('cap_open_newton','core','train',Path('/runs'))
    indices=attach(ds,root/'history_sweep.npz',(1,0),'motion')
    assert len(indices)==26997
    base=np.arange(len(indices))
    evidence={}
    for seed in (42,73):
        s=EpochWindows(indices,128,seed,300)
        assert s.steps==63300 and s.draws_at(s.steps)==8099100
        assert s.lr_factor(5*211-1)==1 and abs(s.lr_factor(s.steps-1)-.05)<1e-12
        digest=hashlib.sha256()
        for e in range(300):
            b=list(s.batches(128,e*211,(e+1)*211))
            assert all(len(x)==128 for x in b[:-1]) and len(b[-1])==117
            row=np.concatenate(b).astype('<i8')
            np.testing.assert_array_equal(np.sort(row),base)
            digest.update(indices[row].astype('<i8').tobytes())
        whole=list(s.batches(128,0,213))
        assert whole[210:]==list(s.batches(128,210,213))
        evidence[seed]=digest.hexdigest()
    assert len(set(evidence.values()))==2
    (root/'epoch_acceptance.json').write_text(json.dumps(dict(windows=len(indices),steps=63300,
        tail=117,draws=8099100,epoch_permutations_sha256=evidence),indent=2))

if __name__=='__main__':check(Path(sys.argv[1]))
