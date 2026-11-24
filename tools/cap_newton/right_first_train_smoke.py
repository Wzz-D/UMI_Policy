"""Check raw observation-only loading against a matching cached example, including history padding."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import default_collate

from wzz_dp.newton import NewtonDataset
from wzz_dp.policy import Policy
from wzz_dp.right_first import attach_history
from wzz_dp.run import context, load_observation, to_device


def main(root):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    ds=NewtonDataset('cap_open_newton','core','validation',Path('/runs'))
    attach_history(ds,root/'history.npz')
    folder=root/'smoke'
    folder.mkdir(exist_ok=True)
    tests=[]
    for complete in (False,True):
        offset=0
        for name,rec in zip(ds.names,ds.records):
            matched=np.flatnonzero(rec['history_complete']==complete)
            if not len(matched):
                offset+=len(rec['anchor']);continue
            j=int(matched[0]);i=rec['anchor'][j]
            sample=ds[offset+j]
            with np.load(root/'history.npz') as h:
                length=int(h[name][i])
            poses=rec['state'][i-np.minimum(np.arange(3,-1,-1),length-1),11:20]
            path=folder/f'input-history-{length}.npz'
            np.savez_compressed(path,rgb=sample['rgb'].reshape(2,2,*sample['rgb'].shape[1:]),
                                state=sample['state'],tactile_N=sample['hist'],right_pose_history=poses)
            external=load_observation(path,newton=True)
            for field in external:np.testing.assert_array_equal(external[field],sample[field])
            tests.append((external,length))
            break
    assert len(tests)==2
    result={}
    for key in ('A','B'):
        checkpoint=root/f'{key}42'/'step-5000.pt'
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
        model=Policy(ck['stats'],prediction_type='sample',action_target='joint_force_delta').cuda().eval()
        model.load_state_dict(ck['ema'])
        with torch.inference_mode(),context(torch.device('cuda')):
            for obs,length in tests:
                if key=='B':obs={k:v for k,v in obs.items() if k!='right_motion'}
                pred=model.predict(to_device(default_collate([obs]),'cuda'),torch.Generator(device='cuda').manual_seed(42))
                assert pred.shape==(1,16,26) and torch.isfinite(pred).all()
                result[f'{key}-{length}']={'shape':list(pred.shape[1:]),'max_abs':float(pred.abs().max())}
        del model,ck
    (folder/'check.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    main(p.parse_args().root)
