"""Build real smoke batches; verify newton round trips and final materialized cache."""
import argparse,csv,gzip,json
from pathlib import Path
import numpy as np
import torch
from wzz_dp.newton import NewtonDataset
from wzz_dp.action_targets import transform,fit_targets
from wzz_dp.run import hold
from torch.utils.data import default_collate
root=Path('/runs')
def check(phase,variant,full=False):
    task='cap_'+phase+'_newton';ds=NewtonDataset(task,variant,'train',root)
    out=root/(phase+'-'+variant)/'smoke';out.mkdir(exist_ok=True,parents=True)
    choices=[];seen=set();offset=0
    for name,rec in zip(ds.names,ds.records):
        dev=name.split('_')[0]
        if (root/'rgb'/(name+'.zip')).exists() and dev not in seen:
            s=ds[offset];im=s['rgb'];assert im.shape[0]==4 and im.shape[-1]==3 and im.dtype==np.uint8
            batch=default_collate([s]);a=batch['action'];d=transform(a,batch,'joint_force_delta')
            torch.testing.assert_close(transform(d,batch,'joint_force_delta',decode=True),a,rtol=1e-5,atol=3e-5)
            np.testing.assert_allclose(d[0,:,[11,12,24,25]].numpy(),s['action'][:,[11,12,24,25]]-s['hist'][:,-1],atol=2e-6)
            joint=[9,10,22,23];force=[11,12,24,25]
            current=s['state'][-1,[9,10,20,21]]
            np.testing.assert_allclose(d[0,:,joint].numpy(),s['action'][:,joint]-current,atol=2e-6)
            zero=transform(torch.zeros_like(a),batch,'joint_force_delta',decode=True)[0]
            np.testing.assert_array_equal(zero[:,joint].numpy(),np.broadcast_to(current,(16,4)))
            np.testing.assert_array_equal(zero[:,force].numpy(),np.broadcast_to(s['hist'][:,-1],(16,4)))
            choices.append(dict(index=offset,record=name,anchor_ns=int(s['anchor_ns'])));seen.add(dev)
            if len(choices)==1:
                np.savez_compressed(out/'obs.npz',rgb=im.reshape(2,2,*im.shape[1:]),state=s['state'],tactile_N=s['hist'])
        offset+=len(rec['anchor'])
    assert choices and (not full or len(seen)==4),(phase,seen)
    if not full:
        (out/'windows.json').write_text(json.dumps(dict(task=task,data_version=ds.version,windows=choices)))
        return
    stats=fit_targets(ds,'joint_force_delta')
    # Expose training scale and fraction of validation force deltas outside the DDIM range.
    val=NewtonDataset(task,variant,'validation',root);c=[11,12,24,25]
    v=np.concatenate([r['action'][:,:,c]-r['hist'][:,None,:,-1] for r in val.records],axis=0)
    center=np.asarray(stats['action']['center'])[c];scale=np.asarray(stats['action']['scale'])[c]
    (out/'input_acceptance.json').write_text(json.dumps(dict(checked_devices=sorted(seen),train_windows=len(ds),validation_windows=len(val),force_delta_center_N=center.tolist(),force_delta_scale_N=scale.tolist(),validation_force_delta_outside_range=(np.abs((v-center)/scale)>1).mean(axis=(0,1)).tolist()),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase');p.add_argument('variant');p.add_argument('--full',action='store_true');a=p.parse_args();check(a.phase,a.variant,a.full)
