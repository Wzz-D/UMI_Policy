"""Paired 200-update extensions from one stable 5k state and frozen core normalizer."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import default_collate

from wzz_dp import run
from wzz_dp.action_targets import transform
from wzz_dp.newton import NewtonDataset
from wzz_dp.run import to_device

PHASES=('core_only','approach_or_grasp','twist_candidate','contact_or_hold','release_or_retract')


class Auxiliary:
    def __init__(self, phase, root, manifest):
        self.config=dict(phase=phase,core_batch=12,extra_batch=0 if phase=='core_only' else 2,
                         core_draws=2400,extra_draws=0 if phase=='core_only' else 400,
                         manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                         parent_step=5000)
        self.clipped=np.zeros(26,dtype=np.int64)
        self.ntargets=0
        if phase=='core_only':
            return
        ds=NewtonDataset('cap_open_newton','expanded','train',root)
        index={}
        count=0
        for name,rec in zip(ds.names,ds.records):
            for j,anchor in enumerate(rec['anchor']):
                index[(name,int(anchor))]=count+j
            count+=len(rec['anchor'])
        with gzip.open(manifest,'rt') as f:
            pool=np.array([index[(r['device']+'_'+r['session'],int(r['grid_index']))]
                          for r in csv.DictReader(f) if r['phase']==phase])
        assert len(pool)>=200 and len(pool)==len(set(pool))
        rng=np.random.default_rng(20261123)
        self.ids=np.concatenate([rng.permutation(pool) for _ in range((400+len(pool)-1)//len(pool))])[:400].reshape(200,2)
        self.ds=ds
        self.config.update(available=len(pool),unique_draws=int(len(np.unique(self.ids))),
                           expanded_data_version=ds.version)

    def combine(self,policy,step,core_loss,device):
        if self.config['phase']=='core_only':
            return core_loss
        b=to_device(default_collate([self.ds[int(i)] for i in self.ids[step-5001]]),device)
        with torch.no_grad():
            target=policy.norm.encode('action',transform(b['action'],b,policy.action_target))
            self.clipped+=(target.abs()>1.000001).sum((0,1)).cpu().numpy()
            self.ntargets+=target.shape[0]*target.shape[1]
        # Restore the RNG after the auxiliary pass so every core batch sees paired corruptions and crops.
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(315700+step)
            aux_loss=policy.objective(b)
        return .75*core_loss+.25*aux_loss


def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=PHASES);p.add_argument('checkpoint',type=Path)
    p.add_argument('out',type=Path);p.add_argument('manifest',type=Path)
    a=p.parse_args()
    aux=Auxiliary(a.phase,Path('/runs'),a.manifest)
    sys.argv=['run','train','--task','cap_open_newton','--variant','core','--cache','/runs',
              '--checkpoint',str(a.checkpoint),'--output',str(a.out),'--stop-after','5200','--rolling']
    run.main(train_auxiliary=aux)
    before=torch.load(a.checkpoint,map_location='cpu',weights_only=False,mmap=True)
    after=torch.load(a.out/'step-5200.pt',map_location='cpu',weights_only=False,mmap=True)
    assert before['stats']==after['stats'] and before['config']['data_version']==after['config']['data_version']
    ids=np.array(list(run.select_batches(27426,12,before['config']['seed'],5000,5200)),dtype='<i4')
    meta=dict(**aux.config,core_indices_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
              clipped_fraction=(aux.clipped/max(1,aux.ntargets)).tolist())
    (a.out/'exposure.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    main()

