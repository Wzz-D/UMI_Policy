"""Exercise full multi-horizon evaluation on a real smoke batch before validation starts."""
from pathlib import Path
import json
from types import SimpleNamespace
from unittest.mock import patch
from wzz_dp.run import run_eval
from wzz_dp.newton import NewtonDataset
import torch
def main():
    root=Path('/runs');out=root/'open-core'/'smoke';manifest=json.loads((out/'windows.json').read_bytes())
    ds=NewtonDataset('cap_open_newton','core','train',root)
    class SmokeRows:
        version=ds.version
        def __len__(self):return len(manifest['windows'])
        def __getitem__(self,index):return ds[manifest['windows'][index]['index']]
    with patch('wzz_dp.run.NewtonDataset',return_value=SmokeRows()):
        run_eval(SimpleNamespace(mode='evaluate',task='cap_open_newton',variant='core',split='smoke',cache=root,checkpoint=out/'step-2.pt',output=out,device='cpu',batch=1,workers=0,seed=42))
    result=json.loads((out/'evaluate.json').read_bytes())
    assert result['windows']==len(manifest['windows']) and set(result['horizons'])=={'0.1','0.8','1.6'}
    for values in [result,*result['horizons'].values()]:
        for name in ('ema','hold'):
            for hand in ('left','right'):
                assert set(values[name][hand])=={'position_mm','rotation_deg','q0_mae_deg','q1_mae_deg','force0_mae_N','force1_mae_N'}
if __name__=='__main__':
    torch.set_num_threads(2);main()
