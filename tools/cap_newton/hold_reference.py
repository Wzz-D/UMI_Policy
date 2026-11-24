"""Compute the full-validation hold reference without sampling a policy or reading test labels."""
import csv
from pathlib import Path
import torch
from wzz_dp.newton import NewtonDataset
from wzz_dp.run import errors,hold
root=Path('/runs')
def run():
    rows=[]
    for phase in ('open','close'):
        ds=NewtonDataset(f'cap_{phase}_newton','core','validation',root)
        total=torch.zeros(16,2,6,dtype=torch.float64)
        for r in ds.records:
            n=len(r['anchor']);gt=torch.as_tensor(r['action']).reshape(-1,16,2,13).double()
            batch={'rgb':range(n),'action':gt,'state':torch.as_tensor(r['state'][r['anchor']])[:,None].double(),'hist':torch.as_tensor(r['hist']).double()}
            total+=errors(hold(batch),gt).sum(0)
        total/=len(ds)
        for name,rr in [('mean_16',total.mean(0)),('0.1',total[0]),('0.8',total[7]),('1.6',total[15])]:
            for hand,vals in zip(('left','right'),rr.tolist()):
                rows.append(dict(task=phase,hand=hand,horizon=name,windows=len(ds),**dict(zip(('position_mm','rotation_deg','q0_mae_deg','q1_mae_deg','force0_mae_N','force1_mae_N'),vals))))
    with (root/'validation_hold.csv').open('w',newline='') as f:w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    torch.set_num_threads(2);run()
