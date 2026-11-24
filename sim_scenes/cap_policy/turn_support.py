"""Measure forward cap travel under simultaneous bilateral contact in completed rollouts."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def trial(path):
    meta=json.loads(path.with_suffix('.json').read_bytes())
    with np.load(path) as z:
        deg=np.degrees(z['turn_rad']-meta['initial']['turn_rad'])
        peak=int(np.argmax(deg))
        left=z['left_hold'].astype(bool)
        right=z['right_contact'].astype(bool)
        supported=left & right & (z['actual_force'].max(axis=2)>=1).all(axis=1)
        return dict(policy=path.parent.name,tier=meta['tier'],seed=meta['seed'],
                    peak_sampled_forward_deg=max(float(deg[peak]),0),peak_time_s=float(z['control_step'][peak])/10,
                    left_bottle_at_peak=bool(left[peak]),right_cap_at_peak=bool(right[peak]),
                    bilateral_loaded_at_peak=bool(supported[peak]),tilt_at_peak_deg=float(z['tilt_deg'][peak]),
                    max_right_force_at_peak_N=float(z['actual_force'][peak,1].max()),
                    max_sampled_forward_deg_bilateral_loaded=max(0,float(deg[supported].max())) if supported.any() else 0,
                    bilateral_loaded_ticks=int(supported.sum()))


def run(root,output,policies):
    cases=json.loads((root/'cases.json').read_bytes())['cases']
    rows=[trial(root/'results'/name/f"{c['tier']}-{c['seed']}.npz") for name in policies for c in cases]
    with output.open('w',newline='',encoding='utf8') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('output',type=Path);p.add_argument('policies',nargs='+')
    args=p.parse_args();run(args.root,args.output,args.policies)
