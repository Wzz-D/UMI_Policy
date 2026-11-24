"""Summarize complete, paired closed-loop trials using task state only for scoring."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SIDES=('left','right')
TIERS=('contact','approach')
def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def wilson(count,total):
    z=1.95996398454
    p=count/total
    center=(p+z*z/(2*total))/(1+z*z/total)
    radius=z*np.sqrt(p*(1-p)/total+z*z/(4*total**2))/(1+z*z/total)
    return max(0,center-radius),min(1,center+radius)

def parse_trial(root,name,case):
    file=root/'results'/name/f"{case['tier']}-{case['seed']}.json"
    meta=json.loads(file.read_bytes())
    assert all(meta[k]==v for k,v in case.items())
    assert meta['initial']['left_bottle'] and meta['initial']['right_cap']==(case['tier']=='contact')
    with np.load(file.with_suffix('.npz'),allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    assert all(np.isfinite(v).all() for v in data.values())
    count=len(data['turn_rad'])
    assert count>0 and len(data['measured_force_history'])==count
    h=hashlib.sha256()
    for k in ('observed_wrist','observed_state','measured_force_history'):h.update(data[k][0].tobytes())
    success=bool(meta['final']['success']); assert success==(meta['reason']=='opened')
    rc=data['right_contact'].astype(bool); left=data['left_hold'].astype(bool)
    release=data['released'].astype(bool)
    idx=np.flatnonzero(rc)
    # World +Z is the bottle axis at reset. At high tilt this yaw is only a proxy.
    dR=data['wrist_target'][:,1,:3,:3]@data['observed_wrist'][:,1,:3,:3].transpose(0,2,1)
    requested_yaw=np.rad2deg(Rotation.from_matrix(dR).as_rotvec()[:,2])
    first_state=data['observed_state'][0]
    first_action=data['target_action'][0].reshape(2,13)[1]
    first_force=data['measured_force_history'][0,:,-1].reshape(2,2)[1]
    measured=data['actual_force'][0,1]
    after_right=data['right_contact']
    peak=meta['final']['peak_turn_rad']-meta['initial']['turn_rad']
    row=dict(policy=name,**case,initial_observation_sha256=h.hexdigest(),checkpoint_step=meta['checkpoint_step'],
             success=int(success),stop_reason=meta['reason'],physics_seconds=meta['duration_s'],wall_seconds=meta['wall_seconds'],
             decisions=count,unlock=int(release.any()),peak_forward_turn_deg=max(0,np.rad2deg(peak)),
             final_forward_turn_deg=np.rad2deg(data['turn_rad'][-1]-meta['initial']['turn_rad']),
             max_clearance_after_unlock_mm=float(max(data['lift_m'][release])*1000) if release.any() else None,
             left_bottle_contact_fraction=left.mean(),right_cap_contact_fraction=rc.mean(),both_contact_fraction=(rc&left).mean(),
             right_reached_cap=int(meta['initial']['right_cap'] or rc.any()),
             first_right_contact_s=0 if meta['initial']['right_cap'] else ((idx[0]+1)/10 if len(idx) else None),
             mean_abs_requested_world_yaw_deg=np.mean(abs(requested_yaw)),
             max_bottle_tilt_deg=max(data['tilt_deg']),controller_fault=meta.get('controller_fault'))
    row.update(right_contact_after_first_tick=int(after_right[0]),
               right_q0_first_requested_change_deg=float(first_action[9]-first_state[20]),
               right_q1_first_requested_change_deg=float(first_action[10]-first_state[21]),
               right_initial_F0_N=float(first_force[0]),right_initial_F1_N=float(first_force[1]),
               right_first_predicted_F0_N=float(first_action[11]),right_first_predicted_F1_N=float(first_action[12]),
               right_first_measured_F0_N=float(measured[0]),right_first_measured_F1_N=float(measured[1]),
               right_first_requested_translation_mm=float(np.linalg.norm(first_action[:3])*1000),
               right_first_requested_rotation_deg=float(np.rad2deg(Rotation.from_matrix(dR[0]).magnitude())))
    tracking=[]
    calibration=json.loads((root/'calibration.json').read_bytes())
    for j,side in enumerate(SIDES):
        angles=abs(data['target_robot_q'][:,j]-data['actual_robot_q'][:,j])
        h=calibration['hands'][side]
        physical=data['actual_robot_q'][:,j]
        policy_angles=(physical-np.rad2deg(h['angle_offset_rad']))/(np.array(h['angle_gain'])*h['angle_sign'])
        policy_angles=policy_angles[:,np.argsort(h['channel_for_finger'])]
        target_q=data['target_action'].reshape(-1,2,13)[:,j,9:11]
        qerr=abs(target_q-policy_angles)
        force=abs(data['predicted_force'][:,j]-data['actual_force'][:,j])
        metrics=dict(translation_mm=data['ik_pos_mm'][:,j],rotation_deg=data['ik_rot_deg'][:,j],
                     joint1_deg=angles[:,0],joint2_deg=angles[:,1],q0_deg=qerr[:,0],q1_deg=qerr[:,1],
                     F0_N=force[:,0],F1_N=force[:,1])
        for channel,v in metrics.items():
            tracking.append(dict(policy=name,tier=case['tier'],seed=case['seed'],hand=side,channel=channel,
                                 mean_abs_error=float(v.mean()),p90_abs_error=float(np.quantile(v,.9)),decisions=count))
    return row,tracking

def main(root,names,out=None,seeds=None):
    out=out or root/'report';out.mkdir(exist_ok=True,parents=True)
    cases=json.loads((root/'cases.json').read_bytes())['cases']
    assert len(cases)==40
    if seeds:cases=[c for c in cases if c['seed'] in seeds]
    expected=len(cases)//2
    trials=[];tracking=[]
    for name in names:
        for case in cases:
            trial,hand=parse_trial(root,name,case);trials.append(trial);tracking.extend(hand)
    bykey={(t['policy'],t['tier'],t['seed']):t for t in trials}
    totals=[];pairs=[]
    for tier in TIERS:
        for name in names:
            selected=[r for r in trials if r['policy']==name and r['tier']==tier]
            n=len(selected);assert n==expected
            count=sum(r['success'] for r in selected)
            lo,hi=wilson(count,n)
            totals.append(dict(policy=name,tier=tier,successes=count,trials=n,success_rate=count/n,
                         wilson95_low=lo,wilson95_high=hi,unlocked=sum(r['unlock'] for r in selected),
                         right_contact_trials=sum(r['right_reached_cap'] for r in selected),
                         median_peak_turn_deg=np.median([r['peak_forward_turn_deg'] for r in selected]),
                         max_peak_turn_deg=max(r['peak_forward_turn_deg'] for r in selected),
                         mean_left_contact_fraction=np.mean([r['left_bottle_contact_fraction'] for r in selected]),
                         mean_right_contact_fraction=np.mean([r['right_cap_contact_fraction'] for r in selected]),
                         stop_counts=json.dumps(Counter(r['stop_reason'] for r in selected),sort_keys=True)))
        for a,b in combinations(names,2):
            for c in (c for c in cases if c['tier']==tier):
                l=bykey[a,tier,c['seed']];r=bykey[b,tier,c['seed']]
                if l['initial_observation_sha256']!=r['initial_observation_sha256']:
                    raise ValueError(f"Unpaired initial inputs {tier} {c['seed']}")
                pairs.append(dict(policy_a=a,policy_b=b,tier=tier,seed=c['seed'],success_a=l['success'],
                                  success_b=r['success'],peak_turn_b_minus_a_deg=r['peak_forward_turn_deg']-l['peak_forward_turn_deg']))
    write_csv(out/'trials.csv',trials);write_csv(out/'tracking_by_trial.csv',tracking)
    write_csv(out/'success_by_tier.csv',totals);write_csv(out/'paired_outcomes.csv',pairs)
    first_columns=[k for k in trials[0] if k.startswith(('right_first_','right_initial_','right_q0_first_','right_q1_first_'))]
    first=[]
    for name in names:
        for tier in TIERS:
            group=[r for r in trials if (r['policy'],r['tier'])==(name,tier)]
            record=dict(policy=name,tier=tier,trials=len(group),first_tick_right_contacts=sum(r['right_contact_after_first_tick'] for r in group))
            record.update({k+'_mean':np.mean([r[k] for r in group]) for k in first_columns})
            first.append(record)
    write_csv(out/'first_step.csv',first)
    tracking_groups=[]
    for name in names:
        for tier in TIERS:
            for side in SIDES:
                for channel in ('translation_mm','rotation_deg','joint1_deg','joint2_deg','q0_deg','q1_deg','F0_N','F1_N'):
                    selected=[r for r in tracking if (r['policy'],r['tier'],r['hand'],r['channel'])==(name,tier,side,channel)]
                    tracking_groups.append(dict(policy=name,tier=tier,hand=side,channel=channel,
                        episode_mean_MAE=np.mean([r['mean_abs_error'] for r in selected]),
                        episode_mean_P90=np.mean([r['p90_abs_error'] for r in selected])))
    write_csv(out/'tracking_by_tier.csv',tracking_groups)
    print(json.dumps(totals,indent=2,default=float))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('policies',nargs='+')
    p.add_argument('--out',type=Path);p.add_argument('--seeds',type=int,nargs='+')
    a=p.parse_args();main(a.root,a.policies,a.out,a.seeds)
