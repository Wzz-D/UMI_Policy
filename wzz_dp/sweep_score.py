"""Pick-and-place checkpoint ranking with independent hand/channel baselines."""
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path('/mnt/local_data/Wzz/dp_runs/pnp_sweep_v2')
OLD = Path('/root/Wzz/dp_runs/pnp_trajectory_v1/full_x0')
SCREEN = (1000,2000,4000,8000,12000)
LONG = (20000,30000,40000)
GROUPS = {'pose':('position_mm','rotation_deg'), 'joint':('joint0_deg','joint1_deg'),
          'adc':('finger0_counts','finger1_counts')}
GROUP_WEIGHT = {'pose':.4, 'joint':.4, 'adc':.2}
SESSIONS = {'pick_and_place_008':(.4,1077), 'pick_and_place_009':(.4,1139), 'pick_and_place_010':(.2,533)}
HANDS = ('left','right')
FINAL_SEEDS = (17,42,97)


def read(path):
    return json.loads(path.read_text())


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False,ensure_ascii=False))
    temp.replace(path)


def score(report,sessions=None):
    sessions=SESSIONS if sessions is None else sessions
    if (report['n']!=sum(n for _,n in sessions.values()) or set(report['sessions'])!=set(sessions) or
        report['weights']!='ema' or report['prediction_type']!='sample'):
        raise ValueError('Unexpected validation contract')
    groups={g:0. for g in GROUPS}
    by_session={}
    for session,(sw,count) in sessions.items():
        record=report['sessions'][session]
        if record['n']!=count:
            raise ValueError('Validation split differs')
        errors=record['errors']
        local={}
        for g,metrics in GROUPS.items():
            values=[]
            for side in HANDS:
                for m in metrics:
                    ratios=[]
                    for h in ('mean_16','0.1s'):
                        dp,hold=(errors[k][h][side][m] for k in ('prediction','hold'))
                        if not (math.isfinite(dp) and dp>=0 and math.isfinite(hold) and hold>0):
                            raise ValueError(f'Undefined score for {session} {side} {m} {h}')
                        ratios.append(dp/hold)
                    values.append(.75*ratios[0]+.25*ratios[1])
            local[g]=mean(values)
            groups[g]+=sw*local[g]
        by_session[session]=dict(**local,total=sum(local[g]*w for g,w in GROUP_WEIGHT.items()))
    return dict(total=sum(groups[g]*w for g,w in GROUP_WEIGHT.items()),**groups,sessions=by_session)


def checked_score(path,step,seeds=(42,),sessions=None):
    report=read(path)
    if report['step']!=step or report['seeds']!=list(seeds):
        raise ValueError(f'Unexpected step/noise seeds in {path}')
    return score(report,sessions)


def old_scores():
    scores={}
    for step,expected in ((2000,1.4210),(5000,1.2745),(10000,1.1852),(20000,1.1677)):
        s=checked_score(OLD/f'eval-{step}'/'metrics.json',step)
        if abs(s['total']-expected)>.00006:
            raise ValueError(f'Historical acceptance failed: {step} {s} != {expected}')
        scores[str(step)]=s
    return scores


def grid():
    return [dict(id=f'b{b:02}-lr{int(lr*10000)}-q{q}',batch=b,policy_lr=lr,
                 vision_lr=1e-5,joint_loss_weight=q)
            for b in (8,12,24) for lr in (.0001,.0002,.0004) for q in (1,2,4,8)]


def run_dir(cfg,seed):
    return ROOT/'runs'/cfg['id']/f'seed-{seed}'


def metric_path(folder,step):
    return folder/f'eval-{step}'/'metrics.json'


def lowest_checkpoint(folder):
    return min((checked_score(metric_path(folder,k),k)['total'],k) for k in (*SCREEN,*LONG))


if __name__=='__main__':
    write(ROOT/'legacy_scores.json',old_scores())
    print({k:round(v['total'],5) for k,v in old_scores().items()})

