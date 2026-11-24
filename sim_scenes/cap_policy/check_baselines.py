"""Release the two reserved simulation GPUs only after both scored tables are complete."""
import json
import os
import sys
from pathlib import Path

def verify(root):
    cases=json.loads((root/'cases.json').read_bytes())['cases']
    assert len(cases)==40 and len({(c['tier'],c['seed']) for c in cases})==40
    counts={}
    for name,step in [('H20',20000),('H30',30000)]:
        counts[name]=0
        for case in cases:
            source=root/'results'/name/f"{case['tier']}-{case['seed']}.json"
            if not source.exists():return
            row=json.loads(source.read_bytes())
            assert row['checkpoint_step']==step and all(row[k]==v for k,v in case.items())
            assert row['initial']['left_bottle'] and row['initial']['right_cap']==(case['tier']=='contact')
            assert row['reason'] in ('opened','bottle_fell','controller_stop','no_forward_thread_travel',
                                      'insufficient_thread_travel','lift_or_hold_incomplete')
            assert row['final']['success']==(row['reason']=='opened') and source.with_suffix('.npz').is_file()
            counts[name]+=1
    dst=root/'baselines-complete.json'
    from summarize_rollouts import main as summarize
    summarize(root,['H20','H30'])
    tmp=dst.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(dict(counts=counts,valid_trials=sum(counts.values())),indent=2)+'\n')
    os.replace(tmp,dst)

def confirm(root):
    import fcntl
    with (root/'baseline-report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (root/'baselines-complete.json').is_file():verify(root)

if __name__=='__main__':confirm(Path(sys.argv[1]))
