"""Bundle scored tables and exact representative recordings after all requested trials exist."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile
import time
from types import SimpleNamespace

def jobs_done(root,names,cases):
    return all((root/'results'/name/f"{c['tier']}-{c['seed']}.json").is_file() for name in names for c in cases)

def main(a):
    root=a.root.resolve();cache=a.cache.resolve()
    cases=json.loads((root/'cases.json').read_bytes())['cases'];sensitivity=[c for c in cases if c['seed'] in [1100,1101]]
    reg=['registered-H20','registered-H30'];bundle=root/'publication'/a.label
    while not jobs_done(root,a.policies,cases) or not jobs_done(root,reg,sensitivity):time.sleep(12)
    from check_reset_support import main as support
    from summarize_rollouts import main as summarize
    summarize(root,a.policies,bundle)
    from turn_support import run as turn_support
    turn_support(root,bundle/'turn_support.csv',a.policies)
    summarize(root,reg,bundle/'registered',[1100,1101])
    controls=('H20','H30') if a.registered_main else ()
    if controls:
        accepted=root/'registered-reset-acceptance'
        assert json.loads((accepted/'decision.json').read_bytes())['accepted']
        with (accepted/'acceptance.csv').open() as f:
            expected={(r['tier'],r['seed']):r['initial_sha256'] for r in csv.DictReader(f)}
        with (bundle/'trials.csv').open() as f:
            for r in csv.DictReader(f):assert expected[r['tier'],r['seed']]==r['initial_observation_sha256']
        summarize(root,controls,bundle/'domain_shift')
        support(SimpleNamespace(cache=cache,root=root,out=bundle/'support',policy=reg[0],observations=accepted))
        support(SimpleNamespace(cache=cache,root=root,out=bundle/'domain_shift'/'support',policy='H20'))
    else:
        support(SimpleNamespace(cache=cache,root=root,out=bundle/'support',policy='H20'))
    support(SimpleNamespace(cache=cache,root=root,out=bundle/'registered'/'support',policy='registered-H20'))
    dest=root/(a.label+'-delivery.tgz')
    with tarfile.open(dest.with_suffix('.tmp'),'w:gz',compresslevel=3) as tar:
        for path in bundle.rglob('*'):
            if path.is_file():tar.add(path,arcname=str(path.relative_to(bundle)))
        for name in dict.fromkeys([*a.policies,*reg,*controls]):
            for tier in ('contact','approach'):
                for ext in ('npz','mp4','json','observation.npz'):
                    file=root/'results'/name/f'{tier}-1100.{ext}'
                    if not file.exists():raise FileNotFoundError(file)
                    tar.add(file,arcname=f'replays/{name}/{file.name}')
        for file in root.glob('registered-*.log'):
            if file.stem in ('registered-open','registered-hold','registered-wrong','registered-pull'):
                tar.add(file,arcname='registered/'+file.name)
        if controls:
            for filename in ('decision.json','acceptance.csv'):
                tar.add(accepted/filename,arcname='registered/'+filename)
    dest.with_suffix('.tmp').replace(dest)
    digest=hashlib.sha256(dest.read_bytes()).hexdigest()
    manifest=dict(policies=a.policies,closed_loop_trials=len(a.policies)*len(cases),registration_sensitivity_trials=8,
                  primary_registered=a.registered_main,domain_shift_trials=80 if controls else 0,
                  sensitivity_is_subset=bool(controls),archive=dest.name,bytes=dest.stat().st_size,sha256=digest)
    (root/(a.label+'-delivery.json')).write_text(json.dumps(manifest,indent=2)+'\n')
    print(manifest)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('cache',type=Path);p.add_argument('label');p.add_argument('policies',nargs='+')
    p.add_argument('--registered-main',action='store_true')
    main(p.parse_args())
