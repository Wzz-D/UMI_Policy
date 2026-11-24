"""Fetch the live tmux status and the final checked report to a local workspace."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import tempfile
import time

ROOT='/mnt/local_data/Wzz/dp_runs/cap_newton/open_b128_e300_v1'
OUT=Path(__file__).resolve().parents[2]/'reports'/'cap_open_b128_e300'

def remote(host,*args):
    return subprocess.check_output(['ssh','-oBatchMode=yes','-oConnectTimeout=15',host,shlex.join(args)],
                                   text=True,encoding='utf8',timeout=60).strip()

def fetch(host,out):
    status=json.loads(remote(host,'cat',ROOT+'/status.json'))
    display=remote(host,'python3',ROOT+'/tools/epoch_dispatch.py','status')
    text=('# Open-cap 300-epoch experiment\n\nServer tmux: `wzz-cap-b128-e300`  \n'
          +'Last checked: '+time.strftime('%Y-%m-%d %H:%M:%S %z')+'\n\n'
          +'26,997 training windows, stride 1, batch 128, 211 updates per full epoch.\n\n'
          +'```text\n'+display+'\n```\n')
    tmp=out/'LIVE.md.tmp';tmp.write_text(text,encoding='utf8');tmp.replace(out/'LIVE.md')
    if status['stage']=='error':raise RuntimeError(str(status))
    if status['stage']!='complete':return False
    sha=remote(host,'cat',ROOT+'/results.sha256')
    with tempfile.TemporaryDirectory(dir=out) as td:
        bundle=Path(td)/'results.tgz'
        subprocess.run(['scp','-oBatchMode=yes','-oConnectTimeout=15',host+':'+ROOT+'/results.tgz',str(bundle)],
                       timeout=180,check=True)
        if sha!=hashlib.sha256(bundle.read_bytes()).hexdigest():raise ValueError('Bundle digest mismatch')
        with tarfile.open(bundle) as z:
            names=set(z.getnames())
            assert {'REPORT.md','ranking.csv','training_loss.png','right_wrist.png','epoch9_to_300.csv',
                    'movement.csv','physical_errors.csv','decision.json','training.csv'}<=names
            for m in z:
                assert m.isfile() and m.name==Path(m.name).name
                (Path(td)/m.name).write_bytes(z.extractfile(m).read())
        with (Path(td)/'ranking.csv').open() as f:assert len(list(csv.DictReader(f)))==8
        for name in sorted(names):os.replace(Path(td)/name,out/name)
        os.replace(bundle,out/'results.tgz')
    return True

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='litchi018');p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--wait',action='store_true')
    a=p.parse_args();assert re.fullmatch(r'[A-Za-z0-9_.@-]+',a.host) and not a.host.startswith('-')
    a.output.mkdir(parents=True,exist_ok=True)
    while True:
        try:
            if fetch(a.host,a.output) or not a.wait:return
        except (subprocess.SubprocessError,OSError) as ex:
            if not a.wait:raise
            print(time.ctime(),ex,flush=True)
        time.sleep(180)

if __name__=='__main__':main()
