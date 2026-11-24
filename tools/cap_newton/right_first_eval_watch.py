"""Host-side paired-evaluation watcher for the bounded right-first experiment."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time


def main(root):
    root=root.resolve()
    inside='/runs/'+root.name
    tools=root/'tools'
    def docker(name,*args):
        subprocess.run(['docker','exec','-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=2',
                        'wzz-cap-newton-train','python','-u',inside+'/tools/'+name,*args],check=True)
    def wait(paths):
        while not all(p.is_file() for p in paths):
            time.sleep(20)
    def evaluate(mode):docker('right_first_eval.py',mode,inside)
    evaluate('baseline')
    wait([root/f'{k}42'/f'eval-{n}.npz' for k in ('A','B') for n in (5000,10000,20000)])
    if not (root/'frozen.json').is_file():evaluate('freeze')
    v=json.loads((root/'frozen.json').read_bytes())
    if v['candidate']:
        k,t=v['candidate'],v['step']
        wait([root/f'{k}73'/f'eval-{t}.npz'])
        if not (root/'confirmed.json').is_file():evaluate('confirm')
        if json.loads((root/'confirmed.json').read_bytes())['test']:
            subprocess.run([sys.executable,str(tools/'right_first_eval_native.py'),str(root),
                '/mnt/local_data/Wzz/data/bottle_caps_20261121/audit','test'],check=True)
            docker('right_first_eval_data.py',inside,'test')
            wait([root/'test'/f'{k}42-{t}.npz',root/'test/H42-20000.npz'])
            evaluate('test')
    docker('right_first_eval_report.py',inside)
    tmp=root/'eval-delivery.tgz.tmp'
    with tarfile.open(tmp,'w:gz') as archive:
        for p in sorted((root/'report').glob('*')):
            if p.is_file():archive.add(p,p.name)
        for pat in ('*-audit.json','*-active.csv','*-mask.json','frozen.json','confirmed.json','*-ranking.json'):
            for p in sorted(root.glob(pat)):archive.add(p,p.name)
    os.replace(tmp,root/'eval-delivery.tgz')
    print('Evaluation delivery complete',flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))
