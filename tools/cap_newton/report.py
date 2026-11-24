"""Write validation selection, test errors and training curves after all four runs finish."""
import csv,hashlib,json,os,subprocess,sys,tarfile
from pathlib import Path
JOBS=['open-core','open-expanded','close-core','close-expanded']
def report(root):
    from plot_curves import plot
    plot(root)
    rows=[];choices={};curves=[]
    for j in JOBS:
        folder=root/j;sel=json.loads((folder/'selection.json').read_text())
        val=sorted((int(k),v) for k,v in sel['scores'].items())
        for s,v in val:curves.append(dict(job=j,step=s,validation_score=v))
        d=json.loads((folder/'test/evaluate.json').read_text())
        for horizon,doc in [('mean_16',d),*d['horizons'].items()]:
            for side in ('left','right'):
                for m,x in doc['ema'][side].items():rows.append(dict(job=j,step=sel['step'],windows=d['windows'],horizon=horizon,hand=side,metric=m,ema=x,hold=doc['hold'][side][m]))
        phase=j.split('-')[0];score=min(sel['scores'].values())
        if phase not in choices or score<choices[phase][0]:choices[phase]=(score,j,sel['step'])
    for name,rr in [('test_errors.csv',rows),('validation_scores.csv',curves)]:
        with (root/name).open('w',newline='') as f:w=csv.DictWriter(f,rr[0]);w.writeheader();w.writerows(rr)
    frozen=json.loads((root/'frozen_winners.json').read_text())
    assert all((v['score'],v['job'],v['step'])==choices[p] for p,v in frozen.items())
    lines=['# Bottle-cap Newton policies','','Selection uses core validation scores. Errors compare paired predictions on held-out successful demonstrations.','']
    champions=root/'champions';champions.mkdir(exist_ok=True);receipts={}
    for p,(_,j,step) in choices.items():
        src=root/j/f'step-{step}.pt'
        dest=champions/f'cap_{p}_newton_{j.split("-")[1]}_ema_{step}_seed42.pt'
        if not dest.exists() or not os.path.samefile(src,dest):
            temp=dest.with_suffix('.part');temp.unlink(missing_ok=True);os.link(src,temp);os.replace(temp,dest)
        with dest.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        receipts[dest.name]={'bytes':dest.stat().st_size,'sha256':digest}
        lines.append(f'- {p}: [{j} at step {step}](champions/{dest.name})')
    for p in choices:
        lines+=['',f'## {p.capitalize()} test set','','| Average over hands and 16 steps | Core | Expanded | Hold |','|---|---:|---:|---:|']
        for m in ('position_mm','rotation_deg','q0_mae_deg','q1_mae_deg','force0_mae_N','force1_mae_N'):
            errors=[]
            for v in ('core','expanded'):
                rr=[r for r in rows if r['job']==p+'-'+v and r['horizon']=='mean_16' and r['metric']==m]
                errors.append(sum(r['ema'] for r in rr)/2)
            hold=sum(r['hold'] for r in rr)/2
            lines.append(f'| {m} | {errors[0]:.4f} | {errors[1]:.4f} | {hold:.4f} |')
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n');(root/'winners.json').write_text(json.dumps(choices,indent=2))
    (champions/'checksums.json').write_text(json.dumps(receipts,indent=2))
    files=[root/n for n in ('REPORT.md','winners.json','frozen_winners.json','training_curves.png','test_errors.csv','validation_scores.csv','champions/checksums.json')]
    for job in JOBS:
        f=root/job
        files.extend(f/n for n in ('selection.json','test/evaluate.json','test/predict.json','smoke/input_acceptance.json','train.log'))
        files.extend(sorted(f.glob('val-*/evaluate.json')))
    tmp=root/'final_metrics.part'
    with tarfile.open(tmp,'w:gz') as tf:
        for f in files:tf.add(f,arcname=f.relative_to(root).as_posix(),recursive=False)
    tmp.replace(root/'final_metrics.tgz')
if __name__=='__main__':
    if sys.argv[1]=='/runs':report(Path('/runs'))
    else:subprocess.run(['docker','exec','wzz-cap-newton-train','python','report.py','/runs'],check=True)
