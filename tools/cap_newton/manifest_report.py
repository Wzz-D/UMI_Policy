"""Publish exact train/validation/test anchors and coverage per direction and device."""
import collections,csv,gzip,json,sys
from pathlib import Path
def main(root):
    data=json.loads((root/'index.json').read_text());out=root/'manifests';out.mkdir(exist_ok=True)
    rows=[]
    for label,table in data['tables'].items():
        job,sp=label.split('/');phase,variant=job.split('-');by=collections.defaultdict(list)
        with gzip.open(out/(job+'-'+sp+'.csv.gz'),'wt',newline='') as f:
            w=csv.writer(f);w.writerow(['device','session','grid_index','phase'])
            for k,ids in sorted(table.items()):
                d,s=k.split('/');by[d].append(ids);w.writerows((d,s,i,phase) for i in sorted(ids))
        for d,ss in by.items():
            ticks=sum(len({j for i in ids for j in range(i,i+16)}) for ids in ss)
            rows.append(dict(task=phase,variant=variant,split=sp,device=d,sessions=len(ss),windows=sum(map(len,ss)),unique_minutes=round(ticks/600,5)))
    with (out/'coverage.csv').open('w',newline='') as f:w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main(Path(sys.argv[1]))
