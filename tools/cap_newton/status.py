"""Print a compact tmux status page using durable on-disk milestones."""
from pathlib import Path
import json,sys
from score import score as hold_relative_score
from datetime import datetime
p=Path(sys.argv[1]);print(datetime.now().astimezone().isoformat(timespec='seconds'))
ready=len(list((p/'rgb').glob('*.zip')));print('RGB sessions',ready,'/ 685')
for job in ('open-core','open-expanded','close-core','close-expanded'):
    d=p/job;st=json.loads((d/'status.json').read_text()) if (d/'status.json').exists() else {'stage':'queued'}
    step=max([0]+[int(z.stem.split('-')[1]) for z in d.glob('step-*.pt')]);score=None
    if (d/'train.log').exists():
        with (d/'train.log').open('rb') as f:
            f.seek(max(0,f.seek(0,2)-16384))
            for line in f:
                if line.startswith(b'{"step":'):
                    try:step=max(step,json.loads(line)['step'])
                    except ValueError:pass
    for z in sorted(d.glob('val-*/evaluate.json'),key=lambda z:int(z.parent.name[4:])):
        v=json.loads(z.read_text())
        score=hold_relative_score(v)
    print(job.ljust(15),st['stage'].ljust(16),'step',step,'val',round(score,4) if score is not None else '-',st.get('gpu',''))
    if st['stage']=='failed' and (d/'last_error.txt').exists():print('   ',(d/'last_error.txt').read_text()[-180:])
