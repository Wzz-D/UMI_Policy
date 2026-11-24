"""Use spare devices to validate saved EMA milestones while their trainers continue."""
import json
import subprocess
import time

from stability_dispatch import ROOT, MOUNT, TOOLS, gpu_rows, python_command
from stability_spec import FULL, PROBE


def main():
    active={}
    while True:
        for folder,(child,log,uid) in list(active.items()):
            if child.poll() is not None:
                log.close()
                if child.returncode:
                    raise RuntimeError(f'Validation helper failed for {folder}')
                del active[folder]
        stage=json.loads((ROOT/'state.json').read_text())
        if stage['status']=='complete':
            marker=ROOT/'targets/state.json'
            target=json.loads(marker.read_text()) if marker.exists() else {}
            if target.get('status') in ('complete','insufficient_stability') and not active:
                return
        queued=any(not (ROOT/j/'train.log').exists() and not (ROOT/j/'complete').exists()
                   for j in stage.get('jobs',[]))
        if not queued:
            used={v[2] for v in active.values()} | set(stage.get('active',{}).values())
            free=[u for _,u in gpu_rows() if u not in used]
            paths=[*ROOT.glob('*-??/train.log'),*(ROOT/'targets').glob('*-??/train.log')]
            for tr in paths:
                folder=tr.parent; job=str(folder.relative_to(ROOT));inside=MOUNT+'/'+job
                if not free or len(active)>=2:break
                if folder in active or (folder/'step-12000.pt').exists():continue
                steps=FULL if folder.parent==ROOT/'targets' else PROBE
                pending=[s for s in steps if (folder/f'step-{s}.pt').exists() and
                         (not (folder/f'probe-{s}.json').exists() or
                          s in FULL and not (folder/f'full-{s}.json').exists())]
                if not pending:continue
                uid=free.pop(0);log=(folder/'concurrent-validation.log').open('a')
                cmd=python_command(uid)+[TOOLS+'/stability_eval.py',inside,'--out',inside,
                                        '--manifest',MOUNT+'/manifest.json','--steps',*map(str,pending)]
                active[folder]=(subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT),log,uid)
        time.sleep(12)


if __name__=='__main__':
    main()

