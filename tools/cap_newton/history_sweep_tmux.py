"""Start or recover the isolated cap-opening sweep on the training host."""
import os
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    here=Path(__file__).resolve().parent
    root=here.parent
    session='wzz-cap-history-batch'
    def tmux(*args,**kwargs):
        return subprocess.run(['tmux',*args],**kwargs)
    existing=tmux('has-session','-t','='+session,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
    runner=shlex.join(['env','SIM_RESERVED_GPUS='+os.environ.get('SIM_RESERVED_GPUS','6,7'),
                       'SIM_BASELINES_COMPLETE='+os.environ.get('SIM_BASELINES_COMPLETE',''),
                       sys.executable,'-u',str(here/'history_sweep_dispatch.py')])
    runner+=' >> '+shlex.quote(str(root/'dispatch.log'))+' 2>&1'
    if existing:
        windows=tmux('list-windows','-t','='+session,'-F','#{window_name}',capture_output=True,text=True,check=True).stdout.splitlines()
        if 'train' not in windows:tmux('new-window','-d','-t',session,'-n','train',runner,check=True)
    else:
        tmux('new-session','-d','-s',session,'-n','train',runner,check=True)
        status=shlex.join([sys.executable,str(here/'history_sweep_status.py'),str(root)])
        tmux('new-window','-d','-t',session,'-n','progress','watch -n 10 '+shlex.quote(status),check=True)
    print(session)


if __name__=='__main__':main()
