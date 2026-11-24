"""Fetch the atomic final report and resume interrupted checkpoint transfers."""
import argparse,hashlib,json,os,subprocess,tarfile,time
from pathlib import Path
def main(host,remote,out):
    out.mkdir(parents=True,exist_ok=True)
    options=['-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=20']
    archive=out/'final_metrics.tgz'
    while True:
        exists=subprocess.run(['ssh',*options,host,'test -s '+remote+'/final_metrics.tgz'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        if exists.returncode==0:
            tmp=archive.with_suffix('.part')
            cp=subprocess.run(['scp',*options,host+':'+remote+'/final_metrics.tgz',str(tmp)])
            if cp.returncode==0:
                tmp.replace(archive);break
        time.sleep(45)
    with tarfile.open(archive) as tf:
        for m in tf:
            target=out/m.name
            if not m.isfile() or not target.resolve().is_relative_to(out.resolve()):raise ValueError(m.name)
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(tf.extractfile(m).read())
    print('Final validation and test reports downloaded',flush=True)
    rec=json.loads((out/'champions/checksums.json').read_bytes())
    for name,v in rec.items():
        if Path(name).name!=name:raise ValueError(name)
        dest=out/'champions'/name
        part=dest.with_suffix('.part');source=remote+'/champions/'+name
        for attempt in range(25):
            if dest.exists() and dest.stat().st_size==v['bytes'] and hashlib.sha256(dest.read_bytes()).hexdigest()==v['sha256']:break
            command='reget' if part.exists() else 'get'
            cp=subprocess.run(['sftp',*options,'-b','-',host],cwd=part.parent,input=f'{command} "{source}" "{part.name}"\n',text=True)
            if cp.returncode==0 and part.stat().st_size==v['bytes']:
                with part.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
                if digest!=v['sha256']:raise ValueError('Checkpoint digest mismatch: '+name)
                part.replace(dest);print('Verified',name,flush=True);break
            time.sleep(15)
        else:raise RuntimeError('Checkpoint transfer incomplete: '+name)
    print('Local delivery complete',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('host');p.add_argument('remote');p.add_argument('out',type=Path);a=p.parse_args();main(a.host,a.remote,a.out)
