"""Resume checkpoint delivery in bounded chunks when long SSH streams stall."""
import argparse,concurrent.futures,hashlib,json,shlex,subprocess,tempfile,time
from pathlib import Path
def main(host,remote,out):
    receipt=json.loads((out/'checksums.json').read_bytes())
    chunk_size=8*1024*1024
    for name,meta in sorted(receipt.items()):
        assert Path(name).name==name
        dest=out/name
        if dest.is_file():
            with dest.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()==meta['sha256']:continue
        total=meta['bytes'];parts=out/(name+'.chunks');parts.mkdir(exist_ok=True)
        def transfer(i):
            p=parts/f'{i:04d}';start=i*chunk_size;length=min(chunk_size,total-start)
            if p.exists() and p.stat().st_size==length:return
            cmd=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=8','-o','ServerAliveCountMax=2',host,
                'dd if='+shlex.quote(remote+'/'+name)+f' bs=1M iflag=skip_bytes,count_bytes skip={start} count={length} status=none']
            for attempt in range(10):
                tmp=p.with_suffix('.partial')
                try:
                    with tmp.open('wb') as f:
                        proc=subprocess.run(cmd,stdout=f,stderr=subprocess.PIPE,timeout=100)
                    if proc.returncode==0 and tmp.stat().st_size==length:tmp.replace(p);return
                except subprocess.TimeoutExpired:pass
                time.sleep(min(2+attempt,10))
            raise RuntimeError(f'{name}: chunk {i} could not be fetched')
        n=(total+chunk_size-1)//chunk_size
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for i,_ in enumerate(pool.map(transfer,range(n)),1):
                if i%10==0:print(name,i,n,flush=True)
        h=hashlib.sha256();tmp=out/(name+'.assembling')
        with tmp.open('wb') as f:
            for i in range(n):
                blob=(parts/f'{i:04d}').read_bytes();h.update(blob);f.write(blob)
        if tmp.stat().st_size!=total or h.hexdigest()!=meta['sha256']:raise ValueError('Checkpoint checksum mismatch')
        tmp.replace(dest)
        for i in range(n):(parts/f'{i:04d}').unlink()
        parts.rmdir()
        print('Verified',name,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('host');p.add_argument('remote');p.add_argument('out',type=Path);a=p.parse_args();main(a.host,a.remote,a.out)
