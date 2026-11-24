"""Download a completed cap-open sweep, resume interrupted weights, and verify their SHA-256."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import shlex
import subprocess
import tarfile


def fetch(host, remote, dest, resume=False):
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = int(subprocess.check_output(ssh(host, 'stat -c %s -- '+shlex.quote(remote)), text=True))
    if not resume:
        dest.write_bytes(b'')
    fetch_range(host, remote, dest, 0, size)


def ssh(host, command):
    return ['ssh','-oBatchMode=yes','-oConnectTimeout=15','-oServerAliveInterval=15',
            '-oServerAliveCountMax=3',host,command]


def fetch_range(host, remote, part, start, length):
    done = part.stat().st_size if part.is_file() else 0
    if done>length:
        part.write_bytes(b'')
        done=0
    for attempt in range(6):
        if done==length:
            return
        command = f'dd if={shlex.quote(remote)} bs=1M iflag=skip_bytes,count_bytes skip={start+done} count={length-done} status=none'
        with part.open('ab') as f:
            try:
                subprocess.run(ssh(host,command),stdout=f,check=True,timeout=180)
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
                if attempt==5:
                    raise
        done=part.stat().st_size
    if done!=length:
        raise IOError(f'Incomplete transfer of {part}')


def fetch_weight(host,remote,dest,size,digest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    ranges=dest.parent/(dest.name+'.parts')
    ranges.mkdir(exist_ok=True)
    block=16*1024*1024
    starts=list(range(0,size,block))
    def copy_block(start):
        path=ranges/f'{start}.bin'
        fetch_range(host,remote,path,start,min(size-start,block))
        return path
    # Separate SSH connections allow a frozen transfer to resume without discarding another range.
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths=list(pool.map(copy_block,starts))
    staged=dest.with_suffix('.assembled')
    with staged.open('wb') as f:
        for p in paths:
            with p.open('rb') as src:
                shutil.copyfileobj(src,f,length=4*1024*1024)
    verified=staged.stat().st_size==size and sha256(staged)==digest
    if verified:
        staged.replace(dest)
    else:
        staged.unlink()
    for p in paths:
        p.unlink()
    ranges.rmdir()
    if not verified:
        raise ValueError(f'Server checksum mismatch for {dest.name}; retry starts with fresh ranges')


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def relative(name):
    parts = PurePosixPath(name)
    if parts.is_absolute() or '..' in parts.parts or ':' in name or '\\' in name:
        raise ValueError(f'Unexpected archive path {name}')
    return parts


def retrieve(host, remote, output, existing):
    remote = remote.rstrip('/')
    output.mkdir(exist_ok=True, parents=True)
    archive = output/'reports.tgz'
    temp = archive.with_suffix('.part')
    fetch(host, remote+'/reports.tgz', temp)
    with tarfile.open(temp, 'r:gz') as bundle:
        members = bundle.getmembers()
        for member in members:
            relative(member.name)
            if not member.isfile():
                raise ValueError(f'Expected regular file {member.name}')
        if not {'REPORT.md', 'weights.json', 'decision.json'}.issubset({m.name for m in members}):
            raise ValueError('The report archive is incomplete')
        for m in members:
            dest = output/relative(m.name)
            dest.parent.mkdir(exist_ok=True, parents=True)
            staged = dest.with_name(dest.name+'.part')
            with bundle.extractfile(m) as data, staged.open('wb') as f:
                shutil.copyfileobj(data, f)
            staged.replace(dest)
    temp.replace(archive)
    release = json.loads((output/'weights.json').read_text(encoding='utf8'))
    visited = set()
    for label in ('confirmed', 'fixed40k'):
        desc = release[label]
        name = relative(desc['file'])
        if name.parts[0] != 'weights' or len(name.parts) != 2:
            raise ValueError(f'Unexpected weight path {name}')
        if name in visited:
            continue
        dest = output/name
        dest.parent.mkdir(exist_ok=True, parents=True)
        if dest.is_file() and dest.stat().st_size == desc['bytes'] and sha256(dest) == desc['sha256']:
            visited.add(name)
            continue
        reuse = next((p for p in existing if p.is_file() and p.stat().st_size == desc['bytes']
                      and sha256(p) == desc['sha256']), None)
        if reuse:
            staged = dest.with_suffix('.from-local')
            if staged.exists():staged.unlink()
            try:
                os.link(reuse, staged)
            except OSError:
                shutil.copyfile(reuse, staged)
            staged.replace(dest)
        else:
            fetch_weight(host,remote+'/delivery/'+name.as_posix(),dest,desc['bytes'],desc['sha256'])
        print(f'{label} verified {name}', flush=True)
        visited.add(name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('host')
    parser.add_argument('remote')
    parser.add_argument('output', type=Path)
    parser.add_argument('--existing', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    retrieve(args.host, args.remote, args.output.resolve(), args.existing)
