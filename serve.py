"""Loopback-only report server with byte-range support for seekable MP4 previews."""
import argparse,functools,http.server,re
from pathlib import Path

class Handler(http.server.SimpleHTTPRequestHandler):
    def send_head(self):
        path=Path(self.translate_path(self.path));header=self.headers.get('Range')
        self.remaining=None
        if not header or not path.is_file():return super().send_head()
        size=path.stat().st_size;m=re.fullmatch(r'bytes=(\d*)-(\d*)',header)
        if not m or not any(m.groups()):self.send_error(416);return None
        if m[1]:start=int(m[1]);end=min(int(m[2]),size-1) if m[2] else size-1
        else:start=max(0,size-int(m[2]));end=size-1
        if start>=size or start>end:self.send_error(416);return None
        f=path.open('rb');f.seek(start);self.send_response(206);self.send_header('Content-Type',self.guess_type(str(path)));self.send_header('Accept-Ranges','bytes');self.send_header('Content-Range',f'bytes {start}-{end}/{size}');self.send_header('Content-Length',str(end-start+1));self.end_headers();self.remaining=end-start+1;return f
    def copyfile(self,source,outputfile):
        if self.remaining is None:return super().copyfile(source,outputfile)
        while self.remaining:
            b=source.read(min(65536,self.remaining))
            if not b:break
            outputfile.write(b);self.remaining-=len(b)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,default=Path('reports'));p.add_argument('--port',type=int,default=8767);a=p.parse_args()
    with http.server.ThreadingHTTPServer(('127.0.0.1',a.port),functools.partial(Handler,directory=str(a.directory.resolve()))) as server:
        print(f'http://127.0.0.1:{a.port}/v1/index.html',flush=True);server.serve_forever()
