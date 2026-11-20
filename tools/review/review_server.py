"""Persistent local human review service. Raw recordings are never written."""
import argparse,csv,functools,hashlib,http.server,io,json,threading,datetime,os
from pathlib import Path
from serve import Handler as MediaHandler

class Store:
    def __init__(self,root):
        self.root=Path(root);self.lock=threading.Lock();self.path=self.root/'human_reviews.json'
        self.sessions={s['id']:s for s in json.loads((self.root/'session_timeline.json').read_text())}
    def read(self):return json.loads(self.path.read_text(encoding='utf8')) if self.path.exists() else {'revision':0,'records':{}}
    def save(self,record,revision):
        sid=record.get('session');s=self.sessions.get(sid)
        if not s:raise ValueError('unknown session')
        if record.get('decision') not in ['usable','unusable','pending','partial']:raise ValueError('invalid decision')
        if record.get('side') not in ['unknown','left','right','both']:raise ValueError('invalid side')
        if record.get('success') not in ['unknown','success','failure']:raise ValueError('invalid success')
        spans=record.get('spans',[])
        if not isinstance(spans,list) or len(spans)>200:raise ValueError('invalid ranges')
        if record['decision']=='partial' and not spans:raise ValueError('部分可用必须添加可用范围')
        if record['decision'] in ['usable','partial'] and not str(record.get('task','')).strip() and not all(str(x.get('task','')).strip() for x in spans):raise ValueError('请填写任务')
        if record['decision']=='usable' and not str(record.get('task','')).strip():raise ValueError('整段可用请填写任务')
        if record['decision']=='usable' and spans:raise ValueError('已有局部范围，请使用部分可用，或先移除范围')
        for x in spans:
            if not isinstance(x.get('task'),str) or not x['task'].strip() or x.get('side') not in ['unknown','left','right','both'] or x.get('success') not in ['unknown','success','failure']:raise ValueError('范围需要任务、参与侧和结果')
            if not all(isinstance(x.get(k),str) and x[k].isdigit() for k in ['start_ns','end_ns']):raise ValueError('invalid range timestamps')
            if not int(s['start_ns'])<=int(x['start_ns'])<int(x['end_ns'])<=int(s['end_ns']):raise ValueError('范围超出session')
        ordered=sorted(spans,key=lambda x:int(x['start_ns']))
        if any(int(a['end_ns'])>int(b['start_ns']) for a,b in zip(ordered,ordered[1:])):raise ValueError('可用范围不能重叠')
        clean={k:record.get(k) for k in ['session','decision','task','side','success','reason','notes','spans']}
        clean['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat();clean['approved_for_training']=False
        with self.lock:
            state=self.read()
            if revision!=state['revision']:raise RuntimeError('另一页面已更新，请刷新后重试；当前输入尚未保存')
            state['revision']+=1;state['records'][sid]=clean
            history=self.root/'review_history';history.mkdir(exist_ok=True)
            payload=json.dumps(state,ensure_ascii=False,indent=2)
            (history/f"revision_{state['revision']:06d}.json").write_text(payload,encoding='utf8')
            tmp=self.path.with_suffix('.tmp');tmp.write_text(payload,encoding='utf8');os.replace(tmp,self.path)
            return state

class Handler(MediaHandler):
    def reply(self,status,obj):
        data=json.dumps(obj,ensure_ascii=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
    def do_GET(self):
        if self.path=='/api/reviews':return self.reply(200,self.server.store.read())
        return super().do_GET()
    def do_POST(self):
        if self.path!='/api/reviews':return self.reply(404,{'error':'not found'})
        origin=self.headers.get('Origin');host=self.headers.get('Host')
        if host not in [f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'] or (origin and origin!='http://'+host):return self.reply(403,{'error':'same-origin requests only'})
        if self.headers.get('Content-Type')!='application/json':return self.reply(415,{'error':'JSON required'})
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<200000:raise ValueError('invalid body size')
            body=json.loads(self.rfile.read(n));state=self.server.store.save(body['record'],body['revision']);return self.reply(200,state)
        except RuntimeError as e:return self.reply(409,{'error':str(e)})
        except (ValueError,KeyError,TypeError) as e:return self.reply(400,{'error':str(e)})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,default=Path(__file__).resolve().parents[2]/'reports/v1');p.add_argument('--port',type=int,default=8768);a=p.parse_args()
    server=http.server.ThreadingHTTPServer(('127.0.0.1',a.port),functools.partial(Handler,directory=str(a.directory.resolve())));server.store=Store(a.directory)
    print(f'http://127.0.0.1:{a.port}/dashboard.html',flush=True);server.serve_forever()
