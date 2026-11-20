import json,pathlib,hashlib,collections,concurrent.futures,re,time
from mcap.reader import NonSeekingReader
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('raw',type=pathlib.Path,help='Root of the source recordings')
raw=parser.parse_args().raw
root=pathlib.Path(__file__).resolve().parents[2];out=root/'reports/v1/bottle_recheck';reviews=json.loads((out/'additional_candidates.json').read_text());audits={r['id']:r for r in json.loads((root/'reports/v1/chunks.json').read_text())};schemas={}
def check(cid):
 r=audits[cid];p=raw/r['source']/'data.mcap';h=hashlib.sha256();topics=collections.Counter();keys=collections.defaultdict(set);found=[];schema={};opaque=collections.Counter()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 def walk(x,path=''):
  if isinstance(x,dict):
   for k,v in x.items():
    yield path+'/'+k
    yield from walk(v,path+'/'+k)
  elif isinstance(x,list):
   for v in x[:2]:yield from walk(v,path+'[]')
 with p.open('rb') as f:
  for s,c,m in NonSeekingReader(f,validate_crcs=True).iter_messages(log_time_order=False):
   topics[c.topic]+=1
   if s:schema[s.name]={'encoding':s.encoding,'data_hex':s.data.hex()}
   if c.message_encoding=='json':
    d=json.loads(m.data);ks=set(walk(d));keys[c.topic].update(ks)
   elif c.topic.endswith('/frames'):opaque[len(m.data)]+=1
 for topic,ks in keys.items():
  for k in ks:
   if re.search(r'pose|position|rotation|quaternion|tracking|locked|transform',k,re.I):found.append([topic,k])
 return {'id':cid,'size':p.stat().st_size,'sha256':h.hexdigest(),'matches_server_audit':h.hexdigest()==r['source_sha256'] and p.stat().st_size==r['source_bytes'],'topics':dict(topics),'json_key_paths':{k:sorted(v) for k,v in keys.items()},'pose_like_keys':found,'schemas':schema,'raw_frame_message_lengths':dict(opaque),'parse_crc_check':'passed'}
if __name__=='__main__':
 ids=[c for r in reviews for c in r['source_chunks']];rows=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for r in pool.map(check,ids):
   rows.append(r)
   if len(rows)%20==0:print('checked',len(rows),flush=True)
 (out/'usb_deep_check.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
 print(json.dumps({'files':len(rows),'hash_mismatches':[r['id'] for r in rows if not r['matches_server_audit']],'topics':sorted({t for r in rows for t in r['topics']}),'pose_like_keys':sorted({tuple(k) for r in rows for k in r['pose_like_keys']}),'schemas':sorted({k for r in rows for k in r['schemas']})}),flush=True)
