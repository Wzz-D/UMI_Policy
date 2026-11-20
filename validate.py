"""Check derived audit invariants; accept human reviews only as pending annotations."""
import argparse,collections,json
from pathlib import Path
from audit import dump,group_split

def validate_review(record,timelines):
    required={'session','source_chunks','start_ns','end_ns','task','side','success','approved_for_training'}
    if not required<=record.keys():raise ValueError('missing review fields')
    if record['side'] not in ['unknown','left','right','both']:raise ValueError('invalid side')
    if record['success'] not in ['unknown','success','failure']:raise ValueError('invalid success state')
    if record['approved_for_training'] is not False:raise ValueError('audit importer cannot approve training data')
    if record['task'] is not None and not isinstance(record['task'],str):raise ValueError('task must be a string or null')
    if not all(isinstance(record[k],str) and record[k].isdigit() for k in ['start_ns','end_ns']):raise ValueError('times must be integer nanosecond strings')
    s=next((s for s in timelines if s['id']==record['session']),None)
    if s is None:raise ValueError('unknown session')
    start,end=int(record['start_ns']),int(record['end_ns'])
    if not int(s['start_ns'])<=start<end<=int(s['end_ns']):raise ValueError('invalid episode bounds')
    overlap=[r['id'] for r in s['chunks'] if int(r['end_ns'])>=start and int(r['start_ns'])<=end]
    if not overlap or set(record['source_chunks'])!=set(overlap):raise ValueError('source chunk provenance does not cover the review interval')
    return {**record,'split_proposal':group_split(record['session']),'status':'pending_semantic_and_action_review'}

def validate(out):
    read=lambda name:json.loads((out/name).read_text(encoding='utf-8'))
    rows=read('chunks.json');candidates=read('candidates.json');inventory=read('inventory.json');summary=read('summary.json');integrity=read('source-integrity.json');byid={r['id']:r for r in rows};errors=[]
    def check(ok,reason):
        if not ok:errors.append(reason)
    check(len(byid)==len(rows)==summary['source_files'],'duplicate/missing chunk results')
    check(sum(not i['backup'] for i in inventory)==len(rows),'inventory coverage mismatch')
    check(integrity['matched']==len(rows) and not integrity['mismatches'],'source hash mismatch')
    check(all(not r['errors'] for r in rows),'parse errors present (see chunks)')
    splits=collections.defaultdict(set)
    for i in inventory:splits[i['lineage_group']].add(i['split_proposal'])
    check(all(len(v)==1 for v in splits.values()),'lineage split leakage')
    for r in rows:
        for topic,v in r['videos'].items():
            check(v['ok'] and v.get('timing_verified'),r['id']+topic+' preview verification failed')
            ts=v.get('frame_source_ns',[])
            check(bool(ts) and all(a<b for a,b in zip(ts,ts[1:])),r['id']+topic+' invalid preview frame times')
            check(v.get('decoded_frames')==v['message_count'],r['id']+topic+' frame/message count mismatch')
    for c in candidates:
        check(c['approved'] is False,c['candidate_id']+' unexpected training approval')
        check(c['end_s']>c['start_s'],c['candidate_id']+' invalid bounds')
        check(all(i in byid and byid[i]['session']==c['session'] for i in c['source_chunks']),c['candidate_id']+' cross-session provenance')
        check(c['split_proposal']==group_split(c['session']),c['candidate_id']+' split mismatch')
        if c['status']=='needs_semantic_review':
            for cid in c['source_chunks']:
                r=byid[cid]
                for topic in ['/tracking/poses','/'+c['side']+'/sensors','/'+c['side']+'/camera/video']:
                    check(topic in r['topic_stats'] and not r['topic_stats'][topic]['nonincreasing'],cid+' invalid essential topic')
    result={'ok':not errors,'errors':errors,'chunks_checked':len(rows),'candidates_checked':len(candidates),'source_sha256_matched':integrity['matched'],'lineage_split_groups':len(splits),'training_episodes_approved':0,'checks':['complete main inventory','source hashes','video message/frame provenance','monotonic preview times','same-session candidate lineage','group split consistency','no implicit training approval','essential topic presence and monotonicity']}
    dump(out/'validation.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--review',type=Path);a=p.parse_args()
    if a.review:
        record=validate_review(json.loads(a.review.read_text(encoding='utf-8')),json.loads((a.output/'session_timeline.json').read_text()))
        name=record['session'].replace('/','__')+'_'+record['start_ns']+'_'+record['end_ns']+'.json';target=a.output/'pending_reviews'/name
        if target.exists():raise FileExistsError('existing review is preserved; resolve revisions explicitly')
        dump(target,record);print(target)
    else:
        result=validate(a.output);print(json.dumps(result));raise SystemExit(0 if result['ok'] else 1)
