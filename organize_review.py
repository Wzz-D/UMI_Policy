"""Create a non-destructive, English-named task collection from human review."""
import argparse,collections,csv,hashlib,json
from decimal import Decimal
from pathlib import Path

TASKS={'\u5f00\u74f6':'bottle_opening','\u6413\u7eb8':'paper_rubbing','\u6293\u53d6\u653e\u7f6e':'pick_and_place','\u62e7\u87ba\u4e1d':'screw_turning'}
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=True),encoding='utf8')
def union(xs):
    out=[]
    for a,b in sorted(xs):
        if b<=a:continue
        if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
        else:out.append([a,b])
    return out
def intersect(a,b):return union([(max(x,u),min(y,v)) for x,y in a for u,v in b if max(x,u)<min(y,v)])
def seconds(xs):return sum(b-a for a,b in union(xs))/1e9
def ns(v):return int(Decimal(str(v))*1_000_000_000)

def organize(review,audit,source,out,confirmed):
    if out.exists():raise FileExistsError('Use a new output directory; existing collections are preserved.')
    original=review.read_bytes();data=json.loads(original.decode('utf-8-sig'))
    timelines={s['id']:s for s in json.loads((audit/'session_timeline.json').read_text())}
    chunks={r['id']:r for r in json.loads((audit/'chunks.json').read_text())}
    candidates=json.loads((audit/'candidates.json').read_text());inventory=json.loads((audit/'inventory.json').read_text())
    unknown=set(data['tasks'])-set(TASKS)
    if unknown:raise ValueError('Unmapped task labels: '+repr(unknown))
    entries=[];seen=[]
    for label,records in data['tasks'].items():
        task=TASKS[label]
        for i,r in enumerate(records,1):
            sid=r['session'];s=timelines[sid];a,b=int(r['start_ns']),int(r['end_ns'])
            if not int(s['start_ns'])<=a<b<=int(s['end_ns']):raise ValueError('Invalid review bounds')
            expected={c['id'] for c in s['chunks'] if int(c['end_ns'])>=a and int(c['start_ns'])<=b}
            if set(r['source_chunks'])!=expected:raise ValueError('Incorrect source provenance: '+sid)
            if any(xsid==sid and max(a,x)<min(b,y) for xsid,x,y in seen):raise ValueError('Overlapping human selections')
            seen.append((sid,a,b))
            if not any(c['session']==sid for c in candidates):raise ValueError('Review includes session without motion candidates')
            if not (source/sid).is_dir():raise FileNotFoundError(source/sid)
            for cid in expected:
                if not (source/chunks[cid]['source']/'data.mcap').is_file():raise FileNotFoundError(cid)
            good={side:union([(max(a,ns(c['start_s'])),min(b,ns(c['end_s']))) for c in candidates if c['session']==sid and c['side']==side and c['status']=='needs_semantic_review' and max(a,ns(c['start_s']))<min(b,ns(c['end_s']))]) for side in ['left','right']}
            both=intersect(good['left'],good['right']);either=union(good['left']+good['right'])
            overlaps=[{'candidate_id':c['candidate_id'],'side':c['side'],'status':c['status'],'start_ns':str(max(a,ns(c['start_s']))),'end_ns':str(min(b,ns(c['end_s'])))} for c in candidates if c['session']==sid and max(a,ns(c['start_s']))<min(b,ns(c['end_s']))]
            entry={'record_id':f'{task}_{i:03d}','task':task,'session':sid,'start_ns':str(a),'end_ns':str(b),'duration_seconds':(b-a)/1e9,'source_chunks':sorted(expected),'source_session_path':str(source/sid),'original_export_success':r['success'],'success':'success' if confirmed else r['success'],'participation_confirmed':confirmed,'confirmation_source':'user_chat_2026-11-18' if confirmed else None,'source_export_side':r['side'],'policy_side_assignment':'not_assigned','split_proposal':r['split_proposal'],'human_accepted':True,'approved_for_training':False,'training_gate':'Select policy side and apply technical quality intervals before training. Human success confirmation does not repair tracking or timestamps.','quality_seconds':{'left':seconds(good['left']),'right':seconds(good['right']),'either_side_unique':seconds(either),'both_sides_simultaneous':seconds(both)},'quality_intervals_ns':{k:[[str(x),str(y)] for x,y in v] for k,v in {**good,'either_side_unique':either,'both_sides_simultaneous':both}.items()},'candidate_overlaps':overlaps,'source_sha256':{cid:chunks[cid]['source_sha256'] for cid in sorted(expected)}}
            entries.append(entry)
    out.mkdir(parents=True);(out/'provenance').mkdir();(out/'provenance/source_review.json').write_bytes(original)
    dump(out/'provenance/import.json',{'source_review_sha256':hashlib.sha256(original).hexdigest(),'review_revision':data['review_revision'],'organizer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'confirmation':{'all_selected_records_successful':confirmed,'participation_confirmed':confirmed,'source':'user_chat_2026-11-18'},'raw_data_policy':'No source files moved, rewritten, or removed. Per-record raw directories are symlinks.','candidate_time_precision':'Candidate timestamps inherited from audit float seconds; review bounds retain exact integer nanoseconds.'})
    totals=[]
    for task in TASKS.values():
        group=[e for e in entries if e['task']==task]
        for e in group:
            dest=out/'tasks'/task/'records'/e['record_id'];dest.mkdir(parents=True);dump(dest/'record.json',e);(dest/'raw').symlink_to(source/e['session'],target_is_directory=True)
        dump(out/'tasks'/task/'manifest.json',group)
        totals.append({'task':task,'selected_records':len(group),'sessions':len({e['session'] for e in group}),'selected_seconds':sum(e['duration_seconds'] for e in group),'source_chunks':len({c for e in group for c in e['source_chunks']}),**{'quality_'+key+'_seconds':sum(e['quality_seconds'][key] for e in group) for key in ['left','right','either_side_unique','both_sides_simultaneous']},'success_count':sum(e['success']=='success' for e in group)})
    selected={e['session'] for e in entries};motion={c['session'] for c in candidates}
    preserved=[{'session':sid,'source_path':str(source/sid),'status':'not_in_selected_export','has_motion_candidates':sid in motion,'preserved':True} for sid in timelines if sid not in selected]
    dump(out/'preserved_other_sessions.json',preserved);dump(out/'backup_inventory.json',[x for x in inventory if x['backup']]);dump(out/'summary.json',totals);dump(out/'selected_records.json',entries)
    with (out/'summary.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(totals[0]));w.writeheader();w.writerows(totals)
    (out/'README.md').write_text('# Human-reviewed task collection\n\nEnglish task folders contain manifests and raw-session symlinks. The original Chinese review is preserved verbatim under provenance only.\n\nA selected record is one user-labeled time range, not necessarily one task execution. This export selects full sessions. All records are successful and participation-confirmed per the user. The controlled side is not inferred from that confirmation.\n\nTechnical quality overlaps are stored separately, without trimming or discarding the human selection. Either-side duration is a union, not the sum of left and right. Both-side duration is their intersection. All other sessions and backups remain at their original paths. Non-exported records are not automatically classified as failures. Split proposals remain grouped by session and require task-balance review.\n',encoding='utf8')
    assert len(selected)+len(preserved)==len(timelines)
    links=list(out.glob('tasks/*/records/*/raw'));assert len(links)==len(entries) and all(p.resolve().is_dir() for p in links)
    dump(out/'validation.json',{'passed':True,'selected_records':len(entries),'selected_sessions':len(selected),'preserved_other_sessions':len(preserved),'preserved_unselected_motion_sessions':len(motion-selected),'preserved_no_motion_sessions':len(set(timelines)-motion),'backup_chunks_preserved':sum(x['backup'] for x in inventory),'raw_symlinks_verified':len(links),'source_main_mcap_count':len(list(source.glob('UMI*/*/*/data.mcap'))),'all_bounds_and_provenance_checked':True})
    print(json.dumps(totals))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--review',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--user-confirmed-success-and-participation',action='store_true');a=p.parse_args();organize(a.review,a.audit,a.source,a.output,a.user_confirmed_success_and_participation)
