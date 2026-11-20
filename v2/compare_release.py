"""Compare exact 100 ms coverage cells touched by complete DP windows."""
import argparse,bisect,collections,hashlib
from pathlib import Path
from bimanual import load,save,STEP,ROOT,AUDIT
def cells(d,spans=None):
    coverage=set();f=d['frames']
    for i,e in d['windows']:
        if spans is None:
            if e<0:continue
        elif not any(a<=f[i-1]['t'] and f[i+16]['t']<b for a,b in spans):continue
        coverage.update(range(f[i-1]['t'],f[i+16]['t'],STEP))
    return coverage
def blocks(times):
    b=[]
    for t in sorted(times):
        if b and b[-1][1]==t:b[-1][1]+=STEP
        else:b.append([t,t+STEP])
    return b
def compare(root,out):
    out.mkdir(exist_ok=True)
    oldroot=ROOT.parent/'review_r55_bimanual_v1/data'
    first=Path('/root/Wzz/data_audit/r55_bimanual_development')
    totals=collections.defaultdict(collections.Counter);ledger=[];samples={};changes=[]; priority=[];vis=[]
    candidates=collections.defaultdict(list)
    for c in load(AUDIT/'candidates.json'):candidates[c['session']].append(c)
    sel={r['record_id']:r for r in load(ROOT/'selected_records.json')}
    chunks={c['id']:c for c in load(AUDIT/'chunks.json')}
    for r in load(root/'index.json'):
        k=r['record'];d=load(root/(k+'.json'));old=load(oldroot/(k+'.json'));pre=load(first/(k+'.json'))
        source=sel[k];span=d['episodes'];oldcells=cells(old);new=cells(d); potential=cells(pre,span)
        allpre=cells(pre,[(int(source['start_ns']),int(source['end_ns'])+1)])
        q=d['alignment']['quarantine'];cb=d['barriers'];starts=[x[0] for x in cb]
        ids=source['source_chunks'];classtimes=collections.defaultdict(set)
        def evidence(lo,hi):
            prior={side:sorted({c['status'] for c in candidates[d['session']] if c['side']==side and c['start_s']*1e9<hi and c['end_s']*1e9>=lo}) for side in ('left','right')}
            return dict(previous_side_flags=prior,chunks=[c for c in ids if chunks[c]['start_ns']<hi and chunks[c]['end_ns']>=lo],
                        alignment_flags=sorted({s+'_'+reason for a,b,s,reason in q if a<hi+17*STEP and b>=lo-17*STEP}),
                        boundary_flags=sorted({why for _,why0 in cb[bisect.bisect_left(starts,lo-17*STEP):bisect.bisect_right(starts,hi+17*STEP)] for why in why0}))
        categories={'retained':oldcells&new,'recovered':new-oldcells,'removed_from_v1':oldcells-new,
                    'pending':potential-new-oldcells,'semantic_exclusion':allpre-potential-new-oldcells}
        for name,ts in categories.items():
            for lo,hi in blocks(ts):
                flags=evidence(lo,hi);changes.append(dict(record=k,task=d['task'],status=name,start_ns=str(lo),end_ns=str(hi),**flags))
        assert not oldcells or old['split']==d['split']
        row=dict(record=k,session=d['session'],old_task=old['task'],task=d['task'],split=d['split'],windows=r['approved_windows'],
                 old_s=len(oldcells)/10,new_s=len(new)/10,**{z+'_s':len(x)/10 for z,x in categories.items()})
        ledger.append(row);g=totals[d['task']]
        for name in ['old_s','new_s','recovered_s','removed_from_v1_s','pending_s','semantic_exclusion_s']:g[name]+=row[name]
        if new:g[d['split']+'_sessions']+=1;g[d['split']+'_windows']+=r['approved_windows']
        if new and not oldcells:g['new_sessions']+=1
        if oldcells:g['v1_sessions']+=1
        sigs={};old_quality=source['quality_intervals_ns']['both_sides_simultaneous']
        for lo,hi in blocks(categories['recovered']):
            fl=evidence(lo,hi)['previous_side_flags']
            sigs[(lo,hi)]={s for vs in fl.values() for s in vs if s!='needs_semantic_review'} or {'whole_record_reclassified' if k=='pick_and_place_016' else 'local_interval_or_horizon_recovered'}
        for i,e in d['windows']:
            if e<0:continue
            f=d['frames'];t=f[i]['t'];classes=set()
            if d['task'] not in samples:classes.add(d['task'])
            if k=='pick_and_place_016':classes.add('human_task_correction')
            if any(lo<=t<hi for lo,hi in sigs):
                for (lo,hi),labels in sigs.items():
                    if lo<=t<hi:classes.update(labels)
            for c in classes:
                if c not in samples:samples[c]=[k,i,t]
        for ev in d['alignment']['events']:
            if ev['kind'] in ('backward_tick','repeated_tick_advancing_seq','duplicate_tick_same_seq','clock_step_or_drift'):
                t=ev['after'][0]; next_good=next((a for a,b in d['alignment']['accepted'] if a>t),None)
                item=dict(record=k,session=d['session'],resume_alignment_ns=next_good,**ev);vis.append(item)
                if k=='screw_turning_001':priority.append(item)
        if r['approved_windows']:
            for name,pred in [('tracking_reacquired',lambda s:'invalid_pose' in s),('storage_seam',lambda s:False)]:
                t=next((t for t,why in cb if any(pred(s) for s in why)),None) if name!='storage_seam' else chunks[ids[len(ids)//2]]['start_ns']
                if t is not None:vis.append(dict(record=k,session=d['session'],kind=name,after=[t]))
    save(out/'summary.json',totals);save(out/'sessions.json',ledger);save(out/'interval_changes.json',changes)
    save(out/'samples.json',samples);save(out/'clock_events_priority.json',priority);save(out/'visual_points.json',vis)
if __name__=='__main__':
    import sys;compare(Path(sys.argv[1]),Path(sys.argv[2]))
