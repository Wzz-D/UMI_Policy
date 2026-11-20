"""Read-only alignment checks in the time domain shared by the two master clocks."""
import bisect
import collections
import math

MS=1_000_000
POLICY=dict(peer_age_ms=20,peer_residual_ms=8,offset_band_ms=10,min_buckets=3,
            max_abs_ppm=250,paired_exposure_ms=20,min_paired_fraction=.80,grid_stereo_max_ms=50,min_recovery_ms=500)
def offset(t,tick,hz):
    return t-(tick*10**9//hz)

def gate_clock(clocks,cameras,meta,legacy,start,end):
    """Return inclusive accepted intervals, per-cause quarantines and transition evidence."""
    bounds=[]; bad=[]; events=[]
    times={k:[r[0] for r in vals] for k,vals in clocks.items()}
    vt={k:[r[0] for r in vals] for k,vals in cameras.items()}
    sum_video=collections.Counter((cid,side) for side,items in cameras.items() for t,(cid,n) in items)
    # Verify a consistent paired trigger train over each second. Individual missed
    # exposures are handled at the policy grid by age and stereo skew, not as clock resets.
    pairs=collections.defaultdict(list)
    for side,items in cameras.items():
        opposite=vt['right' if side=='left' else 'left']
        for t,(cid,n) in items:
            j=bisect.bisect_left(opposite,t)
            pairs[side,t//10**9].append(any(abs(x-t)<=20*MS for x in opposite[max(0,j-1):j+1]))
    paired={k:sum(v)/len(v) for k,v in pairs.items()}
    lines={}; ref_offsets=[]
    for cid,ret in meta.items():
        for side in clocks:
            s=ret['topics'].get('/'+side+'/sensors',{})
            fits=[round(x['offsetMs']*MS) for x in s.get('lines',[]) if x.get('buckets',0)>=3 and abs(x['ppm'])<=250]
            lines[cid,side]=fits
            if fits:ref_offsets.extend(fits)
    # Both boards use masterTimeTicks. Anchor to the first mutually supported epoch;
    # a simultaneous clock reset cannot authorize itself solely by monotonicity.
    anchor=None
    for cid in sorted(meta):
        for a in lines[cid,'left']:
            if any(abs(a-b)<=8*MS for b in lines[cid,'right']):
                anchor=a;break
        if anchor is not None:break
    for side,series in clocks.items():
        other='right' if side=='left' else 'left';peer=clocks[other]
        native_tainted=False;intervals=[];begin=None;prev=None;last_reason=None;bad_start=None
        for row in series:
            t,tick,hz,seq,uid,cid=row
            reason=None; event=None
            if prev:
                pt,pc,ph,ps,pu,_=prev
                if uid!=pu or hz!=ph:event='board_or_rate_change'
                elif tick==pc:event='duplicate_tick_same_seq' if seq==ps else 'repeated_tick_advancing_seq'
                elif tick<pc:event='backward_tick'
                elif seq<=ps:event='sequence_restart_or_duplicate'
                elif abs((t-pt)-(tick-pc)*10**9//hz)>20*MS:event='clock_step_or_drift'
                elif t-pt>50*MS:event='sensor_gap'
            off=offset(t,tick,hz)
            j=bisect.bisect_left(times[other],t)
            near=min(peer[max(0,j-1):j+1],key=lambda z:abs(z[0]-t),default=None)
            residual=None if not near else off-offset(*near[:3])
            ret=meta[cid]
            if not ret['retimed']:
                if not any(a<=t<=b for a,b in legacy):reason='native_clock_outside_verified_baseline'
                native_tainted=native_tainted or bool(event and event!='sensor_gap')
                if native_tainted:reason='native_reset_unverified'
            else:
                if anchor is None or abs(off-anchor)>10*MS:reason='master_epoch_offset'
                elif not any(abs(off-f)<=10*MS for f in lines[cid,side]):reason='weak_or_inconsistent_retime_fit'
                elif not near or abs(near[0]-t)>20*MS or abs(residual)>8*MS:reason='peer_clock_disagreement'
                else:
                    v=ret['topics'].get('/'+side+'/camera/video',{})
                    if not (0<v.get('latencyMs',0)<100 and v.get('framesOnOneTrigger')==0 and v.get('messages')==sum_video[cid,side]):
                        reason='camera_trigger_unverified'
                    elif paired.get((side,t//10**9),0)<.80:reason='persistent_camera_pair_skew'
            if event:
                events.append(dict(side=side,kind=event,before=prev,after=row,peer=near,peer_offset_residual_ns=residual,fit=ret['topics'].get('/'+side+'/sensors',{}).get('lines',[])))
                reason=reason or event
            if reason!=last_reason and last_reason:
                bad.append([bad_start,prev[0],side,last_reason])
            if reason and reason!=last_reason:bad_start=t
            if reason and begin is not None:
                intervals.append((begin,prev[0]));begin=None
            if reason is None and begin is None:begin=t
            prev=row;last_reason=reason
        if begin is not None:intervals.append((begin,prev[0]))
        if last_reason:bad.append([bad_start,prev[0],side,last_reason])
        validated=[]
        for a,b in intervals:
            # Require sustained evidence after an interruption before allowing observations.
            if b>=a+500*MS:validated.append((a+500*MS,b))
            bad.append([a,min(b,a+500*MS-1),side,'reacquire_evidence'])
        bounds.append(validated)
    both=sorted((max(a,c),min(b,d)) for a,b in bounds[0] for c,d in bounds[1] if max(a,c)<min(b,d))
    return both,bad,events,anchor
