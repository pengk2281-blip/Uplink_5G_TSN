"""Audit the existing H10/C10 first-divergence events with no policy fitting."""
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
import json

from tools.check_kj1_window_budget import OUT, base, dyn


class Observed(dyn.Public):
    def __init__(self, *args):
        super().__init__(*args)
        self.records = []

    def observe(self, tick, records):
        self.records.extend(records)
        super().observe(tick, records)


class Episode(dyn.Episode):
    state_type = Observed


def public(s, steps, b):
    cutoff = b*base.AIR.CYCLE
    assert all(t < cutoff for t,_ in s.records)
    info = {}
    for u in base.AIR.EVENT_UES:
        sr, crc = [], []
        for t,(kind,data) in s.records:
            if kind=='radio':
                if data[0]==u:
                    crc.append([t//1000,data[1]//1000,data[2]])
            else:
                sample,positive,suppressed=data
                sr.append([sample//1000,'suppressed' if u in suppressed else
                           'positive' if u in positive else 'silent'])
        grants=[[i,g] for i,row in enumerate(steps[:b]) for g in row['grants'] if g[0]==u]
        req=s.pending.get(u)
        info[u]=dict(sr=sr,crc=crc,grants=grants,last_rx=s.last_rx.get(u),
                     pending=vars(req) if req else None,
                     prior_birth_bounds=s.last_birth_bound.get(u),silent_at=s.silent_at.get(u),
                     in_flight=u in s.committed, retry=u in s.retry_requests)
    return dict(digest=s.history_digest.hex(),ue=info,
                state_history=sorted((u,i,ok) for (u,i),ok in s.state_history.items()),
                pending=sorted(s.pending),inflight=sorted(s.committed),retry=sorted(s.retry_requests))


def snapshots(steps, b, seed, lag):
    states,events=base.make_traffic('control',seed)
    ep=Episode(dyn.Profile.create('control',7,fixed=False),sorted(states+events),None,
               base.h.cross.Clock('freeze_500',notify_us=lag,freeze_us=500),
               base.h.Radio(seed+100000,Fraction(7382,82608),Fraction(1,7380)))
    out=[]
    for index in range(b+2):
        tick=base.AIR.CONTROL+index*base.AIR.CYCLE
        ep.runtime.advance(tick)
        ep.public.observe(tick,ep.port.drain())
        if index>=b:
            out.append(public(ep.public,steps,index))
        for gdata in steps[index]['grants']:
            u,slot,rb,width,ndi,pid,retry=gdata
            g=next(g for g in ep.public.legal_actions() if
                   (g.ue,g.slot,g.rb,g.width,g.ndi,g.pid,g.retry)==tuple(gdata))
            ep.port.submit(g)
            ep.public.commit(g)
    return out


def path(arm,u,seq,lag):
    attempts,journal,_=arm
    m=journal[u,seq]
    rows=[r for r in attempts if r[1]==u and r[6]==seq]
    assert len(rows)==1 and rows[0][5]==1
    slot,_,retry,_,_,_,_,ok=rows[0]
    assert not retry
    rank=sum(r[0]==slot and r[1]<u and r[7] for r in attempts)
    hypothetical=base.destination(slot,rank)
    assert m[4]==(hypothetical if ok else None)
    assert m[5]==(ok and hypothetical<=m[3]*1000)
    # A failure notice must arrive strictly before the grant cutoff.
    notify_us=slot//2*5000+4500+slot%2*500+lag
    earliest_retry=base.destination(2*(notify_us//5000+1),0)
    return dict(slot=slot,rank=rank,decoded=ok,end_ns=m[4],timely=m[5],
                end_if_decoded_ns=hypothetical, earliest_retry_ns=earliest_retry if not ok else None)


def audit(pair, check, seed, lag):
    h,c=pair
    b=next(i for i,(x,y) in enumerate(zip(h[2],c[2])) if x['actual']!=y['actual'])
    assert b==check['batch'] and check['unmatched']==check['keep_unmatched']==0
    assert h[2][:b]==c[2][:b] and h[2][b]['extra']==c[2][b]['extra']
    hs,_=snapshots(h[2],b,seed,lag)
    cs,cs_next=snapshots(c[2],b,seed,lag)
    assert hs==cs
    out=[]
    for u,pos,retry,lo,hi in h[2][b]['extra']:
        j=[m for (ue,_),m in h[1].items() if ue==u and lo<=m[2]<=hi]
        assert len(j)==1 and not retry
        m=j[0]
        n=m[1]
        assert m[:4]==c[1][u,n][:4] and m[3]==m[2]+20000
        ph,pc=path(h,u,n,lag),path(c,u,n,lag)
        assert ph['slot']==2*b+pos and pc['slot']//2==b+1
        assert [u,n,ph['timely'],pc['timely']] in check['target_pair']
        t=hs['ue'][u]
        assert (t['pending']['low_us'],t['pending']['high_us'])==(lo,hi)
        y='both' if ph['timely'] and pc['timely'] else 'neither'
        if ph['timely']!=pc['timely']:
            y='H' if ph['timely'] else 'C'
        reason='tie'
        if y in ('H','C'):
            losing=pc if y=='H' else ph
            if losing['decoded']:
                assert losing['end_ns']>m[3]*1000
                reason='decoded_late'
            else:
                assert losing['end_if_decoded_ns']<=m[3]*1000<losing['earliest_retry_ns']
                reason='failed_in_time_no_timely_retry'
        earliest=base.destination(2*b+2,0)
        at_risk=max(0,min(hi+20001,(earliest+999)//1000)-lo-20000)
        still_waiting=[v for v,info in hs['ue'].items() if info['pending'] and
                       v not in {g[0] for g in c[2][b]['actual']} and
                       (info['pending']['high_us']+20000)*1000>=earliest]
        possible_retries=[]
        for v,p,re in c[2][b]['actual']:
            if lag or v<12 or p!=0 or re:
                continue
            original=base.AIR.Request(**hs['ue'][v]['pending'])
            head=base.h.possible_head(original,b*5000+4000,20000)
            if head and base.h.timely_window(head,2*b+2):
                possible_retries.append(v)
        due_witness=None
        if reason=='decoded_late':
            # Holding both recorded exits fixed, can a different hidden birth
            # inside the reported interval and the same neighbouring gaps
            # make both timely? This is interval arithmetic, not a new run.
            prev=h[1].get((u,n-1))
            after=h[1].get((u,n+1))
            earliest_born=max(lo,(pc['end_ns']+999)//1000-20000,
                              prev[2]+20000 if prev else 0,after[2]-50000 if after else 0)
            latest_born=min(hi,prev[2]+50000 if prev else 34999,after[2]-20000 if after else hi)
            if earliest_born<=latest_born:
                due_witness=earliest_born+20000
        out.append(dict(lag=lag,seed=seed,batch=b,ue=u,seq=n,group=y,witness=reason,
                        lo_us=lo+20000,hi_us=hi+20000,born_us=m[2],due_us=m[3],
                        earliest_next_ns=earliest,at_risk_ticks=at_risk,support_ticks=hi-lo+1,
                        H=ph,C=pc,extra_pos=pos,public=t,public_digest=hs['digest'],
                        public_pending=hs['pending'],public_inflight=hs['inflight'],
                        public_retries=hs['retry'],required=h[2][b]['required'],
                        public_state=hs['state_history'],H_plan=h[2][b]['actual'],C_plan=c[2][b]['actual'],
                        C_next_plan=c[2][b+1]['actual'],C_next_pending=cs_next['pending'],
                        C_next_requests={ue:info['pending'] for ue,info in cs_next['ue'].items() if info['pending']},
                        all_requests={ue:info['pending'] for ue,info in hs['ue'].items() if info['pending']},
                        C_known_remaining=still_waiting,C_possible_fast_retries=possible_retries,
                        both_timely_due_witness_us=due_witness))
    return out


def main():
    src=OUT/'traces.jsonl.gz'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((OUT/'receipt.json').read_text())[src.name]
    with gzip.open(OUT/'known_contention.jsonl.gz','rt') as f:
        checks={(r['lag'],r['seed']):r for r in map(json.loads,f) if r['first']}
    rows=[]
    with gzip.open(src,'rt') as f:
        for (lag,se,arm),_,attempts,journal,steps in map(json.loads,f):
            if arm not in ('H10','C10'):
                continue
            record=attempts,{tuple(m[:2]):m for m in journal},steps
            if arm=='H10':
                previous=(lag,se,record)
            else:
                assert previous[:2]==(lag,se)
                rows.extend(audit((previous[2],record),checks[lag,se],se,lag))
    assert len(checks)==48 and len(rows)==62
    assert Counter(r['group'] for r in rows)==dict(H=14,C=6,both=40,neither=2)
    (OUT/'first_event_evidence.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1),encoding='utf8')


if __name__=='__main__':
    main()
