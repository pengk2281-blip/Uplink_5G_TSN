"""Read the recorded 35 one-UE deficit reductions. No policy call, fit, new traffic or radio draw."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import groupby, product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import review_kj1_harq_deferrals as prior
from r20_6g_tsn.research import kj1_industrial_event_harq_ppo_v1 as p

SOURCE = prior.SOURCE.parent / 'kj1_harq_last_slot_continuous_v1_20261114'
INPUTS = ('run.json', 'audit.json', 'switches.csv', 'events.csv', 'decisions.jsonl.gz',
          'continuous.jsonl.gz', 'branches.jsonl.gz')
UES = range(12, 24)
CYCLE = 5000
US = 1000


def sign(x):
    return int(x>0)-int(x<0)


def label(action):
    return ('R' if action%4>=2 else 'N')+str(12+action//4)


def start_us(slot):
    return slot//2*CYCLE+4000+slot%2*500


def indexed_arm(rows, journal):
    events = {(u,n):(born,due,end,ok,always) for u,n,born,due,end,ok,always in journal if u>=12}
    attempts=defaultdict(list)
    for r in rows:
        if r[6] is not None:
            attempts[r[1],r[6]].append(r)
    assert all(g is None or g==prior.finish(next(r[0] for r in attempts[k] if r[7]))
               for k,(_,_,g,_,_) in events.items())
    return dict(rows={r[0]:r for r in rows},events=events,attempts=attempts)


def read_inputs():
    with (SOURCE/'switches.csv').open(encoding='utf8',newline='') as f:
        cases={(int(r['seed']),int(r['rep']),int(r['batch'])):r for r in csv.DictReader(f)
               if (r['condition'],r['lag_us'],r['left'],r['right'])==('oai','0','matched','individual')
               and int(r['base_deficit'])-int(r['new_deficit'])==1}
    assert len(cases)==35 and Counter(sign(int(r['net'])) for r in cases.values())=={1:15,-1:7,0:13}
    expected=defaultdict(dict)
    with (SOURCE/'events.csv').open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            if (r['condition'],r['lag_us'],r['left'],r['right'],r['stage'])!=(
                    'oai','0','matched','individual','switch'):
                continue
            key=tuple(int(r[n]) for n in ('seed','rep','batch'))
            if key in cases:
                event=int(r['ue']),int(r['seq'])
                assert event not in expected[key]
                expected[key][event]=1 if r['effect']=='saved' else -1
    wanted={(s,i,n) for (s,i,b),r in cases.items() for n in ('matched',r['base_path'],r['new_path'])}
    arms={}
    for fn in ('continuous','branches'):
        for (tag,lag,seed,rep),name,_,rows,journal in prior.records(SOURCE/f'{fn}.jsonl.gz'):
            k=seed,rep,name
            if (tag,lag)==('oai',0) and k in wanted:
                assert k not in arms
                arms[k]=indexed_arm(rows,journal)
    assert set(arms)==wanted
    return cases,expected,arms


def public_messages(arm, steps, end_batch):
    """Transcribe radio/SR messages from an archived path, never giving the observer a private head."""
    grants=defaultdict(list)
    for b,_,a,_ in steps:
        if a!=p.STOP:
            grants[b].append(12+a//4)
    tx0={k:start_us(r[0][0]) for k,r in arm['attempts'].items()}
    observations=[]
    sr={}
    for b in range(end_batch+1):
        tick=b*CYCLE
        suppressed=tuple(grants[b])
        sample=tick+4500
        positive=tuple(sorted(u for (u,n),(bo,du,*_) in arm['events'].items()
                              if bo<=sample<du and u not in suppressed and
                              tx0.get((u,n),float('inf'))>sample))
        assert len(positive)==len(set(positive))
        sr[b]=positive
        observations.append(((sample+500)*US,1,0,('sr',(sample*US,positive,suppressed))))
        for pos in (0,1):
            slot=2*b+pos
            at=start_us(slot)*US
            # Periodic payloads are present throughout the source and decode on their reserved grants.
            radio=[(6*(b%2)+3*pos+j,True) for j in range(3)] if tick<1_000_000 else []
            row=arm['rows'].get(slot)
            if row:
                radio.append((row[1],row[7]))
            observations.extend((at+500*US,0,u,('radio',(u,at,ok))) for u,ok in radio)
    observations.sort()
    return [(t,msg) for t,_,_,msg in observations],sr


def snapshot(state, view, batch, seen_radios, seen_sr, previous_grants, picked):
    t=batch*CYCLE
    def reqs(d):
        return {str(u):p.features(r) for u,r in d.items()}
    assert reqs(state.pending)==view['fresh'] and reqs(state.retry_requests)==view['unresolved']
    assert {str(u):[g.slot,int(g.retry),p.features(r)] for u,(g,r) in state.committed.items()}==view['committed']
    menu={p.code(g):g for g in state.legal_actions()}
    assert set(menu)==set(view['menu'])
    raw,vq,mask,ledger=p.encode(state,menu,7382/82608,detail=True)
    assert {str(u):v for u,v in ledger.items()}==view['ledger']
    last_sample,last_positives=seen_sr[-1]
    assert last_sample==t-5500
    history={}
    for u in UES:
        reports=seen_radios[u]
        recent=[int(ok) for ready,ok in reports if ready>=t-20000]
        fb=state.last_feedback.get(u)
        prev=state.last_birth_bound.get(u)
        history[u]=dict(last_issue=state.last_issue_us.get(u),last_rx=state.last_rx.get(u),
                        last_report=None if fb is None else [fb[0]//US,int(fb[1]),int(fb[2])],
                        last_silent_sample=state.silent_at.get(u),last_birth_bound=prev,
                        received_last_20ms=sum(recent),undecoded_last_20ms=len(recent)-sum(recent),
                        last_sr_sample=last_sample,positive_at_last_sample=u in last_positives)
    a,z=picked
    base,chosen=12+a//4,12+z//4
    # This is the same last-decoded timestamp used by the project's service-history tie break.
    recency=state.last_rx.get(base,-1)-state.last_rx.get(chosen,-1)
    def relative(r):
        return None if r is None else tuple(t-i for i in r)
    role=[]
    for u in UES:
        code_list=sorted(n for n in menu if 12+n//4==u)
        g=state.committed.get(u)
        if not code_list and g is None:
            continue
        element=(u==base,u==chosen,relative(p.features(state.pending.get(u))),
                 relative(p.features(state.retry_requests.get(u))),
                 tuple((c%4,tuple(view['windows'][str(c)])) for c in code_list),
                 None if g is None else (g[0].slot-2*batch,int(g[0].retry),relative(p.features(g[1]))))
        role.append(json.dumps(element,separators=(',',':')))
    shape=sorted(role)
    core=[shape,tuple(view['windows'][str(a)]),tuple(view['windows'][str(z)]),
          view['actions'][str(a)]['next_unavoidable_count'],view['actions'][str(z)]['next_unavoidable_count']]
    # At the next cutoff the latest eligible SR was sampled 0.5 ms before *this* cutoff.
    # For an unrepresented UE, an already-confirmed generation lower bound plus the public
    # minimum gap can exclude a new head. No realised future report enters this conservative bound.
    represented=set(state.pending)|set(state.committed)|set(state.retry_requests)
    possible_novel=[]
    for u in set(UES)-represented-set(previous_grants):
        lb=state.last_birth_bound.get(u)
        if lb is None or lb[0]+20000<=t-500:
            possible_novel.append(u)
    def feedback_role(u):
        x=history[u]['last_report']
        return None if x is None else x[1:]
    return dict(cutoff_us=t,history_digest=state.history_digest.hex(),
                actor_input_digest=hashlib.sha256(raw.tobytes()+vq.tobytes()+mask.tobytes()).hexdigest(),
                public_shape=core,history=history,first=view['first'],base=a,new=z,
                base_windows=view['windows'][str(a)],matched_windows=view['windows'][str(z)],ledger=view['ledger'],
                vq_pick=view['choices']['vq'],actor_margin=view['scores'][str(z)]-view['scores'][str(a)],
                recency_difference=recency,last_report_pair=[feedback_role(base),feedback_role(chosen)],
                unresolved_count=len(state.retry_requests),inflight_count=len(state.committed),
                reports_last_20ms={k:sum(h[k] for h in history.values())
                                    for k in ('received_last_20ms','undecoded_last_20ms')},
                pending=reqs(state.pending),old=reqs(state.retry_requests),committed=view['committed'],
                possible_unreported_ues=sorted(possible_novel))


def transcribe(arm,steps,mixed,selected):
    end=max(selected)
    obs,sr=public_messages(arm,steps,end)
    pub=p.Public(p.air.Profile.create('control',7),p.harq.cross.Clock('freeze_500',notify_us=0,freeze_us=500))
    cursor=verified=0
    radios=defaultdict(list)
    sr_seen=[]
    last_issued=[]
    snapshots={}
    for b,group in groupby(steps,key=lambda x:x[0]):
        if b>end:
            break
        tick=b*CYCLE
        begin=cursor
        while cursor<len(obs) and obs[cursor][0]<tick*US:
            ready,(kind,data)=obs[cursor]
            if kind=='radio' and data[0] in UES:
                radios[data[0]].append((ready//US,data[2]))
            elif kind=='sr':
                sr_seen.append((data[0]//US,data[1]))
            cursor+=1
        pub.observe((tick+500)*US,obs[begin:cursor])
        now_issued=[]
        for _,micro,a,digest in group:
            assert pub.history_digest.hex()==digest, (b,micro,'public transcript mismatch')
            verified+=1
            if micro==1 and b in selected:
                v=mixed[str(b)]
                s=snapshot(pub,v,b,radios,sr_seen,last_issued,(v['choices']['individual'],v['choices']['matched']))
                snapshots[b]=s
            if a!=p.STOP:
                grant=next(g for g in pub.legal_actions() if p.code(g)==a)
                now_issued.append(grant.ue)
                pub.commit(grant)
        last_issued=now_issued
    assert set(snapshots)==set(selected)
    return snapshots,sr,verified


def identified_heads(view, arm):
    names=defaultdict(set)
    def add(ue,req,role):
        _,lo,hi=req
        found=[key for key,x in arm['events'].items() if key[0]==ue and lo<=x[0]<=hi]
        assert len(found)<=1
        for event in found:
            names[event].add(role)
    for u,r in view['fresh'].items():
        add(int(u),r,'fresh')
    for u,data in view['ledger'].items():
        row=arm['rows'][data[0]]
        assert row[1]==int(u) and not row[2] and not row[7]
        if row[6] is not None:
            names[row[1],row[6]].add('retry' if u in view['unresolved'] else 'commit')
    for u,(slot,retry,req) in view['committed'].items():
        if not retry:
            add(int(u),req,'commit')
    return names


def resolve_action(action, view, heads, arm):
    u=12+action//4
    if action%4>=2:
        row=arm['rows'][view['ledger'][str(u)][0]]
        assert row[6] is not None
        event=u,row[6]
        assert 'retry' in heads[event]
        return event
    return next(k for k,roles in heads.items() if k[0]==u and 'fresh' in roles)


def bounded_interval(event, lo, hi, arm, times):
    """Keep neighbouring births and both truth values at every relevant check time fixed."""
    u,n=event
    born=arm['events'][event][0]
    if n:
        prev=arm['events'][u,n-1][0]
        lo,hi=max(lo,prev+20000),min(hi,prev+50000)
    else:
        lo,hi=max(0,lo),min(34999,hi)
    following=arm['events'].get((u,n+1))
    if following:
        lo,hi=max(lo,following[0]-50000),min(hi,following[0]-20000)
    else:
        lo,hi=max(lo,1_000_000-50000),min(hi,999999)
    for t in times:
        if born<=t:
            hi=min(hi,t)
        else:
            lo=max(lo,t+1)
        if born+20000<=t:
            hi=min(hi,t-20000)
        else:
            lo=max(lo,t-20000+1)
    assert lo<=born<=hi
    for candidate in (lo,hi):
        assert all((candidate<=t,candidate+20000<=t)==(born<=t,born+20000<=t) for t in times)
    return lo,hi


def compatible_births(event, action, view, arm, batch, focal):
    """Prefix certificate for the local scheduled/deferrable slot, conditional on decoding."""
    u,n=event
    _,lo,hi=view['ledger'][str(u)][1] if action%4>=2 else view['fresh'][str(u)]
    times={b*CYCLE+4500 for b in range(batch+1)}
    times.update(start_us(s) for s,r in arm['rows'].items() if r[1]==u and start_us(s)<=start_us(focal))
    times.add(start_us(focal))
    lo,hi=bounded_interval(event,lo,hi,arm,times)
    slots=[focal,2*batch+2,2*batch+3]
    # These inequalities check a deadline against a slot's physical finish, conditional on decoding.
    # They do not assign a future slot or compute a counterfactual episode return.
    threshold=[(prior.finish(s)+US-1)//US-20000 for s in slots]
    return dict(interval_us=[lo,hi],thresholds_us=threshold,
                ambiguous=[lo<k<=hi for k in threshold],actual_timely=[arm['events'][event][0]>=k for k in threshold])


def verify_fixed_service(arm,births):
    """Read both schedules as fixed. Reconstruct HARQ payload identity and all SR bits, including late tails."""
    streams=defaultdict(list)
    for (u,n),record in arm['events'].items():
        streams[u].append((n,record[0],births.get((u,n),record[0])))
    for u,stream in streams.items():
        stream.sort()
        assert 0<=stream[0][2]<35000 and all(20000<=y[2]-x[2]<=50000 for x,y in zip(stream,stream[1:]))
        assert 950000<=stream[-1][2]<1_000_000
        sent=set()
        old=None
        def waiting(at,idx):
            return [row[0] for row in stream if row[0] not in sent and row[idx]<=at<row[idx]+20000]
        for b in range(205):
            issued=False
            for slot in (2*b,2*b+1):
                r=arm['rows'].get(slot)
                if r is None or r[1]!=u:
                    continue
                assert not issued
                issued=True
                q=waiting(start_us(slot),2)
                assert q==waiting(start_us(slot),1) and len(q)<=1
                if not r[2]:
                    old=None
                if old is not None:
                    n,round_no=old,2
                elif q:
                    n,round_no=q[0],1
                    sent.add(n)
                else:
                    n,round_no=None,0
                assert (round_no,n)==(r[5],r[6])
                old=n if not r[2] and not r[7] else None
            if not issued:
                assert waiting(b*CYCLE+4500,2)==waiting(b*CYCLE+4500,1)
    timely={event for event,record in arm['events'].items() if record[2] is not None and
            record[2]<=(births.get(event,record[0])+20000)*US}
    return timely


def same_transcript_returns(heads,view,baseline,matched):
    """Vary only already represented heads within legal intervals on the two recorded radio paths."""
    assert len({u for u,n in heads})==len(heads)  # separate UE streams for all adjustable heads in these 35 cases
    extremes=[{},{}]
    evidence=[]
    for event,roles in sorted(heads.items()):
        u,n=event
        bounds=[]
        if 'fresh' in roles:
            bounds.append(view['fresh'][str(u)][1:])
        if str(u) in view['ledger']:
            data=view['ledger'][str(u)]
            if baseline['rows'][data[0]][6]==n:
                bounds.append(data[1][1:])
        if 'commit' in roles and not view['committed'][str(u)][1]:
            bounds.append(view['committed'][str(u)][2][1:])
        lo,hi=max(x[0] for x in bounds),min(x[1] for x in bounds)
        times={b*CYCLE+4500 for b in range(205)}
        times.update(start_us(s) for a in (baseline,matched) for s,r in a['rows'].items() if r[1]==u)
        lo,hi=bounded_interval(event,lo,hi,baseline,times)
        gates=[a['events'][event][2] for a in (baseline,matched)]
        orig=baseline['events'][event][0]
        cuts={lo,hi+1}
        for gate in gates:
            if gate is not None:
                threshold=(gate+US-1)//US-20000
                if lo<threshold<=hi:
                    cuts.add(threshold)
        def payoff(x):
            a,b=(int(g is not None and g<=(x+20000)*US) for g in gates)
            return b-a
        cuts=sorted(cuts)
        bands=[(l,h-1) for l,h in zip(cuts,cuts[1:])]
        assert all(payoff(l)==payoff(h) for l,h in bands)
        reachable={payoff(l) for l,h in bands}
        assert len(reachable)==max(reachable)-min(reachable)+1
        best=[]
        for i,direction in enumerate((1,-1)):
            l,h=min(bands,key=lambda band:(direction*payoff(band[0]),-(band[1]-band[0]),band[0]))
            # Keep the actual time if it already witnesses the extremum. Otherwise use
            # the middle of an admissible interval rather than relying on a one-tick boundary.
            x=orig if payoff(orig)==payoff(l) else (l+h)//2
            if x!=orig:
                extremes[i][event]=x
            best.append([x,payoff(x)])
        evidence.append(dict(event=event,born_us=orig,interval_us=[lo,hi],minimum=best[0],maximum=best[1]))
    ordinary=[{k for k,v in a['events'].items() if v[3]} for a in (baseline,matched)]
    original_net=len(ordinary[1])-len(ordinary[0])
    nets=[]
    for index,changed in enumerate(extremes):
        base,alt=[verify_fixed_service(a,changed) for a in (baseline,matched)]
        net=len(alt)-len(base)
        predicted=original_net+sum(x['minimum' if index==0 else 'maximum'][1]-
                       (int(tuple(x['event']) in ordinary[1])-int(tuple(x['event']) in ordinary[0])) for x in evidence)
        assert net==predicted and ((base^ordinary[0])|(alt^ordinary[1]))<=set(changed)
        nets.append(net)
    assert nets[0]<=original_net<=nets[1]
    return dict(original_net=original_net,net_range=nets,heads=evidence,
                witness_birth_changes=[[[u,n,t] for (u,n),t in x.items()] for x in extremes])


def after(c, view, baseline, alternative, src, sr, expected):
    t=c['cutoff_us']
    b=t//CYCLE
    assert baseline['events'].keys()==alternative['events'].keys()==src['events'].keys()
    assert all(x[:2]==alternative['events'][k][:2]==src['events'][k][:2] for k,x in baseline['events'].items())
    root=2*b+c['new']%2
    def common(arm):
        return {s:r for s,r in arm['rows'].items() if s//2<=b and s!=root}
    assert common(baseline)==common(alternative)==common(src)
    heads=identified_heads(view,src)
    target=[resolve_action(a,view,heads,src) for a in (c['base'],c['new'])]
    assert target[0]!=target[1]
    for arm,event in zip((baseline,alternative),target):
        assert tuple(arm['rows'][root][i] for i in (1,6))==event
    live_ues={int(u) for group in ('fresh','unresolved','committed') for u in view[group]}
    prefetched=set(sr[b-1])-live_ues
    assert prefetched<=set(c['possible_unreported_ues'])
    # Check the physical birth behind each unseen positive retrospectively.
    hidden_heads={}
    for u in prefetched:
        sample=t-500
        candidates=[k for k,(born,due,*_) in src['events'].items() if k[0]==u and born<=sample<due and
                    all(start_us(r[0])>sample for r in src['attempts'].get(k,[]))]
        assert len(candidates)==1
        hidden_heads[u]=candidates[0]
    changes=[]
    gates=0
    for k,old in baseline['events'].items():
        new=alternative['events'][k]
        if old[3]==new[3]:
            continue
        born,due=old[:2]
        visibility=('public_head' if k in heads else 'already_born_unreported' if born<t
                    else 'at_cutoff' if born==t else 'born_later')
        assert visibility!='public_head' or born<t
        effect=1 if new[3] else -1
        fail,win=(baseline,alternative) if effect==1 else (alternative,baseline)
        missed=fail['attempts'].get(k,[])
        won=win['attempts'][k]
        timely_fail=[r for r in missed if prior.finish(r[0])<=due*US]
        assert all(not r[7] for r in timely_fail)
        # The negative original CRC leading to a retry request was already seen in both
        # arms. A common committed grant can also still be awaiting its report. Neither
        # shows different wireless exposure following the focal choice.
        opportunity=[r for r in missed if r[0]//2>b or r[0]==root]
        available=[r for r in timely_fail if r in opportunity]
        same={(w[0],w[5]) for w in won}
        radio_difference=[r for r in available if (r[0],r[5]) not in same]
        if radio_difference:
            why='different_timely_attempt_failed'
        elif available:
            why='only_shared_timely_attempt_failed'
        elif opportunity:
            why='only_late_attempts_after_choice'
        else:
            why='no_attempt_after_choice'
        switched_crc=[r[5] for r in radio_difference for w in won if
                      w[5]==r[5] and w[7] and prior.finish(w[0])<=due*US and w[0]!=r[0]]
        assert all(not (x[0]==y[0] and x[5]==y[5]) or x[7]==y[7] for x,y in product(won,missed))
        gate_matters=any(bool(v[3])!=(v[4] is not None and v[4]<=due*US) for v in (old,new))
        gates+=gate_matters
        changes.append(dict(event=k,born_us=born,due_us=due,effect=effect,visibility=visibility,
                            role='base_target' if k==target[0] else 'matched_target' if k==target[1] else 'other',
                            public_obligations=sorted(heads.get(k,())),unreleased_sr_head=k in hidden_heads.values(),
                            miss_path=why,timely_failed_slots_after_choice=[r[0] for r in available],
                            already_shared_failed_slots=[r[0] for r in timely_fail if r not in opportunity],
                            different_crc_same_round=switched_crc,gate_changed=gate_matters,
                            base_gate_ns=old[2],matched_gate_ns=new[2],base_attempts=baseline['attempts'].get(k,[]),
                            matched_attempts=alternative['attempts'].get(k,[])))
    assert {tuple(e['event']):e['effect'] for e in changes}==expected
    focus=[]
    for k,action in zip(target,(c['base'],c['new'])):
        focus.append(dict(event=k,born_us=src['events'][k][0],due_us=src['events'][k][1],
                          base_ok=baseline['events'][k][3],matched_ok=alternative['events'][k][3],
                          base_gate_ns=baseline['events'][k][2],matched_gate_ns=alternative['events'][k][2],
                          base_attempts=baseline['attempts'].get(k,[]),matched_attempts=alternative['attempts'].get(k,[]),
                          compatible_birth=compatible_births(k,action,view,src,b,root)))
    return dict(unreleased_new_sr=sorted(prefetched),unreleased_new_heads=sorted(hidden_heads.values()),
                next_sr_sample_us=t-500,public_heads={f'{u}/{n}':sorted(roles) for (u,n),roles in heads.items()},
                targets=focus,changed=changes,gate_changes=gates,
                same_transcript=same_transcript_returns(heads,view,baseline,alternative))


def counts(values):
    return dict(positive=sum(v>0 for v in values),zero=sum(v==0 for v in values),negative=sum(v<0 for v in values))


def tabulate(cases):
    results={}
    for strata,rows in [('all',cases),('positive',[r for r in cases if r['net']>0]),
                        ('negative',[r for r in cases if r['net']<0]),('zero',[r for r in cases if not r['net']])]:
        stat={}
        for field in ('visibility','miss_path','role'):
            values=defaultdict(Counter)
            for r in rows:
                for e in r['outcomes']['changed']:
                    values[e[field]]['saved' if e['effect']==1 else 'lost']+=1
            stat[field]=values
        subsets=dict(public_only=lambda e:e['visibility']=='public_head',
                     pre_cutoff=lambda e:e['visibility'] in ('public_head','already_born_unreported'),
                     only_targets=lambda e:e['role']!='other',
                     exclude_different_timely_crc=lambda e:e['miss_path']!='different_timely_attempt_failed',
                     neither_later_nor_different_crc=lambda e:e['visibility'] in ('public_head','already_born_unreported')
                     and e['miss_path']!='different_timely_attempt_failed')
        stat['partial_nets']={k:counts([sum(e['effect'] for e in r['outcomes']['changed'] if keep(e))
                                       for r in rows]) for k,keep in subsets.items()}
        stat['cases_with']={}
        for k,f in dict(later=lambda e:e['visibility']=='born_later',unreported=lambda e:e['visibility']=='already_born_unreported',
                       different_timely_crc_fail=lambda e:e['miss_path']=='different_timely_attempt_failed',
                       changed_same_round_crc=lambda e:bool(e['different_crc_same_round']),
                       later_and_different_crc=lambda e:e['visibility']=='born_later' and e['miss_path']=='different_timely_attempt_failed',
                       focal_target_changed=lambda e:e['role']!='other',held_sr_head=lambda e:e['unreleased_sr_head']).items():
            selected=[e for r in rows for e in r['outcomes']['changed'] if f(e)]
            stat['cases_with'][k]=dict(cases=sum(any(f(e) for e in r['outcomes']['changed']) for r in rows),
                                       saved=sum(e['effect']>0 for e in selected),lost=sum(e['effect']<0 for e in selected))
        stat['target_and_next_sr']=dict(
            deferred_new_still_timely=sum(r['outcomes']['targets'][1]['base_ok'] for r in rows),
            baseline_target_timely_if_served_now=sum(r['outcomes']['targets'][0]['base_ok'] for r in rows),
            both_focal_transmissions_decode=sum(all(x[7] for x in r['focal_attempts']) for r in rows),
            possible_unreported_counts=sorted({len(r['public']['possible_unreported_ues']) for r in rows}),
            actual_unreported_counts=sorted({len(r['outcomes']['unreleased_new_sr']) for r in rows}),
            cases_with_unseen_next_sr=sum(bool(r['outcomes']['unreleased_new_sr']) for r in rows))
        stat['ambiguous_deadline_on_identical_public_prefix']={
            k:[sum(r['outcomes']['targets'][i]['compatible_birth']['ambiguous'][j] for r in rows) for j in range(3)]
            for i,k in enumerate(('base','matched'))}
        ranges=[r['outcomes']['same_transcript']['net_range'] for r in rows]
        stat['same_transcript']=dict(spans_zero=sum(a<=0<=b for a,b in ranges),
                                     both_signs=sum(a<0<b for a,b in ranges),
                                     has_negative=sum(a<0 for a,b in ranges),has_positive=sum(b>0 for a,b in ranges))
        results[strata]=stat
    return results


def summarize_public(cases):
    partitions={}
    methods=dict(
        base_action=lambda r:'regrant' if r['public']['base']%4>=2 else 'new',
        deficit_before=lambda r:r['deficit'][0],recent_negative_reports=lambda r:r['public']['reports_last_20ms']['undecoded_last_20ms'],
        actor_pick=lambda r:'matched' if r['public']['vq_pick']==r['public']['new'] else
        'base' if r['public']['vq_pick']==r['public']['base'] else 'third',
        last_decoded_priority=lambda r:sign(r['public']['recency_difference']),
        prior_committed=lambda r:r['public']['inflight_count']-1,
        recent_crc_roles=lambda r:r['public']['last_report_pair'])
    for key,f in methods.items():
        groups=defaultdict(list)
        for r in cases:
            groups[json.dumps(f(r),separators=(',',':'))].append(r['net'])
        partitions[key]={k:counts(v) for k,v in groups.items()}
    strata={}
    for name in ('windows','windows_and_service_order','windows_service_order_crc','all_public_input','full_history'):
        groups=defaultdict(list)
        for r in cases:
            v=r['public']
            if name=='all_public_input':
                sig=v['actor_input_digest']
            elif name=='full_history':
                sig=v['history_digest']
            else:
                sig=[v['public_shape']]
                if name!='windows':
                    sig.extend((sign(v['recency_difference']),v['last_report_pair']))
                if name=='windows_service_order_crc':
                    sig.extend((v['reports_last_20ms'],r['batch']%2))
            groups[json.dumps(sig,sort_keys=True,separators=(',',':'))].append(r)
        opposite=set()
        for group in groups.values():
            for r,s in product(group,repeat=2):
                if r['seed']!=s['seed'] and r['net']*s['net']<0:
                    opposite.add((r['seed'],r['rep'],r['batch']))
        strata[name]=dict(distinct=len(groups),repeated_groups=sum(len(x)>1 for x in groups.values()),
                          groups_spanning_sources=sum(len({r['seed'] for r in x})>1 for x in groups.values()),
                          positive_with_opposite_other_source=sum(r['net']>0 and (r['seed'],r['rep'],r['batch']) in opposite for r in cases),
                          negative_with_opposite_other_source=sum(r['net']<0 and (r['seed'],r['rep'],r['batch']) in opposite for r in cases))
    comparisons={}
    for rep in (73,137):
        pairs=[(x,y) for x,y in product(cases,repeat=2) if x['net']>0>y['net'] and
               x['seed']!=y['seed'] and x['rep']==y['rep']==rep]
        comparisons[rep]={}
        for name,score in [('matched_score_gap',lambda r:r['matched_score_gap']),
                           ('last_decoded_priority',lambda r:r['public']['recency_difference']),
                           ('frozen_actor_score_gap',lambda r:r['public']['actor_margin'])]:
            comparisons[rep][name]=counts([score(x)-score(y) for x,y in pairs])
    return dict(partitions=partitions,overlap=strata,positive_vs_negative_different_source_pair_order=comparisons)


def review(out):
    cases,expected,arms=read_inputs()
    groups=defaultdict(set)
    for s,i,b in cases:
        groups[s,i].add(b)
    results=[]
    verified=0
    for (tag,lag,seed,rep),method,steps,mixed in prior.records(SOURCE/'decisions.jsonl.gz'):
        if (tag,lag,method)!=('oai',0,'matched') or (seed,rep) not in groups:
            continue
        src=arms[seed,rep,'matched']
        pubs,sr,n=transcribe(src,steps,mixed,groups[seed,rep])
        verified+=n
        for b,public in pubs.items():
            raw=cases[seed,rep,b]
            v=mixed[str(b)]
            assert public['history_digest']==raw['public_history']
            actions=v['actions']
            c,z=str(public['base']),str(public['new'])
            outcome=after(public,v,arms[seed,rep,raw['base_path']],arms[seed,rep,raw['new_path']],src,sr,expected[seed,rep,b])
            assert sum(e['effect'] for e in outcome['changed'])==int(raw['net'])
            results.append(dict(seed=seed,radio=seed+100000,rep=rep,batch=b,net=int(raw['net']),
                                base_path=raw['base_path'],matched_path=raw['new_path'],
                                deficit=[int(raw['base_deficit']),int(raw['new_deficit'])],
                                matched_score_gap=round(actions[z]['matched']-actions[c]['matched'],10),
                                individual_score_gap=round(actions[z]['individual']-actions[c]['individual'],10),
                                focal_attempts=[json.loads(raw['base_target_attempt']),json.loads(raw['new_target_attempt'])],
                                public=public,outcomes=outcome))
    assert len(results)==len(cases) and {r['public']['history_digest'] for r in results}=={row['public_history'] for row in cases.values()}
    results.sort(key=lambda r:(r['seed'],r['rep'],r['batch']))
    summary=dict(verified_prefix_decisions=verified,trajectory_count=len(groups),source_count=len({r['seed'] for r in results}),
                 source_batches=len({(r['seed'],r['batch']) for r in results}),public=summarize_public(results),
                 outcomes=tabulate(results))
    out.mkdir(parents=True,exist_ok=True)
    data=dict(input_sha256={k:hashlib.sha256((SOURCE/k).read_bytes()).hexdigest() for k in INPUTS},
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),summary=summary,cases=results)
    (out/'history_review.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8')
    with (out/'history_cases.csv').open('w',newline='',encoding='utf8') as stream:
        sink=csv.writer(stream)
        sink.writerow(('seed','rep','batch','freeze_ms','base','matched','frozen_actor','missing_before','missing_after',
                       'last_rx_matched_older','possible_not_reported','actual_not_reported_next_sr','saved','lost','net',
                       'public_head_net','already_born_unreported_net','born_at_or_after_net','different_timely_crc_failure_net',
                       'same_history_net_min','same_history_net_max','base_path','matched_path'))
        for r in results:
            v,o=r['public'],r['outcomes']
            e=o['changed']
            ids=lambda effect:' '.join(f"{x['event'][0]}/{x['event'][1]}" for x in e if x['effect']==effect)
            sink.writerow([r['seed'],r['rep'],r['batch'],r['batch']*5,label(v['base']),label(v['new']),label(v['vq_pick']),
                           *r['deficit'],sign(v['recency_difference']),len(v['possible_unreported_ues']),
                           len(o['unreleased_new_sr']),ids(1),ids(-1),r['net'],
                           sum(x['effect'] for x in e if x['visibility']=='public_head'),
                           sum(x['effect'] for x in e if x['visibility']=='already_born_unreported'),
                           sum(x['effect'] for x in e if x['visibility'] in ('born_later','at_cutoff')),
                           sum(x['effect'] for x in e if x['miss_path']=='different_timely_attempt_failed'),
                           *o['same_transcript']['net_range'],r['base_path'],r['matched_path']])
    print('Verified',len(results),'cases and',verified,'public decision digests')


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--out',type=Path,default=SOURCE)
    review(args.parse_args().out)
