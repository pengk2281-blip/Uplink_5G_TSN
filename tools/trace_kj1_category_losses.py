"""Frozen slow-feedback traces, one-grant interventions, and a public-only diagnostic."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch
from tools import run_kj1_category_grants as w

P=w.policy
OUT=w.OUT.with_name('industrial_category_grant_trace_20261117')


def req_of(state,action):
    c,u,_=w.KEYS[action]
    if c in (1,2):
        return (state.pending if c==1 else state.retry_requests)[u]


def wire_us(batch,action):
    return P.previous.window_ends(batch)[w.KEYS[action][2]]


def still_possible(batch,state,a):
    r=req_of(state,a)
    return r is not None and r.high_us+20000>=wire_us(batch,a)


def best(rows,subset):
    return max(subset,key=lambda a:(rows[a],-a),default=None)


class Observe:
    def __init__(self,model=None,repair=False):
        self.model,self.repair=model,repair
        self.rule=None if model is not None else w.look.Controller(w.StationaryPrior(),'look')
        self.hist=None
        self.steps=[]
        self.changed=0

    def choose(self,state):
        b=state.tick//P.air.CYCLE
        if self.hist is None or self.hist.batch!=b:
            self.hist=P.BatchHistory(state)
        menu,_=self.hist.menu(state)
        scores={}
        if self.rule is not None:
            a=P.action_id(self.rule.choose(state))
        elif len(menu)==1:
            a=next(iter(menu))
            scores[a]=0.
        else:
            raw,q,mask=P.encode(state,self.hist,menu)
            with torch.inference_mode():
                s,_=self.model(*(torch.from_numpy(v[None]) for v in (raw,q,mask)))
                logs=s[0].log_softmax(0).numpy()
            scores={k:float(logs[k]) for k in menu}
            a=w.decode(logs,mask,True)
        if self.repair and req_of(state,a) is not None and not still_possible(b,state,a):
            c,u,pos=w.KEYS[a]
            alt=best(scores,(k for k in menu if w.KEYS[k][0]==c and w.KEYS[k][2]==pos
                            and w.KEYS[k][1]!=u and still_possible(b,state,k)))
            if alt is not None:
                a=alt
                self.changed+=1
        assert a in menu
        def requests(bank):
            return {u:(r.first_us,r.low_us,r.high_us) for u,r in bank.items()}
        self.steps.append(dict(b=b,m=len(state.issued),a=a,g=menu[a],menu=tuple(menu),
            score=scores,h=state.history_digest.hex(),required=sorted(self.hist.required-state.issued),
            pending=requests(state.pending),retry=requests(state.retry_requests),
            com={u:(g.slot,int(g.retry)) for u,(g,_) in state.committed.items()},
            issued=sorted(state.issued),periodic=list(state.periodic_inflight_at_start),
            prbs=list(state.prbs_used)))
        return menu[a]


def play(src,ctrl):
    msgs,clock,radio=src
    ep=P.dyn.Episode(w.base.PROFILE,msgs,ctrl,clock,radio)
    while not ep.complete:
        ep.step()
    rows=w.receipt_rows(ep,ep.result())
    flows=w.base.verify_contract(rows)
    events=[v for v in rows if v[0]>=12]
    return dict(events=events,flows=flows,cost=dict(ep.runtime.resource),grants=len(ep.grant_log),
        attempts=ep.runtime.attempts,on={(r[0],r[1]) for r in events if r[-1]})


class Fork:
    def __init__(self,steps,idx,action,model):
        self.steps,self.idx,self.action=steps,idx,action
        self.count=0
        self.after=w.Controller(model,True)
        self.changed=False

    def choose(self,state):
        i=self.count
        self.count+=1
        if i<self.idx:
            return self.steps[i]['g']
        if i==self.idx:
            old=self.steps[i]
            assert (state.tick//P.air.CYCLE,len(state.issued),state.history_digest.hex())==(old['b'],old['m'],old['h'])
            menu,_=P.BatchHistory(state).menu(state)
            assert set(menu)==set(old['menu']) and self.action in menu
            self.changed=True
            return menu[self.action]
        return self.after.choose(state)


def delta(orig,new):
    diffs={k:new['cost'].get(k,0)-orig['cost'].get(k,0) for k in
           ('dg_actual_prb_symbols','dg_reserved_prb_symbols','empty_dg','regrant')}
    return dict(gained=sorted(new['on']-orig['on']),lost=sorted(orig['on']-new['on']),
                flex=sum(new['flows'])-sum(orig['flows']),grants=new['grants']-orig['grants'],**diffs)


def context(s):
    return {k:s[k] for k in ('b','m','a','menu','h','required','pending','retry','com','issued','periodic','prbs')}


def group_counts(s):
    c,u,pos=w.KEYS[s['a']]
    old=s['com']
    return dict(target_older=u in old and old[u][0]//2<s['b'],
                older_events=sum(slot//2<s['b'] for slot,_ in old.values()),
                same_batch_events=sum(slot//2==s['b'] for slot,_ in old.values()),
                prior_periodic=len(s['periodic']))


def mode_difference(orig,alt):
    c,u,p=w.KEYS[orig]
    d,v,q=w.KEYS[alt]
    if c!=d:
        return 'category'
    if u==v:
        return 'slot' if p!=q else 'identical'
    return 'terminal' if p==q else 'terminal_and_slot'


def alternative_empty(s):
    a=s['a']
    c,u,pos=w.KEYS[a]
    def feasible(k):
        d,v,_=w.KEYS[k]
        return (s['pending'] if d==1 else s['retry'])[v][2]+20000>=wire_us(s['b'],k)
    opts=s['menu']
    scores=s['score']
    same_terminal=[k for k in opts if w.KEYS[k][0:2]==(c,u) and k!=a and feasible(k)]
    other_ue=[k for k in opts if w.KEYS[k][0]==c and w.KEYS[k][2]==pos and w.KEYS[k][1]!=u and feasible(k)]
    cats=[d for d in sorted({w.KEYS[k][0] for k in opts}) if d!=c]
    masses={d:sum(np.exp(scores[k]) for k in opts if w.KEYS[k][0]==d) for d in cats}
    second=max(cats,key=lambda d:(masses[d],-d),default=None)
    return {'terminal':best(scores,other_ue),'slot':best(scores,same_terminal),
            'category':best(scores,[k for k in opts if w.KEYS[k][0]==second])}


def read_expected(seed):
    path=w.OUT/f'held_{seed}.jsonl.gz'
    done=json.loads((w.OUT/'completion.json').read_text('utf8'))
    assert w.base.checksum(path)==done['held_sha256'][path.name]
    with gzip.open(path,'rt') as f:
        return {d['rep']:d for d in map(json.loads,f) if d['lag']==500 and not d['joint']
                and (d['arm']=='look' or (d['node']==64 and d['arm']=='split_vq'))}


def match(actual,saved):
    assert all(actual[k]==saved[k] for k in ('events','flows','cost','grants'))


def attempts_by_message(res):
    result=defaultdict(list)
    for x in res['attempts']:
        if x[5]:
            result[x[1],x[6]].append(x)
    return result


def diagnose(seed,rep,src,model,ref,actual,steps):
    path=OUT/f'{seed}_{rep}.json.gz'
    by_batch=defaultdict(list)
    indexes={}
    for i,s in enumerate(steps):
        by_batch[s['b']].append(i)
        if s['g'] is not None:
            indexes[s['g'].slot,s['g'].ue]=i
    actual_msgs=attempts_by_message(actual)
    ref_msgs=attempts_by_message(ref)
    ref_empty={(x[0],x[1],x[2]) for x in ref['attempts'] if x[5]==0}
    actual_empty={(x[0],x[1],x[2]) for x in actual['attempts'] if x[5]==0}
    table={(v[0],v[1]):v for v in actual['events']}
    ref_table={(v[0],v[1]):v for v in ref['events']}
    changes={}
    def measure(i,a):
        if a is None or a==steps[i]['a']:
            return None
        key=f'{i}_{a}'
        if key not in changes:
            ctrl=Fork(steps,i,a,model)
            new=play(src,ctrl)
            assert ctrl.changed
            changes[key]=dict(i=i,a=a,**delta(actual,new))
        return key
    empties=[]
    for sl,u,re in sorted(actual_empty):
        i=indexes[sl,u]
        s=steps[i]
        request=(s['retry'] if re else s['pending'])[u]
        alternatives=alternative_empty(s)
        shared=(sl,u,re) in ref_empty
        empties.append(dict(slot=sl,ue=u,retry=re,shared=shared,ctx=context(s),**group_counts(s),
            latest_due=request[2]+20000,wire=wire_us(s['b'],s['a']),start=s['b']*5000+4000+500*(sl%2),
            alternatives=alternatives,branches={} if shared else {k:measure(i,a) for k,a in alternatives.items()}))
    def eligible_first(key,born,due):
        u,_=key
        first=actual_msgs[key][0][0]//2 if actual_msgs[key] else 10**8
        available=[]
        for b in range(max(0,born//5000-1),min(due//5000,first)+1):
            for i in by_batch[b]:
                s=steps[i]
                r=s['pending'].get(u)
                if not r or not r[1]<=born<=r[2]:
                    continue
                for p in (0,1):
                    k=w.INDEX[1,u,p]
                    if k in s['menu'] and wire_us(b,k)<=due:
                        available.append([i,k])
        return available
    losses=[]
    for key in sorted(ref['on']-actual['on']):
        u,n=key
        target=next(x for x in ref_msgs[key] if x[-1])
        sl=target[0]
        b=sl//2
        a=w.INDEX[1+int(target[2]),u,sl%2]
        own=actual_msgs[key]
        born,due=table[key][2:4]
        avail=eligible_first(key,born,due)
        indices=by_batch[b]
        start=steps[indices[0]]
        candidates=[i for i in indices if a in steps[i]['menu']]
        seen=[i for i in indices if steps[i]['a']==a]
        completion=table[key][4]
        x=dict(id=key,born=born,due=due,ref=ref_table[key],own=table[key],ref_attempts=ref_msgs[key],
               own_attempts=own,ref_action=a,ref_slot=sl,first_legal_points=len(avail),last_legal_first=None,
               endpoint='never_sent' if not own else 'decoded_late' if completion is not None else 'failed',
               ref_batch_start=context(start),branches={})
        if avail:
            i,k=avail[-1]
            x['last_legal_first']=dict(i=i,target=k,ctx=context(steps[i]))
        if seen:
            x['mode']='same_physical'
        elif candidates:
            i=candidates[-1]
            s=steps[i]
            c,v,p=w.KEYS[a]
            group=[k for k in s['menu'] if w.KEYS[k][0]==c]
            other=mode_difference(s['a'],a)
            x.update(mode=other,ctx=context(s),visible=group_counts(s),next_target_inflight=u in s['com'])
            variants={'exact':a}
            if other=='category':
                variants['class_only']=best(s['score'],group)
            if other=='terminal_and_slot':
                variants['ue_only']=best(s['score'],[k for k in group if w.KEYS[k][1]==v])
                variants['slot_only']=best(s['score'],[k for k in group if w.KEYS[k][2]==p])
            x['dials']=variants
            x['branches']={k:measure(i,act) for k,act in variants.items()}
        else:
            bank=start['retry'] if target[2] else start['pending']
            x['mode']=('target_inflight' if u in start['com'] else 'missing_request' if u not in bank
                       else 'other_mask')
            if x['mode']=='target_inflight':
                previous_slot=start['com'][u][0]
                j=indexes[previous_slot,u]
                before=steps[j]
                assert before['b']<b
                x['prior_attempt']=next(v for v in actual['attempts'] if v[:2]==(previous_slot,u))
                x['prior_crc_available_us']=5000*(previous_slot//2)+4500+500*(previous_slot%2)+500
                assert x['prior_crc_available_us']>=5000*b
                opts=[k for k in before['menu'] if w.KEYS[k][1]!=u]
                # Apply the PPO's two-stage greedy decoder on the admissible alternatives.
                probs={k:np.exp(before['score'][k]) for k in opts}
                cats=sorted({w.KEYS[k][0] for k in opts})
                c=max(cats,key=lambda cat:sum(probs[k] for k in opts if w.KEYS[k][0]==cat),default=None)
                alt=best(before['score'],[k for k in opts if w.KEYS[k][0]==c])
                x['prior_choice']=dict(i=j,alt=alt,ctx=context(before))
                x['branches']['avoid_prior']=measure(j,alt)
        losses.append(x)
    repair=Observe(model,True)
    repaired=play(src,repair)
    costs={k:actual[k] for k in ('cost','flows','grants')}
    report=dict(seed=seed,rep=rep,empty=empties,ref_empty=sorted(ref_empty),losses=losses,
        gained=[dict(id=k,own=table[k],ref=ref_table[k],own_attempts=actual_msgs[k],ref_attempts=ref_msgs[k])
                for k in sorted(actual['on']-ref['on'])],
        branch=changes,public_repair=dict(changes=repair.changed,**delta(actual,repaired)),original=costs,
        ref_cost=ref['cost'])
    # Denominator for the hindsight empty-grant selections and the deployable criterion.
    exposure=Counter()
    for sl,u,re,pid,ndi,round_n,seq,ok in actual['attempts']:
        s=steps[indexes[sl,u]]
        a=s['a']
        r=(s['retry'] if re else s['pending'])[u]
        expired=r[2]+20000<wire_us(s['b'],a)
        others=group_counts(s)['older_events']>0
        exposure[f'{int(expired)}_{int(others)}_{int(round_n==0)}']+=1
    report['event_grant_exposures']=exposure
    with gzip.open(path.with_suffix('.part'),'wt',encoding='utf8',compresslevel=4) as f:
        json.dump(report,f,separators=(',',':'))
    path.with_suffix('.part').replace(path)
    return len(changes)


def main():
    w.scaled.setup()
    start=time.monotonic()
    models={}
    for rep in w.base.REPLICAS:
        ck=w.checkpoint(rep,'split_vq',64)
        meta=json.loads((w.OUT/f'train_{rep}_split_vq.json').read_text('utf8'))
        assert w.base.checksum(ck)==meta['weights'][ck.name]
        models[rep]=w.Actor(rep,True)
        models[rep].load_state_dict(torch.load(ck,weights_only=True))
        models[rep].eval()
    hashes={str(p.relative_to(w.base.ROOT)):w.base.checksum(p) for p in
        (Path(__file__),Path(w.__file__),OUT/'PROTOCOL.md',w.OUT/'completion.json')}
    printed=0
    for seed in w.HELD:
        expected=read_expected(seed)
        src=w.base.inputs(seed,500)
        ref=play(src,Observe())
        match(ref,expected[0])
        for rep,model in models.items():
            ctrl=Observe(model)
            actual=play(src,ctrl)
            match(actual,expected[rep])
            printed+=diagnose(seed,rep,src,model,ref,actual,ctrl.steps)
        if (seed-w.HELD.start+1)%4==0:
            print('sources',seed-w.HELD.start+1,'unique forks',printed,flush=True)
    w.base.save(OUT/'run.json',dict(hashes=hashes,seconds=time.monotonic()-start,unique_forks=printed,
        files={p.name:w.base.checksum(p) for p in sorted(OUT.glob('*.json.gz'))}))


if __name__=='__main__':
    main()
