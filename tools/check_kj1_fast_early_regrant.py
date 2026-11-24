"""Fast feedback, early fresh grants and next-batch recourse on frozen K-J1 sources."""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path

import torch

from tools import check_kj1_terminal_recourse as previous
from tools.audit_kj1_window_last_grant import projected_service

w, trace, policy = previous.w, previous.trace, previous.policy
OUT = w.OUT.with_name('industrial_fast_early_regrant_20261117')
ARMS = ('original','deadline','no_regrant','no_debt','full')
OK = previous.RADIO_OK


def expected(seed):
    path = w.OUT/f'held_{seed}.jsonl.gz'
    done = json.loads((w.OUT/'completion.json').read_text('utf8'))
    assert w.base.checksum(path)==done['held_sha256'][path.name]
    with gzip.open(path,'rt') as stream:
        rows = {r['rep']:r for r in map(json.loads,stream) if r['lag']==0 and not r['joint'] and
                (r['arm']=='look' or (r['arm']=='split_vq' and r['node']==64))}
    assert set(rows)=={0,*w.base.REPLICAS}
    return rows


@lru_cache(maxsize=24000)
def matched(rows, protected):
    return projected_service(rows,protected)


def next_value(waiting, risks, protected):
    # Only next-batch service adapts to the outcome; today's other grants stay fixed.
    def value(i, extra):
        if i==len(risks):
            return matched(tuple(sorted((*waiting,*extra))),protected)
        failure, row = risks[i]
        return (1-failure)*value(i+1,extra)+failure*value(i+1,(*extra,row))
    return value(0,())


def retry_risk(g,req,state,batch,ends):
    if g.retry or not previous.crc_before_next(g,state,batch):
        return None
    low = max(req.low_us,g.interval[0]//policy.air.US-20000+1)
    if low>req.high_us:
        return None
    live = (req.high_us-low+1)/(req.high_us-req.low_us+1)
    f = previous.old.fraction((low,req.high_us),ends)[2:]
    if not any(f):
        return None
    return (1-OK[0])*live,tuple(OK[1]*x for x in f)


def nominations(state,hist,g,menu,candidates):
    batch = hist.batch
    ends = policy.previous.window_ends(batch)
    now_required = len(hist.required-state.issued)
    next_required = previous.old.upcoming_required(state,hist)
    assert g.slot%2==0 and not g.retry and previous.crc_before_next(g,state,batch)
    public = {}
    for retry,bank in ((False,state.pending),(True,state.retry_requests)):
        for u,req in bank.items():
            if u not in state.committed and u not in state.issued:
                public[u,retry] = previous.fractions(req,ends)
    events = [h for h in menu.values() if h and h.ue>=12]
    def priority(h):
        f=public[h.ue,h.retry]
        pos=h.slot%2
        return (OK[h.retry]*(f[pos]-f[2]),OK[h.retry]*f[pos],-h.ue,-pos,-int(h.retry))
    ordered = sorted(events,key=priority,reverse=True)
    urgency = {h.ue:priority(h)[:2] for h in candidates}
    best_urgent=max(candidates,key=priority)
    picks={'deadline':g.ue if urgency[g.ue]==urgency[best_urgent.ue] else best_urgent.ue}
    future_waiting = {}
    for (u,retry), f in public.items():
        best=future_waiting.get(u,(0.,0.))
        future_waiting[u]=tuple(max(v,OK[retry]*x) for v,x in zip(best,f[2:]))
    existing_risks = [risk for old,req in state.committed.values()
                      if (risk:=retry_risk(old,req,state,batch,ends))]
    scores={arm:{} for arm in ('full','no_regrant','no_debt')}
    distinct_risk=set()
    for h in candidates:
        risk_h = retry_risk(h,state.pending[h.ue],state,batch,ends)
        distinct_risk.add(round(risk_h[0]*max(risk_h[1]) if risk_h else 0.,10))
        for account_debt in (True,False):
            need = now_required if account_debt else 0
            protected = next_required if account_debt else 0
            space=[51-x for x in state.prbs_used]
            controls=4-len(state.issued)
            used=set()
            risks=list(existing_risks)
            immediate=0.
            for index,grant in enumerate((h,*ordered)):
                u,re=grant.ue,grant.retry
                p=grant.slot%2
                if u in used or (index>0 and not public[u,re][p]):
                    continue
                space[p]-=grant.width
                if not previous.feasible((0,0),space,controls-1,need):
                    space[p]+=grant.width
                    assert grant is not h
                    continue
                controls-=1
                used.add(u)
                immediate+=OK[re]*public[u,re][p]
                if not re:
                    risk=retry_risk(grant,state.pending[u],state,batch,ends)
                    if risk:
                        risks.append(risk)
                if controls==need:
                    break
            rest=tuple(v for u,v in future_waiting.items() if u not in used)
            future=(next_value(rest,risks,protected) if batch<previous.LAST_BATCH else 0.)
            scores['full' if account_debt else 'no_debt'][h.ue]=immediate+future
            if account_debt:
                fixed=matched(tuple(sorted(rest)),protected) if batch<previous.LAST_BATCH else 0.
                scores['no_regrant'][h.ue]=immediate+fixed
    for arm,s in scores.items():
        highest=max(s.values())
        best=[u for u,v in s.items() if highest-v<=previous.EPS]
        picks[arm]=g.ue if g.ue in best else max(best,key=lambda u:(urgency[u],-u))
    return picks,scores,dict(debt=hist.debt,required=[now_required,next_required],
        existing=len(existing_risks),distinct_risk=len(distinct_risk)>1)


class Controller:
    def __init__(self,model,arm):
        self.actor = (w.Controller(model,True) if model is not None else
                      w.look.Controller(w.StationaryPrior(),'look'))
        self.arm=arm
        self.hist=None
        self.opening={}
        self.count=Counter()
        self.prefix=[]
        self.focal=None

    def choose(self,state):
        b=state.tick//policy.air.CYCLE
        if self.hist is None or self.hist.batch!=b:
            self.hist=policy.BatchHistory(state)
            menu,_=self.hist.menu(state)
            self.opening[b]=[(h.ue,h.slot) for h in menu.values() if h and h.retry]
        g=self.actor.choose(state)
        if self.arm!='short' and g and g.ue>=12 and not g.retry and g.slot%2==0:
            menu,opts=previous.choices(state,self.hist,g)
            if len(opts)>1:
                picks,scores,ctx=nominations(state,self.hist,g,menu,opts)
                full=picks['full']
                self.count['multiple']+=1
                self.count['different_recovery_chance']+=ctx['distinct_risk']
                self.count['existing_flight_value']+=ctx['existing']>0
                self.count['required']+=any(ctx['required'])
                for k,u in picks.items():
                    self.count['full_diff_'+k]+=u!=full
                self.count['full_diff_original']+=g.ue!=full
                other=picks['no_regrant']
                clear=full!=other and scores['full'][full]>scores['full'][other]+previous.EPS
                self.count['strict_regrant_difference']+=clear
                gs={h.ue:h for h in opts}
                if clear and self.arm=='original' and self.focal is None:
                    self.focal=dict(prefix=tuple(self.prefix),batch=b,micro=len(state.issued),
                        digest=state.history_digest.hex(),full=gs[full],no_regrant=gs[other],
                        context=ctx,scores=scores,requests={h.ue:previous.old.bounds(state.pending[h.ue])
                                                         for h in opts})
                if self.arm in picks:
                    g=gs[picks[self.arm]]
        if self.arm=='original' and self.focal is None:
            self.prefix.append(g)
        return g


class Fork:
    def __init__(self,model,focal,label):
        self.actor=w.Controller(model,True)
        self.focal,self.label=focal,label
        self.n=0
        self.forced=False

    def choose(self,state):
        k=self.n
        self.n+=1
        prefix=self.focal['prefix']
        if k<len(prefix):
            return prefix[k]
        if k==len(prefix):
            assert state.history_digest.hex()==self.focal['digest']
            grant=self.focal[self.label]
            assert grant in policy.BatchHistory(state).menu(state)[0].values()
            self.forced=True
            return grant
        return self.actor.choose(state)


def census(res,ctrl):
    messages={(r[0],r[1]):r for r in res['events']}
    attempts={(x[0],x[1]):x for x in res['attempts']}
    failures=[]
    counts=[Counter(),Counter()]
    for sl,u,re,_,_,rnd,seq,ok in res['attempts']:
        if re:
            continue
        c=counts[sl%2]
        c['fresh_grants']+=1
        if not rnd:
            c['empty']+=1
            continue
        assert rnd==1
        c['sent']+=1
        if ok:
            continue
        c['crc_fail']+=1
        b=sl//2+1
        msg=messages[u,seq]
        legal=[slot for ue,slot in ctrl.opening.get(b,[]) if ue==u]
        ends=policy.previous.window_ends(b)
        timely=[slot for slot in legal if ends[slot%2]<=msg[3]]
        retry=next((x for slot in legal if (x:=attempts.get((slot,u))) and x[2]),None)
        same=bool(retry and retry[5]==2 and retry[6]==seq)
        delivered=bool(same and retry[7] and msg[-1])
        c['legal']+=bool(legal)
        c['can_meet_original']+=bool(timely)
        c['same_retried']+=same
        c['same_next_on']+=delivered
        c['opportunity_unserved']+=bool(timely and not same)
        c['any_final_on']+=bool(msg[-1])
        assert not delivered or (retry[0] in timely)
        assert sl%2==0 or not legal
        failures.append(dict(ue=u,seq=seq,slot=sl,due=msg[3],legal=legal,timely=timely,
                             retry=retry,final_end=msg[4],final_on=msg[-1]))
    return dict(count=counts,failures=failures)


def evaluate():
    w.scaled.setup()
    models={}
    for rep in w.base.REPLICAS:
        ck=w.checkpoint(rep,'split_vq',64)
        meta=json.loads((w.OUT/f'train_{rep}_split_vq.json').read_text('utf8'))
        assert w.base.checksum(ck)==meta['weights'][ck.name]
        model=w.Actor(rep,True)
        model.load_state_dict(torch.load(ck,weights_only=True))
        models[rep]=model.eval()
    path=OUT/'episodes.jsonl.gz'
    with gzip.open(path.with_suffix('.part'),'wt',encoding='utf8') as stream:
        for seed in w.HELD:
            src=w.base.inputs(seed,0)
            refs=expected(seed)
            ctrl=Controller(None,'short')
            short=trace.play(src,ctrl)
            trace.match(short,refs[0])
            short_census=census(short,ctrl)
            for rep,model in models.items():
                original=previous.baseline(refs[rep])
                row=dict(seed=seed,rep=rep,arms={},fork=None)
                if rep==w.base.REPLICAS[0]:
                    row['short_census']=short_census
                for arm in ARMS:
                    ctrl=Controller(model,arm)
                    res=trace.play(src,ctrl)
                    assert [v[:4] for v in res['events']]==[v[:4] for v in original['events']]
                    if arm=='original':
                        trace.match(res,original)
                        focal=ctrl.focal
                    row['arms'][arm]=dict(vs_short=trace.delta(short,res),vs_original=trace.delta(original,res),
                        counts=ctrl.count,flows=res['flows'],cost=res['cost'])
                    if arm in ('original','full'):
                        row['arms'][arm]['census']=census(res,ctrl)
                if focal:
                    out={}
                    first={}
                    for label in ('full','no_regrant'):
                        ctrl=Fork(model,focal,label)
                        out[label]=trace.play(src,ctrl)
                        assert ctrl.forced
                        g=focal[label]
                        first[label]=next(x for x in out[label]['attempts'] if x[:2]==(g.slot,g.ue))
                    row['fork']={k:v for k,v in focal.items() if k not in ('prefix','full','no_regrant')}
                    row['fork'].update(chosen={l:focal[l].ue for l in out},attempts=first,
                                       delta=trace.delta(out['no_regrant'],out['full']))
                stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            if (seed-w.HELD.start+1)%6==0:
                print('finished sources',seed-w.HELD.start+1,flush=True)
    path.with_suffix('.part').replace(path)


if __name__=='__main__':
    evaluate()
