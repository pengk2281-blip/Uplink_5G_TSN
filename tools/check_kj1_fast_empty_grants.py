"""Public empty-grant diagnostics and paired, frozen TSN endpoint replays."""
from collections import Counter
import gzip
import json
from pathlib import Path

import torch

from tools import check_kj1_fast_early_regrant as fast
from tools.summarize_kj1_terminal_recourse import delivered

w, trace, policy = fast.w,fast.trace,fast.policy
OUT=w.OUT.with_name('industrial_fast_empty_grants_20261117')
TTL=20000


def signal(state,hist,g,parents):
    cutoff=state.tick//policy.air.US-state.clock.freeze_us
    end=policy.previous.window_ends(hist.batch)[g.slot%2]
    start=g.interval[0]//policy.air.US
    parent=None
    live=1.
    recent=False
    if g.retry:
        assert g.ue in state.retry_requests
        previous,req=parents[g.ue]
        tx,finish=(ns//policy.air.US for ns in previous.interval)
        ready=finish+state.clock.notify_us
        assert ready<cutoff and g.ue not in state.committed
        low=max(req.low_us,tx-TTL+1)
        live=max(0,req.high_us-low+1)/(req.high_us-req.low_us+1)
        pending=state.pending.get(g.ue)
        recent=bool(pending and pending.first_us>tx and pending.high_us+TTL>=end)
        parent=dict(slot=previous.slot,tx=tx,ready=ready,live=live)
    else:
        req=state.pending[g.ue]
    late=req.high_us+TTL<end and not recent
    ambiguous=(g.retry and 1.-live>live*float(w.base.EVENT_RATE) and not recent)
    return dict(late=late,ambiguous=ambiguous,recent=recent,parent=parent,
                origin=[req.first_us,req.low_us,req.high_us],wire=end,start=start,cutoff=cutoff,
                old_inflight=sum(h.slot//2<hist.batch for h,_ in state.committed.values()),
                current_inflight=sum(h.slot//2==hist.batch for h,_ in state.committed.values()))


def flagged(facts,criterion):
    return facts['late'] or (criterion=='main' and facts['ambiguous'])


def alternatives(state,hist,g,menu,parents,criterion):
    end=policy.previous.window_ends(hist.batch)
    events=[]
    states=[]
    for code,h in menu.items():
        if h is None or h.ue==g.ue:
            continue
        if h.ue<12:
            states.append((h.ue in hist.required,h.slot==g.slot,-code,code))
            continue
        req=(state.retry_requests if h.retry else state.pending)[h.ue]
        f=fast.previous.fractions(req,end)
        pos=h.slot%2
        if f[pos]>0 and not flagged(signal(state,hist,h,parents),criterion):
            events.append((h.slot==g.slot,f[pos]-f[2],f[pos],-h.ue,-code,code))
    event=max(events)[-1] if events else None
    periodic=max(states)[-1] if states else None
    return event,periodic,policy.STOP if policy.STOP in menu else None


class Observer:
    def __init__(self,model,arm,criterion=None,trace_all=False):
        self.base=fast.Controller(model,arm)
        self.parents={}
        self.criterion=criterion
        self.trace_all=trace_all
        self.prefix=[]
        self.records={}
        self.changes=[]

    def choose(self,state):
        g=self.base.choose(state)
        hist=self.base.hist
        if g and g.ue>=12:
            facts=signal(state,hist,g,self.parents)
            material=self.trace_all or (self.criterion and flagged(facts,self.criterion))
            if material:
                menu,_=hist.menu(state)
                event,periodic,stop=alternatives(state,hist,g,menu,self.parents,self.criterion or 'main')
                swap=event if event is not None else periodic
                point=dict(i=len(self.prefix),b=hist.batch,m=len(state.issued),digest=state.history_digest.hex(),
                    proposal=policy.action_id(g),menu=sorted(menu),swap=swap,stop=stop,signal=facts)
                if self.trace_all:
                    self.records[g.slot,g.ue,g.retry]=point
                if self.criterion:
                    alt=event if event is not None else stop if stop is not None else periodic
                    if alt is not None:
                        self.changes.append(dict(b=hist.batch,m=point['m'],old=point['proposal'],new=alt,
                            reason='late' if facts['late'] else 'ambiguous',recent=facts['recent']))
                        g=menu[alt]
        if g and g.ue>=12 and not g.retry:
            self.parents[g.ue]=g,state.pending[g.ue]
        if self.trace_all:
            self.prefix.append(g)
        return g


class Branch:
    def __init__(self,model,prefix,point,code):
        self.after=fast.Controller(model,'full')
        self.prefix,self.point,self.code=prefix,point,code
        self.n=0
        self.forced=False

    def choose(self,state):
        i=self.n
        self.n+=1
        if i<self.point['i']:
            return self.prefix[i]
        if i==self.point['i']:
            assert state.history_digest.hex()==self.point['digest'] and len(state.issued)==self.point['m']
            menu,_=policy.BatchHistory(state).menu(state)
            assert sorted(menu)==self.point['menu'] and self.code in menu
            self.forced=True
            return menu[self.code]
        return self.after.choose(state)


def empty_set(res):
    return {tuple(a[:3]) for a in res['attempts'] if a[5]==0}


def origin_audit(full,short,ctrl):
    empties=empty_set(full)
    reference=empty_set(short)
    confidence=Counter()
    labels=[]
    for slot,u,re,_,_,rnd,seq,ok in full['attempts']:
        rec=ctrl.records[slot,u,re]
        facts=rec['signal']
        typ='retry' if re else 'fresh'
        empty=rnd==0
        on=bool(ok and (u,seq) in full['on'])
        for name,test in [('all',True),('late',facts['late']),('ambiguous',facts['ambiguous']),
                          ('main',flagged(facts,'main')),('other_inflight',facts['old_inflight']>0)]:
            if test:
                for label,n in [('n',1),('empty',empty),('nonempty',not empty),('on',on)]:
                    confidence[typ+'/'+name+'/'+label]+=n
        if empty or flagged(facts,'main'):
            labels.append(dict(slot=slot,ue=u,retry=re,round=rnd,seq=seq,ok=bool(ok),on=on,
                               shared=(slot,u,re) in reference,**rec))
    return dict(early_only=sorted(empties-reference),short_only=sorted(reference-empties),
                common=sorted(empties&reference),classification=confidence,labels=labels)


def replay_row(src,model,rep,seed,short,saved,archive):
    own=fast.previous.baseline(saved[rep])
    baseline=Observer(model,'full',trace_all=True)
    base=trace.play(src,baseline)
    prior=archive['arms']['full']
    assert base['cost']==prior['cost'] and base['flows']==prior['flows']
    assert delivered(short['on'],prior['vs_short'])==base['on']
    assert [v[:4] for v in base['events']]==[v[:4] for v in own['events']]
    diag=origin_audit(base,short,baseline)
    forks=[]
    for key in diag['early_only']:
        point=baseline.records[tuple(key)]
        for dial in ('swap','stop'):
            code=point[dial]
            if code is None:
                continue
            branch=Branch(model,baseline.prefix,point,code)
            res=trace.play(src,branch)
            assert branch.forced
            forks.append(dict(key=key,kind=dial,alt=code,delta=trace.delta(base,res)))
    arms={}
    for name,arm,criterion in [('main','full','main'),('expiry','full','late'),
                               ('matched','no_regrant','main')]:
        ctrl=Observer(model,arm,criterion)
        res=trace.play(src,ctrl)
        assert [v[:4] for v in res['events']]==[v[:4] for v in own['events']]
        arms[name]=dict(vs_short=trace.delta(short,res),vs_full=trace.delta(base,res),
            cost=res['cost'],flows=res['flows'],changes=ctrl.changes,
            empty=sorted(empty_set(res)),census=fast.census(res,ctrl.base)['count'])
    return dict(rep=rep,seed=seed,diagnosis=diag,forks=forks,arms=arms)


def main():
    w.scaled.setup()
    old=fast.OUT/'episodes.jsonl.gz'
    hashes=json.loads((fast.OUT/'audit.json').read_text('utf8'))['sha256']
    assert w.base.checksum(old)==hashes[str(old.relative_to(w.base.ROOT))]
    with gzip.open(old,'rt') as fp:
        archive={(r['seed'],r['rep']):r for r in map(json.loads,fp)}
    models={}
    for rep in w.base.REPLICAS:
        ck=w.checkpoint(rep,'split_vq',64)
        meta=json.loads((w.OUT/f'train_{rep}_split_vq.json').read_text('utf8'))
        assert w.base.checksum(ck)==meta['weights'][ck.name]
        model=w.Actor(rep,True)
        model.load_state_dict(torch.load(ck,weights_only=True))
        models[rep]=model.eval()
    path=OUT/'episodes.jsonl.gz'
    with gzip.open(path.with_suffix('.part'),'wt',encoding='utf8') as dst:
        for seed in w.HELD:
            src=w.base.inputs(seed,0)
            saved=fast.expected(seed)
            short=trace.play(src,fast.Controller(None,'short'))
            trace.match(short,saved[0])
            for rep,model in models.items():
                row=replay_row(src,model,rep,seed,short,saved,archive[seed,rep])
                dst.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            if (seed-w.HELD.start+1)%6==0:
                print('completed sources',seed-w.HELD.start+1,flush=True)
    path.with_suffix('.part').replace(path)


if __name__=='__main__':
    main()
