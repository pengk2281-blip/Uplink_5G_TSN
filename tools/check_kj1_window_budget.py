"""Continuous window-contract accounting on the existing industrial development seeds."""
from collections import Counter
import csv
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path

from tools import run_kj1_periodic_dynamic as base
from tools.audit_kj1_periodic_dynamic import FLEX
from r20_6g_tsn.research import kj1_periodic_dynamic_v1 as dyn

OUT = base.OUT.parent / 'kj1_window_budget_v1_20261115'


class View:
    def __init__(self, state, required):
        self.state = state
        self.previous_timely = {u: False for u in required}

    def __getattr__(self, name):
        return getattr(self.state, name)


class WindowPolicy:
    def __init__(self, k, selective):
        self.k, self.selective = k, selective
        self.tick, self.queue, self.batches = None, [], []

    def choose(self, s):
        if self.tick != s.tick:
            assert not self.queue
            self.tick = s.tick
            b = s.tick // base.AIR.CYCLE
            n = b // 2
            optional = dyn.flex_ues(b)
            required = [u for u in optional if self.k is None or any(
                not s.state_history[u,i] for i in range(max(0,n-self.k+1),n))]
            normal = base.joint_plans(View(s, required))[True]
            all_states = normal if len(required)==len(optional) else base.joint_plans(View(s,optional))[True]
            extra = {u for u,_,_ in normal if u>=12} - {u for u,_,_ in all_states if u>=12}
            evidence = []
            for u,pos,retry in normal:
                if u in extra:
                    req = (s.retry_requests if retry else s.pending)[u]
                    evidence.append([u,pos,retry,req.low_us,req.high_us])
            certain = any((r[4]+20000)*1000 < base.destination(2*b+2,0) for r in evidence)
            chosen = all_states if self.selective and not certain else normal
            self.queue = list(chosen)
            self.batches.append(dict(batch=b, last=dict(s.previous_timely), actual=chosen,
                                     ordinary=normal, keep_all=all_states, extra=evidence, required=required))
        if not self.queue:
            return None
        u,pos,retry=self.queue.pop(0)
        return next(g for g in s.legal_actions() if (g.ue,g.slot%2,g.retry)==(u,pos,retry))


def summarize(journal, attempts, k):
    counts=Counter()
    flows={}
    last_events=set()
    successes={(r[1],r[6]):r[0] for r in attempts if r[7]}
    for u in range(12):
        flags=[journal[u,n][3] for n in range(100)]
        misses=[i for i,ok in enumerate(flags) if not ok]
        worst=max(sum(not v for v in flags[i:i+k]) for i in range(101-k)) if k else len(misses)
        doubles=sum(not (a or b) for a,b in zip(flags,flags[1:]))
        flows[u]=[sum(flags),doubles,worst]
        if u in FLEX:
            counts['flex_timely']+=sum(flags)
        else:
            assert all(flags)
    for key,(_,due,end,ok,_) in journal.items():
        if key[0]>=12 and ok:
            counts['events']+=1
            if base.destination((successes[key]//2+1)*2,0)>due*1000:
                last_events.add(key)
    counts['last_batch_events']=len(last_events)
    return counts, flows, last_events


def main():
    profiles=dyn.Profile.create('control',7,fixed=False)
    archived={}
    with gzip.open(base.OUT/'episodes.jsonl.gz','rt',encoding='utf8') as f:
        for key,stats,attempts,jrows in map(json.loads,f):
            if key[2] in ('fixed','history'):
                archived[tuple(key)]=(stats,attempts,{(r[0],r[1]):tuple(r[2:]) for r in jrows})
    summary=[]
    with gzip.open(OUT/'traces.jsonl.gz','xt',encoding='utf8',compresslevel=2) as log, (OUT/'event_changes.csv').open('x',encoding='utf8',newline='') as cf:
        changes=csv.writer(cf)
        changes.writerow('lag_us seed reference target ue seq born_us due_us effect ref_end_ns target_end_ns last_batch_in_timely_arm'.split())
        for seed in range(104000,104024):
            source=base.make_traffic('control',seed)
            radio=base.h.Radio(seed+100000,Fraction(7382,82608),Fraction(1,7380))
            for lag in (0,500):
                clock=base.h.cross.Clock('freeze_500',notify_us=lag,freeze_us=500)
                arms={}
                for name,k,sel in [('fixed',None,False),('all',None,False)]+[
                        (f'{prefix}{w}',w,conservative) for w in (2,3,10)
                        for prefix,conservative in [('H',False),('C',True)]]:
                    direct=0
                    if name=='fixed':
                        stats,attempts,j=archived[lag,seed,'fixed']
                        cost=stats['cost']
                    else:
                        policy=WindowPolicy(k,sel)
                        ep=dyn.Episode(profiles, sorted(source[0]+source[1]),policy,clock,radio)
                        while not ep.complete:
                            ep.step()
                        ends=ep.result()
                        j={(m.ue,m.seq):(m.born,m.due,t,ok,ep.runtime.egress.always_open.get(m)) for m,(t,ok) in ends.items()}
                        attempts=ep.runtime.attempts
                        cost=dict(ep.runtime.resource)
                        for row in policy.batches:
                            gs=ep.runtime.grants_by_batch.get(row['batch'],())
                            row['grants']=[[g.ue,g.slot,g.rb,g.width,g.ndi,g.pid,g.retry] for g in gs]
                            direct+=row['actual']!=row['ordinary']
                        journal=[[u,n,*v] for (u,n),v in sorted(j.items())]
                        if name=='H2':
                            old,att,end=archived[lag,seed,'history']
                            assert attempts==[tuple(a) for a in att] and j==end and Counter(cost)==Counter(old['cost'])
                        log.write(json.dumps([[lag,seed,name],cost,attempts,journal,policy.batches],separators=(',',':'))+'\n')
                    counts,flows,last=summarize(j,attempts,k)
                    assert all(v[1]==0 and v[2]<=int(k is not None) for v in flows.values())
                    arms[name]=j,last
                    summary.append(dict(seed=seed,lag=lag,arm=name,counts=dict(counts),flows=flows,cost=cost,direct=direct))
                for target in sorted(arms.keys()-{'fixed'}):
                    refs=['fixed'] if target=='all' else ['fixed','all']
                    if target.startswith('C'):
                        refs.append('H'+target[1:])
                    for ref in refs:
                        a,la=arms[ref]
                        z,lz=arms[target]
                        for (u,n),r in a.items():
                            s=z[u,n]
                            assert r[:2]==s[:2]
                            if u>=12 and r[3]!=s[3]:
                                changes.writerow([lag,seed,ref,target,u,n,*s[:2],'saved' if s[3] else 'lost',
                                                  r[2],s[2],int((u,n) in (lz if s[3] else la))])
    (OUT/'sources.json').write_text(json.dumps(summary,separators=(',',':')),encoding='utf8')
    receipt={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
             (Path(__file__),Path(base.__file__),Path(dyn.__file__),OUT/'PROTOCOL.md',OUT/'sources.json',OUT/'event_changes.csv',OUT/'traces.jsonl.gz')}
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
