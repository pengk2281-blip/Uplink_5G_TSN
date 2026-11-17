"""Prospective common data/control budgets for the frozen industrial K-J1 policies."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
import argparse
import gzip
import json
import math
from pathlib import Path
import time

import torch

from tools import eval_kj1_paired_grant as study

base, policy, old = study.base, study.policy, study.old
OUT = study.OUT.with_name("industrial_frozen_quota_20261116")
SEEDS = range(765100, 765124)
N_STATE = base.AIR.SOURCE_END // 10000
STATE_COST = base.PROFILE.state_width * 12
EVENT_COST = base.PROFILE.event_width * 12


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def calibrate():
    path = OUT / "calibration.json"
    if path.exists():
        raise FileExistsError(path)
    original = read(base.OUT / "training.json")["demonstrations"]
    rows = []
    for seed, lag, grants, on in original:
        ctrl = policy.Controller()
        ep, journal = base.rollout(base.inputs(seed, lag), ctrl)
        block = base.capture(ep, journal, ctrl)
        assert len(block["grants"])==grants and sum(r[5] for r in block["messages"][1200:])==on
        states = sum(g[0]<12 for g in block["grants"])
        rows.append(dict(seed=seed, lag=lag, state=states, event=len(block["grants"])-states))
    assert [r["seed"] for r in rows]==list(base.DEMO)
    index = math.ceil(.1*len(rows))-1
    s, e = (sorted(r[k] for r in rows)[index] for k in ("state","event"))
    cap = [s+e, STATE_COST*s+EVENT_COST*e]
    base.save(path, dict(protocol=base.checksum(OUT/"PROTOCOL.md"), rows=rows, S=s, E=e, cap=cap))
    print("calibrated",s,e,cap,flush=True)


@lru_cache(maxsize=8192)
def required_after(first, last_miss):
    count = max(0,N_STATE-first)
    first_skip = max(first,last_miss+policy.WINDOW)
    allowed_skips = max(0,(N_STATE-1-first_skip)//policy.WINDOW+1)
    return count-allowed_skips


class Budget:
    def __init__(self, cap):
        self.left_grants, self.left_data = cap
        self.batch = -1
        self.last_miss = {u:-policy.WINDOW for u in policy.FLEX}
        self.states = set()
        self.floors = {}

    def advance(self, batch):
        if self.batch==batch:
            return
        assert batch==self.batch+1
        for ue in set(policy.dyn.flex_ues(self.batch))-self.states:
            self.last_miss[ue]=self.batch//2
        self.batch=batch
        self.states=set()
        self.floors={}

    def floor(self, served):
        served=frozenset(served)
        if served not in self.floors:
            total=0
            for ue in policy.FLEX:
                first=(self.batch+int(ue//6!=self.batch%2))//2
                first+=int(ue in served)
                total+=required_after(first,self.last_miss[ue])
            self.floors[served]=total
        return self.floors[served]

    def permits(self, states, n_events):
        rest=self.floor(self.states.union(states))
        n=len(states)+rest
        return (n+n_events<=self.left_grants and
                STATE_COST*n+EVENT_COST*n_events<=self.left_data)

    def apply(self, grant):
        if grant is not None:
            self.left_grants-=1
            self.left_data-=grant.width*12
            if grant.ue<12:
                self.states.add(grant.ue)
        assert self.permits((),0)

    def menu(self, original):
        return {i:g for i,g in original.items() if g is None or
                self.permits((g.ue,) if g.ue<12 else (),int(g.ue>=12))}


def constrained_layout(state, history, book):
    batch=history.batch
    initial=study.deadline_layout(state,batch)
    states=[u for u,p,r in initial if u<12]
    if book.permits(states,len(initial)-len(states)):
        return list(initial),False
    ends=policy.previous.window_ends(batch)
    candidates=[]
    for g in state.legal_actions():
        a=(g.ue,g.slot%2,g.retry)
        if g.ue>=12:
            req=(state.retry_requests if g.retry else state.pending)[g.ue]
            now=study.timely_fraction(req,ends[a[1]])
            urg=now-study.timely_fraction(req,ends[2])
        else:
            now=urg=0
        candidates.append((a,g.width,urg,now))
    best=None
    best_plan=None
    preferred=set(initial)
    free=[51-v for v in state.prbs_used]
    for size in range(min(4,book.left_grants,len(candidates))+1):
        for choice in combinations(candidates,size):
            plan=tuple(v[0] for v in choice)
            ues={a[0] for a in plan}
            if len(ues)!=size or not history.required<=ues:
                continue
            states=ues.intersection(policy.FLEX)
            if not book.permits(states,size-len(states)):
                continue
            used=[0,0]
            for a,width,_,_ in choice:
                used[a[1]]+=width
            if any(w>f for w,f in zip(used,free)):
                continue
            score=(sum(v[2] for v in choice),len(states),sum(v[3] for v in choice),
                   -size,len(preferred.intersection(plan)))
            canonical=tuple(sorted(plan,key=lambda a:(a[1],a[0],a[2])))
            if best is None or score>best or (score==best and canonical<best_plan):
                best,best_plan=score,canonical
    assert best_plan is not None
    return list(best_plan),True


class Controller:
    collect=False

    def __init__(self, cap, name, rep):
        self.book=Budget(cap)
        self.name,self.rep=name,rep
        self.picks=[]
        self.stats=Counter()
        self.filtered_batches=set()
        self.replanned=set()
        self.plan=[]

    def choose(self,state):
        b,m=state.tick//old.CYCLE,len(state.issued)
        if b!=self.book.batch:
            self.book.advance(b)
            self.history=policy.BatchHistory(state)
            if self.name=="deadline":
                assert not self.plan
                self.plan,constrained=constrained_layout(state,self.history,self.book)
                if constrained:
                    self.replanned.add(b)
        original,physical=self.history.menu(state)
        menu=self.book.menu(original)
        assert menu
        if len(menu)<len(original):
            self.filtered_batches.add(b)
            self.stats["quota_filtered"]+=1
        if self.name=="deadline":
            if self.plan:
                a=self.plan.pop(0)
                grant=next(g for g in menu.values() if g and (g.ue,g.slot%2,g.retry)==a)
                chosen=policy.action_id(grant)
            else:
                chosen=policy.STOP
        elif len(menu)==1:
            chosen=next(iter(menu))
        else:
            raw,q,mask=policy.encode(state,self.history,menu)
            if self.name!="vqPair":
                q.fill(0)
            with torch.inference_mode():
                scores=study.prefix.MODELS[self.rep,self.name](
                    *(torch.from_numpy(x[None]) for x in (raw,q,mask)))[0]
            chosen=int(scores[0].argmax())
        grant=menu[chosen]
        self.book.apply(grant)
        self.picks.append([b,m,chosen,physical,len(menu),None])
        self.stats["decisions"]+=1
        self.stats["controllable"]+=int(len(menu)>1)
        return grant


def preflight(cap):
    # Compare the floor with the exact binary update/skip recursion near and far from a deadline.
    @lru_cache(None)
    def exact(first,age):
        if first>=N_STATE:
            return 0
        transmit=1+exact(first+1,min(10,age+1))
        return min(transmit,exact(first+1,1)) if age>=10 else transmit
    for i in range(N_STATE+2):
        for age in range(1,12):
            assert required_after(i,i-age)==exact(i,min(10,age))
    for lag in base.CLOCKS:
        src=base.inputs(base.TRAIN[0],lag)
        ids=[[m.ue,m.seq,m.born,m.due] for m in sorted(src[0])]
        for name in ("deadline","bc","noPair","vqPair"):
            rep=base.REPLICAS[0]
            ctrl=study.DeadlineRule() if name=="deadline" else policy.Controller(
                study.prefix.MODELS[rep,name],vq=name=="vqPair")
            ep,j=base.rollout(src,ctrl)
            ref=base.capture(ep,j,ctrl)
            check=Controller((1000,200000),name,rep)
            ep,j=base.rollout(src,check)
            test=base.capture(ep,j,check)
            assert not check.filtered_batches and ref["messages"]==test["messages"]
            assert ref["grants"]==test["grants"] and ref["cost"]==test["cost"]
            tight=Controller(cap,name,rep)
            ep,j=base.rollout(src,tight)
            test=base.capture(ep,j,tight)
            old.audit.metrics(test,ids,src[2])
            assert len(test["grants"])+tight.book.left_grants==cap[0]
            assert test["cost"]["dg_reserved_prb_symbols"]+tight.book.left_data==cap[1]


def business(job):
    seed,cap,deadline=job
    archive=OUT/f"business_{seed}.jsonl.gz"
    with gzip.open(archive,"xt",encoding="utf8",compresslevel=1) as stream:
        rows=0
        for lag in base.CLOCKS:
            src=base.inputs(seed,lag)
            ids=[[m.ue,m.seq,m.born,m.due] for m in sorted(src[0])]
            configs=[(r,n) for r in base.REPLICAS for n in ("bc","noPair","vqPair")]+[(0,"deadline")]
            for rep,name in configs:
                study.scales.budget(deadline)
                ctrl=Controller(cap,name,rep)
                ep,j=base.rollout(src,ctrl)
                block=base.capture(ep,j,ctrl)
                metrics,flows,_=old.audit.metrics(block,ids,src[2])
                assert metrics["locked"]+ctrl.book.left_data==cap[1]
                assert metrics["grants"]+ctrl.book.left_grants==cap[0]
                assert metrics["actual"]<=metrics["locked"] and metrics["fixed"]==800
                old.write_line(stream,[[seed,lag,rep,name],block,metrics,flows,
                                     sorted(ctrl.filtered_batches),sorted(ctrl.replanned)])
                rows+=1
    return [seed,rows,base.checksum(archive)]


def execute():
    calib=read(OUT/"calibration.json")
    t=read(study.OUT/"training.json")
    assert t["status"]=="complete" and calib["protocol"]==base.checksum(OUT/"PROTOCOL.md")
    inputs={str(p.relative_to(base.ROOT)):base.checksum(p) for p in
            (OUT/"PROTOCOL.md",OUT/"calibration.json",Path(__file__).resolve(),Path(study.__file__).resolve())}
    for bank,root in (("files",study.OUT),("inputs",base.ROOT)):
        for n,h in t[bank].items():
            if n.endswith(".pt"):
                p=root/n
                assert base.checksum(p)==h
                inputs[str(p.relative_to(base.ROOT))]=h
    cap=calib["cap"]
    study.setup()
    preflight(cap)
    print("preflight passed",flush=True)
    file=OUT/"run.json"
    if file.exists():
        raise FileExistsError(file)
    start=time.time()
    receipt=dict(status="running",cap=cap,start=start,inputs=inputs,sources=[])
    base.save(file,receipt)
    try:
        with ProcessPoolExecutor(max_workers=4,initializer=study.setup) as pool:
            for row in pool.map(business,[(s,cap,start+15*60) for s in SEEDS]):
                receipt["sources"].append(row)
                base.save(file,receipt)
        assert [r[:2] for r in receipt["sources"]]==[[s,14] for s in SEEDS]
        receipt["status"]="complete"
    except Exception as e:
        receipt.update(status="failed",error=repr(e))
        raise
    finally:
        receipt["seconds"]=time.time()-start
        base.save(file,receipt)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["calibrate","evaluate"])
    args=parser.parse_args()
    if args.stage=="calibrate":
        calibrate()
    else:
        execute()
