"""Replay protected same-batch conflicts with two fixed suffix policies."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from tools import train_kj1_quota_learning as trial

base, policy = trial.base, trial.policy
OUT = trial.OUT.with_name("industrial_contention_rank_20261116")
MODELS = {}


def setup():
    trial.paired.scales.setup()
    for name in ("vq", "bc"):
        MODELS[name] = trial.weights(73, name)


def fits_together(state, history, book, a, b, menu):
    required = history.required - state.issued
    controls = 4 - len(state.issued) - 2
    if controls < len(required) or not book.permits(required | {a.ue}, 1):
        return False
    left = [51 - used for used in state.prbs_used]
    for s in menu.values():
        if not s or s.ue != a.ue:
            continue
        for e in menu.values():
            if not e or e.ue != b.ue or e.retry:
                continue
            space = left.copy()
            space[s.slot % 2] -= s.width
            space[e.slot % 2] -= e.width
            if min(space) >= 0 and policy.room_for_remaining(space, controls, len(required), a.width):
                return True
    return False


def check_exclusion(state, history, book, a, b, menu):
    for first, other in ((a,b), (b,a)):
        for option in menu.values():
            if not option or (option.ue, option.retry) != (first.ue, first.retry):
                continue
            after, balance = deepcopy(state), deepcopy(book)
            after.commit(option)
            balance.apply(option)
            # Once four DCIs are used no subsequent grant is possible.
            if len(after.issued) == 4:
                continue
            legal = balance.menu(history.menu(after)[0])
            assert not any(g and (g.ue,g.retry)==(other.ue,other.retry) for g in legal.values())


def kind(g):
    if g is None:
        return "stop"
    if g.ue < 12:
        return "state"
    return "retry" if g.retry else "new"


def features(state, history, book, menu, actions, raw, q):
    ends = policy.previous.window_ends(history.batch)
    e = menu[actions["E"]]
    result = {}
    for name, action in actions.items():
        g = menu[action]
        alt = kind(g)
        basic = [state.clock.notify_us/500, history.batch/200, len(state.issued)/4,
                 *(float(x) for x in raw[0,42:44]), book.left_grants/trial.CAP[0],
                 book.left_data/trial.CAP[1], int(alt=="state"), int(alt=="retry"),
                 int(alt=="stop"), -1 if g is None else g.slot%2, e.slot%2]
        req = state.pending[e.ue]
        coverage = policy.ppo.opportunity_values(req, ends)
        extra = [*map(float,q[0,7:]), len(state.periodic_inflight_at_start),
                 len(state.committed), len(state.pending), len(state.retry_requests),
                 (req.high_us-req.low_us)/20000,
                 (state.tick//policy.air.US-state.clock.freeze_us-req.high_us)/20000,
                 coverage[e.slot%2],coverage[2], *map(float,q[action,:7])]
        result[name] = [basic, extra]
    return result


class Scan(trial.Actor):
    def __init__(self, seed, lag, half):
        super().__init__(teacher=True)
        self.seed, self.lag, self.half = seed, lag, half
        self.census = Counter()
        self.batches = defaultdict(set)

    def choose(self, state):
        self.public = state
        return super().choose(state)

    def emit(self, batch, micro, chosen, menu, physical):
        if 90*self.half <= batch < 90*(self.half+1):
            self.inspect(batch,micro,chosen,menu)
        return super().emit(batch,micro,chosen,menu,physical)

    def inspect(self,b,m,chosen,menu):
        state, history = self.public, self.history
        self.census["positions"] += 1
        states = [(s,g) for s,g in menu.items() if g and g.ue<12 and g.ue not in history.required]
        fresh = [(e,g) for e,g in menu.items() if g and g.ue>=12 and not g.retry]
        pairs = [(s,e) for s,a in states for e,h in fresh if a.slot==h.slot]
        if not pairs:
            return
        self.census["same_slot"] += 1
        self.batches["same_slot"].add(b)
        strict = [(s,e) for s,e in pairs if not fits_together(state,history,self.book,menu[s],menu[e],menu)]
        if not strict:
            return
        self.census["exclusive"] += 1
        self.batches["exclusive"].add(b)
        rank = trial.trace_hash([self.seed,self.lag,b,m])
        if self.selected and rank >= self.selected["rank"]:
            return
        s,e = min(strict,key=lambda pair:(chosen not in pair,pair))
        check_exclusion(state,history,self.book,menu[s],menu[e],menu)
        raw,q,mask = policy.encode(state,history,menu)
        balances = [self.book.left_grants/trial.CAP[0],self.book.left_data/trial.CAP[1],1-b/trial.END_BATCHES]
        x = np.concatenate((raw,np.broadcast_to(np.asarray(balances,np.float32),(len(raw),3))),axis=1)
        with torch.inference_mode():
            logits = MODELS["vq"](*(torch.from_numpy(arr[None]) for arr in (x,q,mask)))[0][0]
        ordered = sorted(menu,key=lambda a:(-float(logits[a]),a))
        actions = dict(S=s,E=e)
        third = next((a for a in ordered if a not in (s,e)),None)
        if third is not None:
            actions["T"] = third
        grants = {n:None if menu[a] is None else [menu[a].ue,menu[a].slot%2,kind(menu[a])]
                  for n,a in actions.items()}
        self.selected = dict(rank=rank,pos=[b,m],history=state.history_digest.hex(),menu=sorted(menu),
            balance=self.balance(),actions=list(actions.values()),named=actions,grants=grants,
            prefix=[d[:3] for d in self.picks],top=next(n for n,a in actions.items() if a==ordered[0]),
            features=features(state,history,self.book,menu,actions,raw,q),debt=history.debt,
            required=sorted(history.required-state.issued),teacher=chosen)


def source_job(job):
    seed,lag,half,deadline=job
    scan=Scan(seed,lag,half)
    trial.execute(seed,lag,scan)
    case=scan.selected
    census=dict(scan.census,**{k+"_batches":len(v) for k,v in scan.batches.items()})
    if case is None:
        return dict(seed=seed,lag=lag,census=census,case=None)
    sides={}
    path=OUT/f"source_{seed}.jsonl.gz"
    with gzip.open(path,"xt",encoding="utf8",compresslevel=1) as f:
        for suffix,model in MODELS.items():
            sides[suffix]={}
            for name,action in case["named"].items():
                trial.paired.scales.budget(deadline)
                actor=trial.Actor(model,vq=suffix=="vq",case=case,forced=action)
                block,_,met,flows=trial.execute(seed,lag,actor)
                assert actor.focus is not None
                assert actor.picks[len(case["prefix"])][:3]==[*case["pos"],action]
                assert [d[:3] for d in actor.picks[:len(case["prefix"])]]==case["prefix"]
                layout=sorted([u,s%2,w,r] for u,s,_,w,_,_,r in block["grants"] if s//2==case["pos"][0])
                su,eu=(case["grants"][n][0] for n in ("S","E"))
                assert not (any(g[0]==su for g in layout) and any(g[0]==eu and not g[3] for g in layout))
                if suffix=="vq":
                    raw,q,mask=actor.focus[:3]
                    with torch.inference_mode():
                        scores=model(*(torch.from_numpy(a[None]) for a in (raw,q,mask)))[0][0]
                    assert int(scores.argmax())==case["named"][case["top"]]
                sides[suffix][name]=dict(metrics={k:met[k] for k in
                    ("on","actual","locked","grants","flex","fixed","events","empty","on_open")},
                    flows=flows,layout=layout)
                trial.old.write_line(f,[[seed,lag,suffix,name,action],block])
    return dict(seed=seed,lag=lag,census=census,case=case,sides=sides,archive=base.checksum(path))


def main():
    target=OUT/"results.json"
    if target.exists() or any(OUT.glob("source_*.gz")):
        raise FileExistsError(OUT)
    prior=trial.quota.read(trial.OUT/"training.json")
    files={}
    for name in ("vq_73.pt","bc_73.pt"):
        files[name]=base.checksum(trial.OUT/name)
        assert prior["files"][name]==files[name]
    start=time.time()
    jobs=[(s,base.CLOCKS[i%2],i//2%2,start+900) for i,s in enumerate(base.TRAIN)]
    with ProcessPoolExecutor(max_workers=4,initializer=setup) as pool:
        rows=list(pool.map(source_job,jobs))
    assert [r["seed"] for r in rows]==list(base.TRAIN)
    base.save(target,dict(protocol=base.checksum(OUT/"PROTOCOL.md"),weights=files,
                          code=base.checksum(Path(__file__)),rows=rows,seconds=time.time()-start))
    print("sources",len(rows),"with conflict",sum(r["case"] is not None for r in rows),flush=True)


if __name__=="__main__":
    main()
