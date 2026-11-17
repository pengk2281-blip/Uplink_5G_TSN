"""Matched complete counterfactuals for fresh-event choice versus temporary quota reservation."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import json
from pathlib import Path
import time

from tools import review_kj1_first_tx_opportunity as parent

age, trial, base, policy, air = parent.age, parent.trial, parent.base, parent.policy, parent.air
OUT = parent.OUT.with_name("industrial_swap_or_reserve_20261117")
RELEASE = 184
COST = trial.quota.EVENT_COST
TAIL_US = RELEASE*5000+500


def rank(*items):
    return trial.trace_hash(items)


def number(*items):
    return int(rank(*items)[:12],16)


def read_gz(path):
    with gzip.open(path,"rt",encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def coverage(req, ns):
    first = (ns+999)//1000-20000
    return max(0,req.high_us-max(first,req.low_us)+1)/(req.high_us-req.low_us+1)


def window(req,slot):
    t = (slot//2+1)*air.CYCLE
    now = coverage(req,air.wire_finish(t+(slot%2)*air.SLOT,False))
    later = coverage(req,air.wire_finish(t+air.CYCLE,False))
    return [now,later,now-later]


def is_fresh(g):
    return g is not None and g.ue>=12 and not g.retry


def describe(actor, st, b, m, a, alternative, menu, mode):
    original = menu[a]
    donor = window(st.pending[original.ue],original.slot)
    alt = menu[alternative]
    candidate = window(st.pending[alt.ue],alt.slot) if alt else [0.0]*3
    book = actor.book
    floor = book.floor(book.states)
    headroom = min(book.left_grants-floor,(book.left_data-floor*trial.quota.STATE_COST)//COST)
    demand = len(st.pending)+12*max(0,200-b)*5000/35000
    h = actor.history
    vq = [sum(h.debt[u] for u in h.due),sum(d for u,d in h.debt.items() if u not in h.due),
          len(h.required-st.issued),len(st.committed),len(st.periodic_inflight_at_start),len(st.retry_requests)]
    simple = candidate[2]>donor[2] if mode=="swap" else donor[1]>=.5 and demand>headroom
    return dict(pos=[b,m],prefix=st.history_digest.hex(),balance=actor.balance(),menu=sorted(menu),
                actions=[a,alternative],donor=[original.ue,original.slot],
                candidate=[alt.ue,alt.slot] if alt else None,donor_window=donor,alt_window=candidate,
                current_budget_floor=floor,event_capacity=headroom,expected_demand=demand,
                simple=simple,raw=[*donor,*candidate,b,len(st.pending),headroom,demand-headroom],
                vq=vq)


class Scan(trial.Actor):
    """Collect prospective choices without changing a single original policy decision."""
    def __init__(self, key, jobs):
        super().__init__(parent.MODELS[key[2]],vq=True)
        self.jobs=jobs
        self.found={}
        self.swap_start=5+number("swap_start",*key)%160
        self.reserve_start=10+number("reserve_start",*key)%70

    def choose(self, st):
        self.st=st
        return super().choose(st)

    def public_swap(self, b, m, selected, menu):
        st=self.st
        alts=[(i,g) for i,g in menu.items() if is_fresh(g) and g.ue!=selected.ue and g.slot==selected.slot
              and window(st.pending[g.ue],g.slot)[0]>0]
        if not alts:
            return None
        if m<3:
            shadow,book=deepcopy(st),deepcopy(self.book)
            book.apply(selected)
            shadow.commit(selected)
            left=book.menu(self.history.menu(shadow)[0])
            still={g.ue for g in left.values() if is_fresh(g) and window(st.pending[g.ue],g.slot)[0]>0}
            alts=[pair for pair in alts if pair[1].ue not in still]
        def order(item):
            i,g=item
            now,_,urg=window(st.pending[g.ue],g.slot)
            return (-urg,-now,st.pending[g.ue].high_us,i)
        return min(alts,key=order)[0] if alts else None

    def emit(self,b,m,a,menu,n):
        g=menu[a]
        for job in self.jobs:
            ident=job["id"]
            if ident in self.found or not is_fresh(g):
                continue
            mode=job["mode"]
            if mode=="reserve":
                if not self.reserve_start<=b<100 or m!=3 or policy.STOP not in menu:
                    continue
                alt=policy.STOP
            elif job["set"]=="mechanism":
                original=job["case"]["last"]
                if original["pos"]!=[b,m]:
                    continue
                assert original["action"]==a and original["prefix"]==self.st.history_digest.hex()
                alt=original["alternative"]
                assert is_fresh(menu[alt]) and menu[alt].slot==g.slot
            else:
                if b<self.swap_start:
                    continue
                alt=self.public_swap(b,m,g,menu)
                if alt is None:
                    continue
            self.found[ident]=describe(self,self.st,b,m,a,alt,menu,mode)
        return super().emit(b,m,a,menu,n)


class Change(trial.Actor):
    def __init__(self,key,site,mode):
        super().__init__(parent.MODELS[key[2]],vq=True)
        self.site,self.mode=site,mode
        self.fired=self.held=self.released=False
        self.first_marginal=None
        self.unlock=None

    def choose(self,st):
        self.st=st
        b=st.tick//air.CYCLE
        if self.held and b==RELEASE:
            self.book.left_grants+=1
            self.book.left_data+=COST
            self.held=False
            self.released=True
            self.unlock=self.balance()
        return super().choose(st)

    def emit(self,b,m,a,menu,n):
        site=self.site
        if [b,m]==site["pos"]:
            assert not self.fired and self.st.history_digest.hex()==site["prefix"]
            assert self.balance()==site["balance"] and sorted(menu)==site["menu"] and a==site["actions"][0]
            a=site["actions"][1]
            if self.mode=="reserve":
                assert m==3 and a==policy.STOP and self.book.permits((),1)
                self.book.left_grants-=1
                self.book.left_data-=COST
                assert self.book.permits((),0)
                self.held=True
            self.fired=True
        g=menu[a]
        if self.released and self.first_marginal is None and g:
            states=(g.ue,) if g.ue<12 else ()
            if not self.book.permits(states,int(g.ue>=12)+1):
                self.first_marginal=[b,m,g.ue,g.slot,int(g.retry)]
        return super().emit(b,m,a,menu,n)


def cohorts(rows):
    ordered=sorted(age.NEW,key=lambda s:rank("split",s))
    dev=set(ordered[:12])
    hold=sorted(set(ordered)-dev)
    jobs=[]
    def add(key,mode,subset,case=None):
        jobs.append(dict(id=len(jobs),key=list(key),mode=mode,set=subset,case=case))
    for lag in base.CLOCKS:
        pool=[r for r in rows if r["key"][0] in dev and r["key"][1]==lag]
        swaps=sorted([r for r in pool if r["class"]=="fresh_event"],key=lambda r:rank("swap",*r["key"]))
        tails={tuple(r["key"][:3]) for r in pool if r["class"]=="blocked_by_quota"}
        assert len(swaps)>=16 and len(tails)>=14
        for r in swaps[:16]:
            add(r["key"][:3],"swap","mechanism",r)
        for k in sorted(tails,key=lambda k:rank("reserve",*k))[:14]:
            add(k,"reserve","mechanism")
        for seed in hold:
            rep=trial.REPS[number("rep",seed,lag)%len(trial.REPS)]
            for mode in ("swap","reserve"):
                add((seed,lag,rep),mode,"held")
    return sorted(dev),hold,jobs


def scan(job):
    seed,jobs,parent_sha,until=job
    assert base.checksum(age.OUT/f"business_{seed}.jsonl.gz")==parent_sha
    data=parent.archive(seed)
    by_key=defaultdict(list)
    for j in jobs:
        by_key[tuple(j["key"])].append(j)
    anchors={}
    for key,group in by_key.items():
        assert time.time()<until
        _,lag,rep=key
        ctrl=Scan(key,group)
        block,_,_,_=trial.execute(seed,lag,ctrl)
        assert trial.trace_hash(block)==trial.trace_hash(data[lag,rep][0])
        anchors.update(ctrl.found)
        assert all(j["id"] in ctrl.found for j in group if j["case"])
    return anchors


def target_outcome(block, key):
    ue,seq=key
    r,= (row for row in block["messages"] if row[:2]==[ue,seq])
    tx=[row for row in block["attempts"] if row[1]==ue and row[6]==seq]
    return dict(id=[ue,seq],on=r[5],end=r[4],first=tx[0][:3] if tx else None)


def settle(job,site,fact,old,block,met,ctrl,rule,blocked):
    b,m=site["pos"] if site else [-1,-1]
    if site:
        p=next(i for i,d in enumerate(fact["decisions"]) if d[:2]==[b,m])
        assert block["decisions"][:p]==fact["decisions"][:p] and block["decisions"][p][2]==site["actions"][1]
    assert met["fixed"]==old["fixed"]==800
    base.verify_contract(block["messages"])
    delta={f:met[f]-old[f] for f in ("on","actual","locked","grants","flex","fixed")}
    changes={f:[] for f in ("event_saved","event_lost","state_saved","state_lost")}
    early=0
    for x,y in zip(fact["messages"],block["messages"]):
        assert x[:4]==y[:4]
        if x[5]!=y[5]:
            typ="event" if x[0]>=12 else "state"
            changes[typ+("_saved" if y[5] else "_lost")].append(x[:2])
            if x[0]>=12 and x[3]<=TAIL_US:
                early+=y[5]-x[5]
    for name,typ in (("on","event"),("flex","state")):
        assert delta[name]==len(changes[typ+"_saved"])-len(changes[typ+"_lost"])
    targets=[target_outcome(block,t) for t in blocked]
    donor=alt=None
    if site:
        def first(ledger,pair):
            u,s=pair
            r,=(x for x in ledger["attempts"] if x[0]==s and x[1]==u)
            return [u,r[6]] if r[6] is not None else None
        identity=first(fact,site["donor"])
        donor=identity and [target_outcome(fact,identity),target_outcome(block,identity)]
        if job["mode"]=="swap":
            identity=first(block,site["candidate"])
            alt=identity and [target_outcome(fact,identity),target_outcome(block,identity)]
            if job["case"]:
                assert identity==job["case"]["key"][-2:] and not alt[0]["first"]
    return dict(id=job["id"],key=job["key"],mode=job["mode"],set=job["set"],site=site,
        delta=delta,changes=changes,early=early,late=delta["on"]-early,donor=donor,alt=alt,blocked=targets,
        marginal=ctrl.first_marginal if ctrl else None,unlock=ctrl.unlock if ctrl else None,
        original={k:old[k] for k in delta},deadline={k:rule[k] for k in delta},
        trace=trial.trace_hash(block),baseline=trial.trace_hash(fact))


def execute(job):
    seed,jobs,until=job
    data=parent.archive(seed)
    result=[]
    with gzip.open(OUT/f"source_{seed}.jsonl.gz","wt",encoding="utf8",compresslevel=2) as stream:
        for j in jobs:
            assert time.time()<until
            _,lag,rep=j["key"]
            fact,old=data[lag,rep]
            site=j["site"]
            if site:
                ctrl=Change(j["key"],site,j["mode"])
                block,_,met,_=trial.execute(seed,lag,ctrl)
                assert ctrl.fired and not ctrl.held and ctrl.released==(j["mode"]=="reserve")
                stream.write(json.dumps([j["id"],block],separators=(",",":"))+"\n")
            else:
                ctrl,block,met=None,fact,old
            result.append(settle(j,site,fact,old,block,met,ctrl,data[lag,0][1],j["blocked"]))
    return result


def main():
    receipt=OUT/"receipt.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    proto=base.checksum(OUT/"PROTOCOL.md")
    par=age.read(parent.OUT/"receipt.json")
    assert par["status"]=="complete" and base.checksum(parent.OUT/"census.jsonl.gz")==par["files"]["census.jsonl.gz"]
    ev=age.read(age.OUT/"evaluation.json")
    tr=age.read(age.OUT/"training.json")
    assert par["parent"]==base.checksum(age.OUT/"evaluation.json") and ev["training"]==base.checksum(age.OUT/"training.json")
    for a in tr["arms"]:
        if a["arm"]=="vq":
            assert a["model"]==base.checksum(age.OUT/f"vq_{a['rep']}.pt")
    rows=[r for r in read_gz(parent.OUT/"census.jsonl.gz") if r["class"] in ("fresh_event","blocked_by_quota")]
    assert Counter(r["class"] for r in rows)=={"fresh_event":346,"blocked_by_quota":296}
    blocked=defaultdict(list)
    for r in rows:
        if r["class"]=="blocked_by_quota":
            blocked[tuple(r["key"][:3])].append(r["key"][-2:])
    dev,hold,jobs=cohorts(rows)
    start=time.time()
    until=start+1080
    with ProcessPoolExecutor(max_workers=4,initializer=parent.setup) as pool:
        todo=[(s["seed"],[j for j in jobs if j["key"][0]==s["seed"]],s["file"],until) for s in ev["sources"]]
        anchors={}
        for d in pool.map(scan,todo):
            anchors.update(d)
        for j in jobs:
            j["site"]=anchors.get(j["id"])
            j["blocked"]=blocked[tuple(j["key"])] if j["mode"]=="reserve" else []
        parent.dump(OUT/"anchors.jsonl.gz",jobs)
        print("fixed positions",Counter((j["set"],j["mode"],j["site"] is not None) for j in jobs),flush=True)
        todo=[(s,[j for j in jobs if j["key"][0]==s],until) for s in age.NEW]
        results=[r for group in pool.map(execute,todo) for r in group]
    assert len(results)==len(jobs)==108 and len({r["id"] for r in results})==108
    parent.dump(OUT/"outcomes.jsonl.gz",results)
    paths=[OUT/"anchors.jsonl.gz",OUT/"outcomes.jsonl.gz",*sorted(OUT.glob("source_*.jsonl.gz"))]
    assert len(anchors)+par["n_branches"]<=128
    base.save(receipt,dict(status="complete",dev=dev,held=hold,branches=len(anchors),parents_prior=par["n_branches"],
        seconds=time.time()-start,protocol=proto,parent=base.checksum(parent.OUT/"receipt.json"),
        code=base.checksum(Path(__file__)),files={p.name:base.checksum(p) for p in paths}))
    print("complete",len(anchors),flush=True)


if __name__=="__main__":
    main()
