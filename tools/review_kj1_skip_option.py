"""One prospective state/event intervention per independent development source."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from pathlib import Path
import time

import numpy as np

from tools import review_kj1_contention_futures as future
from tools.audit_kj1_contention_rank import estimate

trial,base,policy,rank=future.trial,future.base,future.policy,future.rank
OUT=trial.OUT.with_name("industrial_skip_option_20261117")
DEV=range(769400,769464)
WINDOWS=((0,67),(67,134),(134,200))
NAMES=("basic","full","deadline","E","S")
BASE_NAMES=("lag","batch","micro","grants_left","prb_symbols_left","room_0","room_1",
            "event_now","event_next_0","event_next_1")
MORE_NAMES=("other_debt_due","other_debt_offphase","other_debt_max","inflight_older",
            "inflight_this_batch","periodic_inflight","inflight_retry_possible_next","other_waiting_now",
            "other_waiting_next","next_batch_required","future_optional_dates",
            "future_dates_other_required","pressure_at_optional_dates","event_deferral_x_other_required")


def phase(batch):
    return next(i for i,(lo,hi) in enumerate(WINDOWS) if lo<=batch<hi)


def describe(st,h,book,state,event):
    b,ue=h.batch,state.ue
    assert ue in h.due and h.debt[ue]==0 and not event.retry
    ends=policy.previous.window_ends(b)
    coverage=lambda req:policy.ppo.opportunity_values(req,ends)
    value=coverage(st.pending[event.ue])
    basic=[st.clock.notify_us/500,b/200,len(st.issued)/4,book.left_grants/trial.CAP[0],
           book.left_data/trial.CAP[1],*(51-x for x in st.prbs_used),
           value[event.slot%2],value[2],value[3]]
    other={u:v for u,v in h.debt.items() if u!=ue}
    # Only obligations already incurred before this decision are counted.
    def outstanding(t):
        return sum(t//2-book.last_miss[u]<policy.WINDOW
                   for u in policy.dyn.flex_ues(t) if u!=ue)
    dates=list(range(b+2,min(200,b+2*policy.WINDOW),2))
    overlap=sum(outstanding(t) for t in dates)
    prior=sum(g.slot//2<b for g,_ in st.committed.values())
    inretry=0
    for g,req in st.committed.values():
        if g.retry or g.interval[1]+st.clock.notify_us*policy.air.US>=(b+1)*policy.air.CYCLE:
            continue
        head=policy.dyn.harq.possible_head(req,g.interval[0]//policy.air.US,st.profile.min_gap_us)
        if head and max(coverage(head)[2:])>0:
            inretry+=1
    pressure=np.zeros(4)
    for u in (st.pending.keys()|st.retry_requests.keys())-st.committed.keys()-{event.ue}:
        available=[coverage(table[u]) for table in (st.pending,st.retry_requests) if u in table]
        pressure+=np.max(available,axis=0)
    carry=max(pressure[2:])+inretry
    ratio=overlap/max(1,len(dates))
    more=[sum(v for u,v in other.items() if u in h.due),
          sum(v for u,v in other.items() if u not in h.due),max(other.values()),prior,
          len(st.committed)-prior,len(st.periodic_inflight_at_start),inretry,max(pressure[:2]),max(pressure[2:]),
          outstanding(b+1) if b+1<200 else 0,len(dates),overlap,carry*ratio,
          max(value[2:])*ratio]
    assert len(basic)==len(BASE_NAMES) and len(more)==len(MORE_NAMES)
    return [float(x) for x in basic],[float(x) for x in more]


class Located(Exception):
    pass


class Scan(trial.Actor):
    def __init__(self,archived=None,span=None):
        super().__init__(teacher=True)
        self.archived,self.span=archived,span
        self.result=None
        self.counts=[set() for _ in WINDOWS]
        self.covered=[set() for _ in WINDOWS]

    def choose(self,state):
        self.public=state
        return super().choose(state)

    def emit(self,b,m,chosen,menu,n):
        if self.span and b>=self.span[1]:
            raise Located
        if b<200 and (self.span is None or self.span[0]<=b):
            self.inspect(b,m,chosen,menu)
        return super().emit(b,m,chosen,menu,n)

    def inspect(self,b,m,chosen,menu):
        st,h=self.public,self.history
        states=[(s,g) for s,g in menu.items() if g and g.ue<12 and h.debt[g.ue]==0]
        events=[(e,g) for e,g in menu.items() if g and g.ue>=12 and not g.retry]
        pairs=[(s,e) for s,g in states for e,k in events if g.slot==k.slot and
               not rank.fits_together(st,h,self.book,g,k,menu)]
        if not pairs:
            return
        self.counts[phase(b)].add(b)
        actual=[p for p in pairs if chosen in p]
        if actual:
            self.covered[phase(b)].add(b)
        old=self.archived
        if old:
            if old["pos"]!=[b,m]:
                return
            s,e=(old["named"][x] for x in ("S","E"))
            assert (s,e) in pairs and chosen==old["teacher"]
        elif actual:
            s,e=min(actual)
        else:
            return
        rank.check_exclusion(st,h,self.book,menu[s],menu[e],menu)
        named={"S":s,"E":e}
        raw,q,mask=policy.encode(st,h,menu)
        stamp=hashlib.sha256(raw.tobytes()+q.tobytes()+mask.tobytes()).hexdigest()
        case=dict(pos=[b,m],history=st.history_digest.hex(),menu=sorted(menu),balance=self.balance(),
                  prefix=[v[:3] for v in self.picks],actions=[s,e],named=named,
                  grants={k:[menu[v].ue,menu[v].slot%2,rank.kind(menu[v])] for k,v in named.items()},
                  features=rank.features(st,h,self.book,menu,named,raw,q))
        if old:
            for k in ("pos","history","menu","balance","prefix"):
                assert case[k]==old[k]
            for name in named:
                assert case["features"][name]==old["features"][name] and case["grants"][name]==old["grants"][name]
        self.result=dict(case=case,stamp=stamp,x=describe(st,h,self.book,menu[s],menu[e]),
                         teacher=("S" if chosen==s else "E" if chosen==e else "T"))
        if self.span:
            raise Located


def fit_source(job):
    row,checksum,due=job
    trial.paired.scales.budget(due)
    seed,lag=row["seed"],row["lag"]
    scan=Scan(archived=row["case"])
    trial.execute(seed,lag,scan)
    data=scan.result
    assert data is not None
    path=future.OUT/f"source_{seed}.json"
    assert base.checksum(path)==checksum
    archive=trial.quota.read(path)
    assert (archive["history"],archive["lag"])==(data["case"]["history"],lag)
    groups=archive["groups"]
    assert len(groups)==12 and all(g["public"]==data["stamp"] for g in groups)
    gaps=[g["sides"]["bc"]["S"]["metrics"]["on"]-g["sides"]["bc"]["E"]["metrics"]["on"] for g in groups]
    return dict(seed=seed,lag=lag,pos=data["case"]["pos"],x=data["x"],teacher=data["teacher"],
                history=archive["history"],gaps=gaps,y=float(np.mean(gaps)),
                census=[sorted(c) for c in scan.counts],deadline_in_pair=[sorted(c) for c in scan.covered])


def design(parts,extended):
    return parts[0]+parts[1] if extended else parts[0]


def fit(rows,extended):
    X=np.asarray([design(r["x"],extended) for r in rows])
    y=np.array([r["y"] for r in rows])
    mu,sd=X.mean(0),X.std(0)
    sd[sd<1e-9]=1
    z=(X-mu)/sd
    coef=np.linalg.solve(z.T@z+len(rows)*.5*np.eye(z.shape[1]),z.T@(y-y.mean()))
    return dict(names=list(BASE_NAMES+(MORE_NAMES if extended else ())),mu=mu.tolist(),sd=sd.tolist(),
                coef=coef.tolist(),center=float(y.mean()),extended=extended)


def predict(model,parts):
    x=np.array(design(parts,model["extended"]))
    return float(model["center"]+((x-model["mu"])/model["sd"])@model["coef"])


def setup():
    future.rank.setup()


def development(job):
    i,models,due=job
    seed=DEV[i]
    lag=base.CLOCKS[i%2]
    band=i//2%3
    lo,hi=WINDOWS[band]
    start=lo+future.number("skip-start",seed)%((hi-lo)//2)
    scan=Scan(span=(start,hi))
    src=base.inputs(seed,lag)
    ep=policy.dyn.Episode(base.PROFILE,src[0],scan,src[1],src[2])
    try:
        while not ep.complete:
            ep.step()
    except Located:
        pass
    item=dict(seed=seed,lag=lag,phase=band,start=start)
    if scan.result is None:
        return dict(item,absent=True)
    found=scan.result
    case=found["case"]
    scores={k:predict(v,found["x"]) for k,v in models.items()}
    picks={k:("S" if val>0 else "E") for k,val in scores.items()}
    picks.update(deadline=found["teacher"],S="S",E="E")
    assert picks["deadline"] in ("S","E")
    # All predictions are made before either rollout and only receive public data.
    sides,flags,states={}, {}, {}
    b=case["pos"][0]
    u=case["grants"]["S"][0]
    first=b//2
    stop=min(first+10,100)
    ids=[[m.ue,m.seq,m.born,m.due] for m in src[0]]
    path=OUT/f"dev_{seed}.jsonl.gz"
    with gzip.open(path,"xt",encoding="utf8",compresslevel=1) as stream:
        for name in ("S","E"):
            trial.paired.scales.budget(due)
            a=case["named"][name]
            actor=future.Branch(rank.MODELS["bc"],case=case,forced=a)
            ep,j=base.rollout(src,actor)
            block=base.capture(ep,j,actor)
            met,flows,bits=trial.old.audit.metrics(block,ids,src[2])
            assert actor.public_hash==found["stamp"] and actor.focus is not None
            assert actor.balance()==[trial.CAP[0]-met["grants"],trial.CAP[1]-met["locked"]]
            assert [d[:3] for d in actor.picks[:len(case["prefix"])]]==case["prefix"]
            assert actor.picks[len(case["prefix"])][:3]==[*case["pos"],a]
            flags[name]=np.frombuffer(bits,np.uint8)[1200:].astype(bool)
            states[name]=[int(m[5]) for m in block["messages"][100*u+first:100*u+stop]]
            assert states[name][0]==int(name=="S") and sum(1-v for v in states[name])<=1
            sides[name]=dict(metrics={k:met[k] for k in future.METRICS},flows=flows,state_window=states[name])
            trial.old.write_line(stream,[[seed,lag,name],block])
    gain=int((flags["S"]&~flags["E"]).sum())
    loss=int((flags["E"]&~flags["S"]).sum())
    assert gain-loss==sides["S"]["metrics"]["on"]-sides["E"]["metrics"]["on"]
    return dict(item,pos=case["pos"],prefix=case["prefix"],history=case["history"],menu=case["menu"],
                stamp=found["stamp"],balance=case["balance"],named=case["named"],grants=case["grants"],
                x=found["x"],predictions=scores,choices=picks,source=trial.trace_hash(ids),sides=sides,
                later_skip=0 in states["S"][1:],saved=gain,lost=loss,archive=base.checksum(path))


def compare(rows,a,b):
    tally=Counter()
    vectors=[]
    for r in rows:
        if r.get("absent"):
            vectors.append([0]*len(future.METRICS))
            continue
        left,right=(r["choices"][n] for n in (a,b))
        d=[r["sides"][left]["metrics"][k]-r["sides"][right]["metrics"][k] for k in future.METRICS]
        vectors.append(d)
        tally["opportunities"]+=1
        tally["S"]+=int(left=="S")
        if left!=right:
            tally["switch"]+=1
            tally["win"]+=int(d[0]>0)
            tally["loss"]+=int(d[0]<0)
            tally["tie"]+=int(d[0]==0)
            tally["saved"]+=r["saved"] if left=="S" else r["lost"]
            tally["displaced"]+=r["lost"] if left=="S" else r["saved"]
    delta={k:estimate(v) for k,v in zip(future.METRICS,zip(*vectors))}
    assert abs(delta["on"][0]*len(rows)-(tally["saved"]-tally["displaced"]))<1e-8
    return dict(n=len(rows),counts=tally,delta=delta)


def summarize(rows):
    result={}
    for name,part in [("all",rows)]+[(f"lag_{k}",[r for r in rows if r["lag"]==k]) for k in base.CLOCKS]+[
            (f"phase_{k}",[r for r in rows if r["phase"]==k]) for k in range(3)]:
        result[name]={f"{a}-{b}":compare(part,a,b) for a,b in
                      (("full","deadline"),("full","E"),("full","basic"),("S","E"),("basic","deadline"))}
    return result


def main():
    target=OUT/"run.json"
    if target.exists():
        raise FileExistsError(target)
    inputs=trial.quota.read(future.OUT/"run.json")
    assert inputs["status"]=="complete" and inputs["inputs"]==base.checksum(rank.OUT/"results.json")
    assert inputs["weights"]["bc_73.pt"]==base.checksum(trial.OUT/"bc_73.pt")
    archive=trial.quota.read(rank.OUT/"results.json")["rows"]
    assert [r["seed"] for r in archive]==list(base.TRAIN)
    assert set(DEV).isdisjoint(set(base.TRAIN)|set(base.DEMO)|set(base.HELD)|set(trial.NEW)|set(trial.DEV)|set(range(768300,768324)))
    checks=dict(inputs["files"])
    start=time.time()
    due=start+1080
    rec=dict(status="fit",protocol=base.checksum(OUT/"PROTOCOL.md"),code=base.checksum(Path(__file__)),
             parents=base.checksum(future.OUT/"run.json"),suffix=base.checksum(trial.OUT/"bc_73.pt"))
    base.save(target,rec)
    try:
        with ProcessPoolExecutor(max_workers=4,initializer=setup) as pool:
            train=list(pool.map(fit_source,[(r,checks[r["seed"]],due) for r in archive]))
            models={k:fit(train,k=="full") for k in ("basic","full")}
            base.save(OUT/"fit.json",dict(rows=train,models=models))
            rec.update(status="development",fit=base.checksum(OUT/"fit.json"))
            base.save(target,rec)
            held=list(pool.map(development,[(i,models,due) for i in range(len(DEV))]))
        assert [r["seed"] for r in held]==list(DEV)
        base.save(OUT/"development.json",held)
        base.save(OUT/"summary.json",summarize(held))
        rec.update(status="complete",development=base.checksum(OUT/"development.json"),
                   summary=base.checksum(OUT/"summary.json"),branches=2*sum(not r.get("absent") for r in held))
    except Exception as exc:
        rec.update(status="failed",error=repr(exc))
        raise
    finally:
        rec["seconds"]=time.time()-start
        base.save(target,rec)


if __name__=="__main__":
    main()
