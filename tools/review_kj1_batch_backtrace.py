"""Compare causal whole-batch layouts before the archived K-J1 last-grant conflicts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path
import time

from tools import review_kj1_contention_futures as future

rank,trial,base,policy=future.rank,future.trial,future.base,future.policy
read=trial.quota.read
OUT=future.OUT.with_name("industrial_batch_backtrace_20261116")
FOCUS=(761259,761261)
STOP=policy.STOP


def description(g):
    return None if g is None else [g.ue,g.slot%2,rank.kind(g)]


def snapshot(st,hist,book):
    ends=policy.previous.window_ends(hist.batch)
    def request(req):
        return [req.low_us,req.high_us,*policy.ppo.opportunity_values(req,ends)]
    return dict(digest=st.history_digest.hex(),budget=[book.left_grants,book.left_data],
        due=list(hist.due),debt=hist.debt,last_miss=dict(book.last_miss),
        required=sorted(hist.required),pending={u:request(r) for u,r in st.pending.items()},
        retries={u:request(r) for u,r in st.retry_requests.items()},
        inflight={u:[g.slot//2,g.slot%2,int(g.retry),*request(r)] for u,(g,r) in st.committed.items()})


class Mother(trial.Actor):
    def __init__(self,case):
        super().__init__(teacher=True)
        self.case0=case
        self.copies={}
        self.steps=[]

    def choose(self,st):
        batch=st.tick//trial.old.CYCLE
        if batch in (self.case0["pos"][0]-1,self.case0["pos"][0]):
            self.observed=st
        return super().choose(st)

    def emit(self,b,m,a,menu,physical):
        c=self.case0
        if b in (c["pos"][0]-1,c["pos"][0]):
            st=self.observed
            if m==0:
                self.copies[b]=(deepcopy(st),deepcopy(self.book))
            if b==c["pos"][0] and m<=c["pos"][1]:
                su,eu=(c["grants"][k][0] for k in ("S","E"))
                s=next((g for g in menu.values() if g and g.ue==su),None)
                e=next((g for g in menu.values() if g and g.ue==eu and not g.retry),None)
                together=bool(s and e and rank.fits_together(st,self.history,self.book,s,e,menu))
                self.steps.append(dict(m=m,free=[51-x for x in st.prbs_used],controls=4-m,
                    required=sorted(self.history.required-st.issued),action=a,grant=description(menu[a]),
                    together=together))
        return super().emit(b,m,a,menu,physical)


def simulate(st,book,forced,finish=None):
    """Issue through the public contract exactly as the real four-decision loop does."""
    st=deepcopy(st)
    book=deepcopy(book)
    h=policy.BatchHistory(st)
    actor=trial.Actor(rank.MODELS[finish],vq=finish=="vq") if finish else None
    if actor:
        actor.history,actor.book=h,book
    issued=[]
    for m in range(4):
        legal=book.menu(h.menu(st)[0])
        if m<len(forced) or not actor:
            action=forced[m] if m<len(forced) else STOP
            if action not in legal:
                return None
            g=legal[action]
            book.apply(g)
        else:
            g=actor.choose(st)
            action=policy.action_id(g)
        if g is None:
            break
        issued.append(action)
        st.commit(g)
    return issued,st,book


def can_fit_next(st,book,include_inflight):
    h=policy.BatchHistory(st)
    b=h.batch
    next_cut=(b+1)*policy.air.CYCLE
    ends=policy.previous.window_ends(b)[2:]
    possible={}
    def add(ue,req,keep_expired):
        slots={i for i,end in enumerate(ends) if end<=req.high_us+20000}
        if slots or keep_expired:
            possible.setdefault(ue,set()).update(slots)
    for ue in st.pending.keys()-st.committed.keys():
        add(ue,st.pending[ue],True)
    for ue,req in st.retry_requests.items():
        if ue not in st.committed:
            add(ue,req,True)
    if include_inflight:
        for ue,(g,req) in st.committed.items():
            if g.retry or g.interval[1]+st.clock.notify_us*policy.air.US>=next_cut:
                continue
            retry=policy.dyn.harq.possible_head(req,g.interval[0]//policy.air.US,st.profile.min_gap_us)
            if retry is not None:
                add(ue,retry,False)
    after=deepcopy(book)
    after.advance(b+1)
    required=[u for u in policy.dyn.flex_ues(b+1) if (b+1)//2-after.last_miss[u]<policy.WINDOW]
    if len(possible)+len(required)>4 or not after.permits(required,len(possible)):
        return False
    for slots in product(*possible.values()):
        room=[51-st.profile.configured_width-slots.count(i)*st.profile.event_width for i in (0,1)]
        if min(room)>=0 and sum(x//st.profile.state_width for x in room)>=len(required):
            return True
    return False


def plan_batch(st,book,original,case,detailed,prior):
    hist=policy.BatchHistory(st)
    menu=book.menu(hist.menu(st)[0])
    ends=policy.previous.window_ends(hist.batch)
    def next_fraction(a):
        g=menu[a]
        return policy.ppo.opportunity_values(st.pending[g.ue],ends)[2]
    plans={"deadline":original}
    best={}
    if not prior:
        plans["frozen"]=simulate(st,book,[],"vq")[0]
    used={menu[i].ue for i in original}
    for j,old_action in enumerate(original):
        old=menu[old_action]
        for a,g in menu.items():
            if g is None or g.ue in used:
                continue
            proposed=original[:j]+[a]+original[j+1:]
            if prior:
                if (old.ue<12 or old.retry or g.ue<12 or g.retry or g.slot!=old.slot):
                    continue
                if policy.ppo.opportunity_values(st.pending[g.ue],ends)!=policy.ppo.opportunity_values(st.pending[old.ue],ends):
                    continue
                if simulate(st,book,proposed):
                    plans[f"replace_{j}_{a}"]=proposed
                continue
            if g.ue>=12 or g.ue in hist.required:
                continue
            layout=simulate(st,book,proposed)
            if not layout:
                continue
            if (detailed and j<case["pos"][1] and g.ue==case["grants"]["S"][0] and
                any(menu[i].ue==case["grants"]["E"][0] and not menu[i].retry for i in proposed)):
                plans[f"replace_{j}_{a}"]=proposed
            if old.ue<12 or old.retry:
                continue
            score=(next_fraction(old_action),old.slot==g.slot,j,-a)
            for key,flag in (("no_inflight",False),("with_inflight",True)):
                if can_fit_next(layout[1],layout[2],flag) and (key not in best or score>best[key][0]):
                    best[key]=score,proposed
    if not prior:
        for key in ("no_inflight","with_inflight"):
            plans[key]=best[key][1] if key in best else original
    return plans


def prepare(row):
    c,seed,lag=row["case"],row["seed"],row["lag"]
    ctrl=Mother(c)
    trial.execute(seed,lag,ctrl)
    b=c["pos"][0]
    assert [p[:3] for p in ctrl.picks[:len(c["prefix"])]]==c["prefix"]
    output=[]
    for anchor in ((b,b-1) if seed in FOCUS else (b,)):
        st,book=ctrl.copies[anchor]
        h=policy.BatchHistory(st)
        menu=book.menu(h.menu(st)[0])
        seq=[p[2] for p in ctrl.picks if p[0]==anchor and p[2]!=STOP]
        plans=plan_batch(st,book,seq,c,seed in FOCUS,anchor!=b)
        assert all(simulate(st,book,plan)[0]==plan for plan in plans.values())
        archived={p:{} for p in ("bc","vq")}
        if anchor==b:
            for p in archived:
                for name,a in c["named"].items():
                    acted=[d[2] for d in c["prefix"] if d[0]==anchor]+[a]
                    out=simulate(st,book,acted,p)[0]
                    archived[p][",".join(map(str,out))]=name
        output.append(dict(seed=seed,lag=lag,anchor=anchor,prior=anchor!=b,public=snapshot(st,h,book),
            prev_public=snapshot(ctrl.copies[b-1][0],policy.BatchHistory(ctrl.copies[b-1][0]),ctrl.copies[b-1][1]),
            prev_layout=[p[2] for p in ctrl.picks if p[0]==anchor-1 and p[2]!=STOP],
            menu={str(i):description(g) for i,g in menu.items()},plans=plans,archived=archived,
            steps=ctrl.steps if anchor==b else [],prefix=[d[:3] for d in c["prefix"] if d[0]<anchor]))
    return output


class LayoutActor(trial.Actor):
    def __init__(self,model,arm,entry,plan):
        super().__init__(model,vq=arm=="vq")
        self.entry,self.plan=entry,plan
        self.next_info=None

    def choose(self,st):
        b,m=st.tick//trial.old.CYCLE,len(st.issued)
        point=self.entry["anchor"]
        if b==point+1 and m==0:
            self.next_info=dict(pending=sorted(st.pending.keys()-st.committed.keys()),
                retry=sorted(st.retry_requests),inflight=sorted(st.committed),
                required=sorted(policy.BatchHistory(st).required))
        if b>point:
            return super().choose(st)
        if b!=self.book.batch:
            self.book.advance(b)
            self.history=policy.BatchHistory(st)
        if b==point:
            if m==0:
                assert st.history_digest.hex()==self.entry["public"]["digest"]
                assert self.balance()==self.entry["public"]["budget"]
            action=self.plan[m] if m<len(self.plan) else STOP
        else:
            eb,em,action=self.entry["prefix"][len(self.picks)]
            assert (b,m)==(eb,em)
        legal,n=self.history.menu(st)
        return self.emit(b,m,action,self.book.menu(legal),n)


def key(plan):
    return ",".join(map(str,plan))


def run(entry_and_due):
    entry,due=entry_and_due
    seed,b=entry["seed"],entry["anchor"]
    oldrows=read(future.OUT/f"source_{seed}.json")["groups"]
    original=base.inputs(seed,entry["lag"])
    rows=[]
    n_reuse=n_new=0
    for i in range(future.N_FUTURES):
        src=future.make_future(seed,i,entry["lag"],b*5000,original)
        ids=[[m.ue,m.seq,m.born,m.due] for m in src[0]]
        if not entry["prior"]:
            assert trial.trace_hash(ids)==oldrows[i]["identity"] and src[2].future.seed==oldrows[i]["radio"]
        for arm in ("vq","bc"):
            results={}
            for name,plan in entry["plans"].items():
                k=key(plan)
                if k in results:
                    continue
                match=entry["archived"][arm].get(k)
                # For the two explanatory cases also verify exact next-batch availability and receipt.
                if match and seed not in FOCUS:
                    results[k]=dict(metrics=oldrows[i]["sides"][arm][match]["metrics"],archive=match)
                    n_reuse+=1
                    continue
                trial.paired.scales.budget(due)
                actor=LayoutActor(rank.MODELS[arm],arm,entry,plan)
                ep,j=base.rollout(src,actor)
                block=base.capture(ep,j,actor)
                met,flows,_=trial.old.audit.metrics(block,ids,src[2])
                assert actor.balance()==[trial.CAP[0]-met["grants"],trial.CAP[1]-met["locked"]]
                assert [d[2] for d in block["decisions"] if d[0]==b and d[2]!=STOP]==plan
                trace=trial.trace_hash([block["grants"],block["attempts"],block["decoded"]])
                metrics={a:met[a] for a in future.METRICS}
                if match:
                    ref=oldrows[i]["sides"][arm][match]
                    assert ref["trace"]==trace and ref["metrics"]==metrics and ref["flows"]==flows
                later=[d[2] for d in block["decisions"] if d[0]==b+1 and d[2]!=STOP]
                results[k]=dict(metrics=metrics,next=actor.next_info,next_layout=later,trace=trace,
                    retry=met["tb_retry"],flows=flows)
                n_new+=1
            rows.append(dict(group=i,arm=arm,layouts=results))
    path=OUT/f"source_{seed}_{b}.json"
    base.save(path,rows)
    return dict(file=path.name,hash=base.checksum(path),reused=n_reuse,new=n_new)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("plan","run"))
    args=parser.parse_args()
    reg=OUT/"plans.json"
    original=rank.OUT/"results.json"
    if args.stage=="plan":
        if reg.exists():
            raise FileExistsError(reg)
        prior=read(future.OUT/"run.json")
        assert prior["status"]=="complete" and prior["inputs"]==base.checksum(original)
        for w,v in prior["weights"].items():
            assert base.checksum(trial.OUT/w)==v
        assert all(base.checksum(future.OUT/f"source_{s}.json")==v for s,v in prior["files"])
        with ProcessPoolExecutor(max_workers=4,initializer=rank.setup) as pool:
            entries=[e for group in pool.map(prepare,read(original)["rows"]) for e in group]
        n=sum(12*sum(1 for k in {key(p) for p in e["plans"].values()}
            if k not in e["archived"][arm] or e["seed"] in FOCUS) for e in entries for arm in ("vq","bc"))
        base.save(reg,dict(protocol=base.checksum(OUT/"PROTOCOL.md"),parent=base.checksum(future.OUT/"run.json"),
            code=base.checksum(Path(__file__)),estimated_replays=n,entries=entries))
        print(len(entries),"anchors;",n,"new rollouts")
        return
    plan=read(reg)
    assert plan["code"]==base.checksum(Path(__file__)) and plan["protocol"]==base.checksum(OUT/"PROTOCOL.md")
    reg_out=OUT/"run.json"
    if reg_out.exists():
        raise FileExistsError(reg_out)
    start=time.time()
    state=dict(start=start,status="running",plan=base.checksum(reg),files=[])
    try:
        base.save(reg_out,state)
        with ProcessPoolExecutor(max_workers=4,initializer=rank.setup) as pool:
            for row in pool.map(run,[(e,start+1200) for e in plan["entries"]]):
                state["files"].append(row)
                base.save(reg_out,state)
        assert sum(r["new"] for r in state["files"])==plan["estimated_replays"]
        state["status"]="complete"
    except Exception as exc:
        state.update(status="failed",error=repr(exc))
        raise
    finally:
        state["seconds"]=time.time()-start
        base.save(reg_out,state)


if __name__=="__main__":
    main()
