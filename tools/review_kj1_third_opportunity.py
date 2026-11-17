"""Next-batch opportunities of known third UEs in the archived fresh-grant swaps."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
import csv

import numpy as np

from tools import review_kj1_swap_or_reserve as swap
from tools import summarize_kj1_swap_or_reserve as judge

trial, policy, air, base, parent = swap.trial, swap.policy, swap.air, swap.base, swap.parent
OUT = swap.OUT.with_name("industrial_third_opportunity_20261117")
HARQ = policy.dyn.harq


def reqpair(req):
    return (req.low_us,req.high_us)


def finish(batch,off,index=0):
    end=(batch+1)*air.CYCLE+off*air.SLOT
    for _ in range(index+1):
        end=air.wire_finish(end,False)
    return end


def timely(bound,ns):
    return ns <= (bound+20000)*air.US


def branches_this_batch(st,book,history,model,g):
    """Everything after this choice up to the batch boundary is publicly computable."""
    s,bk=deepcopy(st),deepcopy(book)
    ctrl=trial.Actor(model,vq=True)
    ctrl.book,ctrl.history=bk,history
    actions=[]
    grants=[]
    while True:
        actions.append(policy.action_id(g))
        if g is None:
            break
        grants.append(g)
        if len(grants)==1:
            bk.apply(g)
        s.commit(g)
        if len(s.issued)==4:
            break
        g=ctrl.choose(s)  # Charges its own budget, no new reports in this batch.
    return s,bk,actions,grants


def make_side(st,book,history,model,g,peer,prior_issued):
    batch=history.batch
    s,bk,actions,issued=branches_this_batch(st,book,history,model,g)
    next_b=batch+1
    bk.advance(next_b)
    must=tuple(u for u in policy.dyn.flex_ues(next_b) if next_b//2-bk.last_miss[u]<policy.WINDOW)
    counts=set()
    for n0,n1 in product(range(3),repeat=2):
        n=n0+n1
        if n+len(must)>4 or not bk.permits(must,n):
            continue
        if any(all(s.profile.configured_width+(n0,n1)[i]*s.profile.event_width+
                   offsets.count(i)*s.profile.state_width<=51 for i in (0,1))
               for offsets in product(range(2),repeat=len(must))):
            counts.add((n0,n1))
    assert (0,0) in counts
    # A known waiting head that could still meet its deadline had to have
    # remained in the queue at the previous physical SR sample.
    fresh={}
    for u,r in s.pending.items():
        if u not in prior_issued and s.last_issue_us.get(u,-1)<batch*5000-500:
            fresh[u]=reqpair(r)
    retry={u:reqpair(r) for u,r in s.retry_requests.items()}
    unresolved={}
    cutoff=next_b*air.CYCLE
    for u,(c,r) in s.committed.items():
        if c.retry or c.interval[1]+s.clock.notify_us*air.US>=cutoff:
            continue
        supported=HARQ.possible_head(r,c.interval[0]//air.US,s.profile.min_gap_us)
        if supported:
            bounds=(max(r.low_us,supported.low_us),min(r.high_us,supported.high_us))
            if bounds[0]<=bounds[1] and timely(bounds[1],finish(next_b,0)):
                unresolved[u,c.slot]=bounds
    return dict(batch=next_b,peer=peer,actions=actions,issued=issued,capacity=counts,must=must,
                balance=[bk.left_grants,bk.left_data],fresh=fresh,retry=retry,unknown=unresolved)


def masks(side,failures,index):
    windows={}
    def add(u,bounds):
        windows[u]=max(windows.get(u,-1),bounds[index])
    for u,bounds in side["fresh"].items():
        add(u,bounds)
    for u,bounds in side["retry"].items():
        add(u,bounds)
    for key,bounds in side["unknown"].items():
        if key in failures:
            add(key[0],bounds)
    return windows


@lru_cache(maxsize=20000)
def match(batch,capacities,items,third,peer,already):
    """Exhaust all up-to-four event allocations with certified room for compulsory states."""
    windows=dict(items)
    third=set(third)
    already=set(already)
    opts={off:[u for u,bound in items if timely(bound,finish(batch,off))] for off in (0,1)}
    allocations=[]
    for n0,n1 in capacities:
        for first in combinations(opts[0],n0):
            for second in combinations(opts[1],n1):
                if set(first).intersection(second):
                    continue
                if all(timely(windows[u],finish(batch,k,i)) for k,group in enumerate((first,second)) for i,u in enumerate(group)):
                    allocations.append((first,second))
    individual={u for a in allocations for slot in a for u in slot}
    slots={u:sorted({k for a in allocations for k,slot in enumerate(a) if u in slot}) for u in third&individual}
    co=[set(a+b) for a,b in allocations if peer not in individual or peer in a+b]
    def service(plans):
        return [already | (p&third) for p in plans]
    sets=service(co)
    best=max(map(len,sets))
    optimal=[v for v in sets if len(v)==best]
    any_co=set.union(*co)&third
    return dict(slots=slots,co=sorted(any_co),capacity=best,
        unreserved=max(map(len,service([set(a+b) for a,b in allocations]))),
        possible_optimal=sorted(set.union(*optimal)),always_optimal=sorted(set.intersection(*optimal)),
        peer_possible=peer in individual,already=sorted(already))


def scheduled_third(st,side,third,index,prior_batch_grants):
    # Count a timely scheduling opportunity (conditional on carrying the head
    # and decoding), never an observed success. Include same-slot serialization.
    group=[(g.ue,g.slot) for g in side["issued"] if g.ue>=12]
    all_grants=prior_batch_grants+group
    served=set()
    for g in side["issued"]:
        u=g.ue
        if u not in third:
            continue
        req=(st.retry_requests if g.retry else st.pending)[u]
        i=sum(s==g.slot and other<u for other,s in all_grants)
        if timely(reqpair(req)[index],finish(g.slot//2,g.slot%2,i)):
            served.add(u)
    return tuple(sorted(served))


def evaluate(side,windows,third,served):
    return match(side["batch"],tuple(sorted(side["capacity"])),tuple(sorted(windows.items())),
                 tuple(sorted(third)),side["peer"] if side["peer"] in side["fresh"] else -1,served)


def differences(left,right):
    def relative(a,b):
        return sorted(set(a)-set(b))
    return dict(lost_if_B=relative(left["slots"],right["slots"]),gained_if_B=relative(right["slots"],left["slots"]),
        lost_slots_if_B=sorted([u,k] for u,slots in left["slots"].items() for k in slots if k not in right["slots"].get(u,[])),
        gained_slots_if_B=sorted([u,k] for u,slots in right["slots"].items() for k in slots if k not in left["slots"].get(u,[])),
        lost_with_peer=relative(left["co"],right["co"]),gained_with_peer=relative(right["co"],left["co"]),
        lost_optimal=relative(left["possible_optimal"],right["possible_optimal"]),
        gained_optimal=relative(right["possible_optimal"],left["possible_optimal"]),
        joint=right["capacity"]-left["capacity"],alone=right["unreserved"]-left["unreserved"])


def signed(diffs):
    return min(diffs) if min(diffs)>0 else max(diffs) if max(diffs)<0 else 0


def project(st,book,h,model,menu,site,picks):
    pair=site["actions"]
    a,b=(menu[i] for i in pair)
    assert a.slot==b.slot and a.ue!=b.ue and swap.is_fresh(a) and swap.is_fresh(b)
    third=(set(st.pending)|set(st.retry_requests)|set(st.committed))-{a.ue,b.ue}
    prior=set()
    before=[]
    for batch,_,act,*_ in picks:
        if act==policy.STOP or batch<h.batch-1:
            continue
        u=policy.FLEX[act//2] if act<8 else 12+(act-8)//4
        if batch==h.batch-1:
            prior.add(u)
        elif u>=12:
            before.append((u,2*batch+act%2))
    sides=[make_side(st,book,h,model,menu[i],peer,prior) for i,peer in zip(pair,(b.ue,a.ue))]
    uncertain=sorted(set(sides[0]["unknown"])|set(sides[1]["unknown"]))
    scenarios=[]
    bounds=[]
    for index in (1,0):
        already=[scheduled_third(st,s,third,index,before) for s in sides]
        ds=[]
        for pattern in product((False,True),repeat=len(uncertain)):
            fails={k for k,v in zip(uncertain,pattern) if v}
            ways=[evaluate(s,masks(s,fails,index),third,done) for s,done in zip(sides,already)]
            diff=differences(*ways)
            ds.append(diff["joint"])
            if index==1:
                scenarios.append(dict(fail=sorted(fails),A=ways[0],B=ways[1],diff=diff))
        bounds.append([min(ds),max(ds),signed(ds)])
    meta=[dict(actions=s["actions"],capacity=sorted(s["capacity"]),must=s["must"],balance=s["balance"],
               fresh=s["fresh"],retry=s["retry"],unknown=[[u,slot,*v] for (u,slot),v in s["unknown"].items()])
          for s in sides]
    return dict(third=sorted(third),waiting=sorted(set(st.pending)&third),retry=sorted(set(st.retry_requests)&third),
                inflight=sorted(set(st.committed)&third),uncertain=uncertain,sides=meta,scenarios=scenarios,
                last_issue={u:st.last_issue_us[u] for u in (set(st.committed)|set(st.retry_requests))&third},
                feasible=bounds[0],all_ages=bounds[1])


class Done(Exception):
    pass


class Trace(trial.Actor):
    def __init__(self,key,site,which):
        super().__init__(parent.MODELS[key[2]],vq=True)
        self.site,self.which=site,which
        self.prefix_result=self.next_view=None

    def choose(self,st):
        self.st=st
        return super().choose(st)

    def emit(self,b,m,a,menu,n):
        site=self.site
        if [b,m]==site["pos"]:
            assert self.st.history_digest.hex()==site["prefix"] and a==site["actions"][0]
            assert self.balance()==site["balance"] and sorted(menu)==site["menu"]
            if self.which==0:
                self.prefix_result=project(self.st,self.book,self.history,self.model,menu,site,self.picks)
            a=site["actions"][self.which]
        if [b,m]==[site["pos"][0]+1,0]:
            self.next_view=dict(required=sorted(self.history.required),balance=self.balance(),
                fresh={g.ue:reqpair(self.st.pending[g.ue]) for g in menu.values() if swap.is_fresh(g)},
                retry={g.ue:reqpair(self.st.retry_requests[g.ue]) for g in menu.values() if g and g.retry},
                menu=sorted(menu))
            raise Done
        return super().emit(b,m,a,menu,n)


def replay(key,site,which,ledger):
    actor=Trace(key,site,which)
    ms,clk,radio=base.inputs(key[0],key[1])
    ep=policy.dyn.Episode(base.PROFILE,ms,actor,clk,radio)
    try:
        while not ep.complete:
            ep.step()
    except Done:
        assert ledger["decisions"][:len(actor.picks)]==actor.picks
        if which==0:
            f=actor.prefix_result
            heads={}
            for u in f["waiting"]:
                msg=ep.runtime.sr_heads[site["pos"][0]-2][u]
                heads.setdefault(u,set()).add(msg.seq)
            for u,stamp in f["last_issue"].items():
                at,=(r for r in ledger["attempts"] if r[1]==u and r[0]//2==stamp//5000)
                if at[6] is not None:
                    heads.setdefault(u,set()).add(at[6])
            actor.audit_heads=sorted([u,seq] for u,seqs in heads.items() for seq in seqs)
        return actor
    raise ValueError("missing following batch")


def actual_audit(feature,side,actual,ledger,site,k):
    s=feature["sides"][side]
    batch=site["pos"][0]
    assert actual["balance"]==s["balance"] and actual["required"]==list(s["must"])
    actions=[d[2] for d in ledger["decisions"] if d[0]==batch and d[1]>=site["pos"][1]]
    assert actions==s["actions"]
    reports={(a[1],a[0]):bool(a[7]) for a in ledger["attempts"]}
    unknown={(u,sl):(lo,hi) for u,sl,lo,hi in s["unknown"]}
    fails={key for key in unknown if not reports[key]}
    # Intersect the actual next legal menu with the originally known head
    # bounds. A possibly renewed but unreported head cannot validate an old request.
    from_prefix={"fresh":s["fresh"],"retry":dict(s["retry"])}
    from_prefix["retry"].update({u:v for (u,sl),v in unknown.items() if (u,sl) in fails})
    slots=defaultdict(set)
    for mode,reqs in from_prefix.items():
        for u,(lo,hi) in reqs.items():
            bounds=actual[mode].get(u)
            if not bounds or u not in feature["third"]:
                continue
            for off in (0,1):
                act=8+4*(u-12)+2*int(mode=="retry")+off
                if (act in actual["menu"] and max(lo,bounds[0])<=min(hi,bounds[1]) and
                        timely(min(hi,bounds[1]),finish(batch+1,off))):
                    slots[u].add(off)
    eligible=[c for c in feature["scenarios"] if set(map(tuple,c["fail"])).intersection(unknown)==fails]
    projected=eligible[0][k]["slots"]
    assert all(c[k]["slots"]==projected for c in eligible)
    assert all(u in projected and v.issubset(projected[u]) for u,v in slots.items())
    return dict(slots={u:sorted(v) for u,v in slots.items()},fail=sorted(fails),
                conditional_unconfirmed=sorted([u,off] for u,ss in projected.items() for off in ss if off not in slots.get(u,set())))


def audit_source(job):
    seed,jobs,hashes=job
    path=swap.OUT/f"source_{seed}.jsonl.gz"
    assert base.checksum(path)==hashes[0] and base.checksum(swap.age.OUT/f"business_{seed}.jsonl.gz")==hashes[1]
    other=dict(swap.read_gz(path))
    facts=parent.archive(seed)
    result=[]
    for j in jobs:
        key,site=j["key"],j["site"]
        fact=facts[key[1],key[2]][0]
        ledgers=[fact,other[j["id"]]]
        traces=[replay(key,site,i,block) for i,block in enumerate(ledgers)]
        f=traces[0].prefix_result
        checks=[actual_audit(f,i,t.next_view,block,site,k) for i,(t,block,k) in enumerate(zip(traces,ledgers,("A","B")))]
        outcomes=[{},{}]
        for i,block in enumerate(ledgers):
            for u,seq,_,_,_,on,_ in block["messages"]:
                if u in f["third"]:
                    outcomes[i][u,seq]=on
        assert outcomes[0].keys()==outcomes[1].keys()
        gains=[key for key,on in outcomes[1].items() if on>outcomes[0][key]]
        losses=[key for key,on in outcomes[1].items() if on<outcomes[0][key]]
        known=set(map(tuple,traces[0].audit_heads))
        result.append(dict(id=j["id"],key=key,set=j["set"],site=site["pos"],AB=[site["donor"][0],site["candidate"][0]],
            **f,actual=checks,third_ue_all_episode_saved=gains,third_ue_all_episode_lost=losses,
            known_heads=sorted(known),known_saved=sorted(known.intersection(gains)),known_lost=sorted(known.intersection(losses)),
            hashes=[trial.trace_hash(block) for block in ledgers]))
    return result


def summarize(rows, predictions):
    picked=np.array(predictions)>0
    gaps=np.array([r["delta"]["on"] for r in rows])
    chosen=[r for r,p in zip(rows,picked) if p]
    keys=("event_saved","event_lost","state_saved","state_lost")
    return dict(n=len(rows),selected=len(chosen),bad=int(sum(picked&(gaps<0))),
        missed_good=int(sum(~picked&(gaps>0))),good=int(sum(picked&(gaps>0))),ties=int(sum(picked&(gaps==0))),
        counts={k:sum(len(r["changes"][k]) for r in chosen) for k in keys},
        totals={k:sum(r["delta"][k] for r in chosen) for k in rows[0]["delta"]},
        intervals={k:judge.interval(rows,[int(p)*r["delta"][k] for r,p in zip(rows,picked)])
                   for k in ("on","actual")})


def analyze(features,outcomes):
    index={r["id"]:r for r in features}
    original={r["id"]:r for r in swap.read_gz(swap.OUT/"judgments.jsonl.gz") if r["mode"]=="swap"}
    models={}
    for vq in (True,False):
        for expanded in (False,True):
            name=("vq" if vq else "raw")+("_third" if expanded else "")
            rows=deepcopy(outcomes)
            if expanded:
                for row in rows:
                    row["site"]["raw"].append(index[row["id"]]["feasible"][2])
            for row in rows:
                row["pred"]={}
            dev=[r for r in rows if r["set"]=="mechanism"]
            held=[r for r in rows if r["set"]=="held"]
            models[name]=judge.prediction(dev,held,vq)
            for r in held:
                pred=r["pred"]["vq" if vq else "raw"]
                if not expanded:
                    assert abs(original[r["id"]]["pred"][name]-pred)<1e-9
                index[r["id"]].setdefault("pred",{})[name]=pred
    held=[r for r in outcomes if r["set"]=="held"]
    result={}
    for pop,rows in (("all",held),("fast",[r for r in held if r["key"][1]==0]),
                     ("slow",[r for r in held if r["key"][1]!=0]),
                     ("near",[r for r in held if abs(r["delta"]["actual"])<=180]),
                     ("equal",[r for r in held if r["delta"]["actual"]==0])):
        section={}
        for name in models:
            section[name]=summarize(rows,[index[r["id"]]["pred"][name] for r in rows])
        for name in ("vq","raw"):
            sign=[int(index[r["id"]]["pred"][name+"_third"]>0)-int(index[r["id"]]["pred"][name]>0) for r in rows]
            section[name+"_change"]=dict(
                choices=sum(abs(v) for v in sign),
                on=judge.interval(rows,[v*r["delta"]["on"] for v,r in zip(sign,rows)]),
                actual=judge.interval(rows,[v*r["delta"]["actual"] for v,r in zip(sign,rows)]))
        result[pop]=section
    return dict(evaluation=result,models=models)


def main():
    assert not (OUT/"receipt.json").exists()
    receipt=swap.age.read(swap.OUT/"receipt.json")
    assert receipt["status"]=="complete"
    for fname in ("anchors.jsonl.gz","outcomes.jsonl.gz"):
        assert receipt["files"][fname]==base.checksum(swap.OUT/fname)
    source=swap.age.read(swap.age.OUT/"evaluation.json")
    train=swap.age.read(swap.age.OUT/"training.json")
    for a in train["arms"]:
        if a["arm"]=="vq":
            assert a["model"]==base.checksum(swap.age.OUT/f"vq_{a['rep']}.pt")
    jobs=[j for j in swap.read_gz(swap.OUT/"anchors.jsonl.gz") if j["mode"]=="swap"]
    todo=[]
    for src in source["sources"]:
        seed=src["seed"]
        group=[j for j in jobs if j["key"][0]==seed]
        if group:
            todo.append((seed,group,[receipt["files"][f"source_{seed}.jsonl.gz"],src["file"]]))
    with ProcessPoolExecutor(max_workers=4,initializer=parent.setup) as pool:
        features=[r for part in pool.map(audit_source,todo) for r in part]
    outcomes=[r for r in swap.read_gz(swap.OUT/"outcomes.jsonl.gz") if r["mode"]=="swap"]
    indexes={r["id"]:r for r in outcomes}
    assert len(set(r["id"] for r in features))==len(indexes)==56
    for f in features:
        r=indexes[f["id"]]
        assert f["hashes"]==[r["baseline"],r["trace"]] and r["delta"]["fixed"]==0
        f["delta"]=r["delta"]
    dev={r["key"][0] for r in features if r["set"]=="mechanism"}
    held={r["key"][0] for r in features if r["set"]=="held"}
    assert len(held)==12 and dev.isdisjoint(held)
    result=analyze(features,outcomes)
    parent.dump(OUT/"opportunities.jsonl.gz",features)
    base.save(OUT/"summary.json",result)
    with (OUT/"positions.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["id","source","lag_us","weight","subset","batch","micro","A_UE","B_UE","third_UEs",
            "waiting","retry","inflight","possible_min","possible_max","feature","all_ages_feature",
            "lost_next_slots_if_B_any_scenario","gained_next_slots_if_B_any_scenario",
            "third_known_saved","third_known_lost","net_events","actual_delta","before_prediction","after_prediction"])
        for f in sorted(features,key=lambda x:x["id"]):
            def changed(k):
                return sorted({tuple(v) for c in f["scenarios"] for v in c["diff"][k]})
            w.writerow([f["id"],*f["key"],f["set"],*f["site"],*f["AB"],f["third"],f["waiting"],
                f["retry"],f["inflight"],*f["feasible"],f["all_ages"][2],changed("lost_slots_if_B"),
                changed("gained_slots_if_B"),f["known_saved"],f["known_lost"],f["delta"]["on"],f["delta"]["actual"],
                f.get("pred",{}).get("vq"),f.get("pred",{}).get("vq_third")])
    names=("opportunities.jsonl.gz","positions.csv","summary.json","PROTOCOL.md")
    base.save(OUT/"receipt.json",dict(status="complete",code=base.checksum(Path(__file__)),
        parent=base.checksum(swap.OUT/"receipt.json"),n=len(features),held_sources=sorted(held),new_complete_branches=0,
        files={p:base.checksum(OUT/p) for p in names}))


if __name__=="__main__":
    main()
