"""Summarize complete-message consequences of the public batch layouts."""
from collections import Counter
import csv
from dataclasses import replace
import hashlib
from pathlib import Path
import numpy as np

from tools import review_kj1_batch_backtrace as study
from tools.audit_kj1_contention_rank import estimate

OUT,read,base=study.OUT,study.read,study.base
FIELDS=("on","actual","locked","grants","flex")
ARMS=("vq","bc")


def first_difference(a,b):
    return next((i+1 for i,(x,y) in enumerate(zip(a,b)) if x!=y),
                min(len(a),len(b))+1 if len(a)!=len(b) else 0)


def compare(data,entry,name,other):
    a,b=(study.key(entry["plans"][k]) for k in (name,other))
    result={}
    for arm in ARMS:
        rows=[r["layouts"] for r in data if r["arm"]==arm]
        assert len(rows)==12
        delta={k:[row[a]["metrics"][k]-row[b]["metrics"][k] for row in rows] for k in FIELDS}
        summary={k:float(np.mean(v)) for k,v in delta.items()}
        summary["on_halves"]=[float(np.mean(delta["on"][i:i+6])) for i in (0,6)]
        summary["cost_halves"]=[float(np.mean(delta["actual"][i:i+6])) for i in (0,6)]
        summary["win_tie_loss"]=[sum(v>0 for v in delta["on"]),sum(v==0 for v in delta["on"]),sum(v<0 for v in delta["on"])]
        if entry["seed"] in study.FOCUS:
            next_added,next_lost,scheduled_added,scheduled_lost=Counter(),Counter(),Counter(),Counter()
            changes=Counter()
            for row in rows:
                x,y=row[a],row[b]
                pending=lambda t:set(t["next"]["pending"])|set(t["next"]["retry"])
                next_added.update(sorted(pending(x)-pending(y)))
                next_lost.update(sorted(pending(y)-pending(x)))
                def next_ues(side):
                    return {(i//2,"s") if i<8 else ((i-8)//4+12,"r" if (i-8)%4>=2 else "n")
                            for i in side["next_layout"]}
                def label(item):
                    i,mode=item
                    ue=study.policy.FLEX[i] if mode=="s" else i
                    return str(ue)+"_"+mode
                scheduled_added.update(label(i) for i in next_ues(x)-next_ues(y))
                scheduled_lost.update(label(i) for i in next_ues(y)-next_ues(x))
                for key in ("pending","retry","inflight","required"):
                    changes[key]+=int(x["next"][key]!=y["next"][key])
                changes["next_ue_layout"]+=int(next_ues(x)!=next_ues(y))
            summary["next"]=dict(changed=changes,eligible_added=next_added,eligible_lost=next_lost,
                served_added=scheduled_added,served_lost=scheduled_lost,
                mean_tb_retry_change=float(np.mean([row[a]["retry"]-row[b]["retry"] for row in rows])))
        result[arm]=summary
    return result


def summarize(rows,key):
    return {p:{k:estimate([r["effects"][key][p][k] for r in rows]) for k in FIELDS} for p in ARMS}


def public_timing_check(entry,ues):
    """Two legal birth histories with the very same public observation, stopped before action."""
    seed,b,lag=entry["seed"],entry["anchor"],entry["lag"]
    original,clock,radio=base.inputs(seed,lag)
    heads={}
    for ue in ues:
        lo,hi=entry["public"]["pending"][str(ue)][:2]
        head,=[m for m in original if m.ue==ue and lo<=m.born<=hi]
        heads[ue]=head
    u,v=ues
    delta={u:heads[v].born-heads[u].born,v:heads[u].born-heads[v].born}
    alternate=sorted(replace(m,born=m.born+delta[m.ue]) if m.ue in delta and m.seq>=heads[m.ue].seq else m
                     for m in original)
    alternate=[m for m in alternate if m.born<base.flow.SOURCE_END]
    class Reached(Exception):
        pass
    class Observer(study.trial.Actor):
        def choose(self,st):
            if st.tick//study.trial.old.CYCLE==b:
                assert not st.issued
                self.book.advance(b)
                h=study.policy.BatchHistory(st)
                menu=self.book.menu(h.menu(st)[0])
                raw,q,mask=study.policy.encode(st,h,menu)
                self.observation=dict(features=hashlib.sha256(raw.tobytes()+q.tobytes()+mask.tobytes()).hexdigest(),
                    public=study.snapshot(st,h,self.book),last_rx={ue:st.last_rx.get(ue) for ue in ues},
                    last_issue={ue:st.last_issue_us.get(ue) for ue in ues})
                assert [r[:3] for r in self.picks]==entry["prefix"]
                raise Reached
            return super().choose(st)
    checks=[]
    for messages in (original,alternate):
        obs=Observer(teacher=True)
        ep=study.policy.dyn.Episode(base.PROFILE,messages,obs,clock,radio)
        try:
            while not ep.complete:
                ep.step()
        except Reached:
            checks.append(obs.observation)
    assert len(checks)==2 and checks[0]==checks[1]
    assert checks[0]["public"]["digest"]==entry["public"]["digest"]
    earliest=study.policy.air.wire_finish((b+2)*study.policy.air.CYCLE,False)
    deadlines=[{ue:heads[ue].due+factor*delta[ue] for ue in ues} for factor in (0,1)]
    winners=[[ue for ue in ues if caps[ue]*1000>=earliest] for caps in deadlines]
    assert len(winners[0])==len(winners[1])==1 and winners[0]!=winners[1]
    return dict(seed=seed,batch=b,ues=ues,original_and_swapped_deadlines_us=deadlines,
                earliest_next_egress_ns=earliest,timely_possible_next=winners,
                history=checks[0]["public"]["digest"],feature_hash=checks[0]["features"],
                last_rx=checks[0]["last_rx"],last_issue=checks[0]["last_issue"])


def main():
    reg=read(OUT/"run.json")
    assert reg["status"]=="complete" and reg["plan"]==base.checksum(OUT/"plans.json")
    plans=read(OUT/"plans.json")
    assert plans["code"]==base.checksum(Path(study.__file__))
    assert plans["protocol"]==base.checksum(OUT/"PROTOCOL.md")
    source_rows=[]
    details=[]
    old_terminal=read(study.future.OUT/"audit.json")["states"]["all"]["seeds"]
    for e,file in zip(plans["entries"],reg["files"],strict=True):
        path=OUT/file["file"]
        assert file["hash"]==base.checksum(path)
        data=read(path)
        assert {(r["group"],r["arm"]) for r in data}=={(g,p) for g in range(12) for p in ARMS} and len(data)==24
        keys={study.key(plan) for plan in e["plans"].values()}
        for r in data:
            assert set(r["layouts"])==keys
            assert all(v["metrics"]["fixed"]==800 for v in r["layouts"].values())
        baseline=e["plans"]["deadline"]
        if e["seed"] in study.FOCUS:
            details.append(dict(seed=e["seed"],anchor=e["anchor"],prior=e["prior"],
                results={k:compare(data,e,k,"deadline") for k in e["plans"] if k!="deadline"}))
        if e["prior"]:
            continue
        comparisons=(("with_inflight","deadline"),("with_inflight","frozen"),("no_inflight","deadline"),
                     ("with_inflight","no_inflight"),("frozen","deadline"))
        diffs={name:first_difference(p,baseline) for name,p in e["plans"].items()}
        lost=next(st for st in e["steps"] if not st["together"])["m"]
        step=e["steps"][lost-1] if lost else None
        cause="batch_start"
        if step:
            ue,slot,kind=step["grant"]
            if kind=="state":
                cause="required_state" if ue in step["required"] else "optional_state"
            else:
                req=e["public"]["retries" if kind=="retry" else "pending"][str(ue)]
                cause=kind+("_can_defer" if max(req[4:])>0 else "_last_batch")
        terminal_label=next(k for k in ("positive","negative","opposite","tie_involved","cost")
                            if e["seed"] in old_terminal.get(k,[]))
        source_rows.append(dict(seed=e["seed"],anchor=e["anchor"],lost_after=lost,diffs=diffs,
            inflight_change=e["plans"]["with_inflight"]!=e["plans"]["no_inflight"],
            initial_inflight=len(e["public"]["inflight"]),loss_cause=cause,terminal_label=terminal_label,
            effects={a+"_vs_"+b:compare(data,e,a,b) for a,b in comparisons}))
    assert [r["seed"] for r in source_rows]==list(base.TRAIN)
    splits=dict(all=source_rows,first32=source_rows[:32],last32=source_rows[32:],
        early_change=[r for r in source_rows if r["diffs"]["with_inflight"] in (1,2)],
        later_change=[r for r in source_rows if r["diffs"]["with_inflight"] in (3,4)],
        inflight_change=[r for r in source_rows if r["inflight_change"]])
    aggregates={n:dict(n=len(rs),metrics={k:summarize(rs,k) for k in source_rows[0]["effects"]})
                for n,rs in splits.items()}
    data=dict(aggregate=aggregates,positions=source_rows,focus=details,
              first_change=Counter(r["diffs"]["with_inflight"] for r in source_rows),
              lost_after=Counter(r["lost_after"] for r in source_rows),
              loss_cause_by_terminal={c:Counter(r["terminal_label"] for r in source_rows if r["loss_cause"]==c)
                    for c in sorted({r["loss_cause"] for r in source_rows})},
              originally_reused=sum(f["reused"] for f in reg["files"]),new=sum(f["new"] for f in reg["files"]))
    data["timing_witnesses"]=[public_timing_check(next(e for e in plans["entries"] if
        e["seed"]==seed and e["anchor"]==batch),ues) for seed,batch,ues in
        ((761259,111,(18,23)),(761261,53,(18,22)))]
    base.save(OUT/"audit.json",data)
    with (OUT/"positions.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["业务源","批号","哪一笔后不能兼顾状态事件","与期限规则首次分歧的笔次_0为相同","批首旧事件在途数",
            "计入在途是否改变排布","VQ接续完整交付差","BC接续完整交付差","VQ实发差","BC实发差"])
        for r in source_rows:
            e=r["effects"]["with_inflight_vs_deadline"]
            writer.writerow([r["seed"],r["anchor"],r["lost_after"],r["diffs"]["with_inflight"],r["initial_inflight"],
                r["inflight_change"],*[e[p][k] for k in ("on","actual") for p in ARMS]])


if __name__=="__main__":
    main()
