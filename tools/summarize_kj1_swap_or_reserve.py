"""Fit public prefix-only diagnostics on disjoint sources; audit intervention results."""
import csv
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from tools import review_kj1_swap_or_reserve as run

OUT,age,base,parent=run.OUT,run.age,run.base,run.parent


def prediction(rows,tests,vq):
    training=[r for r in rows if r["site"]]
    def features(row):
        s=row["site"]
        return s["raw"]+(s["vq"] if vq else [])
    x=np.array([features(r) for r in training])
    y=np.array([r["delta"]["on"] for r in training])
    mu=x.mean(axis=0)
    sd=x.std(axis=0)
    sd[sd<1e-12]=1
    z=(x-mu)/sd
    w=np.linalg.solve(z.T@z+len(x)*np.eye(x.shape[1]),z.T@(y-y.mean()))
    for r in tests:
        r["pred"]["vq" if vq else "raw"]=float(y.mean()+((features(r)-mu)/sd)@w) if r["site"] else 0.
    return dict(mean=mu.tolist(),scale=sd.tolist(),coef=w.tolist(),intercept=float(y.mean()),n=len(x))


def interval(rows,values):
    if not rows:
        return None
    seed=np.array([r["key"][0] for r in rows])
    v=np.array(values)
    clusters=np.unique(seed)
    sizes=np.array([sum(seed==s) for s in clusters])
    sums=np.array([v[seed==s].sum() for s in clusters])
    ix=np.random.default_rng(4096).integers(len(clusters),size=(10000,len(clusters)))
    return [float(v.mean()),*np.quantile(sums[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist()]


def total(rows):
    ret=dict(n=len(rows),sources=len({r["key"][0] for r in rows}),actual_sites=sum(bool(r["site"]) for r in rows))
    ret["counts"]={k:sum(len(r["changes"][k]) for r in rows) for k in ("event_saved","event_lost","state_saved","state_lost")}
    for k in ("on","actual","locked","grants","flex","fixed"):
        values=[r["delta"][k] for r in rows]
        ret[k]=[sum(values),interval(rows,values)]
    ret["early_late"]=[sum(r[k] for r in rows) for k in ("early","late")]
    ret["signs"]=[sum(np.sign(r["delta"]["on"])==s for r in rows).item() if rows else 0 for s in (1,0,-1)]
    ret["donor_on_before_after"]=[sum(r["donor"][i]["on"] for r in rows if r["donor"]) for i in (0,1)]
    ret["original_blocked"]=[sum(len(r["blocked"]) for r in rows),sum(t["on"] for r in rows for t in r["blocked"])]
    ret["alt_on_before_after"]=[sum(r["alt"][i]["on"] for r in rows if r["alt"]) for i in (0,1)]
    ret["marginal"]=dict(Counter("none" if not r["marginal"] else
                          "state" if r["marginal"][2]<12 else "regrant" if r["marginal"][4] else "fresh"
                          for r in rows if r["mode"]=="reserve"))
    if rows and rows[0]["mode"]=="reserve":
        ret["late_grants_extra_tie_less"]=[sum(int(np.sign(r["tail_grants"])==s) for r in rows) for s in (1,0,-1)]
    return ret


def judged(rows,name):
    take=[r["pred"][name]>0 for r in rows]
    vals=lambda k:[r["delta"][k]*v for r,v in zip(rows,take)]
    counts=[[sum(1 for r,t in zip(rows,take) if t==chosen and int(np.sign(r["delta"]["on"]))==sign)
             for sign in (1,0,-1)] for chosen in (True,False)]
    against={k:interval(rows,[r["original"][k]-r["deadline"][k]+x for r,x in zip(rows,vals(k))])
             for k in ("on","actual","flex")}
    changes={k:sum(len(r["changes"][k]) for r,t in zip(rows,take) if t) for k in rows[0]["changes"]}
    return dict(n=len(rows),take=sum(take),outcome_matrix=counts,changes=changes,
        against_deadline=against,delta={k:interval(rows,vals(k)) for k in ("on","actual","locked","grants","flex")},
        versus_all=interval(rows,[r["delta"]["on"]*(t-1) for r,t in zip(rows,take)]))


def main():
    receipt=age.read(OUT/"receipt.json")
    assert receipt["status"]=="complete"
    assert receipt["protocol"]==base.checksum(OUT/"PROTOCOL.md")
    assert receipt["code"]==base.checksum(Path(run.__file__))
    assert all(base.checksum(OUT/k)==v for k,v in receipt["files"].items())
    rows=run.read_gz(OUT/"outcomes.jsonl.gz")
    jobs={j["id"]:j for j in run.read_gz(OUT/"anchors.jsonl.gz")}
    results={r["id"]:r for r in rows}
    for s in age.NEW:
        original=parent.archive(s)
        for idx,block in run.read_gz(OUT/f"source_{s}.jsonl.gz"):
            r=results[idx]
            k,lag,rep=r["key"]
            ref=original[lag,rep][0]
            assert k==s and run.trial.trace_hash(block)==r["trace"] and run.trial.trace_hash(ref)==r["baseline"]
            assert base.verify_contract(block["messages"]) and [m[:4] for m in ref["messages"]]==[m[:4] for m in block["messages"]]
            r["tail_grants"]=sum(g[1]//2>=run.RELEASE for g in block["grants"])-sum(g[1]//2>=run.RELEASE for g in ref["grants"])
    for r in rows:
        r.setdefault("tail_grants",0)
        r["pred"]={"all":float(bool(r["site"])),"simple":float(r["site"]["simple"]) if r["site"] else 0.}
    report={}
    fits={}
    for mode in ("swap","reserve"):
        mech=[r for r in rows if r["set"]=="mechanism" and r["mode"]==mode]
        held=[r for r in rows if r["set"]=="held" and r["mode"]==mode]
        assert {r["key"][0] for r in mech}.isdisjoint(r["key"][0] for r in held)
        for vq in (False,True):
            fits[f"{mode}_{int(vq)}"]=prediction(mech,held,vq)
        report[mode]={}
        for group,sub in (("mechanism",mech),("held",held)):
            report[mode][group]={}
            for lag in ("all",0,500):
                data=[r for r in sub if lag=="all" or r["key"][1]==lag]
                collect={"all":total(data),"near":total([r for r in data if abs(r["delta"]["actual"])<=180]),
                         "exact":total([r for r in data if r["delta"]["actual"]==0])}
                if group=="held":
                    collect["judge"]={n:judged(data,n) for n in ("all","simple","raw","vq")}
                    collect["vq_minus_raw"]=interval(data,[r["delta"]["on"]*
                        (int(r["pred"]["vq"]>0)-int(r["pred"]["raw"]>0)) for r in data])
                report[mode][group][str(lag)]=collect
    pair={}
    for r in rows:
        if r["set"]=="held":
            pair.setdefault(tuple(r["key"]),{})[r["mode"]]=r
    assert len(pair)==24 and all(len(p)==2 for p in pair.values())
    report["reserve_minus_swap"]={}
    for name in ("all","simple","raw","vq"):
        g=[p["swap"] for p in pair.values()]
        d=[p["reserve"]["delta"]["on"]*(p["reserve"]["pred"][name]>0)-
           p["swap"]["delta"]["on"]*(p["swap"]["pred"][name]>0) for p in pair.values()]
        report["reserve_minus_swap"][name]=interval(g,d)
    original=run.read_gz(parent.OUT/"census.jsonl.gz")
    coverage=Counter()
    with (OUT/"population.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["source","feedback_us","init","ue","seq","original_class","cohort","branch_ids","same_target_timely"])
        for x in original:
            if x["class"] not in ("fresh_event","blocked_by_quota"):
                continue
            found=[]
            for r in rows:
                if r["key"]!=x["key"][:3] or not r["site"]:
                    continue
                target=x["key"][-2:]
                if x["class"]=="fresh_event" and r["mode"]=="swap" and r["site"]["pos"]==x["last"]["pos"] and r["alt"] and r["alt"][1]["id"]==target:
                    found.append([r["id"],r["alt"][1]["on"]])
                if x["class"]=="blocked_by_quota" and r["mode"]=="reserve":
                    target_row,=(t for t in r["blocked"] if t["id"]==target)
                    found.append([r["id"],target_row["on"]])
            coverage[x["class"],bool(found)]+=1
            w.writerow([*x["key"],x["class"],"held" if x["key"][0] in receipt["held"] else "mechanism",
                        ",".join(str(v[0]) for v in found),",".join(str(v[1]) for v in found)])
    report["population"]={str(k):v for k,v in coverage.items()}
    for r in rows:
        r["mechanism_target"]=jobs[r["id"]]["case"]["key"][-2:] if jobs[r["id"]]["case"] else None
        for k in ("on","actual"):
            assert isinstance(r["delta"][k],int)
    base.save(OUT/"judges.json",fits)
    base.save(OUT/"summary.json",report)
    parent.dump(OUT/"judgments.jsonl.gz",rows)
    with (OUT/"comparisons.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["id","source","feedback_us","init","arm","cohort","site","donor_UE_slot","candidate_UE_slot",
                    "event_saved","event_lost","net_early","net_tail","net_event","net_periodic","actual_delta","locked_delta",
                    "grant_delta","tail_grant_delta","original_blocked","blocked_rescued","simple","raw_estimate","vq_estimate"])
        for r in rows:
            st=r["site"] or {}
            w.writerow([r["id"],*r["key"],r["mode"],r["set"],st.get("pos"),st.get("donor"),st.get("candidate"),
                len(r["changes"]["event_saved"]),len(r["changes"]["event_lost"]),r["early"],r["late"],
                *[r["delta"][k] for k in ("on","flex","actual","locked","grants")],r["tail_grants"],
                len(r["blocked"]),sum(t["on"] for t in r["blocked"]),r["pred"]["simple"],
                r["pred"].get("raw"),r["pred"].get("vq")])


if __name__=="__main__":
    main()
