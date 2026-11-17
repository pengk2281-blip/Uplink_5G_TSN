"""Estimate matched future-average delivery gains and check visible-only choices."""
import base64
from collections import Counter
import csv
from pathlib import Path

import numpy as np
from tools import audit_kj1_contention_rank as audit
from tools import review_kj1_contention_futures as replay

OUT,base,rank=replay.OUT,replay.base,replay.rank
READ=rank.trial.quota.read
SUFFIX=audit.SUFFIX
NAMES=audit.NAMES
PUBLIC=("on","actual","grants","locked","flex")


def analyze_source(row,raw):
    seed,case=row["seed"],row["case"]
    groups=raw["groups"]
    assert (seed,row["lag"],case["history"])==(raw["seed"],raw["lag"],raw["history"])
    assert [g["group"] for g in groups]==list(range(replay.N_FUTURES))
    assert len({g["identity"] for g in groups})==len(groups)
    assert len({g["public"] for g in groups})==1
    averages={p:{a:{"metrics":{}} for a in NAMES} for p in SUFFIX}
    for g in groups:
        counts=set()
        for p in SUFFIX:
            for a in NAMES:
                side=g["sides"][p][a]
                m=side["metrics"]
                flags=np.unpackbits(np.frombuffer(base64.b64decode(side["delivered"]),np.uint8),
                                    bitorder="little")[:1200+m["events"]]
                assert int(flags[1200:].sum())==m["on"] and int(flags[:1200].sum())==800+m["flex"]
                periodic=flags[:1200].reshape(12,100)
                assert periodic.sum(axis=1).tolist()==side["flows"]
                for ue,history in enumerate(periodic):
                    missed=np.flatnonzero(history==0)
                    if ue in rank.policy.FLEX:
                        assert np.all(np.diff(missed)>=rank.policy.WINDOW)
                    else:
                        assert not len(missed)
                assert m["locked"]<=rank.trial.CAP[1] and m["grants"]<=rank.trial.CAP[0]
                counts.add(m["events"])
        assert len(counts)==1
    for p in SUFFIX:
        for a in NAMES:
            for k in PUBLIC:
                averages[p][a]["metrics"][k]=float(np.mean([g["sides"][p][a]["metrics"][k] for g in groups]))
    aggregate=dict(seed=seed,case=case,lag=row["lag"],sides=averages)
    details={}
    for ref in ("E",case["top"]):
        for a in NAMES:
            if a==ref or (a,ref) in details:
                continue
            effects={}
            for p in SUFFIX:
                gains=np.array([g["sides"][p][a]["metrics"]["on"]-g["sides"][p][ref]["metrics"]["on"] for g in groups])
                costs=np.array([g["sides"][p][a]["metrics"]["actual"]-g["sides"][p][ref]["metrics"]["actual"] for g in groups])
                effects[p]=dict(on=float(gains.mean()),actual=float(costs.mean()),near=int((np.abs(costs)<=180).sum()),
                    wins=int((gains>0).sum()),ties=int((gains==0).sum()),losses=int((gains<0).sum()),
                    halves=[float(x.mean()) for x in np.split(gains,2)],
                    cost_halves=[float(x.mean()) for x in np.split(costs,2)])
            details[a,ref]=effects
    return aggregate,details


def verify_future_inputs(row,raw):
    seed,lag,cutoff=row["seed"],row["lag"],raw["cutoff"]
    original=base.inputs(seed,lag)
    last_batch=row["case"]["pos"][0]-1
    for group in raw["groups"]:
        messages,_,radio=replay.make_future(seed,group["group"],lag,cutoff,original)
        ids=[[m.ue,m.seq,m.born,m.due] for m in messages]
        assert group["identity"]==rank.trial.trace_hash(ids) and group["radio"]==radio.future.seed
        assert len(messages)-1200==group["sides"]["vq"]["S"]["metrics"]["events"]
        arrivals={}
        for m in messages[1200:]:
            prior=arrivals.get(m.ue)
            if prior is None:
                assert m.seq==0 and 0<=m.born<35000
            else:
                assert m.seq==prior.seq+1 and 20000<=m.born-prior.born<=50000
            arrivals[m.ue]=m
        # Prior late slot reaches this cutoff or later; prior early slot is public only on the fast clock.
        for slot,use_original in ((2*last_batch,lag==0),(2*last_batch+1,False),(2*(last_batch+1),False)):
            expected=radio.original if use_original else radio.future
            for ue in range(12,24):
                for attempt in (1,2):
                    assert radio.fails(ue,slot,attempt)==expected.fails(ue,slot,attempt)


def classify(effects):
    if max(abs(e["actual"]) for e in effects.values())>180:
        return "cost"
    values=[e["on"] for e in effects.values()]
    if min(values)>0:
        return "positive"
    if max(values)<0:
        return "negative"
    return "opposite" if min(values)<0<max(values) else "tie_involved"


def both_halves(effects,positive):
    return all((v>0 if positive else v<0) and abs(c)<=180 for e in effects.values()
               for v,c in zip(e["halves"],e["cost_halves"]))


def relevant_examples(row,acts):
    case=row["case"]
    return dict(seed=row["seed"],lag=row["lag"],pos=case["pos"],top=case["top"],grants=case["grants"],effects={
        a+"-"+b:v for (a,b),v in acts.items()})


def main():
    receipt=READ(OUT/"run.json")
    assert receipt["status"]=="complete" and receipt["code"]==base.checksum(Path(replay.__file__))
    assert receipt["protocol"]==base.checksum(OUT/"PROTOCOL.md") and receipt["inputs"]==base.checksum(rank.OUT/"results.json")
    original=READ(rank.OUT/"results.json")["rows"]
    summaries,details,radios=[],[],set()
    for row,(seed,checksum) in zip(original,receipt["files"],strict=True):
        path=OUT/f"source_{seed}.json"
        assert base.checksum(path)==checksum and row["seed"]==seed
        raw=READ(path)
        verify_future_inputs(row,raw)
        for g in raw["groups"]:
            key=g["radio"]
            assert key not in radios and key==replay.number("radio",seed,g["group"])
            radios.add(key)
        summary,part=analyze_source(row,raw)
        summaries.append(summary)
        details.append(part)

    def summarize_positions(indices,a,ref="E"):
        counts=Counter()
        gains={p:[] for p in SUFFIX}
        costs={p:[] for p in SUFFIX}
        seeds={}
        equal_resource={p:[] for p in SUFFIX}
        for i in indices:
            effect=details[i][a,ref]
            label=classify(effect)
            counts[label]+=1
            counts["near_both_per_draw"]+=sum(1 for g in source_groups[i] if all(
                abs(g["sides"][p][a]["metrics"]["actual"]-g["sides"][p][ref]["metrics"]["actual"])<=180 for p in SUFFIX))
            equal=[g["sides"] for g in source_groups[i] if all(
                g["sides"][p][a]["metrics"]["actual"]==g["sides"][p][ref]["metrics"]["actual"] for p in SUFFIX)]
            counts["equal_both_per_draw"]+=len(equal)
            if equal:
                for p in SUFFIX:
                    equal_resource[p].append(float(np.mean([s[p][a]["metrics"]["on"]-s[p][ref]["metrics"]["on"]
                                                            for s in equal])))
            seeds.setdefault(label,[]).append(summaries[i]["seed"])
            for p in SUFFIX:
                gains[p].append(effect[p]["on"])
                costs[p].append(effect[p]["actual"])
            for pos in (True,False):
                if both_halves(effect,pos):
                    k="repeat_positive" if pos else "repeat_negative"
                    counts[k]+=1
                    seeds.setdefault(k,[]).append(summaries[i]["seed"])
        return dict(n=len(indices),counts=counts,seeds=seeds,means={p:audit.estimate(v) for p,v in gains.items()},
                    costs={p:audit.estimate(v) for p,v in costs.items()},
                    equal_resource_sources=len(equal_resource["vq"]),
                    equal_resource_delivery={p:audit.estimate(v) for p,v in equal_resource.items()})

    source_groups=[READ(OUT/f"source_{r['seed']}.json")["groups"] for r in summaries]
    groups={"all":list(range(64)),"fit":list(range(32)),"hold":list(range(32,64))}
    for b,label,field in ((0,"fast","lag"),(500,"slow","lag"),(2,"third","pos"),(3,"last","pos")):
        groups[label]=[i for i,r in enumerate(summaries) if (r["lag"] if field=="lag" else r["case"]["pos"][1])==b]
    states={k:summarize_positions(ix,"S") for k,ix in groups.items()}
    thirds=summarize_positions(groups["all"],"T")
    original_good=[i for i,r in enumerate(original) if all(audit.diff(r,p,"S","on")>0 and
                   abs(audit.diff(r,p,"S","actual"))<=180 for p in SUFFIX)]
    old_follow=summarize_positions(original_good,"S")
    room=Counter()
    for r,d,m in zip(original,details,summaries):
        top=r["case"]["top"]
        others=[eff for (a,b),eff in d.items() if b==top]
        room["beats_top"]+=int(any(classify(e)=="positive" for e in others))
        room["repeated_beats_top"]+=int(any(both_halves(e,True) for e in others))
        best=[]
        for p in SUFFIX:
            values={a:audit.metric(m,p,a,"on") for a in NAMES}
            best.append({a for a,v in values.items() if v==max(values.values())})
        room["shared_best"]+=int(bool(best[0]&best[1]))
        room["same_unique_best"]+=int(len(best[0])==1 and best[0]==best[1])
    fit,held=summaries[:32],summaries[32:]
    predictions={full:{a:audit.prediction(fit,held,a,full) for a in ("S","T")} for full in (False,True)}
    picks=[]
    for r in held:
        chosen={"event":"E","frozen":r["case"]["top"]}
        for full,estimators in predictions.items():
            scores={"E":0.,**{a:f[r["seed"]] for a,f in estimators.items()}}
            for menu,order in (("pair",("E","S")),("all",NAMES)):
                chosen[("public" if full else "basic")+"_"+menu]=max(order,key=scores.get)
        picks.append(chosen)
    evals={}
    for method in picks[0]:
        out={}
        for p in SUFFIX:
            net={k:[audit.diff(r,p,d[method],k) for r,d in zip(held,picks)] for k in PUBLIC}
            switches=Counter()
            for r,d,gain in zip(held,picks,net["on"]):
                a=d[method]
                if a!="E":
                    switches[a+audit.sign(gain)]+=1
            out[p]=dict(means={k:audit.estimate(v) for k,v in net.items()},switches=switches)
        evals[method]=out
    increments={}
    for name in ("pair","all"):
        for other in ("basic_"+name,"frozen"):
            increments[name+"_vs_"+other]={p:audit.estimate([audit.diff(r,p,d["public_"+name],"on",d[other])
                for r,d in zip(held,picks)]) for p in SUFFIX}
    recognition={}
    for method in picks[0]:
        cm=Counter()
        for choices,d in zip(picks,details[32:]):
            good=classify(d["S","E"])=="positive"
            cm[("actual_positive" if good else "other")+("_state" if choices[method]=="S" else "_pass")]+=1
        recognition[method]=cm
    base.save(OUT/"audit.json",dict(parent=base.checksum(OUT/"run.json"),sources=len(original),future_keys=len(radios),
        branches=len(radios)*6,states=states,third=thirds,old_follow=old_follow,room=room,recognition=recognition,
        evaluation=evals,increments=increments,choices=picks,positions=[relevant_examples(r,d) for r,d in zip(summaries,details)]))
    with (OUT/"positions.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        fields=["业务源","数据划分","反馈延迟_us","批号","批内第几笔","状态UE","事件UE",
                "待授强制状态数","当批两状态欠账之和","事件当前槽可赶及比例","事件下批首槽可赶及比例",
                "已发尚在账事件授权数","当前首选","留出二选预测","留出三选预测","两接续状态优于事件判定",
                "两半均为近成本状态胜","两半均为近成本事件胜"]
        cols=[(p,a,k) for p in SUFFIX for a in ("S","T") for k in ("on","actual","first6","last6")]
        writer=csv.writer(stream)
        writer.writerow(fields+["_".join(c) for c in cols])
        for i,(r,d) in enumerate(zip(summaries,details)):
            c=r["case"]
            extra=c["features"]["E"][1]
            row=[r["seed"],"拟合" if i<32 else "留出",r["lag"],c["pos"][0],c["pos"][1]+1,
                 c["grants"]["S"][0],c["grants"]["E"][0],len(c["required"]),round(extra[0]*18),
                 extra[15],extra[16],extra[10],c["top"],picks[i-32]["public_pair"] if i>=32 else "",
                 picks[i-32]["public_all"] if i>=32 else "",classify(d["S","E"]),
                 both_halves(d["S","E"],True),both_halves(d["S","E"],False)]
            for p,a,k in cols:
                effect=d[a,"E"][p]
                row.append(effect["halves"][0 if k=="first6" else 1] if k in ("first6","last6") else effect[k])
            writer.writerow(row)


if __name__=="__main__":
    main()
