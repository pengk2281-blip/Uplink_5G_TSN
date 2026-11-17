"""Summarize candidate rankings, common-resource switches and train-source holdout."""
from collections import Counter
from itertools import combinations
import gzip
import json
import numpy as np

from tools import review_kj1_contention_rank as replay

OUT,base = replay.OUT,replay.base
NAMES = ("E","S","T")
SUFFIX = ("vq","bc")


def metric(row,suffix,action,key):
    return row["sides"][suffix][action]["metrics"][key]


def diff(row,suffix,action,key,reference="E"):
    return metric(row,suffix,action,key)-metric(row,suffix,reference,key)


def estimate(items):
    x=np.asarray(items,dtype=float)
    if not len(x):
        return None
    ix=np.random.default_rng(4096).integers(len(x),size=(10000,len(x)))
    return [float(x.mean()),*map(float,np.quantile(x[ix].mean(axis=1),[.025,.975]))]


def sign(v):
    return "+" if v>0 else "-" if v<0 else "0"


def features(row,action,full):
    basic,extra=row["case"]["features"][action]
    return basic+extra if full else basic


def prediction(fit,hold,action,full):
    train=[r for r in fit if r["case"] and action in r["case"]["named"]]
    test=[r for r in hold if r["case"] and action in r["case"]["named"]]
    if not test:
        return {}
    if not train:
        return {r["seed"]:float("-inf") for r in test}
    x=np.asarray([features(r,action,full) for r in train])
    y=np.array([np.mean([diff(r,p,action,"on") for p in SUFFIX]) for r in train])
    mean,sd=x.mean(axis=0),x.std(axis=0)
    sd[sd<1.e-10]=1.
    z=(x-mean)/sd
    w=np.linalg.solve(z.T@z+len(x)*np.eye(z.shape[1]),z.T@(y-y.mean()))
    return {r["seed"]:float(((np.asarray(features(r,action,full))-mean)/sd)@w+y.mean()) for r in test}


def main():
    result=replay.trial.quota.read(OUT/"results.json")
    assert result["protocol"]==base.checksum(OUT/"PROTOCOL.md")
    rows=result["rows"]
    census,coverage=Counter(),Counter()
    pairs={p:Counter() for p in ("S:E","T:E","T:S")}
    stable={n:[] for n in ("S","T")}
    ties=Counter()
    examples={}
    layouts=Counter()
    archived=0
    opportunity=Counter()
    deadline_patterns=Counter()
    for r in rows:
        census.update(r["census"])
        c=r["case"]
        if not c:
            continue
        coverage["sources"]+=1
        coverage[f"micro_{c['pos'][1]}"]+=1
        coverage[f"top_{c['top']}"]+=1
        if "T" in c["named"]:
            third=c["grants"]["T"]
            coverage["third_"+(third[2] if third else "stop")]+=1
        path=OUT/f"source_{r['seed']}.jsonl.gz"
        assert base.checksum(path)==r["archive"]
        identities=None
        flags={}
        with gzip.open(path,"rt",encoding="utf8") as stream:
            for line in stream:
                (seed,lag,p,a,aid),block=json.loads(line)
                assert (seed,lag,aid)==(r["seed"],r["lag"],c["named"][a])
                ids=[v[:4] for v in block["messages"]]
                if identities is None:
                    identities=ids
                assert identities==ids
                mask=np.array([v[5] for v in block["messages"][1200:]],bool)
                assert int(mask.sum())==metric(r,p,a,"on")
                flags[p,a]=mask
                archived+=1
        assert len(flags)==2*len(c["named"])
        rankings=[]
        winners=[]
        for p in SUFFIX:
            scores={a:metric(r,p,a,"on") for a in c["named"]}
            rankings.append([sign(scores[a]-scores[b]) for a,b in combinations(c["named"],2)])
            winners.append({a for a,v in scores.items() if v==max(scores.values())})
        ties["same_order"]+=int(rankings[0]==rankings[1])
        ties["overlap_best"]+=int(bool(winners[0]&winners[1]))
        ties["same_unique_best"]+=int(winners[0]==winners[1] and len(winners[0])==1)
        ties["flat_both"]+=int(all(len(v)==len(c["named"]) for v in winners))
        ties["no_shared_best"]+=int(not winners[0]&winners[1])
        # Retrospective headroom over the actual model choice, never a deployable selector.
        top=c["top"]
        beats_top=[a for a in c["named"] if all(diff(r,p,a,"on",top)>0 and
                   abs(diff(r,p,a,"actual",top))<=180 for p in SUFFIX)]
        opportunity["both_beat_model_near"]+=bool(beats_top)
        opportunity["S_beats_model_near"]+=int("S" in beats_top)
        opportunity["E_beats_model_near"]+=int("E" in beats_top)
        opportunity["T_beats_model_near"]+=int("T" in beats_top)
        opportunity["both_beat_model_exact"]+=int(any(all(diff(r,p,a,"actual",top)==0
            for p in SUFFIX) for a in beats_top))
        assert c["debt"][str(c["grants"]["S"][0])]==0
        extra=c["features"]["E"][1]
        # These two fractions describe the public birth interval, not predicted success probability.
        deadline_patterns[str((round(extra[15],4),round(extra[16],4)))]+=1
        for key,bucket in pairs.items():
            a,b=key.split(":")
            if a not in c["named"]:
                continue
            gains=[diff(r,p,a,"on",b) for p in SUFFIX]
            costs=[diff(r,p,a,"actual",b) for p in SUFFIX]
            bucket["".join(map(sign,gains))]+=1
            if max(map(abs,costs))<=180:
                opportunity[key+"_both_wins_near"]+=int(min(gains)>0)
                opportunity[key+"_both_losses_near"]+=int(max(gains)<0)
            if max(map(abs,costs))==0:
                opportunity[key+"_both_wins_exact"]+=int(min(gains)>0)
                opportunity[key+"_reversal_exact"]+=int(gains[0]*gains[1]<0)
            for p in SUFFIX:
                layouts[p+"_"+key]+=int(r["sides"][p][a]["layout"]==r["sides"][p][b]["layout"])
            if b=="E" and min(gains)>0 and max(map(abs,costs))<=180:
                detail=dict(seed=r["seed"],lag=r["lag"],pos=c["pos"],candidate=a,top=c["top"],
                            gains=gains,costs=costs,
                            gross=[[int((flags[p,a]&~flags[p,b]).sum()),int((flags[p,b]&~flags[p,a]).sum())] for p in SUFFIX],
                            states=[diff(r,p,a,"flex") for p in SUFFIX],
                            locks=[diff(r,p,a,"locked") for p in SUFFIX],
                            grants=[diff(r,p,a,"grants") for p in SUFFIX])
                stable[a].append(detail)
            if key=="S:E" and gains[0]*gains[1]<0 and max(map(abs,costs))==0 and "flip" not in examples:
                examples["flip"]=dict(seed=r["seed"],pos=c["pos"],lag=r["lag"],gains=gains,costs=costs)

    fit,hold=rows[:32],rows[32:]
    predictions={full:{a:prediction(fit,hold,a,full) for a in ("S","T")} for full in (False,True)}
    decisions=[]
    for r in hold:
        picks={"event":"E","frozen":r["case"]["top"] if r["case"] else "E"}
        for full,pred in predictions.items():
            scores={"E":0.}
            for a,d in pred.items():
                if r["seed"] in d:
                    scores[a]=d[r["seed"]]
            for menu,options in (("pair",("E","S")),("all",NAMES)):
                picks[("public" if full else "basic")+"_"+menu]=max(
                    (a for a in options if a in scores),key=scores.get)
        decisions.append(picks)
    assessment={}
    for choice in decisions[0]:
        per={}
        for p in SUFFIX:
            vals={k:[] for k in ("on","actual","flex","locked","grants")}
            hist=Counter()
            for r,ds in zip(hold,decisions):
                a=ds[choice]
                gain=diff(r,p,a,"on") if r["case"] else 0
                for k in vals:
                    vals[k].append(diff(r,p,a,k) if r["case"] else 0)
                if a!="E":
                    hist[a+sign(gain)]+=1
            per[p]=dict(metrics={k:estimate(v) for k,v in vals.items()}, switches=hist)
        assessment[choice]=per
    incremental={}
    for pair in ("pair","all"):
        for comparator in ("basic_"+pair,"frozen"):
            incremental[pair+"_vs_"+comparator]={p:estimate([diff(r,p,d["public_"+pair],"on",d[comparator])
                if r["case"] else 0 for r,d in zip(hold,decisions)]) for p in SUFFIX}
    counts={str(lag):sum(1 for r in rows if r["lag"]==lag and r["case"]) for lag in (0,500)}
    base.save(OUT/"audit.json",dict(census=census,coverage=coverage,feedback_sources=counts,
        archived=archived,rank=ties,signs=pairs,equal_layout=layouts,stable=stable,examples=examples,
        heldout_eligible=sum(r["case"] is not None for r in hold),choices=decisions,
        assessment=assessment,incremental=incremental,opportunity=opportunity,
        deadline_patterns=deadline_patterns,raw_hash=base.checksum(OUT/"results.json")))


if __name__=="__main__":
    main()
