"""Endpoint, action treatment, matched transmission, and reserve accounting."""
from collections import Counter,defaultdict
import csv
from itertools import islice
from pathlib import Path

import numpy as np

from tools import audit_kj1_frozen_quota as prior
from tools import train_kj1_quota_learning as trial

OUT,base,old=trial.OUT,trial.base,trial.old
read=trial.quota.read


def verify_pairs(stream,cases,rows,rep,arm,source_cache):
    for r in rows:
        seed,lag=r["seed"],r["lag"]
        c=cases[seed,lag]
        assert c["actions"]==r["actions"] and c["history"]==r["history"] and c["balance"]==r["balance"]
        prefix=c["prefix"]
        flags=[]
        for action,side in zip(c["actions"],("state_side","event_side")):
            key,forced,block=next(stream)
            assert key==[seed,lag,rep,arm] and action==forced
            assert [d[:3] for d in islice(block["decisions"],len(prefix))]==prefix
            assert block["decisions"][len(prefix)][:3]==[*c["pos"],action]
            if (seed,lag) not in source_cache:
                ms,_,radio=base.inputs(seed,lag)
                source_cache[seed,lag]=([[m.ue,m.seq,m.born,m.due] for m in ms],radio)
            ids,radio=source_cache[seed,lag]
            met,_,timeline=old.audit.metrics(block,ids,radio)
            assert met["grants"]<=trial.CAP[0] and met["locked"]<=trial.CAP[1]
            assert all(r[side][k]==met[k] for k in ("on","flex","locked","actual","grants"))
            batch=c["pos"][0]
            assert r[side]["layout"]==sorted([u,s,w,re] for u,s,_,w,_,_,re in block["grants"] if s//2==batch)
            flags.append(np.frombuffer(timeline[1200:],dtype=np.uint8))
        a,b=flags
        saved,lost=int((b>a).sum()),int((a>b).sum())
        assert [r["saved"],r["lost"],r["gap"]]==[saved,lost,saved-lost]


def check_branches(ev,tr):
    cases=read(OUT/"cases.json")
    idx={(s,l):c for sub in cases.values() for s,l,c in sub if c}
    sources={}
    training=defaultdict(Counter)
    for rep in trial.REPS:
        for arm in trial.ARMS:
            stream=old.items(OUT/f"train_{rep}_{arm}.jsonl.gz")
            records=read(OUT/f"log_{rep}_{arm}.json")
            assert len(records)==16 and [ep[0] for g in records for ep in g["episodes"]]==list(base.TRAIN)
            for g in records:
                assert g["error"]<3e-5
                verify_pairs(stream,idx,g["cases"],rep,arm,sources)
                for r in g["cases"]:
                    training[arm]["positive" if r["gap"]>0 else "negative" if r["gap"]<0 else "tie"]+=1
            assert next(stream,None) is None
    diag=defaultdict(list)
    for s,l,h,rows in ev["mechanism"]:
        path=OUT/f"diagnostic_{s}_{l}.jsonl.gz"
        assert base.checksum(path)==h
        stream=old.items(path)
        for r in rows:
            verify_pairs(stream,idx,[r],r["rep"],r["arm"],sources)
            diag[r["arm"]].append(r)
        assert next(stream,None) is None
    results={}
    for arm,rows in diag.items():
        groups={}
        for sign,key in ((1,"event_better"),(-1,"state_better"),(0,"tie")):
            select=[r for r in rows if np.sign(r["gap"])==sign]
            groups[key]=dict(n=len(select),up=sum(r["change"]>1e-10 for r in select),
                             down=sum(r["change"]< -1e-10 for r in select),
                             pp=float(np.mean([100*r["change"] for r in select])) if select else None,
                             saved=sum(r["saved"] for r in select),lost=sum(r["lost"] for r in select))
        groups["same_layout"]=sum(r["state_side"]["layout"]==r["event_side"]["layout"] for r in rows)
        groups["n"]=len(rows)
        results[arm]=groups
    return dict(train=training,diagnostic=results,train_pairs_per_arm=tr["train_pairs"])


def summary(values):
    v=np.asarray(values,dtype=float).reshape(len(trial.NEW),2,len(trial.REPS))
    ix=np.random.default_rng(4096).integers(len(v),size=(10000,len(v)))
    result={}
    for name,arr in (("fast",v[:,0]),("slow",v[:,1]),("all",v.mean(axis=1))):
        source=arr.mean(axis=1)
        result[name]=dict(mean=float(source.mean()),ci=np.quantile(source[ix].mean(axis=1),[.025,.975]).tolist(),
                          reps=arr.mean(axis=0).tolist())
    return result


def main():
    ev=read(OUT/"evaluation.json")
    tr=read(OUT/"training.json")
    assert ev["status"]==tr["status"]=="complete" and base.checksum(OUT/"training.json")==ev["training"]
    assert all(base.checksum(OUT/n)==h for n,h in tr["files"].items())
    assert all(base.checksum(base.ROOT/n)==h for n,h in tr["hashes"].items())
    assert tr["cases"]==base.checksum(OUT/"cases.json")
    assert tr["demo"]["file"]==base.checksum(OUT/"demonstrations.npz")
    assert ev["code"]==base.checksum(Path(__file__).with_name("eval_kj1_quota_learning.py").resolve())
    branch=check_branches(ev,tr)
    samples=defaultdict(list)
    raw=defaultdict(list)
    total=unique=0
    for s,n,h in ev["business"]:
        path=OUT/f"business_{s}.jsonl.gz"
        assert base.checksum(path)==h
        data={}
        sources={}
        for key,block,met,flows,bal,filtered,replanned in old.items(path):
            seed,l,rep,arm,blind=key
            if l not in sources:
                ms,_,radio=base.inputs(seed,l)
                sources[l]=([[m.ue,m.seq,m.born,m.due] for m in ms],radio)
            check,fc,_=old.audit.metrics(block,*sources[l])
            assert seed==s and met==check and fc==flows and (l,rep,arm,blind) not in data
            rec=prior.Record(block,met,flows,filtered,replanned,trial.CAP)
            assert rec.m["idle_g"]>=0 and rec.m["idle_p"]>=0
            earlier=[g for g in block["grants"] if g[1]//2<trial.SPLIT]
            assert bal==[trial.CAP[0]-len(earlier),trial.CAP[1]-sum(g[3]*12 for g in earlier)]
            rec.early_plan=sorted((g[1],g[0],g[3],g[6]) for g in earlier)
            rec.m.update(reserve_g=bal[0],reserve_p=bal[1],late=sum(r[5] for r in rec.events.values() if r[3]>900000))
            raw[arm+("_clock" if blind else ""),l].append((rec.m,flows))
            data[l,rep,arm,blind]=rec
        assert n==len(data)==42
        total+=n
        unique+=len(data[0,0,"deadline",False].events)
        for l in base.CLOCKS:
            for rep in trial.REPS:
                for arm,other,blind in (("vq","no",False),("vq","bc",False),("no","bc",False),
                                        ("vq","deadline",False),("no","deadline",False),
                                        ("vq","vq",True),("no","no",True)):
                    a=data[l,rep,arm,False]
                    b=data[l,0 if other=="deadline" else rep,other,blind]
                    diff,_=prior.contrast(a,b)
                    diff.update({k:a.m[k]-b.m[k] for k in ("reserve_g","reserve_p","late","on_open")})
                    diff["early_schedule_changed"]=int(a.early_plan!=b.early_plan)
                    samples[arm+"-"+other+("_clock" if blind else "")].append(dict(seed=s,lag=l,rep=rep,**diff))
    comparisons={}
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=None
        for name,rows in samples.items():
            rows.sort(key=lambda r:(r["seed"],r["lag"],r["rep"]))
            assert len(rows)==192
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=["comparison",*rows[0]])
                writer.writeheader()
            writer.writerows(dict(comparison=name,**r) for r in rows)
            stats={k:summary([r[k] for r in rows]) for k in
                   ("net","matched","actual","locked","grants","state","reserve_g","reserve_p","late","on_open")}
            groups={}
            for label,when in (("all",None),("fast",0),("slow",500)):
                sel=[r for r in rows if when is None or r["lag"]==when]
                groups[label]={k:sum(r[k] for r in sel) for k in
                               ("saved","lost","s_saved","s_lost","equal","early_schedule_changed")}
                groups[label]["equal_net"]=sum(r["net"] for r in sel if r["equal"])
            comparisons[name]=dict(stats=stats,groups=groups)
    levels={}
    for (arm,l),pairs in raw.items():
        means={k:float(np.mean([m[k] for m,f in pairs])) for k in
               ("on","events","flex","fixed","locked","actual","grants","empty","reserve_g","reserve_p","late")}
        levels.setdefault(arm,{})[str(l)]=dict(means,rate=100*means["on"]/means["events"],
                                             flows=np.mean([f for m,f in pairs],axis=0).tolist())
    decisions={}
    for label in ("fast","slow"):
        v=comparisons["vq-no"]["stats"]
        def positive(ref,key):
            x=comparisons[ref]["stats"][key][label]
            return x["ci"][0]>0 and min(x["reps"])>0
        decisions[label]=dict(vq_gain=positive("vq-no","net"),matched_gain=positive("vq-no","matched"),
                              comparable_actual=(v["actual"][label]["ci"][0]>=-180 and
                                                 v["actual"][label]["ci"][1]<=180),
                              vq_over_bc=positive("vq-bc","net"),no_over_bc=positive("no-bc","net"),
                              vq_over_rule=positive("vq-deadline","net"))
        for arm in trial.ARMS:
            s=comparisons[f"{arm}-{arm}_clock"]["stats"]
            reserves=[s[k][label]["mean"] for k in ("reserve_g","reserve_p")]
            decisions[label][arm+"_useful_reserve"]=(min(reserves)>=0 and max(reserves)>0 and
                all(s[k][label]["ci"][0]>0 for k in ("net","late")))
    base.save(OUT/"audit.json",dict(deployments=total,unique=unique,all_contracts=True,branches=branch,
              arms=levels,comparisons=comparisons,decisions=decisions,evaluation=base.checksum(OUT/"evaluation.json"),
              audit_code=base.checksum(Path(__file__).resolve()),pairs=base.checksum(OUT/"pairs.csv")))


if __name__=="__main__":
    main()
