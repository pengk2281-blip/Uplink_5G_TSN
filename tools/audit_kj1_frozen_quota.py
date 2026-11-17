"""Independently reconcile whole-message outcomes, actual expenditure, and matched attempts."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from tools import eval_kj1_frozen_quota as run

base, old, OUT = run.base, run.old, run.OUT
ARMS=("vqPair","noPair","bc","deadline")
COST=("locked","actual","grants","cce","empty","tb_retry","ev_grants","ev_attempts","filtered")


class Record:
    def __init__(self, block, metrics, flows, filtered, replanned, cap):
        self.events={tuple(r[:2]):r for r in block["messages"][1200:]}
        self.states={tuple(r[:2]):r for r in block["messages"][:1200]}
        self.s_on={k for k,r in self.states.items() if r[5]}
        self.e_on={k for k,r in self.events.items() if r[5]}
        self.flows=flows
        self.first_limited=min([*filtered,*replanned],default=None)
        self.order=[(s,u) for u,s,*_ in block["grants"] if u>=12]
        self.attempts=block["attempts"]
        self.m=dict(metrics,ev_grants=len(self.order),ev_attempts=sum(t[5]>0 for t in self.attempts),
                    filtered=len(filtered),filtered_first=filtered[0] if filtered else None,
                    tight_g=int(metrics["grants"]==cap[0]),tight_p=int(metrics["locked"]==cap[1]),
                    tight_both=int((metrics["grants"],metrics["locked"])==tuple(cap)),
                    idle_g=cap[0]-metrics["grants"],idle_p=cap[1]-metrics["locked"])
        assert set(self.order)=={tuple(t[:2]) for t in self.attempts} and len(self.order)==len(self.attempts)
        assert metrics["grants"]==len(self.order)+metrics["flex"]
        assert metrics["locked"]==self.m["ev_grants"]*180+metrics["flex"]*108
        assert metrics["actual"]==self.m["ev_attempts"]*180+metrics["flex"]*108
        assert len(self.e_on)==metrics["on"] and len(self.s_on)==metrics["fixed"]+metrics["flex"]
        self.resources=tuple(metrics[q] for q in ("grants","locked","actual"))

    def attempted_prefix(self, n_grants):
        eligible=set(self.order[:n_grants])
        return [t for t in self.attempts if t[5] and tuple(t[:2]) in eligible]

    def timely_ids(self, attempts):
        return {(t[1],t[6]) for t in attempts if t[7] and self.events[t[1],t[6]][5]}


def interval(values):
    values=np.array(values,dtype=float)
    assert values.shape==(24,2,2)
    source=values.mean(axis=2)
    idx=np.random.default_rng(4096).integers(24,size=(10000,24))
    result={}
    for name,v,rep in (("fast",source[:,0],values[:,0,:].mean(0)),
                       ("slow",source[:,1],values[:,1,:].mean(0)),
                       ("all",source.mean(1),values.mean((0,1))),
                       ("fast_minus_slow",source[:,0]-source[:,1],(values[:,0,:]-values[:,1,:]).mean(0))):
        lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
        result[name]=dict(mean=float(v.mean()),ci=[lo,hi],reps=rep.tolist(),
                          sources=[int((v>0).sum()),int((v==0).sum()),int((v<0).sum())])
    return result


def contrast(left,right):
    assert left.events.keys()==right.events.keys() and left.states.keys()==right.states.keys()
    g=min(len(left.order),len(right.order))
    a,b=left.attempted_prefix(g),right.attempted_prefix(g)
    n=min(len(a),len(b))
    x,y=left.timely_ids(a[:n]),right.timely_ids(b[:n])
    assert x<=left.e_on and y<=right.e_on
    saved,lost=left.e_on-right.e_on,right.e_on-left.e_on
    up,down=left.s_on-right.s_on,right.s_on-left.s_on
    net=len(saved)-len(lost)
    prefix=len(x)-len(y)
    # Exploratory split by original deadline, using the earlier arm's first quota change.
    first=min((b for b in (left.first_limited,right.first_limited) if b is not None),default=205)
    cutoff=5000*first
    before=sum(left.events[k][3]<=cutoff for k in saved)-sum(left.events[k][3]<=cutoff for k in lost)
    out=dict(net=net,saved=len(saved),lost=len(lost),s_saved=len(up),s_lost=len(down),state=len(up)-len(down),
             common_grants=g,common_attempts=n,matched=prefix,matched_saved=len(x-y),matched_lost=len(y-x),
             tail=net-prefix,equal=int(left.resources==right.resources),
             extra_actual=(left.m["actual"]>right.m["actual"])-(left.m["actual"]<right.m["actual"]),
             left_tail=len(left.e_on-x),right_tail=len(right.e_on-y),first_cutoff_us=cutoff,
             mature_before=before,mature_after=net-before)
    out.update({k:left.m[k]-right.m[k] for k in COST})
    assert out["net"]==left.m["on"]-right.m["on"] and out["state"]==left.m["flex"]-right.m["flex"]
    return out, (saved,lost,up,down)


def main():
    reg=run.read(OUT/"run.json")
    assert reg["status"]=="complete"
    for name,digest in reg["inputs"].items():
        assert base.checksum(base.ROOT/name)==digest
    cap=reg["cap"]
    rows=[]
    raw_metrics=defaultdict(list)
    unique=0
    with gzip.open(OUT/"outcome_changes.jsonl.gz","wt",encoding="utf-8") as changes:
        for seed,n,h in reg["sources"]:
            path=OUT/f"business_{seed}.jsonl.gz"
            assert h==base.checksum(path) and n==14
            data={}
            for key,block,metrics,flows,filtered,replanned in old.items(path):
                s,lag,rep,name=key
                assert s==seed and (lag,rep,name) not in data
                ms,_,radio=base.inputs(seed,lag)
                ids=[[m.ue,m.seq,m.born,m.due] for m in sorted(ms)]
                check,fc,_=old.audit.metrics(block,ids,radio)
                assert metrics==check and fc==flows
                obj=Record(block,metrics,flows,filtered,replanned,cap)
                assert obj.m["idle_g"]>=0 and obj.m["idle_p"]>=0
                data[lag,rep,name]=obj
                raw_metrics[name].append((lag,obj.m,flows))
            assert len(data)==14
            unique+=len(data[0,0,"deadline"].events)
            for lag in base.CLOCKS:
                for rep in base.REPLICAS:
                    left=data[lag,rep,"vqPair"]
                    for name in ARMS[1:]:
                        right=data[lag,0 if name=="deadline" else rep,name]
                        result,groups=contrast(left,right)
                        rows.append(dict(seed=seed,lag=lag,rep=rep,ref=name,**result))
                        for typ,keys in zip(("event_saved","event_lost","state_saved","state_lost"),groups):
                            for k in sorted(keys):
                                table="events" if k[0]>=12 else "states"
                                old.write_line(changes,[[seed,lag,rep,name,typ],getattr(left,table)[k],getattr(right,table)[k]])
    with (OUT/"pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    pairs={}
    for name in ARMS[1:]:
        chosen=[r for r in rows if r["ref"]==name]
        assert len(chosen)==96
        chosen.sort(key=lambda r:(r["seed"],r["lag"],r["rep"]))
        stats={k:interval(np.array([r[k] for r in chosen]).reshape(24,2,2)) for k in
               ("net","state","matched","tail","mature_before","mature_after",*COST)}
        groups={}
        for label,lag in (("all",None),("fast",0),("slow",500)):
            part=[r for r in chosen if lag is None or r["lag"]==lag]
            eq=[r for r in part if r["equal"]]
            groups[label]={k:sum(r[k] for r in part) for k in
                          ("saved","lost","s_saved","s_lost","common_grants","common_attempts",
                           "left_tail","right_tail","matched_saved","matched_lost")}
            groups[label].update(equal_n=len(eq),equal_net=sum(r["net"] for r in eq),
                                 by_spend=[[i,sum(r["extra_actual"]==i for r in part),
                                            sum(r["net"] for r in part if r["extra_actual"]==i)] for i in (-1,0,1)])
        pairs[name]=dict(stats=stats,groups=groups)
    arms={}
    for name,pts in raw_metrics.items():
        arms[name]={}
        for label,when in (("all",None),("fast",0),("slow",500)):
            part=[(m,f) for lag,m,f in pts if when is None or lag==when]
            means={k:float(np.mean([m[k] for m,f in part])) for k in
                   ("events","on","fixed","flex","on_open","idle_g","idle_p",*COST)}
            counts={k:sum(m[k] for m,f in part) for k in ("tight_g","tight_p","tight_both")}
            counts["filtered_episodes"]=sum(bool(m["filtered"]) for m,f in part)
            counts["n"]=len(part)
            starts=[5*m["filtered_first"] for m,f in part if m["filtered_first"] is not None]
            counts["first_filtered_cutoff_ms_median_if_filtered"]=float(np.median(starts)) if starts else None
            arms[name][label]=dict(means=means,rate=100*means["on"]/means["events"],
                                   counts=counts,flows=np.mean([f for _,f in part],axis=0).tolist())
    base.save(OUT/"audit.json",dict(unique_events=unique,deployments=sum(len(v) for v in raw_metrics.values()),
              cap=cap,all_contracts=True,arms=arms,pairs=pairs,run=base.checksum(OUT/"run.json"),
              audit=base.checksum(Path(__file__).resolve()),pairs_hash=base.checksum(OUT/"pairs.csv"),
              changes=base.checksum(OUT/"outcome_changes.jsonl.gz")))
    print("verified",unique,"distinct events,",len(rows),"contrasts",flush=True)


if __name__=="__main__":
    main()
