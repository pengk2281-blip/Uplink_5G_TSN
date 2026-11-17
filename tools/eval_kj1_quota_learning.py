"""Frozen same-history diagnostics and independent quota-learning deployments."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from pathlib import Path
import time

import torch

from tools import train_kj1_quota_learning as trial

OUT,base,old=trial.OUT,trial.base,trial.old
MODELS={}


def setup():
    trial.paired.scales.setup()
    for rep in trial.REPS:
        for name in ("bc",*trial.ARMS):
            MODELS[rep,name]=trial.weights(rep,name)


def mechanism(job):
    seed,lag,case,deadline=job
    output=[]
    path=OUT/f"diagnostic_{seed}_{lag}.jsonl.gz"
    with gzip.open(path,"xt",encoding="utf8",compresslevel=1) as stream:
        if case:
            for rep in trial.REPS:
                for arm in trial.ARMS:
                    trial.paired.scales.budget(deadline)
                    raw,q,mask,s,e,gap,r=trial.branch_pair(MODELS[rep,arm],arm=="vq",seed,lag,case,stream,
                                                          [seed,lag,rep,arm])
                    with torch.inference_mode():
                        logits=MODELS[rep,"bc"](*(torch.from_numpy(x[None]) for x in (raw,q*0,mask)))[0]
                        p=float(logits[0,[s,e]].double().softmax(0)[1])
                    output.append(dict(rep=rep,arm=arm,p_bc=p,change=r["p_event"]-p,**r))
    return [seed,lag,base.checksum(path),output]


def business(job):
    seed,deadline=job
    path=OUT/f"business_{seed}.jsonl.gz"
    n=0
    with gzip.open(path,"xt",compresslevel=1,encoding="utf8") as stream:
        for lag in base.CLOCKS:
            runs=[(rep,arm,blind) for rep in trial.REPS for arm in ("bc",*trial.ARMS)
                  for blind in ((False,) if arm=="bc" else (False,True))]
            for rep,arm,blind in runs+[(0,"deadline",False)]:
                trial.paired.scales.budget(deadline)
                ctrl=(trial.Actor(teacher=True) if arm=="deadline" else
                      trial.Actor(MODELS[rep,arm],vq=arm=="vq",clock_only=blind))
                block,_,m,f=trial.execute(seed,lag,ctrl)
                remaining=ctrl.checkpoint
                # Independent 900 ms balance, before this batch issues any grant.
                prior=[g for g in block["grants"] if g[1]//2<trial.SPLIT]
                assert remaining==[trial.CAP[0]-len(prior),trial.CAP[1]-12*sum(g[3] for g in prior)]
                old.write_line(stream,[[seed,lag,rep,arm,blind],block,m,f,remaining,sorted(ctrl.filtered_batches),
                                      sorted(ctrl.teacher.replanned) if ctrl.teacher else []])
                n+=1
    return [seed,n,base.checksum(path)]


def main():
    tr=trial.quota.read(OUT/"training.json")
    assert tr["status"]=="complete" and tr["cases"]==base.checksum(OUT/"cases.json")
    for n,h in tr["files"].items():
        assert base.checksum(OUT/n)==h
    for p,h in tr["hashes"].items():
        assert base.checksum(base.ROOT/p)==h
    reg=OUT/"evaluation.json"
    if reg.exists():
        raise FileExistsError(reg)
    start=time.time()
    due=tr["start"]+35*60
    state=dict(status="running",start=start,training=base.checksum(OUT/"training.json"),
               code=base.checksum(Path(__file__).resolve()),mechanism=[],business=[])
    base.save(reg,state)
    try:
        with ProcessPoolExecutor(max_workers=4,initializer=setup) as pool:
            dev=trial.quota.read(OUT/"cases.json")["dev"]
            for res in pool.map(mechanism,[(*j,due) for j in dev]):
                state["mechanism"].append(res)
                base.save(reg,state)
            for res in pool.map(business,[(s,due) for s in trial.NEW]):
                state["business"].append(res)
                base.save(reg,state)
        assert [r[:2] for r in state["business"]]==[[s,42] for s in trial.NEW]
        state["status"]="complete"
    except Exception as e:
        state.update(status="failed",error=repr(e))
        raise
    finally:
        state["seconds"]=time.time()-start
        base.save(reg,state)


if __name__=="__main__":
    main()
