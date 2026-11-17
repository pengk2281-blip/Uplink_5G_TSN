"""Frozen whole-layout policies and matched independent business comparisons."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from pathlib import Path
import time

import numpy as np
import torch

from tools import kj1_conditional_age_training as age
from tools.audit_kj1_contention_rank import estimate

base, trial, OUT = age.base, age.trial, age.OUT
MODELS = {}
NAMES = ("bc","previous_no","previous_vq","new_no","new_vq")
EXTRA = ("plain_no","plain_vq")
METRICS = ("on","actual","locked","grants","fixed","flex","events","empty","tb_retry","on_open",
           "gate_lost","gate_saved")
PAIRS = (("new_vq","new_no"),("new_vq","bc"),("new_no","bc"),
         ("new_vq","previous_vq"),("new_no","previous_no"),
         ("new_vq","plain_vq"),("new_no","plain_no"),
         ("new_vq","deadline"),("new_no","deadline"))


class Plain(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        self.net = trial.paired.scales.GrantNet(128)
        self.net.load_state_dict(torch.load(path,weights_only=True))

    def forward(self, raw, queues, mask):
        return self.net(raw[:,:,:age.policy.RAW],queues,mask)


def plain_path(rep,arm):
    name = "no_vq" if arm=="plain_no" else "vq"
    return trial.paired.scales.OUT/f"{name}_{rep}_s128_u16.pt"


def setup():
    age.setup()
    for rep in trial.REPS:
        MODELS[rep,"bc"] = trial.weights(rep,"bc")
        for arm in trial.ARMS:
            MODELS[rep,f"previous_{arm}"] = trial.weights(rep,arm)
            net = trial.Net()
            net.load_state_dict(torch.load(OUT/f"{arm}_{rep}.pt",weights_only=True))
            MODELS[rep,f"new_{arm}"] = net.eval()
        if rep in base.REPLICAS:
            for arm in EXTRA:
                MODELS[rep,arm] = Plain(plain_path(rep,arm)).eval()


def source(job):
    seed, due = job
    keys = [(r,n) for r in trial.REPS for n in NAMES]
    keys.extend((r,n) for r in base.REPLICAS for n in EXTRA)
    keys.append((0,"deadline"))
    path = OUT/f"business_{seed}.jsonl.gz"
    rows = []
    with gzip.open(path,"xt",encoding="utf8",compresslevel=1) as stream:
        ids = None
        for lag in base.CLOCKS:
            for rep,name in keys:
                trial.paired.scales.budget(due)
                ctrl = (trial.Actor(teacher=True) if name=="deadline" else
                        trial.Actor(MODELS[rep,name],vq=name.endswith("_vq")))
                block,_,metrics,flows = trial.execute(seed,lag,ctrl)
                identities = trial.trace_hash([m[:4] for m in block["messages"]])
                if ids is None:
                    ids = identities
                assert identities==ids and metrics["fixed"]==800
                trial.old.write_line(stream,[[seed,lag,rep,name],block,metrics,flows])
                rows.append([lag,rep,name,{k:metrics[k] for k in METRICS},flows])
    return dict(seed=seed,source=ids,file=base.checksum(path),rows=rows)


def compare(sources):
    index = {(s["seed"],lag,rep,name):m for s in sources for lag,rep,name,m,_ in s["rows"]}
    assert len(index)==len(age.NEW)*2*25
    absolute, paired = {}, {}
    for lag in base.CLOCKS:
        absolute[lag],paired[lag] = {},{}
        for name in (*NAMES,*EXTRA,"deadline"):
            arm = [m for (s,c,r,n),m in index.items() if c==lag and name==n]
            absolute[lag][name] = {k:float(np.mean([m[k] for m in arm])) for k in METRICS}
        for new,ref in PAIRS:
            reps = base.REPLICAS if ref in EXTRA else trial.REPS
            def differences(metric):
                return np.array([[index[s,lag,r,new][metric]-
                                  index[s,lag,0 if ref=="deadline" else r,ref][metric]
                                  for r in reps] for s in age.NEW])
            delta = {k:estimate(differences(k).mean(axis=1)) for k in METRICS}
            init = differences("on").mean(axis=0).tolist()
            delta.update(init=init,positive=bool(delta["on"][1]>0 and min(init)>0),
                         near=bool(delta["actual"][1]>=-180 and delta["actual"][2]<=180))
            paired[lag][f"{new}-{ref}"] = delta
    return dict(absolute=absolute,paired=paired)


def main():
    reg = OUT/"evaluation.json"
    if reg.exists():
        raise FileExistsError(reg)
    training = age.read(OUT/"training.json")
    assert training["status"]=="complete" and len(training["arms"])==8
    known = set(base.TRAIN)|set(base.DEMO)|set(base.HELD)|set(trial.NEW)|set(trial.DEV)|set(trial.paired.NEW)|set(trial.quota.SEEDS)
    assert not known.intersection(age.NEW)
    assert training["labels"]==base.checksum(OUT/"labels.json")
    assert training["protocol"]==base.checksum(OUT/"PROTOCOL.md")
    for arm in training["arms"]:
        assert arm["model"]==base.checksum(OUT/f"{arm['arm']}_{arm['rep']}.pt")
    old = age.read(trial.OUT/"training.json")["files"]
    hashes = {key:base.checksum(trial.OUT/key) for key in old if key.endswith(".pt")}
    assert all(old[k]==v for k,v in hashes.items())
    plain = age.read(trial.paired.scales.OUT/"run.json")
    assert plain["status"]=="complete" and plain["scale"]==128
    for rep in base.REPLICAS:
        for name in EXTRA:
            path=plain_path(rep,name)
            hashes[path.name]=base.checksum(path)
            assert hashes[path.name]==plain["weights"][path.name]
    start = time.time()
    state = dict(status="running",training=base.checksum(OUT/"training.json"),
                 code=base.checksum(Path(__file__)),comparators=hashes,sources=[])
    base.save(reg,state)
    try:
        with ProcessPoolExecutor(max_workers=4,initializer=setup) as pool:
            for row in pool.map(source,[(s,start+1080) for s in age.NEW]):
                assert len(row["rows"])==50
                state["sources"].append(row)
                base.save(reg,state)
        assert [r["seed"] for r in state["sources"]]==list(age.NEW)
        base.save(OUT/"summary.json",compare(state["sources"]))
        state.update(status="complete",summary=base.checksum(OUT/"summary.json"))
    except Exception as exc:
        state.update(status="failed",error=repr(exc))
        raise
    finally:
        state["seconds"]=time.time()-start
        base.save(reg,state)


if __name__=="__main__":
    main()
