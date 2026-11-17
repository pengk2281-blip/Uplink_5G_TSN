"""Matched stochastic futures for archived protected industrial-cell decisions."""
import base64
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from tools import review_kj1_contention_rank as rank

trial,base,policy=rank.trial,rank.base,rank.policy
OUT=rank.OUT.with_name("industrial_contention_futures_20261116")
N_FUTURES=12
METRICS=("on","actual","locked","grants","flex","fixed","events","empty","on_open")


def number(*parts):
    key="/".join(map(str,("kj1-conditional-future-v1",*parts))).encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8],"big")


@dataclass(frozen=True)
class ConditionalRadio:
    original: object
    future: object
    cutoff_us: int
    lag: int

    def fails(self,ue,slot,attempt):
        ready=slot//2*5000+4500+(slot%2)*500+self.lag
        model=self.original if ready<self.cutoff_us else self.future
        return model.fails(ue,slot,attempt)


def make_future(seed,group,lag,cutoff,original):
    original_messages,clock,radio=original
    periodic=[m for m in original_messages if m.periodic]
    past=defaultdict(list)
    for msg in original_messages:
        if not msg.periodic and msg.born<cutoff:
            past[msg.ue].append(msg)
    events=[]
    for ue in policy.air.EVENT_UES:
        older=past[ue]
        events.extend(older)
        seq=len(older)
        low,high=(older[-1].born+20000,older[-1].born+50000) if older else (0,34999)
        low=max(low,cutoff)
        assert low<=high
        while True:
            born=low+number("arrival",seed,group,ue,seq)%(high-low+1)
            if born>=base.flow.SOURCE_END:
                break
            events.append(base.flow.Message(ue,seq,born))
            seq+=1
            low,high=born+20000,born+50000
    messages=sorted(periodic+events)
    assert [m for m in messages if m.born<cutoff]==[m for m in original_messages if m.born<cutoff]
    radio_seed=number("radio",seed,group)
    future=policy.dyn.harq.Radio(radio_seed,radio.first_failure,radio.second_failure)
    return messages,clock,ConditionalRadio(radio,future,cutoff,lag)


class Branch(trial.Actor):
    def choose(self,state):
        if [state.tick//trial.old.CYCLE,len(state.issued)]==self.case["pos"]:
            self.at_cut=state
        return super().choose(state)

    def emit(self,b,m,a,menu,physical):
        if [b,m]==self.case["pos"]:
            c=self.case
            raw,q,mask=policy.encode(self.at_cut,self.history,menu)
            assert rank.features(self.at_cut,self.history,self.book,menu,c["named"],raw,q)==c["features"]
            assert sorted(menu)==c["menu"] and self.balance()==c["balance"]
            assert all((None if menu[v] is None else [menu[v].ue,menu[v].slot%2,rank.kind(menu[v])])
                       ==c["grants"][n] for n,v in c["named"].items())
            self.public_hash=hashlib.sha256(raw.tobytes()+q.tobytes()+mask.tobytes()).hexdigest()
            self.at_cut=None
        return super().emit(b,m,a,menu,physical)


def run_sides(source,case,deadline):
    records={}
    ids=[[m.ue,m.seq,m.born,m.due] for m in source[0]]
    stamps=set()
    for suffix,model in rank.MODELS.items():
        variants={}
        for name,action in case["named"].items():
            trial.paired.scales.budget(deadline)
            actor=Branch(model,vq=suffix=="vq",case=case,forced=action)
            ep,journal=base.rollout(source,actor)
            block=base.capture(ep,journal,actor)
            met,flows,flags=trial.old.audit.metrics(block,ids,source[2])
            assert actor.focus is not None and actor.picks[len(case["prefix"])][:3]==[*case["pos"],action]
            assert case["prefix"]==[p[:3] for p in actor.picks[:len(case["prefix"])]]
            assert actor.balance()==[trial.CAP[0]-met["grants"],trial.CAP[1]-met["locked"]]
            assert min(actor.balance())>=0 and met["fixed"]==800
            stamps.add(actor.public_hash)
            packed=np.packbits(np.frombuffer(flags,np.uint8),bitorder="little")
            variants[name]=dict(metrics={k:met[k] for k in METRICS},flows=flows,
                delivered=base64.b64encode(packed.tobytes()).decode("ascii"),
                trace=trial.trace_hash([block["grants"],block["attempts"],block["decoded"]]))
        records[suffix]=variants
    assert len(stamps)==1
    return records,stamps.pop(),trial.trace_hash(ids)


def source_job(job):
    row,deadline=job
    seed,lag,c=row["seed"],row["lag"],row["case"]
    original=base.inputs(seed,lag)
    pos=c["pos"][0]
    cutoff=(pos*base.AIR.CYCLE+base.AIR.CONTROL)//base.AIR.US-original[1].freeze_us
    assert cutoff==5000*pos
    out=dict(seed=seed,lag=lag,cutoff=cutoff,history=c["history"],groups=[])
    if seed in (base.TRAIN[0],base.TRAIN[-1]):
        anchor,stamp,_=run_sides(original,c,deadline)
        for suffix,sides in anchor.items():
            for a,r in sides.items():
                assert r["metrics"]==row["sides"][suffix][a]["metrics"]
                assert r["flows"]==row["sides"][suffix][a]["flows"]
        out["original_verified"]=stamp
    for i in range(N_FUTURES):
        source=make_future(seed,i,lag,cutoff,original)
        records,stamp,identity=run_sides(source,c,deadline)
        out["groups"].append(dict(group=i,radio=source[2].future.seed,identity=identity,
                                  public=stamp,sides=records))
    hashes={g["public"] for g in out["groups"]}
    assert len(hashes)==1 and out.get("original_verified",next(iter(hashes))) in hashes
    assert len({g["identity"] for g in out["groups"]})==N_FUTURES
    path=OUT/f"source_{seed}.json"
    base.save(path,out)
    return [seed,base.checksum(path)]


def main():
    receipt=OUT/"run.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    prior=trial.quota.read(rank.OUT/"results.json")
    assert prior["protocol"]==base.checksum(rank.OUT/"PROTOCOL.md")
    for name,expected in prior["weights"].items():
        assert base.checksum(trial.OUT/name)==expected
    rows=prior["rows"]
    assert [r["seed"] for r in rows]==list(base.TRAIN)
    assert all(set(r["case"]["named"])=={"E","S","T"} for r in rows)
    start=time.time()
    state=dict(status="running",start=start,protocol=base.checksum(OUT/"PROTOCOL.md"),
        inputs=base.checksum(rank.OUT/"results.json"),code=base.checksum(Path(__file__)),
        weights=prior["weights"],files=[])
    base.save(receipt,state)
    try:
        with ProcessPoolExecutor(max_workers=4,initializer=rank.setup) as pool:
            for result in pool.map(source_job,[(r,start+19*60) for r in rows]):
                state["files"].append(result)
                base.save(receipt,state)
        state["status"]="complete"
    except Exception as e:
        state.update(status="failed",error=repr(e))
        raise
    finally:
        state["seconds"]=time.time()-start
        base.save(receipt,state)
    print(len(state["files"]),"sources complete",round(state["seconds"],1),"seconds")


if __name__=="__main__":
    main()
