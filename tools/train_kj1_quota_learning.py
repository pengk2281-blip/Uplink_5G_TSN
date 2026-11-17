"""Train paired PPO arms from shared quota-aware demonstrations and public prefixes."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from tools import eval_kj1_frozen_quota as quota
from tools import train_kj1_paired_grant as paired

base, policy, old, ppo = paired.base, paired.policy, paired.old, paired.ppo
OUT = quota.OUT.with_name("industrial_quota_learning_20261116")
CAP = (702,100152)
REPS = (73,137,211,307)
ARMS = ("no","vq")
DEV = range(765400,765408)
NEW = range(765600,765624)
END_BATCHES = base.AIR.HORIZON//old.CYCLE
SPLIT = 180


class Net(ppo.GrantNet):
    def __init__(self):
        super().__init__(policy.RAW+3,policy.VQ)

    def forward(self, raw, queues, mask):
        scores,value=super().forward(raw,queues,mask)
        return scores,128*value


def weights(rep,name):
    model=Net()
    model.load_state_dict(torch.load(OUT/f"{name}_{rep}.pt",weights_only=True))
    return model.eval()


def trace_hash(data):
    return hashlib.sha256(json.dumps(data,separators=(",",":")).encode()).hexdigest()


class Actor:
    def __init__(self, model=None, *, vq=False, draw=None, collect=False, teacher=False,
                 scan=None, case=None, forced=None, clock_only=False):
        self.model,self.vq,self.draw=model,vq,draw
        self.collect,self.scan,self.case,self.forced=collect,scan,case,forced
        self.clock_only=clock_only
        self.teacher=quota.Controller(CAP,"deadline",0) if teacher else None
        self.book=quota.Budget(CAP)
        self.picks,self.decisions=[],[]
        self.stats=Counter()
        self.filtered_batches=set()
        self.focus=self.selected=self.checkpoint=None

    def balance(self):
        return [self.book.left_grants,self.book.left_data]

    def choose(self,state):
        b,m=state.tick//old.CYCLE,len(state.issued)
        if b!=self.book.batch:
            self.book.advance(b)
            self.history=policy.BatchHistory(state)
            if b==SPLIT:
                self.checkpoint=self.balance()
        original,physical=self.history.menu(state)
        menu=self.book.menu(original)
        if len(menu)<len(original):
            self.filtered_batches.add(b)
        if self.case and len(self.picks)<len(self.case["prefix"]):
            expected=self.case["prefix"][len(self.picks)]
            assert expected[:2]==[b,m]
            return self.emit(b,m,expected[2],menu,physical)
        focal=bool(self.case and [b,m]==self.case["pos"])
        learn=self.collect or focal or (not self.teacher and len(menu)>1)
        action=next(iter(menu))
        value=logp=0.
        if learn:
            raw,q,mask=policy.encode(state,self.history,menu)
            g,p=self.balance()
            balances=(g/CAP[0],p/CAP[1])
            if self.clock_only and b<SPLIT:
                balances=(1-b/200,)*2
            extra=np.broadcast_to(np.asarray((*balances,1-b/END_BATCHES),dtype=np.float32),(len(raw),3))
            raw=np.concatenate((raw,extra),axis=1)
        if self.teacher:
            assert self.balance()==[self.teacher.book.left_grants,self.teacher.book.left_data]
            action=policy.action_id(self.teacher.choose(state))
            if self.scan is not None and m<2 and self.scan[0]<=b<self.scan[1]:
                candidates=[(s,e) for s,g in menu.items() if g and g.ue<12 and g.ue not in self.history.required
                            for e,h in menu.items() if h and h.ue>=12 and not h.retry and h.slot==g.slot]
                if candidates:
                    rank=trace_hash([self.scan[2],self.scan[3],b,m])
                    if self.selected is None or rank<self.selected["rank"]:
                        s,e=min(candidates,key=lambda pair:(action not in pair,pair))
                        self.selected=dict(rank=rank,pos=[b,m],history=state.history_digest.hex(),
                            menu=sorted(menu),balance=self.balance(),actions=[s,e],prefix=[d[:3] for d in self.picks])
        elif learn:
            with torch.inference_mode():
                logits,vals=self.model(*(torch.from_numpy(a[None]) for a in (raw,q if self.vq else q*0,mask)))
                scores=logits[0]
                value=float(vals[0])
                if self.draw is None:
                    action=int(scores.argmax())
                else:
                    key=f"{self.draw}/{b}/{m}".encode("ascii")
                    u=int.from_bytes(hashlib.sha256(key).digest()[:8],"big")/2**64
                    options=np.flatnonzero(mask)
                    cdf=scores.softmax(0).numpy()[options].astype(np.float64).cumsum()
                    action=int(options[min(cdf.searchsorted(u*cdf[-1]),len(options)-1)])
                    logp=float(scores.log_softmax(0)[action])
            if focal:
                c=self.case
                assert self.balance()==c["balance"] and state.history_digest.hex()==c["history"]
                assert sorted(menu)==c["menu"] and self.forced in c["actions"] and self.focus is None
                prob=float(scores[c["actions"]].double().softmax(0)[1])
                self.focus=(raw,q if self.vq else q*0,mask,*c["actions"],prob)
                action=self.forced
        if self.collect:
            self.decisions.append(ppo.Decision(b,m,raw,q,mask,action,logp,value,None))
        return self.emit(b,m,action,menu,physical)

    def emit(self,b,m,a,menu,physical):
        grant=menu[a]
        self.book.apply(grant)
        self.picks.append([b,m,a,physical,len(menu),None])
        self.stats["decisions"]+=1
        self.stats["controllable"]+=int(len(menu)>1)
        return grant


def execute(seed,lag,ctrl):
    source=base.inputs(seed,lag)
    ep,j=base.rollout(source,ctrl)
    block=base.capture(ep,j,ctrl)
    ids=[[m.ue,m.seq,m.born,m.due] for m in source[0]]
    metrics,flows,_=old.audit.metrics(block,ids,source[2])
    assert ctrl.balance()==[CAP[0]-metrics["grants"],CAP[1]-metrics["locked"]]
    assert min(ctrl.balance())>=0 and ctrl.checkpoint is not None
    return block,j,metrics,flows


def demos():
    rows=[]
    episodes=[]
    for i,seed in enumerate(base.DEMO):
        ctrl=Actor(teacher=True,collect=True)
        block,_,metrics,_=execute(seed,base.CLOCKS[i%2],ctrl)
        rows.extend(d for d in ctrl.decisions if d.mask.sum()>1)
        episodes.append([seed,base.CLOCKS[i%2],metrics["on"],trace_hash(block["grants"])])
    path=OUT/"demonstrations.npz"
    np.savez_compressed(path,x=np.stack([d.raw for d in rows]),m=np.stack([d.mask for d in rows]),
                        a=np.array([d.action for d in rows]))
    return dict(n=len(rows),episodes=episodes,file=base.checksum(path))


def clone(rep):
    data=np.load(OUT/"demonstrations.npz")
    x,m,a=(torch.from_numpy(data[k]) for k in ("x","m","a"))
    torch.manual_seed(rep)
    net=Net()
    rng=torch.Generator().manual_seed(rep)
    opt=torch.optim.Adam(net.parameters(),lr=.002)
    # Same masked cross entropy and 20 epochs as clone_teacher; generate zero queue inputs per minibatch.
    for _ in range(20):
        for ix in torch.randperm(len(x),generator=rng).split(256):
            q=x.new_zeros((len(ix),x.shape[1],policy.VQ))
            logits,_=net(x[ix],q,m[ix])
            loss=torch.nn.functional.cross_entropy(logits,a[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        net.critic[-1].weight.div_(128)
        net.critic[-1].bias.div_(128)
    assert torch.count_nonzero(net.queues.weight)==0
    path=OUT/f"bc_{rep}.pt"
    torch.save(net.state_dict(),path)
    return [rep,base.checksum(path)]


def select(job):
    seed,lag,half=job
    ctrl=Actor(teacher=True,scan=(half*90,(half+1)*90,seed,lag))
    execute(seed,lag,ctrl)
    return [seed,lag,ctrl.selected]


def branch_pair(model,enabled,seed,lag,case,stream,key):
    sides=[]
    focus=None
    for action in case["actions"]:
        ctrl=Actor(model,vq=enabled,case=case,forced=action)
        block,_,met,_=execute(seed,lag,ctrl)
        assert ctrl.focus is not None and ctrl.picks[len(case["prefix"])][:3]==[*case["pos"],action]
        if focus is None:
            focus=ctrl.focus
        else:
            assert all(np.array_equal(v,w) for v,w in zip(focus,ctrl.focus))
        b=case["pos"][0]
        layout=sorted([u,s,w,r] for u,s,_,w,_,_,r in block["grants"] if s//2==b)
        flags=np.asarray([r[5] for r in block["messages"][1200:]],dtype=np.uint8)
        sides.append((flags,dict(on=met["on"],flex=met["flex"],locked=met["locked"],actual=met["actual"],
                                 grants=met["grants"],layout=layout)))
        old.write_line(stream,[key,action,block])
    (a,left),(b,right)=sides
    saved,lost=int((b>a).sum()),int((a>b).sum())
    gap=saved-lost
    assert gap==right["on"]-left["on"]
    record=dict(seed=seed,lag=lag,pos=case["pos"],history=case["history"],actions=case["actions"],
                balance=case["balance"],state_side=left,event_side=right,gap=gap,saved=saved,lost=lost,
                p_event=focus[-1])
    return (*focus[:-1],gap,record)


def train(job):
    rep,arm,deadline=job
    model=weights(rep,"bc")
    opt=torch.optim.Adam(model.parameters(),lr=.0003)
    rng=torch.Generator().manual_seed(rep+1)
    cases=quota.read(OUT/"cases.json")["train"]
    records=[]
    with gzip.open(OUT/f"train_{rep}_{arm}.jsonl.gz","xt",encoding="utf8",compresslevel=1) as stream:
        for start in range(0,len(cases),4):
            eps,labels,receipts=[],[],[]
            for seed,lag,case in cases[start:start+4]:
                paired.scales.budget(deadline)
                if case:
                    labels.append(branch_pair(model,arm=="vq",seed,lag,case,stream,[seed,lag,rep,arm]))
                ctrl=Actor(model,vq=arm=="vq",draw=f"{rep}/{seed}",collect=True)
                block,j,met,_=execute(seed,lag,ctrl)
                eps.append((ctrl.decisions,j))
                receipts.append([seed,lag,met["on"],met["flex"],met["locked"],met["grants"],trace_hash(block["decisions"])])
            err=paired.update(model,opt,eps,arm=="vq",rng,labels)
            records.append(dict(error=err,episodes=receipts,cases=[p[-1] for p in labels]))
    assert bool(torch.count_nonzero(model.queues.weight))==(arm=="vq")
    torch.save(model.state_dict(),OUT/f"{arm}_{rep}.pt")
    base.save(OUT/f"log_{rep}_{arm}.json",records)
    return [rep,arm,sum(len(group["cases"]) for group in records),base.checksum(OUT/f"{arm}_{rep}.pt")]


def entry():
    reg=OUT/"training.json"
    if reg.exists():
        raise FileExistsError(reg)
    assert tuple(quota.read(quota.OUT/"calibration.json")["cap"])==CAP
    assert not set(NEW)&(set(DEV)|set(quota.SEEDS)|set(paired.NEW)|set(base.TRAIN)|set(base.DEMO))
    paired.scales.setup()
    start=time.time()
    state=dict(status="starting",start=start,pid=os.getpid(),hashes={str(p.relative_to(base.ROOT)):base.checksum(p)
        for p in (OUT/"PROTOCOL.md",Path(__file__).resolve(),Path(quota.__file__).resolve(),
                  Path(paired.__file__).resolve(),Path(policy.__file__).resolve(),quota.OUT/"calibration.json")})
    base.save(reg,state)
    try:
        state["demo"]=demos()
        with ProcessPoolExecutor(max_workers=4,initializer=paired.scales.setup) as pool:
            state["status"]="cloning"
            base.save(reg,state)
            state["clones"]=list(pool.map(clone,REPS))
            jobs=[(s,base.CLOCKS[i%2],i//2%2) for i,s in enumerate(base.TRAIN)]
            dev=[(s,l,i%2) for i,s in enumerate(DEV) for l in base.CLOCKS]
            allcases=list(pool.map(select,jobs+dev))
            base.save(OUT/"cases.json",dict(train=allcases[:len(jobs)],dev=allcases[len(jobs):]))
            state.update(status="training",cases=base.checksum(OUT/"cases.json"),
                         train_pairs=sum(c is not None for s,l,c in allcases[:len(jobs)]),arms=[])
            base.save(reg,state)
            for row in pool.map(train,[(r,a,start+35*60) for r in REPS for a in ARMS]):
                state["arms"].append(row)
                base.save(reg,state)
        state["status"]="complete"
        state["files"]={p.name:base.checksum(p) for pat in ("*.pt","log_*.json","train_*.gz") for p in OUT.glob(pat)}
    except Exception as e:
        state.update(status="failed",error=repr(e))
        raise
    finally:
        state["seconds"]=time.time()-start
        base.save(reg,state)


if __name__=="__main__":
    entry()
