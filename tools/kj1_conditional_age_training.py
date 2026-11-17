"""Public-history conditional renewal sampling and matched whole-layout labels."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from tools import review_kj1_batch_backtrace as batch

trial,base,policy=batch.trial,batch.base,batch.policy
OUT=trial.OUT.with_name("industrial_hidden_age_20261116")
read=trial.quota.read
NEW=range(768300,768324)


class LoggedPublic(policy.dyn.Public):
    def __init__(self,*args):
        super().__init__(*args)
        self.transcript=[]

    def observe(self,tick,records):
        records=list(records)
        self.transcript.extend(records)
        return super().observe(tick,records)


class Episode(policy.dyn.Episode):
    state_type=LoggedPublic


class Found(Exception):
    pass


def encode(st,h,book,menu):
    raw,q,mask=policy.encode(st,h,menu)
    balance=[book.left_grants/trial.CAP[0],book.left_data/trial.CAP[1],1-h.batch/trial.END_BATCHES]
    return np.column_stack([raw,np.broadcast_to(np.array(balance,np.float32),(len(raw),3))]),q,mask


def pack_hash(tensors):
    return hashlib.sha256(b"".join(a.tobytes() for a in tensors)).hexdigest()


def seq_features(st,h,book,plan):
    st,book=deepcopy(st),deepcopy(book)
    rows=[]
    for a in plan:
        menu=book.menu(h.menu(st)[0])
        rows.append((*encode(st,h,book,menu),a))
        book.apply(menu[a])
        st.commit(menu[a])
    return rows


class Scan(trial.Actor):
    def __init__(self,start):
        super().__init__(teacher=True)
        self.start=start
        self.item=None

    def choose(self,st):
        self.st=st
        return super().choose(st)

    def emit(self,b,m,a,menu,n):
        if b>16:
            raise Found
        if b>=self.start and m==0:
            st,h=self.st,self.history
            chosen,_=trial.quota.constrained_layout(st,h,self.book)
            if len(chosen)==4:
                orig=[next(i for i,g in menu.items() if g and (g.ue,g.slot%2,g.retry)==item) for item in chosen]
                used={menu[i].ue for i in orig}
                for j,old in enumerate(orig):
                    for alt,g in sorted(menu.items(),key=lambda v:(
                            v[1] is None or v[1].slot!=menu[old].slot,v[0])):
                        if (not g or g.ue in used or g.retry or menu[old].retry or
                                (g.ue<12)==(menu[old].ue<12)):
                            continue
                        new=orig[:j]+[alt]+orig[j+1:]
                        if batch.simulate(st,self.book,new) is None:
                            continue
                        public=batch.snapshot(st,h,self.book)
                        self.item=(dict(anchor=b,public=public,plans=[orig,new],prefix=[p[:3] for p in self.picks],
                            transcript=list(st.transcript),menu=sorted(menu),hash=pack_hash(encode(st,h,self.book,menu)),
                            changed=j,ue_pair=[menu[old].ue,g.ue]),[seq_features(st,h,self.book,p) for p in (orig,new)])
                        raise Found
        return super().emit(b,m,a,menu,n)


def public_ops(case,ue):
    """One-UE events in physical order. Suppression and notification time are recorded, not guessed."""
    tx={}
    for b,m,a in case["prefix"]:
        if 8<=a<56 and 12+(a-8)//4==ue:
            slot=2*b+a%2
            tx[b*5000+4000+500*(a%2)]=[slot,(a-8)%4>=2,None]
    ops=[]
    positive_times=[]
    for _,(kind,data) in case["transcript"]:
        if kind=="sr":
            ns,active,issued=data
            if ue not in issued:
                ops.append((ns//1000,1,"sr",ue in active))
                if ue in active:
                    positive_times.append(ns//1000)
            else:
                assert ue not in active
        elif kind=="radio" and data[0]==ue:
            tx[data[1]//1000][2]=bool(data[2])
        else:
            assert kind in ("sr","radio")
    ops.extend((t,0,"tx",g) for t,g in tx.items())
    return sorted(ops),positive_times


def proposal_block(rng,count,cut,ops):
    """Prior draws; the next birth beyond the cutoff is also sampled, never restarted."""
    n=cut//20000+2
    words=rng.bit_generator.random_raw((n,count))
    gaps=(words%np.uint64(30001)).astype(np.int64)+20000
    gaps[0]=(words[0]%np.uint64(35000)).astype(np.int64)
    births=gaps.cumsum(axis=0)
    live=np.ones(count,bool)
    sent=np.full(count,-1,int)
    buffer=np.zeros(count,bool)
    overrides=[]
    for t,_,op,arg in ops:
        head=(births<=t).sum(axis=0)-1
        age=t-np.take_along_axis(births,head.clip(min=0)[None],axis=0)[0]
        queued=(head>=0)&(age<20000)&(head>sent)
        if op=="sr":
            live&=(queued==arg)
        else:
            slot,retry,observed=arg
            reused=buffer.copy() if retry else np.zeros(count,bool)
            fresh=~reused&queued
            sent=np.where(fresh,head,sent)
            thresholds=[(int(rate.numerator)*(1<<64)+int(rate.denominator)-1)//int(rate.denominator)
                        for rate in (base.EVENT_RATE,base.RETRY_RATE)]
            failure1=rng.bit_generator.random_raw(count)<np.uint64(thresholds[0])
            failure2=rng.bit_generator.random_raw(count)<np.uint64(thresholds[1])
            success=(fresh&~failure1)|(reused&~failure2)
            if observed is not None:
                live&=success==observed
            buffer=(fresh&failure1) if not retry else np.zeros(count,bool)
            overrides.extend([(slot,1,failure1),(slot,2,failure2)])
        if not live.any():
            break
    return births,overrides,np.flatnonzero(live)


def draw_ue(seed,ue,cut,ops,n_draw=4):
    rng=np.random.default_rng(batch.future.number("posterior",seed,ue))
    accepted=[]
    proposals=0
    while len(accepted)<n_draw and proposals<4_000_000:
        size=min(256 if not proposals else 4096,4_000_000-proposals)
        births,over,ok=proposal_block(rng,size,cut,ops)
        proposals+=size
        for ix in ok[:n_draw-len(accepted)]:
            times=births[:,ix].tolist()
            # Keep prior-generated births (including the first future renewal), extend with fresh increments.
            while times[-1]<base.flow.SOURCE_END:
                times.append(times[-1]+20000+int(rng.bit_generator.random_raw())%30001)
            accepted.append(([t for t in times if t<base.flow.SOURCE_END],
                {(ue,s,r):bool(x[ix]) for s,r,x in over}))
    if len(accepted)!=n_draw:
        raise RuntimeError(f"conditional sampling budget: seed={seed} UE={ue} accepted={len(accepted)}")
    return accepted,proposals


class Radio:
    def __init__(self,future,overrides):
        self.future,self.overrides=future,overrides

    def fails(self,ue,slot,attempt):
        key=ue,slot,attempt
        if key in self.overrides:
            return self.overrides[key]
        return self.future.fails(ue,slot,attempt)


class Check(batch.LayoutActor):
    def choose(self,st):
        b=st.tick//trial.old.CYCLE
        if b==self.entry["anchor"] and not st.issued:
            book=deepcopy(self.book)
            book.advance(b)
            h=policy.BatchHistory(st)
            menu=book.menu(h.menu(st)[0])
            assert sorted(menu)==self.entry["menu"] and pack_hash(encode(st,h,book,menu))==self.entry["hash"]
            assert st.transcript==self.entry["transcript"]
        return super().choose(st)


def setup():
    trial.paired.scales.setup()


def one_group(job):
    k,due=job
    case=None
    for turn in range(4):
        i=4*k+(k+turn)%4
        seed=base.TRAIN[i]
        lag=base.CLOCKS[i%2]
        original=base.inputs(seed,lag)
        scan=Scan((3,5,7,9,11)[k%5])
        ep=Episode(base.PROFILE,original[0],scan,original[1],original[2])
        try:
            while not ep.complete:
                ep.step()
        except Found:
            pass
        if scan.item:
            case,steps=scan.item
            break
    if case is None:
        return dict(group=k,absent=True)
    cut=case["anchor"]*5000
    by_ue={}
    counts={}
    for ue in policy.air.EVENT_UES:
        trial.paired.scales.budget(due)
        by_ue[ue],counts[ue]=draw_ue(seed,ue,cut,public_ops(case,ue)[0])
    samples=[]
    model=trial.weights(73,"bc")
    for n in range(4):
        msgs=[m for m in original[0] if m.periodic]
        o={}
        ages={}
        for ue,worlds in by_ue.items():
            times,over=worlds[n]
            msgs.extend(base.flow.Message(ue,j,t) for j,t in enumerate(times))
            ages[ue]=[cut-t for t in times if 0<=cut-t<20000]
            o.update(over)
        msgs.sort()
        radio=Radio(policy.dyn.harq.Radio(batch.future.number("next-radio",seed,n),base.EVENT_RATE,base.RETRY_RATE),o)
        ids=[[m.ue,m.seq,m.born,m.due] for m in msgs]
        sides=[]
        for plan in case["plans"]:
            ctrl=Check(model,"bc",case,plan)
            ep=Episode(base.PROFILE,msgs,ctrl,original[1],radio)
            while not ep.complete:
                ep.step()
            block=base.capture(ep,ep.result(),ctrl)
            met,flows,_=trial.old.audit.metrics(block,ids,radio)
            assert [d[2] for d in ctrl.picks if d[0]==case["anchor"]]==plan
            assert ctrl.balance()==[trial.CAP[0]-met["grants"],trial.CAP[1]-met["locked"]]
            sides.append(dict(metrics={key:met[key] for key in batch.future.METRICS},flows=flows,
                              receipt=trial.trace_hash([block["messages"],block["grants"],block["attempts"]])))
        samples.append(dict(sample=n,ages=ages,input=trial.trace_hash(ids),sides=sides,
            diff=sides[1]["metrics"]["on"]-sides[0]["metrics"]["on"]))
    arr={}
    for i,seq in enumerate(steps):
        for name,part in zip(("x","q","m","a"),zip(*seq)):
            arr[name+str(i)]=np.stack(part)
    np.savez_compressed(OUT/f"steps_{k}.npz",**arr)
    base.save(OUT/f"prefix_{k}.json",case)
    return dict(group=k,seed=seed,lag=lag,batch=case["anchor"],changed=case["changed"],pair=case["ue_pair"],
        hash=case["hash"],proposals=counts,samples=samples,gap=float(np.mean([s["diff"] for s in samples])),
        steps=base.checksum(OUT/f"steps_{k}.npz"),prefix=base.checksum(OUT/f"prefix_{k}.json"))


def tests():
    # Before the first possible second birth, one unsuppressed positive SR truncates the uniform first birth.
    rng=np.random.default_rng(4096)
    births,_,ok=proposal_block(rng,150000,5000,[(4500,1,"sr",True)])
    t=births[0,ok]
    assert t.min()>=0 and t.max()<=4500 and abs(len(t)/150000-4501/35000)<.005
    assert abs(t.mean()-2250)<45
    # One fresh grant after a positive SR. Failure is then a real failed TB, and retry can succeed.
    ops=[(4500,1,"sr",True),(9000,0,"tx",[2,False,False]),(14000,0,"tx",[4,True,True])]
    _,o,ok2=proposal_block(rng,80000,15000,ops)
    assert len(ok2)>300 and np.all(o[0][2][ok2]) and not np.any(o[3][2][ok2])
    # On an unobserved queue a negative CRC also includes empty grants.
    b,_,neg=proposal_block(rng,20000,5000,[(4000,0,"tx",[0,False,False])])
    assert np.any(b[0,neg]>4000) and np.any(b[0,neg]<=4000)
    return dict(positive_sample=len(t),first_mean=float(t.mean()),failure_retry_accepted=len(ok2),negative_empty_and_full=True)


def main():
    reg=OUT/"labels.json"
    if reg.exists():
        raise FileExistsError(reg)
    start=time.time()
    state=dict(status="sampling",protocol=base.checksum(OUT/"PROTOCOL.md"),code=base.checksum(Path(__file__)),
               tests=tests(),groups=[])
    try:
        base.save(reg,state)
        with ProcessPoolExecutor(max_workers=4,initializer=setup) as pool:
            for row in pool.map(one_group,[(k,start+1080) for k in range(16)]):
                state["groups"].append(row)
                base.save(reg,state)
        state["status"]="complete"
    except Exception as exc:
        state.update(status="failed",error=repr(exc))
        raise
    finally:
        state["seconds"]=time.time()-start
        base.save(reg,state)


if __name__=="__main__":
    main()
