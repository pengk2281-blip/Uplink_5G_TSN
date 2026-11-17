"""Whole-batch alternatives with separate near and tail TSN delivery labels."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
from pathlib import Path
import time

import numpy as np

from tools import kj1_conditional_age_training as age
from tools.audit_kj1_contention_rank import estimate

batch,trial,base,policy=age.batch,age.trial,age.base,age.policy
rank,future=batch.rank,batch.future
OUT=age.OUT.with_name("industrial_batch_horizon_20261117")
BANDS=((0,67),(67,134),(134,180))
START=770200
COMMON=("context","actions","selected_raw","after_raw")
BLOCKS=(*COMMON,"queues")


def alternative(st,h,book,A,menu):
    used={menu[a].ue for a in A}
    ends=policy.previous.window_ends(h.batch)
    urgency={}
    for a,g in menu.items():
        if g and g.ue>=12:
            req=(st.retry_requests if g.retry else st.pending)[g.ue]
            v=policy.ppo.opportunity_values(req,ends)
            urgency[a]=(v[g.slot%2]-v[2],v[g.slot%2])
    candidates=[]
    for j,a in enumerate(A):
        old=menu[a]
        if old.retry or old.ue in h.required:
            continue
        for k,b in enumerate(A):
            keep=menu[b]
            moved=b^1
            if j==k or min(j,k)>1 or keep.ue<12 or moved not in menu:
                continue
            assert menu[moved].ue==keep.ue and menu[moved].retry==keep.retry and menu[moved].slot!=keep.slot
            for new,g in menu.items():
                if not g or g.retry or g.ue in used or (old.ue<12)==(g.ue<12):
                    continue
                plan=A.copy()
                plan[j],plan[k]=new,moved
                width=[sum(menu[i].width for i in plan if menu[i].slot%2==pos) for pos in (0,1)]
                if any(st.prbs_used[pos]+v>51 for pos,v in enumerate(width)):
                    continue
                priority=[sum(urgency.get(i,(0,0))[col] for i in plan) for col in (0,1)]
                candidates.append(((int(keep.slot%2==0),-priority[0],-priority[1],tuple(plan)),plan,j,k))
    for _,plan,j,k in sorted(candidates):
        result=batch.simulate(st,book,plan)
        if result is not None:
            assert result[0]==plan
            return plan,result,j,k
    return None


def compact_q(q):
    return np.r_[q[:,:7].ravel(),q[0,7:]]


def after_features(h,result):
    plan,st,book=result
    menu=book.menu(h.menu(st)[0])
    raw,q,_=policy.encode(st,h,menu)
    projected=deepcopy(book)
    projected.advance(h.batch+1)
    owed=[]
    for ue in policy.FLEX:
        first=h.batch+(2 if ue in h.due else 1)
        for t in range(first,first+18,2):
            owed.append(max(0,policy.WINDOW-(t//2-projected.last_miss[ue]))/9 if t<200 else 0.)
    owed=np.array(owed)
    # Waiting and in-flight pressure are already known upon issuing the proposed layout.
    extra=np.r_[compact_q(q),owed,owed*q[0,10],owed*q[0,13]]
    return np.r_[raw.ravel(),book.left_grants/trial.CAP[0],book.left_data/trial.CAP[1]],extra


def features(st,h,book,menu,layouts):
    raw,q,_=policy.encode(st,h,menu)
    root=np.r_[raw.ravel(),book.left_grants/trial.CAP[0],book.left_data/trial.CAP[1],
               1-h.batch/trial.END_BATCHES,[book.last_miss[u]/100 for u in policy.FLEX]]
    mask=[];selected=[];after=[];queues=[]
    for layout in layouts:
        plan=layout[0]
        order=np.zeros(policy.STOP+1)
        order[plan]=np.arange(1,len(plan)+1)/4
        mask.append(order)
        selected.append(raw[plan].mean(0))
        obs,debt=after_features(h,layout)
        after.append(obs)
        queues.append(debt)
    values=(root,np.r_[mask[0],mask[1]-mask[0]],np.r_[selected[0],selected[1]-selected[0]],
            after[1]-after[0],np.r_[compact_q(q),queues[0],queues[1]-queues[0]])
    return {k:np.array(v,dtype=np.float64) for k,v in zip(BLOCKS,values)}


class Scan(trial.Actor):
    def __init__(self,lo,hi):
        super().__init__(teacher=True)
        self.lo,self.hi=lo,hi
        self.result=None

    def choose(self,st):
        self.st=st
        return super().choose(st)

    def emit(self,b,m,chosen,menu,n):
        if b>=self.hi:
            raise age.Found
        if b>=self.lo and m==0:
            st,h=self.st,self.history
            # The teacher has just popped the first element of its publicly computed plan.
            if chosen!=policy.STOP and len(self.teacher.plan)>=2:
                A=[chosen]+[next(i for i,g in menu.items() if g and (g.ue,g.slot%2,g.retry)==item)
                            for item in self.teacher.plan]
                other=alternative(st,h,self.book,A,menu)
                if other:
                    B,res,j,k=other
                    original=batch.simulate(st,self.book,A)
                    assert original and original[0]==A
                    assert len(set(A)-set(B))==len(set(B)-set(A))==2
                    entry=dict(anchor=b,public=batch.snapshot(st,h,self.book),prefix=[d[:3] for d in self.picks],
                               A=A,B=B,changed=[j,k],physical={name:[batch.description(menu[a]) for a in p]
                               for name,p in (("A",A),("B",B))},hash=age.pack_hash(age.encode(st,h,self.book,menu)))
                    self.result=entry,features(st,h,self.book,menu,(original,res))
                    raise age.Found
        return super().emit(b,m,chosen,menu,n)


def scan(src,lo,hi):
    actor=Scan(lo,hi)
    ep=policy.dyn.Episode(base.PROFILE,src[0],actor,src[1],src[2])
    try:
        while not ep.complete:
            ep.step()
    except age.Found:
        pass
    return actor.result


class Replay(batch.LayoutActor):
    def choose(self,st):
        if st.tick//trial.old.CYCLE==self.entry["anchor"] and not st.issued:
            h=policy.BatchHistory(st)
            book=deepcopy(self.book)
            book.advance(h.batch)
            menu=book.menu(h.menu(st)[0])
            assert age.pack_hash(age.encode(st,h,book,menu))==self.entry["hash"]
        return super().choose(st)


def run_side(src,entry,side):
    ctrl=Replay(rank.MODELS["bc"],"bc",entry,entry[side])
    ep,journal=base.rollout(src,ctrl)
    return base.capture(ep,journal,ctrl)


def endpoints(src,entry,side,block):
    rows=block["messages"]
    ids=[[m.ue,m.seq,m.born,m.due] for m in src[0]]
    metrics,flows,bits=trial.old.audit.metrics(block,ids,src[2])
    b=entry["anchor"]
    assert [d[:3] for d in block["decisions"] if d[0]<b]==entry["prefix"]
    actions=[d[2] for d in block["decisions"] if d[0]==b and d[2]!=policy.STOP]
    assert actions==entry[side]
    assert metrics["fixed"]==800 and metrics["grants"]<=trial.CAP[0] and metrics["actual"]<=metrics["locked"]<=trial.CAP[1]
    cutoff=b*5000+policy.air.CONTROL//policy.air.US+90000
    near=sum(m[5] for m in rows[1200:] if m[3]<=cutoff)
    far=sum(m[5] for m in rows[1200:] if m[3]>cutoff)
    assert near+far==metrics["on"]
    return dict(near=near,far=far,flows=flows,**{k:metrics[k] for k in future.METRICS}),np.frombuffer(bits,np.uint8)[1200:]


def normalized(X,stats=None):
    if stats is None:
        mu,sd=X.mean(0),X.std(0)
        good=sd>1e-9
        weight=np.zeros(X.shape[1])
        weight[good]=1/(sd[good]*np.sqrt(good.sum()))
    else:
        mu,weight=stats
    return (X-mu)*weight,mu,weight


def train_model(rows):
    data={k:[] for k in BLOCKS}
    labels=[]
    for r in rows:
        if r.get("absent"):
            continue
        with np.load(OUT/r["features"]) as vectors:
            for k in data:
                data[k].append(vectors[k])
        labels.append([r["delta"]["near"],r["delta"]["far"]])
    y=np.array(labels)
    n=len(y)
    assert n>=2
    pars={"mean_y":y.mean(0)}
    matrices={}
    for k,X in data.items():
        z,pars[k+"_mu"],pars[k+"_w"]=normalized(np.stack(X))
        matrices[k]=z/np.sqrt(len(COMMON)) if k in COMMON else z
    raw=np.concatenate([matrices[k] for k in COMMON],axis=1)
    rich=np.column_stack([raw,matrices["queues"]])
    for name,X,target in (("near",raw,0),("no_far",raw,1),("vq_far",rich,1)):
        alpha=np.linalg.solve(X@X.T+n*.5*np.eye(n),y[:,target]-pars["mean_y"][target])
        pars[name]=X.T@alpha
    np.savez_compressed(OUT/"judges.npz",**pars)


def predict(x):
    with np.load(OUT/"judges.npz") as p:
        z={k:normalized(v,(p[k+"_mu"],p[k+"_w"]))[0] for k,v in x.items()}
        common=np.concatenate([z[k] for k in COMMON])/np.sqrt(len(COMMON))
        rich=np.r_[common,z["queues"]]
        near=float(p["mean_y"][0]+common@p["near"])
        ns=float(p["mean_y"][1]+common@p["no_far"])
        vs=float(p["mean_y"][1]+rich@p["vq_far"])
    return {"near":near,"no_far":ns,"vq_far":vs,"no":near+ns,"vq":near+vs}


def source(job):
    seed,lag,lo,hi,archive,due=job
    trial.paired.scales.budget(due)
    src=base.inputs(seed,lag)
    result=scan(src,lo,hi)
    rec=dict(seed=seed,lag=lag,start=lo,end=hi)
    if result is None:
        return dict(rec,absent="no coupled layout")
    entry,x=result
    pred=None if archive else predict(x)
    filename=f"features_{seed}.npz"
    np.savez_compressed(OUT/filename,**x)
    metrics,flags={},{}
    with gzip.open(OUT/f"source_{seed}.jsonl.gz","xt",encoding="utf8",compresslevel=1) as stream:
        for side in ("A","B"):
            if archive and side=="A":
                old,tag,old_hash=archive
                assert entry["A"]==old["plans"]["deadline"] and entry["prefix"]==old["prefix"]
                assert entry["public"]["digest"]==old["public"]["digest"] and entry["public"]["budget"]==old["public"]["budget"]
                path=rank.OUT/f"source_{seed}.jsonl.gz"
                assert base.checksum(path)==old_hash
                block=next(v for (s,c,arm,name,_),v in trial.old.items(path) if (s,c,arm,name)==(seed,lag,"bc",tag))
            else:
                block=run_side(src,entry,side)
            metrics[side],flags[side]=endpoints(src,entry,side,block)
            trial.old.write_line(stream,[[seed,lag,side],block])
    delta={k:metrics["B"][k]-metrics["A"][k] for k in ("near","far",*future.METRICS)}
    gain=int((flags["B"]>flags["A"]).sum())
    loss=int((flags["B"]<flags["A"]).sum())
    assert gain-loss==delta["on"]==delta["near"]+delta["far"]
    return dict(rec,entry=entry,features=filename,features_hash=base.checksum(OUT/filename),
                pred=pred,metrics=metrics,delta=delta,saved=gain,lost=loss,reused=archive[1] if archive else None,
                archive=base.checksum(OUT/f"source_{seed}.jsonl.gz"))


def reversal(near,total):
    return int(np.sign(near)) if near*total<0 else 0


def summary(rows):
    opp=[r for r in rows if not r.get("absent")]
    counts={}
    for arm in ("no","vq"):
        c=Counter();errors=[]
        for r in opp:
            d,p=r["delta"],r["pred"]
            truth=reversal(d["near"],d["on"])
            forecast=reversal(p["near"],p[arm])
            c["B_trap"]+=int(truth==1);c["A_trap"]+=int(truth==-1)
            c["correct_B"]+=int(truth==forecast==1);c["correct_A"]+=int(truth==forecast==-1)
            c["missed"]+=int(bool(truth) and truth!=forecast)
            c["false_alarm"]+=int(bool(forecast) and truth!=forecast)
            c["safe_on_trap"]+=int(bool(truth) and (p[arm]>0)==(d["on"]>0))
            c["B_choices"]+=int(p[arm]>0)
            errors.append([abs(p["near"]-d["near"]),abs(p[arm+"_far"]-d["far"]),abs(p[arm]-d["on"])])
        counts[arm]=dict(counts=c,mae=np.mean(errors,axis=0).tolist() if errors else None)
    results={}
    for left,right in (("vq","no"),("vq","A"),("no","A"),("vq","near"),("near","A"),("B","A")):
        diffs=[];moved=Counter()
        keys=("near","far","on","actual","locked","grants","flex","fixed")
        for r in rows:
            if r.get("absent"):
                diffs.append([0]*len(keys))
                continue
            choose={"B":1,"A":0,**{n:int(r["pred"][n]>0) for n in ("vq","no","near")}}
            w=choose[left]-choose[right]
            diffs.append([w*r["delta"][k] for k in keys])
            if w:
                v=w*r["delta"]["on"]
                moved["switched"]+=1;moved["win" if v>0 else "loss" if v<0 else "tie"]+=1
                moved["saved"]+=r["saved"] if w==1 else r["lost"]
                moved["displaced"]+=r["lost"] if w==1 else r["saved"]
        results[left+"-"+right]=dict(counts=moved,**{k:estimate(v) for k,v in zip(keys,zip(*diffs))})
    return dict(n=len(rows),eligible=len(opp),judges=counts,pairs=results)


def main():
    reg=OUT/"run.json"
    if reg.exists():
        raise FileExistsError(reg)
    start=time.time()
    due=start+1080
    parent=age.read(batch.OUT/"run.json")
    assert parent["status"]=="complete" and parent["plan"]==base.checksum(batch.OUT/"plans.json")
    plans=age.read(batch.OUT/"plans.json")
    prev=age.read(rank.OUT/"results.json")
    assert plans["parent"]==base.checksum(future.OUT/"run.json") and age.read(future.OUT/"run.json")["inputs"]==base.checksum(rank.OUT/"results.json")
    assert prev["weights"]["bc_73.pt"]==base.checksum(trial.OUT/"bc_73.pt")
    byseed={r["seed"]:r for r in prev["rows"]}
    jobs=[];absent=[]
    for e in plans["entries"]:
        if e["prior"]:
            continue
        seed,b=e["seed"],e["anchor"]
        tag=e["archived"]["bc"].get(batch.key(e["plans"]["deadline"]))
        if tag is None:
            absent.append(dict(seed=seed,lag=e["lag"],absent="reference unavailable"))
        else:
            jobs.append((seed,e["lag"],b,b+1,(e,tag,byseed[seed]["archive"]),due))
    rec=dict(status="fit",protocol=base.checksum(OUT/"PROTOCOL.md"),code=base.checksum(Path(__file__)),
             archive_plan=parent["plan"],archive_sources=base.checksum(rank.OUT/"results.json"),bc=prev["weights"]["bc_73.pt"])
    base.save(reg,rec)
    try:
        with ProcessPoolExecutor(max_workers=4,initializer=rank.setup) as pool:
            training=sorted(list(pool.map(source,jobs))+absent,key=lambda r:r["seed"])
            assert [r["seed"] for r in training]==list(base.TRAIN)
            base.save(OUT/"fit.json",training)
            train_model(training)
            n=sum(not r.get("absent") for r in training)
            size=min(64,(128-n)//2)
            assert set(range(START,START+size)).isdisjoint(set(base.TRAIN)|set(base.DEMO)|set(base.HELD)|set(trial.DEV)|set(trial.NEW)|set(age.NEW)|set(range(769400,769464)))
            rec.update(status="development",fit=base.checksum(OUT/"fit.json"),model=base.checksum(OUT/"judges.npz"),
                       fit_new=n,fit_reused=n,development_n=size)
            base.save(reg,rec)
            dev=[]
            for i in range(size):
                seed=START+i
                lo,hi=BANDS[i//2%3]
                lo+=future.number("layout-split",seed)%((hi-lo)//2)
                dev.append((seed,base.CLOCKS[i%2],lo,hi,None,due))
            held=list(pool.map(source,dev))
        base.save(OUT/"held.json",held)
        scopes={"all":held,**{f"lag_{l}":[r for r in held if r["lag"]==l] for l in base.CLOCKS},
                **{f"phase_{i}":[r for r in held if r["end"]==hi] for i,(_,hi) in enumerate(BANDS)}}
        base.save(OUT/"summary.json",{k:summary(v) for k,v in scopes.items()})
        total=n+2*sum(not r.get("absent") for r in held)
        assert total<=128
        rec.update(status="complete",new_branches=total,held=base.checksum(OUT/"held.json"),
                   summary=base.checksum(OUT/"summary.json"))
    except Exception as exc:
        rec.update(status="failed",error=repr(exc))
        raise
    finally:
        rec["seconds"]=time.time()-start
        base.save(reg,rec)


if __name__=="__main__":
    main()
