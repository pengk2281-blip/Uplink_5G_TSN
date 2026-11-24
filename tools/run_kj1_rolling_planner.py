"""Causal sample-based rolling plans; original K-J1 executes all real grants and endpoints."""
import argparse
from collections import Counter, defaultdict
from copy import copy
import ctypes
import gzip
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from tools import kj1_rolling_belief as belief
from tools import run_kj1_category_grants as w
from tools import run_kj1_periodic_dynamic as layouts

base, P = w.base, w.policy
OUT = base.OUT.with_name('industrial_causal_rollout_20261117')
HELD = range(786410,786434)
EMPTY = belief.EMPTY
STOP = P.STOP


class Public(P.dyn.Public):
    def observe(self,tick,records):
        self.new_records = tuple(records)
        super().observe(tick,self.new_records)


class Episode(P.dyn.Episode):
    state_type = Public


def short():
    return w.look.Controller(w.StationaryPrior(),'look')


def clone_for_grants(st):
    # commit() changes these collections; all other public histories are read-only during this batch.
    shadow = copy(st)
    for k in ('pending','committed','retry_requests','used','issued','ndi','last_issue_us',
              'prbs_used','state_grants'):
        setattr(shadow,k,copy(getattr(st,k)))
    return shadow


def baseline_layout(st):
    actor, shadow = short(), clone_for_grants(st)
    out = []
    for _ in range(4):
        g = actor.choose(shadow)
        if g is None:
            break
        out.append(P.action_id(g))
        shadow.commit(g)
    return tuple(out), actor.window.batches[-1]['keep_all']


def proposals(st,h,ref,keep):
    menu = h.menu(st)[0]
    leaves = {i:g for i,g in menu.items() if g is not None}
    bykey = {(g.ue,g.slot%2,g.retry):i for i,g in leaves.items()}
    streams = [[] for _ in range(5)]
    if all(tuple(k) in bykey for k in keep):
        streams[0].append(tuple(bykey[tuple(k)] for k in keep))
    def feasible(plan):
        if len(plan)!=len(ref) or any(a not in leaves for a in plan):
            return False
        served={leaves[a].ue for a in plan}
        return (len(served)==len(plan) and h.required<=served and
                all(sum(leaves[a].width for a in plan if a%2==s)<=51-st.prbs_used[s] for s in (0,1)))
    for j,a in enumerate(ref):
        for i in sorted(leaves):
            if i==a: continue
            alt=ref[:j]+(i,)+ref[j+1:]
            group=0 if i<8<=a else 1 if a<8<=i else 2 if i//2==a//2 else 3
            streams[group].append(alt)
        for k in range(j):
            if a%2!=ref[k]%2:
                alt=list(ref)
                alt[j]^=1
                alt[k]^=1
                streams[4].append(tuple(alt))
    seen={tuple(sorted(ref))}
    result=[ref]
    valid=[]
    for stream in streams:
        ways=[]
        for plan in stream:
            key=tuple(sorted(plan))
            if key not in seen and feasible(plan):
                ways.append(plan)
                seen.add(key)
        valid.append(iter(ways))
    while len(result)<10:
        items=[next(it,None) for it in valid]
        if all(x is None for x in items):
            break
        result.extend(p for p in items if p is not None)
    return result[:10]


def bounds(req):
    return (req.low_us,req.high_us) if req is not None else (EMPTY,EMPTY)


def public_arrays(st,h,previous):
    b=h.batch
    q,old=[],[]
    for u in range(12,24):
        commit=st.committed.get(u)
        busy=commit[0].interval[1]//1000+st.clock.notify_us if commit else EMPTY
        q.append((*bounds(st.pending.get(u)),*bounds(st.retry_requests.get(u)),
                  *st.last_birth_bound.get(u,(EMPTY,EMPTY)),st.last_issue_us.get(u,EMPTY),
                  st.silent_at.get(u,-1),busy))
        old.append(previous.get(u,(-1,0,EMPTY,EMPTY)))
    debt=[h.debt[u] for u in P.FLEX]
    for i,u in enumerate(P.FLEX):
        if u not in h.due and h.unresolved[u] and b:
            debt[i]=max(0,debt[i]-1) if (u,b-1) in st.state_grants else 9
    return [np.asarray(x,dtype=np.int32) for x in (q,debt,old)]


def padded(plan):
    return (*plan,*([STOP]*(4-len(plan))))


class Branches:
    def __init__(self,folder):
        cpp=Path(__file__).with_name('kj1_rolling_branch.cpp')
        dll=Path(folder)/'branch.dll'
        compiler=base.ROOT/'r20_6g_tsn/research_runtime/winlibs_16_2_0_ucrt_r2/mingw64/bin/g++.exe'
        subprocess.run([str(compiler),'-O2','-std=c++17','-shared','-nostdlib','-fno-exceptions',
                        '-fno-asynchronous-unwind-tables','-Wl,--entry,0','-o',
                        str(dll.relative_to(base.ROOT)),str(cpp.relative_to(base.ROOT)),
                        str((compiler.parents[1]/'x86_64-w64-mingw32/lib/libmsvcrt.a').relative_to(base.ROOT))],
                       cwd=base.ROOT,check=True)
        self.dll=ctypes.CDLL(str(dll))
        self.fn=self.dll.score
        self.fn.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*10
        self.fn.restype=None
        self.ends=np.array([(layouts.destination(s,r)+999)//1000 for s in (0,1) for r in (0,1)],np.int32)

    def score(self,b,lag,pub,worlds,plans,script=None,target=20):
        n=worlds[0].shape[0]
        out=np.zeros((len(plans),n,3),np.int32)
        roots=np.array([padded(p) for p in plans],np.int32)
        args=[*pub,*worlds,roots,self.ends,script,out]
        assert all(x is None or x.flags.c_contiguous for x in args)
        self.fn(b,lag,n,len(plans),target,*[x.ctypes.data if x is not None else None for x in args])
        return out

    def close(self):
        import _ctypes
        _ctypes.FreeLibrary(self.dll._handle)


def select(scores):
    diffs=(scores-scores[0]).sum(axis=1)
    legal=(np.abs(diffs[:,1:])<=180*belief.WORLDS).all(axis=1)
    best=0
    for i in range(1,len(diffs)):
        if legal[i] and diffs[i,0]>=3 and diffs[i,0]>diffs[best,0]:
            best=i
    return best,legal,diffs


class Planner:
    def __init__(self,kernel,target):
        self.kernel=kernel
        self.target=target
        self.anchors={}
        self.filter=belief.Filter()
        self.b=-1
        self.previous={}
        self.decisions=[]
        self.queue=[]

    def choose(self,st):
        b=st.tick//P.air.CYCLE
        if b!=self.b:
            assert not self.queue
            self.b=b
            self.filter.observe(b,st.new_records)
            self.h=P.BatchHistory(st)
            ref,keep=baseline_layout(st)
            plans=proposals(st,self.h,ref,keep)
            best=0
            gains=[]
            if len(plans)>1:
                worlds=self.filter.worlds(b)
                pub=public_arrays(st,self.h,self.previous)
                scores=self.kernel.score(b,st.clock.notify_us,pub,worlds,plans,target=self.target)
                best,_,diffs=select(scores)
                gains=diffs.tolist()
                if self.target==20 and b//10 not in self.anchors:
                    snapshot=copy(self.filter)
                    snapshot.log=list(self.filter.log)
                    snapshot.grants={b-1:self.previous.copy()} if b else {}
                    snapshot.observations={k:v for k,v in self.filter.observations.items() if k[0]==b-1}
                    self.anchors[b//10]=(b,pub,worlds,plans,snapshot)
            self.queue=list(plans[best])
            self.decisions.append(dict(b=b,candidates=plans,pick=best,forecast_sums=gains))
            self.previous={}
            self.filter.grants[b]=self.previous
        if not self.queue:
            assert STOP in self.h.menu(st)[0]
            return None
        a=self.queue.pop(0)
        g=self.h.menu(st)[0][a]
        if g.ue>=12:
            req=(st.retry_requests if g.retry else st.pending)[g.ue]
            self.previous[g.ue]=(g.slot%2,g.retry,*bounds(req))
        return g

    def diagnostic(self,lag):
        rows=[]
        for b,pub,worlds,plans,snapshot in self.anchors.values():
            snapshot.rng=np.random.default_rng([2026111709,b,lag])
            test=snapshot.worlds(b)
            for h in (2,20):
                i,allowed,_=select(self.kernel.score(b,lag,pub,worlds,plans,target=h))
                check=self.kernel.score(b,lag,pub,test,plans,target=h)[:,:,0]
                rows.append(dict(b=b,h=h,pick=int(i),n=int(allowed.sum()),
                                 selected_sum=int((check[i]-check[0]).sum()),
                                 hindsight_sum=int((check[allowed].max(axis=0)-check[0]).sum()),
                                 winning=int((check[i]>check[0]).sum()),losing=int((check[i]<check[0]).sum())))
        return rows


class Timed:
    def __init__(self,actor):
        self.actor=actor
        self.times=defaultdict(int)

    def choose(self,st):
        start=time.perf_counter_ns()
        g=self.actor.choose(st)
        self.times[st.tick//P.air.CYCLE]+=time.perf_counter_ns()-start
        return g


def episode(src,actor):
    timed=Timed(actor)
    ep=Episode(base.PROFILE,src[0],timed,src[1],src[2])
    while not ep.complete:
        ep.step()
    rows=w.receipt_rows(ep,ep.result())
    flows=base.verify_contract(rows)
    assert len(rows)==len(src[0]) and len(timed.times)==205
    paid=ep.runtime.resource
    events=[[u,n,b,d,end,int(ok)] for u,n,b,d,end,ok in rows if u>=12]
    return dict(events=events,flows=flows,times_ns=list(timed.times.values()),
                actual=paid['dg_actual_prb_symbols'],locked=paid['dg_reserved_prb_symbols'],
                grants=len(ep.grant_log),cce=paid['dci_cce'],max_sr=ep.runtime.max_run,
                attempts=ep.runtime.attempts,
                grant_codes=[[g.ue,g.slot,int(g.retry)] for v in ep.runtime.grants_by_batch.values() for g in v])


def parity(kernel,source,res):
    # Scripted old-source branches at early, middle, late and drain positions.
    msgs,clock,radio=source
    by_id={(r[0],r[1]):r for r in res['events']}
    pub=np.full((12,9),EMPTY,np.int32);pub[:,7]=-1
    prev=np.full((12,4),-1,np.int32)
    for start in (0,29,77,144,196):
        init=np.full((1,12,5),EMPTY,np.int32); init[:,:,3:]=0
        arr=np.full((1,belief.DEPTH,12),EMPTY,np.int32)
        script=np.full((belief.DEPTH,4),STOP,np.int32)
        pos=Counter()
        for m in msgs:
            if m.periodic: continue
            d=m.born//5000-start
            if d<0: init[0,m.ue-12,0]=max(init[0,m.ue-12,0],m.born)
            elif d<belief.DEPTH: arr[0,d,m.ue-12]=m.born
        for u,slot,r in res['grant_codes']:
            d=slot//2-start
            if 0<=d<belief.DEPTH:
                a=2*P.FLEX.index(u)+slot%2 if u<12 else 8+4*(u-12)+2*r+slot%2
                script[d,pos[d]]=a
                pos[d]+=1
        for slot,u,re,_,_,attempt,seq,success in res['attempts']:
            if slot//2>=start: continue
            born=by_id[u,seq][2] if attempt else EMPTY
            if attempt==1: init[0,u-12,1]=born
            init[0,u-12,2]=born if attempt and not re and not success else EMPTY
        ok=np.array([[[[[not radio.fails(u,2*(start+d)+s,k) for k in (1,2)] for s in (0,1)]
                         for u in range(12,24)] for d in range(belief.DEPTH)]],np.uint8)
        for h in (2,20):
            score=kernel.score(start,clock.notify_us,[pub,np.zeros(4,np.int32),prev],
                               (init,arr,ok),[()],script,target=h)[0,0]
            at=[a for a in res['attempts'] if start<=a[0]//2<start+h+4]
            truth=sum(by_id[a[1],a[6]][-1] for a in at if a[-1] and by_id[a[1],a[6]][2]<(start+h)*5000)
            state_cost=108*int((script[:h+4]<8).sum())
            actual=state_cost+180*sum(bool(a[5]) for a in at)
            locked=state_cost+180*len(at)
            assert list(score)==[truth,actual,locked],(start,h,score,truth,actual,locked)


def filter_check():
    f=belief.Filter()
    f.grants[0]={}
    f.records([(5000000,('sr',(4500000,(12,),())))])
    draws=f.condition(0,f.evidence(0,True),belief.N_PART)
    ages=draws[0][0]
    assert ages.min()>=0 and ages.max()<=4500 and abs(ages.mean()-2250)<350


def pair(kernel,seed,lag,rotation=0):
    src=base.inputs(seed,lag)
    planner=Planner(kernel,20)
    matched=Planner(kernel,2)
    arms=[('short',short()),('matched',matched),('multi',planner)]
    arms=arms[rotation:]+arms[:rotation]
    results={name:episode(src,ctrl) for name,ctrl in arms}
    return dict(seed=seed,lag=lag,**results,decisions=planner.decisions,matched_decisions=matched.decisions,
                diagnostic=planner.diagnostic(lag),rescues=[matched.filter.rescues,planner.filter.rescues])


def run(preflight):
    with tempfile.TemporaryDirectory(prefix='build_',dir=OUT) as folder:
        kernel=Branches(folder)
        try:
            if preflight:
                start=time.monotonic()
                filter_check()
                for lag in base.CLOCKS:
                    row=pair(kernel,761001,lag)
                    src=base.inputs(761001,lag)
                    for key in ('short','matched','multi'):
                        parity(kernel,src,row[key])
                    stock,journal=w.short_lookahead(src)
                    assert [v for v in w.receipt_rows(stock,journal) if v[0]>=12]==row['short']['events']
                print('preflight passed, two paired clock runs in seconds',round(time.monotonic()-start,2))
                return
            proto=OUT/'PROTOCOL.md'
            paths=[proto,Path(__file__),Path(__file__).with_name('kj1_rolling_belief.py'),
                   Path(__file__).with_name('kj1_rolling_branch.cpp')]
            versions={p.name:base.checksum(p) for p in paths}
            receipt=OUT/'registered.json'
            if receipt.exists():
                assert json.loads(receipt.read_text('utf8'))==versions
            else:
                base.save(receipt,versions)
            # Warm both actual policy paths before collecting wall clock times.
            warm=pair(kernel,761001,0)
            parity(kernel,base.inputs(761001,0),warm['multi'])
            for i,seed in enumerate(HELD):
                path=OUT/f'source_{seed}.json.gz'
                if path.exists():
                    continue
                rows=[pair(kernel,seed,lag,(i+j)%3) for j,lag in enumerate(base.CLOCKS)]
                part=path.with_suffix('.part')
                with gzip.open(part,'wt',encoding='utf8') as f:
                    json.dump(rows,f,separators=(',',':'),allow_nan=False)
                part.replace(path)
                print('completed',i+1,'of',len(HELD),flush=True)
        finally:
            kernel.close()


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--preflight',action='store_true')
    run(cli.parse_args().preflight)
