"""Paired, budget-clamped two-control intervention; no learner or training data."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from dataclasses import asdict
import gc
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import time
from types import SimpleNamespace

from r20_6g_tsn.research import kj1_dispersed_inflight_rules_v1 as X

D,Q,M,R,S,B=X.D,X.Q,X.M,X.R,X.S,X.B
ID='KJ1_TWO_BATCH_SCOPE_20261113'
OUT=X.OUT.parent/'kj1_two_batch_scope_v1_20261113'
OLD=((172,615,743,783),(547,593,762))
PHASES=(0,1920)
LIMIT=180


def obj(path):
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)


def sha(raw):return hashlib.sha256(raw).hexdigest()
def dump(o):return pickle.dumps(o,protocol=5)
def snap(raw):
    ep=pickle.loads(raw)
    assert ep.port._DeltaPort__runtime is ep.runtime and ep.runtime._rx.gateway is ep.runtime._cqf
    return ep


def batches(data):
    out=defaultdict(list)
    for row in data['grants']:
        g=R.Grant(**row);out[g.control[0]].append(g)
    return out


def register():
    name=OUT/'registration.json';pre=obj(X.OUT/'registration.json')
    files={};samples={}
    for s in (0,1):
        pools=[];files[f'source_{s}']=B.digest(X.OUT/f'source_{s}.json.gz')
        for p in PHASES:
            path=X.OUT/f'{s}_{p}_INFLIGHT.json.gz'
            files[f'{s}_{p}']=B.digest(path);data=obj(path)
            by=batches(data)
            # No delivery labels consumed by eligibility or ordering.
            gmap={g.grant_id:g for gs in by.values() for g in gs}
            omitted={row[2]:row[3] for row in data['switches'] if row[2] is not None}
            eligible=set()
            for e in range(1,999):
                if e%20==0:continue
                a,b=R.span(e,0,0)[0],R.span(e,0,8)[0]
                if not (any(g.width==12 for g in by.get(a,())) and any(g.width==12 for g in by.get(b,()))):continue
                if any(gmap[gid].control[0]==a for gid in omitted.get(by[b][0].grant_id,{})):eligible.add(e)
            pools.append(eligible)
        pool=set.intersection(*pools)-set(OLD[s])
        bins=[[e for e in pool if e//125==i] for i in range(8)]
        anchors=[min(xs,key=lambda e:sha(f'{ID}/{s}/{e}'.encode())) for xs in bins if xs]
        samples[str(s)]=dict(public_frame=len(pool),strata=[len(xs) for xs in bins],
                            main=anchors,historical=list(OLD[s]))
    val=dict(identity=ID,protocol=B.digest(OUT/'PROTOCOL.md'),runner=B.digest(Path(__file__)),
             inputs=files,sources=pre['sources'],phases=list(PHASES),samples=samples)
    if name.exists():assert obj(name)==val,'frozen registration changed'
    else:B.save(name,val)
    return val


class Episode(X.Episode):
    def settle(self):
        # The rule never sees the evaluator journal. All final labels use the
        # original private settlement, including when a UE was not received.
        if self.runtime.tick==self.horizon:super().settle()


def filtered_view(public,previous,width,diag):
    v=Q.QueryView.from_public(public)
    groups=defaultdict(list);omitted=set();eligible_prev=set()
    for g in public.active:
        issued=g.control[0]
        if issued!=public.tick and (previous is None or issued!=previous):continue
        if g.width!=12 or g.grant_id in public.received or g.ue<4:continue
        st=public.ues[g.ue]
        if st.completed:
            omitted.add(g.grant_id)
            if issued!=public.tick:eligible_prev.add(g.grant_id)
            continue
        if public.first_grant.get(g.ue)!=g.grant_id or st.first_sr<0 or st.hi-st.lo not in (0,1):continue
        fits,n=X.support(st.lo,st.hi,v.law.assembly(g.interval[0]).tick,dict(v.law.delays)['E2'])
        if fits<n and issued!=public.tick:eligible_prev.add(g.grant_id)
        if fits==0:omitted.add(g.grant_id)
        elif fits<n:
            assert (fits,n)==(1,2)
            at=g.interval[1]+R.DECODE+R.FORWARD
            win=(at-public.endpoint.gateway_phase_ticks)//S.CYCLE
            groups[win].append((at,g.ue,int(g.grant_id.split(':')[-1]),g.grant_id))
    for xs in groups.values():omitted.update(z[-1] for z in sorted(xs)[1::2])
    v.exit_source=public
    if omitted:
        sh=copy.copy(public);sh.active=[g for g in public.active if g.grant_id not in omitted];sh._forecast_cache={}
        v.forecast_finish=sh.forecast_finish;v.exit_source=sh
    assert v.active is public.active and v.ledger is public.ledger
    if width is not None:
        rows=tuple(row for row in v.rows() if row[4]==width)
        v.rows=lambda:rows
    diag.append(dict(tick=public.tick,serial=public.serial,allowed_width=width,
                     omitted=sorted(omitted),eligible_previous=sorted(eligible_prev)))
    return v


class Scope(D.Policy):
    def __init__(self,previous=None):
        super().__init__('SCOPE');self.previous=previous;self.width=None;self.audit=[]
        def view(public):return filtered_view(public,self.previous,self.width,self.audit)
        self.select=X.bind(D.Policy.choose,Q=SimpleNamespace(
            QueryView=SimpleNamespace(from_public=view),DemandGraph=X.graph))
    def choose(self,public,width=None):
        self.width=width
        return self.select(self,public)


def prepare(ep):
    ep.retire_intervals()
    t=ep.points[ep.index]
    ep.runtime.advance(t);ep.public.observe(t,ep.port.drain())
    assert ep.public.tick==ep.runtime.tick==t
    return t


def issue(ep,g):
    assert g.control[0]==ep.runtime.tick
    ep.port.submit(g);ep.public.commit(g)
    ep.grant_log.append((ep.runtime.tick,g.ue,g.width,g.interval,g.pid,g.ndi))


def end_batch(ep):
    ep.settle();ep.index+=1


def planned(public,rule):
    v=pickle.loads(dump(public));out=[]
    for _ in range(8):
        g=rule.choose(v)
        if g is None:break
        out.append(g);v.commit(g)
    return out


def constrained(ep,widths,previous):
    rule=Scope(previous);actions=[]
    for w in widths:
        g=rule.choose(ep.public,w)
        if g is None:break
        assert g.width==w
        issue(ep,g);actions.append(g)
    end_batch(ep)
    return actions,rule.audit


def window_cost(ep,intervals,groups):
    r=ep.runtime
    tx={row[1]:(row[0],row[2]=='transmit') for row in r.trace
        if len(row)==4 and row[2] in ('transmit','skip')}
    assert sum(ok for _,ok in tx.values())==r.costs['actual_PUSCH_transmissions']
    # Transmission occasions, not the later instant when the SR became visible.
    cells=ep.public._cells
    sr=[R.span(row['epoch_observed'],*cells[(row['ue']//2)//12],1)[0]
        for _,row in r._public if row['kind']=='SR']
    assert len(sr)==r.costs['actual_positive_SR']
    out=[]
    for (lo,hi),gs in zip(intervals,groups):
        assert all(g.grant_id in tx for g in gs)
        used=[g.width for g in gs if tx[g.grant_id][1]]
        cgs=[ok for gid,(t,ok) in tx.items() if str(gid).startswith('CG:') and lo<=t<hi]
        out.append(dict(wide=sum(g.width==12 for g in gs),narrow=sum(g.width==2 for g in gs),
            DG=sum(2*g.width for g in gs),DCI=len(gs),CCE=2*len(gs),air_wide=used.count(12),
            air_narrow=used.count(2),air_DG=sum(2*w for w in used),positive_SR=sum(lo<=t<hi for t in sr),
            CG_reserved=24*len(cgs),CG_actual=sum(cgs)))
    return out


def outcomes(ep):
    gw=ep.runtime._cqf
    radio={gw._by_key[row['ue'],lcid,sn]:(t,row['grant_id'],lcid,sn)
           for t,row in ep.runtime._public for lcid,sn in row.get('complete_protocols',())}
    sr={}
    for t,row in ep.runtime._public:
        if row['kind']=='SR':sr.setdefault(row['ue'],t)
    return radio,sr


def finish(ep,groups,intervals,deadline):
    ep.policy=X.Policy('INFLIGHT')
    while not ep.complete:
        if ep.index%40==0 and time.monotonic()>=deadline:raise TimeoutError('branch wall clock')
        ep.step()
    result=ep.result(); costs=result['runtime_costs']
    assert result['training_updates']==0 and result['summary']['tick']==B.HORIZON
    assert {k:v['generated'] for k,v in result['summary']['classes'].items()}==S.EXPECTED_COUNTS
    radio,sr=outcomes(ep)
    labels={t:[ep.journal.get(t,(None,False))[0],radio.get(t,(None,None))[0],radio.get(t,(None,None))[1]]
            for t in ep.runtime._messages}
    assert len(labels)==11500
    compact={k:v for k,v in result.items() if k in ('summary','source_receipt','grant_sha256','grants','training_updates','runtime_costs')}
    # Total actually transmitted dynamic radio units, in addition to reserved units.
    tx={row[1]:row[2]=='transmit' for row in ep.runtime.trace if len(row)==4 and row[2] in ('transmit','skip')}
    compact['air_DG_total']=sum(2*g.width for gid,g in ep.public.grants.items() if tx[gid])
    compact['window_costs']=window_cost(ep,intervals,groups)
    compact['labels_sha256']=S.fingerprint(labels)
    return compact,labels


def run_pair(trunk,s,p,e,cohort,ref_actions,source,prehash):
    started=time.monotonic();deadline=started+LIMIT
    # Trunk is poised at A, after all its strict-before feedback, before any grant.
    root=dump(trunk); data=dict(sample=f'D{s+2}',phase=p,epoch=e,cohort=cohort,root_sha256=sha(root),
                               reference_source=prehash,methods=['current','carry'])
    A=root_tick=trunk.public.tick
    arm=snap(root);del root
    assert A==R.span(e,0,0)[0]
    if planned(arm.public,X.Policy('INFLIGHT'))!=list(ref_actions[A]):raise AssertionError('reference A public policy mismatch')
    plan_a=planned(arm.public,Scope());wa=[g.width for g in plan_a]
    aa,audit_a=constrained(arm,wa,None)
    assert aa==plan_a
    t=prepare(arm);assert t==R.span(e,0,8)[0]
    next_t=arm.points[arm.index+1]
    raw=dump(arm);del arm
    data.update(pre_B_sha256=sha(raw),ticks=[root_tick,t,next_t],A=[asdict(g) for g in aa],A_estimate=audit_a)
    cur=snap(raw);prev=snap(raw);del raw
    qb=planned(cur.public,Scope());wb=[g.width for g in qb]
    cb,ca=constrained(cur,wb,None); pb,pa=constrained(prev,wb,A)
    assert cb==qb
    data.update(quota=[wa,wb],B_current=[asdict(g) for g in cb],B_carry=[asdict(g) for g in pb],
                current_forecast=ca,carry_forecast=pa,
                exposed=any(r['eligible_previous'] for r in pa),
                forecast_diff_on_shared_prefix=False)
    for i,(x,y) in enumerate(zip(ca,pa)):
        assert x['serial']==y['serial']
        if x['omitted']!=y['omitted']:data['forecast_diff_on_shared_prefix']=True
        if i>=len(pb) or cb[i]!=pb[i]:break
    if len(pb)!=len(wb):
        return dict(data,status='UNFILLED',seconds=time.monotonic()-started)
    same=cb==pb
    if same:del prev
    cum0,l0=finish(cur,(aa,cb),((A,t),(t,next_t)),deadline)
    del cur;gc.collect()
    if same:cum1,l1=cum0,l0
    else:
        cum1,l1=finish(prev,(aa,pb),((A,t),(t,next_t)),deadline)
        del prev;gc.collect()
    assert l0.keys()==l1.keys()
    # The evaluator alone opens true deadlines and the source-to-radio mapping.
    gained=[];lost=[];diff=[]
    for token,ue,kind,gt,dt in source:
        a,b=l0[token],l1[token]
        ok0=a[0] is not None and a[0]<=dt;ok1=b[0] is not None and b[0]<=dt
        if ok1!=ok0:
            (gained if ok1 else lost).append(token)
            diff.append([token,ue,kind,gt,dt,*a,*b])
    def timely(r):return sum(v['timely'] for v in r['summary']['classes'].values())
    assert timely(cum1)-timely(cum0)==len(gained)-len(lost)
    c0,c1=cum0['window_costs'],cum1['window_costs']
    for a,b in zip(c0,c1):
        assert all(a[k]==b[k] for k in ('wide','narrow','DG','DCI','CCE','CG_reserved'))
    return dict(data,status='complete',same_actions=same,arms=dict(current=cum0,carry=cum1),
                actual_cost_equal=c0==c1, gained=gained,lost=lost,changes=diff,
                seconds=round(time.monotonic()-started,2))


def one_group(job):
    s,p=job;prefix=f'{s}_{p}'
    reg=obj(OUT/'registration.json'); src=obj(X.OUT/f'source_{s}.json.gz')
    receipt=reg['sources'][str(s)];assert S.fingerprint(src)==receipt['source_sha256']
    rows=[X.C.SourceMessage(u,k,g,token,bytes(range(20))) for token,u,k,g,_ in src]
    old=obj(X.OUT/f'{s}_{p}_INFLIGHT.json.gz'); by=batches(old)
    assert old['status']=='complete' and old['result']['source_receipt']==receipt
    sample=reg['samples'][str(s)]
    wants={R.span(e,0,0)[0]:(e,k) for k in ('main','historical') for e in sample[k]}
    trunk=Episode(rows,p,X.Policy('INFLIGHT'),receipt)
    completed=[]
    for idx,t in enumerate(trunk.points):
        assert prepare(trunk)==t
        trunk.public.candidates()
        if t in wants:
            e,k=wants[t];f=OUT/f'pair_{s}_{p}_{e}.json.gz'
            if f.exists():raise FileExistsError(f)
            try:
                payload=run_pair(trunk,s,p,e,k,by,src,receipt['source_sha256'])
            except (S.SrScopeExit,TimeoutError) as exc:
                payload=dict(sample=f'D{s+2}',phase=p,epoch=e,cohort=k,
                             status='SR_SCOPE_EXIT' if isinstance(exc,S.SrScopeExit) else 'TIME_LIMIT',
                             reason=str(exc),diagnostic=getattr(exc,'snapshot',None))
            B.save(f,payload);completed.append([e,k,payload['status']]);del payload;gc.collect()
            B.save(OUT/f'progress_{prefix}.json',dict(cells=completed,planned=len(wants)))
            print(prefix,e,k,completed[-1][-1],flush=True)
        for g in by.get(t,()):issue(trunk,g)
        end_batch(trunk)
    trunk.step();res=trunk.result(); radio,sr=outcomes(trunk)
    assert res['grant_sha256']==old['result']['grant_sha256'] and res['runtime_costs']==old['result']['runtime_costs']
    assert res['summary']['classes']==old['result']['summary']['classes'] and len(completed)==len(wants)
    for row in old['endpoints']:
        token,u,cls,gt,dt,rt,gid,f,ok,first,lc,sn=row
        assert trunk.journal.get(token,(None,False))==(f,ok) and radio.get(token,(None,)*4)==(rt,gid,lc,sn) and sr.get(u)==first
    B.save(OUT/f'reference_{prefix}.json',dict(status='exact',messages=len(old['endpoints']),grants=len(trunk.grant_log),
            source=receipt['source_sha256'],grant_sha256=res['grant_sha256'],runtime_costs=res['runtime_costs'],pairs=completed))
    return prefix


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('register','run'));mode=parser.parse_args().mode
    reg=register()
    if mode=='run':
        path=OUT/'execution.json'
        if path.exists():raise FileExistsError(path)
        state=dict(status='running',groups=[]);B.save(path,state)
        try:
            with ProcessPoolExecutor(max_workers=2) as pool:
                jobs=[pool.submit(one_group,(s,p)) for s in (0,1) for p in PHASES]
                for future in as_completed(jobs):
                    state['groups'].append(future.result());B.save(path,state)
            state['status']='complete';B.save(path,state)
        except Exception as exc:
            state.update(status='technical_error',error=repr(exc));B.save(path,state);raise
