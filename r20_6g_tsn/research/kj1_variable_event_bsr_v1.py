"""Finite page-5 experiment. No learner; frozen source manifests and endpoint identities."""
import argparse
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import gc
import gzip
import hashlib
import json
from pathlib import Path
import pickle
import random
import sys
import time

from r20_6g_tsn.research import kj1_variable_event_rules_v1 as K
from r20_6g_tsn.research import kj1_scenario_common_e1_v1 as M
from r20_6g_tsn.research.standard_nr_kj1_sr_successor_v1 import SrScopeExit

R,S=K.R,K.S
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'r20_6g_tsn/artifacts/kj1_variable_event_bsr_v1_20261113'
PAST=OUT.parent/'kj1_dispersed_inflight_rules_v1_20261112'
DOC=ROOT/'docs/reports/无线端建模组会纪要与后续研究分析_20261111.docx'
DOCSHA='0429b508881e9c70f1dfcd01d6b29f2ed34173ef619d34e821ff472bcc5baaf9'
PHASES=(0,1920); LIMIT=180; POINTS=M.control_points(K.HORIZON)
COUNTS=dict(E2=1400,A0=525,A1=525,B0=263,B1=262)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,separators=(',',':'),sort_keys=True,ensure_ascii=False).encode()
def read(p):
    raw=p.read_bytes();return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)
def save(p,x,*,replace=False):
    if not replace and p.exists():raise FileExistsError(p)
    raw=canon(x)
    if p.suffix=='.gz':raw=gzip.compress(raw,mtime=0)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_bytes(raw);tmp.replace(p)
def registration():
    import r20_6g_tsn.research.kj1_variable_event_runtime_v1 as V
    if (OUT/'registration.json').exists():raise FileExistsError('registration already frozen')
    assert sha(DOC.read_bytes())==DOCSHA
    prev=read(PAST/'registration.json'); inputs={};sources={}
    roster=sorted(random.Random('BSR1-R').sample(range(4,10000),1400))
    for s in ('D2','D3'):
        n=int(s[1])-2
        rawfile=PAST/f'source_{n}.json.gz'; raw=read(rawfile)
        assert S.fingerprint(raw)==prev['sources'][str(n)]['source_sha256']
        inputs[s]=sha(rawfile.read_bytes())
        old={u:(t,g) for t,u,k,g,_ in raw if k=='E2'}; lr=random.Random('BSR1-L-'+s)
        rows=[[old[u][0],u,'E2',old[u][1],old[u][1]+50*R.MS,lr.randint(100,200)] for u in roster]
        rows.extend([f'{s}:{k}:{e}',u,k,e*R.MS,(e+1)*R.MS,20] for k,(u,per,a) in M.C.PERIODIC.items()
                    for e in range(a,1050,per))
        assert Counter(row[2] for row in rows)==COUNTS and len({r[0] for r in rows})==sum(COUNTS.values())
        save(OUT/f'{s}_source.json.gz',rows);sources[s]=sha(canon(rows))
    ds=[Path(__file__),Path(K.__file__),Path(V.__file__),Path(M.__file__),Path(M.C.__file__),
        Path(S.__file__),Path(R.__file__),R.PARENT,R.PROFILE,OUT/'PROTOCOL.md']
    # Hash all imported K-J1 research dependencies used by this variant.
    ds.extend(Path(m.__file__) for n,m in sys.modules.items() if n.startswith('r20_6g_tsn.research.') and getattr(m,'__file__',None))
    deps={str(p.resolve().relative_to(ROOT)).replace('\\','/'):sha(p.read_bytes()) for p in set(ds)}
    save(OUT/'registration.json',dict(identity='KJ1_VARIABLE_EVENT_BSR_V1',minutes=DOCSHA,
        sources=sources,old_inputs=inputs,roster=sha(canon(roster)),python=sys.version,counts=COUNTS,
        phases=PHASES,methods=K.METHODS,horizon=K.HORIZON,limit_seconds=LIMIT,dependencies=deps))


class Episode:
    def __init__(self,rows,phase,*,technical_subset=False):
        from r20_6g_tsn.research import kj1_variable_event_runtime_v1 as V
        data=[(t,u,k,g,d,bytes(range(n))) for t,u,k,g,d,n in rows]
        self.r,self.port=V.make_runtime(data,phase,technical_subset=technical_subset)
        self.public=K.Public(self.r.law,self.r.endpoints)
        self.index=0;self.used=0;self.prepared=False
    def prepare(self):
        assert not self.prepared
        r=self.r
        t=POINTS[self.index] if self.index<len(POINTS) else K.HORIZON
        r.advance(t);self.public.observe(t,self.port.drain());self.prepared=True;self.used=0
    def issue(self,g):
        assert self.prepared and self.used<8 and g.control[0]==self.public.tick==self.r.tick
        self.port.submit(g);self.public.commit(g);self.used+=1


def public_probe(ep,a):
    """Classify UPPER's current action without reading the evaluator or changing any action."""
    p=ep.public;sa=p.demand[a.ue]
    if sa.report_at<0 or K.why(sa,'BSR')!='covered' or K.why(sa,'UPPER')!='needs_service':return None
    b=p.choose('BSR')
    cand=dict(control=p.tick,A=a.ue,location=K.site(a),A_gid=a.grant_id)
    if b is None:return cand|{'kind':'no_B'}
    assert b.ue!=a.ue
    cand.update(B=b.ue,B_location=K.site(b))
    if K.site(a)!=K.site(b):return cand|{'kind':'different_site'}
    return cand|dict(kind='same_site',A_state=p.evidence(a.ue),B_state=p.evidence(b.ue),A_grant=asdict(a),B_grant=asdict(b))


def settle(ep,rows):
    r=ep.r;assert r.tick==K.HORIZON
    result=r.terminal_summary(require_complete=True)
    counts=Counter(x[2] for x in rows)
    assert result['complete'] and {k:x['generated'] for k,x in result['classes'].items()}==counts
    if result['source_contract']['full_population']:assert counts==COUNTS
    gw=r._cqf;fin=gw.deliveries
    radio={gw._by_key[x['ue'],lc,sn]:(t,x['grant_id']) for t,x in r._public for lc,sn in x.get('complete_protocols',())}
    labels=[]
    for token,u,k,g,d,size in rows:
        f=fin.get(token);rx,gid=radio.get(token,(None,None))
        assert (rx is not None) or f is None
        ok=f is not None and f<=d
        assert f is None or (rx<f<=K.HORIZON)
        labels.append([token,u,k,g,d,size,rx,gid,f,ok])
    assert Counter(k for _,_,k,_,_,_,_,_,_,ok in labels if ok)==Counter({k:v['timely'] for k,v in result['classes'].items()})
    assert all(not(v['pending'] or v['future']) for v in result['classes'].values())
    tx={row[1]:(row[0],row[2]=='transmit',row[3]) for row in r.trace if len(row)==4 and row[2] in ('transmit','skip')}
    grants=list(ep.public.grants.values()); cg={gid:v for gid,v in tx.items() if gid.startswith('CG:')}
    dg={g.grant_id:tx[g.grant_id] for g in grants};assert set(tx)==set(cg)|set(dg)
    actual=sum(x[1] for x in dg.values()); costs=dict(r.costs)
    assert len(grants)==costs['DCI'] and 2*len(grants)==costs['CCE'] and 24*len(grants)==costs['DG_reserved_PRB_symbols']
    assert actual+sum(x[1] for x in cg.values())==costs['actual_PUSCH_transmissions']
    assert len(cg)*24==costs['CG_reserved_PRB_symbols']
    assert 24*actual==costs.get('DG_actual_PRB_symbols',0)
    assert 24*sum(v[1] for v in cg.values())==costs.get('CG_actual_PRB_symbols',0)
    pdu={x['grant_id']:x for _,x in r._public if x['kind']=='PUSCH'}
    assert set(pdu)==set(tx)
    assert all((pdu[id]['crc']=='OK')==v[1] for id,v in tx.items())
    def appbytes(row):
        return sum(h['data_octets']-(3 if h['si'] in (0,1) else 0) for h in row.get('rlc',()) if not row.get('duplicate_HARQ'))
    assert all(appbytes(pdu[g.grant_id])==pdu[g.grant_id].get('event_application_bytes',appbytes(pdu[g.grant_id])) for g in grants)
    costs.update(DG_air_PRB_symbols=24*actual,CG_air_PRB_symbols=24*sum(v[1] for v in cg.values()),
                 DG_air=actual,DG_empty=len(dg)-actual,CG_air=sum(v[1] for v in cg.values()),CG_reserved=len(cg),
                 DG_application_octets=sum(appbytes(pdu[k]) for k in dg),
                 CG_application_octets=sum(appbytes(pdu[k]) for k in cg),
                 DG_BSRs=sum(bool(pdu[k].get('bsr')) for k in dg),CG_BSRs=sum(bool(pdu[k].get('bsr')) for k in cg))
    for g in grants:
        if g.ue>=4 and ep.public.demand[g.ue].first_sr>=0:
            assert ep.public.demand[g.ue].first_sr<g.control[0]
    # Grant row: absolute PUSCH geometry, issue control tick, UE, gid, actual emission, decoded app bytes.
    grantrows=[[*K.site(g),g.control[0],g.ue,g.grant_id,int(dg[g.grant_id][1]),appbytes(pdu[g.grant_id])]
               for g in grants]
    assert len({tuple(r[:5]) for r in grantrows})==len(grantrows)
    return dict(status='complete',tick=r.tick,classes=result['classes'],costs=costs,
                labels=labels,grants=grantrows,source_sha=sha(canon(rows)),training_updates=0)


def run_arm(ep,rows,method,scan=False):
    deadline=time.monotonic()+LIMIT
    snapshot=None;witness=None;seen=set();probes=[]
    try:
        while True:
            if not ep.prepared:ep.prepare()
            if ep.index==len(POINTS):break
            if ep.index%24==0 and time.monotonic()>=deadline:raise TimeoutError('trajectory time limit')
            while ep.used<8:
                g=ep.public.choose(method)
                if g is None:break
                if scan:
                    record=public_probe(ep,g)
                    timekey=(ep.public.tick,K.site(g))
                    if record is not None and timekey not in seen:
                        seen.add(timekey);probes.append(record)
                        if record['kind']=='same_site' and snapshot is None:
                            # Model time and all policy/physical state are identical. This snapshot
                            # precedes the first differing grant, including within its control batch.
                            snapshot=pickle.dumps(ep,protocol=5)
                            witness=dict(record,root_sha256=sha(snapshot),batch_rank=ep.used+1)
                ep.issue(g)
            ep.index+=1;ep.prepared=False
        res=settle(ep,rows)
    except (SrScopeExit,TimeoutError) as error:
        res=dict(status='SR_SCOPE_EXIT' if isinstance(error,SrScopeExit) else 'TIME_LIMIT',
                 tick=ep.r.tick,prefix_costs=dict(ep.r.costs),reason=str(error),
                 diagnostic=getattr(error,'snapshot',None),source_sha=sha(canon(rows)))
    res['seconds']=round(LIMIT-(deadline-time.monotonic()),2)
    return res,snapshot,witness,probes


def group(job):
    s,ph=job;reg=read(OUT/'registration.json');rows=read(OUT/f'{s}_source.json.gz')
    assert sha(canon(rows))==reg['sources'][s]
    key=f'{s}_{ph}'; statuses={}
    for method in K.METHODS:
        ep=Episode(rows,ph);res,snap,w,probes=run_arm(ep,rows,method,method=='UPPER')
        res.update(method=method,sample=s,phase=ph)
        save(OUT/f'{key}_{method}.json.gz',res);statuses[method]=res['status']
        print(key,method,res['status'],res['seconds'],flush=True)
        del res,ep;gc.collect()
        if method=='UPPER':
            save(OUT/f'{key}_opportunities.json.gz',probes)
            if snap is None:
                save(OUT/f'{key}_pair.json.gz',dict(status='no_witness' if statuses['UPPER']=='complete' else 'reference_incomplete'))
            else:
                fork=pickle.loads(snap);del snap
                assert fork.public.tick==fork.r.tick==w['control'] and fork.port._DeltaPort__runtime is fork.r
                assert fork.public.choose('UPPER')==R.Grant(**w['A_grant']) and fork.public.choose('BSR')==R.Grant(**w['B_grant'])
                fork.issue(R.Grant(**w['B_grant']))
                alt=run_arm(fork,rows,'UPPER')[0];alt.update(sample=s,phase=ph,witness=w,reference_status=statuses['UPPER'])
                save(OUT/f'{key}_pair.json.gz',alt);print(key,'pair',alt['status'],flush=True)
                del fork,alt;gc.collect()
    return key,statuses


def run():
    reg=read(OUT/'registration.json')
    for f,h in reg['dependencies'].items():assert sha((ROOT/f).read_bytes())==h,f
    p=OUT/'execution.json';state=dict(status='running',groups={});save(p,state)
    try:
        with ProcessPoolExecutor(max_workers=2) as pool:
            for fut in as_completed([pool.submit(group,(s,p)) for s in ('D2','D3') for p in PHASES]):
                k,st=fut.result();state['groups'][k]=st;save(p,state,replace=True)
        state['status']='finished';save(p,state,replace=True)
    except Exception as e:
        state.update(status='technical_error',error=repr(e));save(p,state,replace=True);raise


if __name__=='__main__':
    cmd=argparse.ArgumentParser();cmd.add_argument('mode',choices=('register','run'));args=cmd.parse_args()
    (registration if args.mode=='register' else run)()
