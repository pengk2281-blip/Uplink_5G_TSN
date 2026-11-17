import copy, gzip, pickle, hashlib
from fractions import Fraction as F
from concurrent.futures import ProcessPoolExecutor, as_completed
from .common import *
from .gating import candidate_set, simple_choices, public_features
from ..stage8c4h.runtime import LeanReportedSimulator, guidance
from ..stage8c4j.runtime import metrics
from ..stage8c4j.grid import outcomes
from ..stage8c4k.sensitivity import feature_rows
from ...model.config import load_model_config
from ...model.event_engine import EventType

def rank(sid,tick):return hashlib.sha256(f'{sid}|{tick}|Gated-prospective-v1'.encode()).hexdigest()

class CensusExecutor(LeanReportedSimulator):
    def __init__(self,*args,capture_targets=(),**kwargs):
        super().__init__(*args,**kwargs);self.census_rows=[];self.capture_targets=set(capture_targets)
    def snapshot(self,event,ctx,rejected,decision):
        attrs=[(self,'log'),(self,'decisions'),(self,'monitor_log'),(self,'captured'),(self,'census_rows'),
            (self.scheduler,'audit'),(self.observer,'cost_ledger'),(self.observer,'report_log'),
            (self.transitions,'transitions'),(self.transitions,'prelude')]
        saved=[(obj,k,getattr(obj,k)) for obj,k in attrs]
        try:
            for obj,k,_ in saved:setattr(obj,k,[])
            twin=copy.deepcopy(self);twin.capture_targets=set();twin.root_targets=[]
        finally:
            for obj,k,v in saved:setattr(obj,k,v)
        name=f'{self.scenario_id}_{event.tick}.pkl.gz';path=OUT/'private_roots'/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(path,'wb',compresslevel=1) as stream:pickle.dump((twin,event,ctx,rejected,self.scheduler.last,decision),stream)
        self.captured.append(name)
    def _handle(self,event):
        if event.kind==EventType.UL_OPPORTUNITY:
            ctx,rejected=self._context(event);dec=self.scheduler.select(ctx);ob,O,_=self.scheduler.last
            gate,view=candidate_set(self.config,ob,O,ctx)
            row=dict(tick=ctx.tick,raw=len(gate.actions),H=sum(gate.hard),ND=sum(gate.mask),nonempty=bool(ctx.candidates),
                interval_certificate=gate.interval_certificate,teacher_in_set=gate.mask[gate.actions.index(self.scheduler.audit[-1]['action'])],
                H_error=not gate.hard[gate.actions.index(self.scheduler.audit[-1]['action'])])
            if sum(gate.mask)>1:
                ff=public_features(ob,O,ctx); row.update(actions=gate.actions,hard=gate.hard,mask=gate.mask,
                    vectors=gate.vectors,witnesses=gate.witnesses,features=ff,choices=simple_choices(ob,O,ctx,gate),
                    original=self.scheduler.audit[-1]['action'],sample_rank=rank(self.scenario_id,ctx.tick),
                    class_conflict=len({v['traffic_class'] for v in ff if v['action'] in [a for a,ok in zip(gate.actions,gate.mask) if ok] and v['flow']})>1,
                    Z_conflict=len({v.Z for v in ob.flows})>1,Y_positive=any(v.Y is not None and v.Y>0 for v in ob.flows),
                    Y_action_sensitive=self.scheduler.audit[-1]['Y_action_sensitive'],H_critical=self.scheduler.audit[-1]['H_critical'])
            self.census_rows.append(row)
            if ctx.tick in self.capture_targets:self.snapshot(event,ctx,rejected,dec)
            self.apply_UL(event,ctx,rejected,dec);return
        super()._handle(event)

def one(s,tape,capture=False):
    target=OUT/('captures' if capture else 'census')/f"{s['id']}_r{tape}.json"
    if target.exists():return read(target)
    base=read(OLD/'rules'/f"{s['id']}_B4_r{tape}.json")
    ticks=[]
    if capture:ticks=read(OUT/'root_selection.json')['by_config'][s['id']]
    cc,pp=public_scenario(s);model=load_model_config(require_verified_gates=False)
    sim=CensusExecutor(model,cc,outcomes(s,tape),'B4',horizon=s['horizon_ticks'],capture_targets=ticks)
    sim.scenario_id=s['id'];sim.add_trace(pp);sim.run();m=metrics(sim)
    ah=hashlib.sha256(canonical([(r['tick'],r['action']) for r in sim.scheduler.audit])).hexdigest()
    eh=hashlib.sha256(canonical(sim.log)).hexdigest()
    assert ah==base['action_hash'] and eh==base['event_hash'] and canonical(m)==canonical(base['metrics'])
    rows=sim.census_rows;nf=[r for r in rows if r['ND']>1]
    result=dict(scenario=s['id'],tape=tape,region=s['region'],metrics=m,
        counts=dict(decisions=len(rows),nonempty=sum(r['nonempty'] for r in rows),H_multi=sum(r['H']>1 for r in rows),
            ND_multi=len(nf),raw_slots=sum(r['raw'] for r in rows),H_slots=sum(r['H'] for r in rows),ND_slots=sum(r['ND'] for r in rows),
            free_slots=sum(r['ND'] for r in nf),H_errors=sum(r['H_error'] for r in rows),
            teacher_removed=sum(not r['teacher_in_set'] for r in rows),interval_certificates=sum(r['interval_certificate'] is not None for r in rows)),
        action_hash=ah,event_hash=eh,endpoint_restoration=True,roots=sim.captured,
        rows=rows if not capture else [],held_out_semantic_access=False,policy_updates=0)
    assert len(sim.captured)==len(ticks)
    write(target.relative_to(OUT).as_posix(),result);return result

def main():
    assert not integrity();ss=configurations();cc=read(CONFIG)
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(one,s,t) for s in ss for t in cc['census_CRN']]
        for n,f in enumerate(as_completed(futures),1):
            r=f.result();print('census',n,'/48',r['scenario'],r['tape'],r['counts']['ND_multi'],flush=True)
    selection={}
    for s in ss:
        rr=read(OUT/'census'/f"{s['id']}_r0.json")['rows'];free=[r for r in rr if r['ND']>1]
        selection[s['id']]=[r['tick'] for r in sorted(free,key=lambda r:r['sample_rank'])[:cc['max_roots_per_config']]]
    write('root_selection.json',dict(by_config=selection,roots=sum(map(len,selection.values())),labels_accessed=False,
        algorithm=cc['root_sampling'],conditional_uniform_without_replacement=True))
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(one,s,0,True) for s in ss if selection[s['id']]]
        for n,f in enumerate(as_completed(futures),1):
            r=f.result();print('capture',n,r['scenario'],len(r['roots']),flush=True)
