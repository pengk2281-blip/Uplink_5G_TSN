"""New load-only diagnostic executor; inherited frozen kernel/H/O/business debt."""
import copy, gzip, pickle, hashlib
from fractions import Fraction as F
from .common import OUT
from ..stage8c4h.runtime import LeanReportedSimulator, RuleScheduler, rule_action, guidance
from ..stage8c4h.replay import unavailable_segments, between
from ...model.event_engine import EventType
from ...baselines.base_scheduler import choose

def selected_sample(sid,tick):
    return int.from_bytes(hashlib.sha256(f'{sid}|{tick}|4J-sample'.encode()).digest()[:8],'big')<2**64//8

def margin_action(obs,O,ctx):
    legal=[a for a,ok in zip(O.action_ids,O.legal_mask) if ok]
    pp={p.packet_id:p for p in ctx.candidates};vv={v.contract.flow_id:v for v in obs.flows}
    def key(a):
        if a=='idle':return (0,10**30,a)
        p=pp[a];v=vv[p.flow_id];margin=F(v.M,v.N)-v.contract.epsilon if v.N else -v.contract.epsilon
        return (-margin,p.deadline_tick,a)
    return min(legal,key=key)

class Scheduler(RuleScheduler):
    def select(self,ctx):
        d=super().select(ctx)
        if self.kind=='B5':
            obs,O,_=self.last;a=margin_action(obs,O,ctx);self.audit[-1]['action']=a
            return choose(ctx,next((p for p in ctx.candidates if p.packet_id==a),None),'fixed released margin + H')
        return d

class Executor(LeanReportedSimulator):
    def __init__(self,*args,sample=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.scheduler=Scheduler(self.observer,self.config,self.scheduler.kind)
        self.sample=sample;self.sample_frame=[]

    def snapshot(self,event,ctx,rejected,decision):
        attrs=[(self,'log'),(self,'decisions'),(self,'monitor_log'),(self,'captured'),(self,'sample_frame'),
            (self.scheduler,'audit'),(self.observer,'cost_ledger'),(self.observer,'report_log'),
            (self.transitions,'transitions'),(self.transitions,'prelude')]
        saved=[(o,k,getattr(o,k)) for o,k in attrs]
        try:
            for o,k,_ in saved:setattr(o,k,[])
            twin=copy.deepcopy(self);twin.sample=False;twin.root_targets=[]
        finally:
            for o,k,v in saved:setattr(o,k,v)
        name=f'{self.scenario_id}_{event.tick}.pkl.gz';path=OUT/'private_roots'/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(path,'wb') as f:pickle.dump((twin,event,ctx,rejected,self.scheduler.last,decision),f)
        self.captured.append(name)

    def _handle(self,event):
        if event.kind==EventType.UL_OPPORTUNITY:
            ctx,rejected=self._context(event);decision=self.scheduler.select(ctx)
            if self.sample:
                obs,O,_=self.scheduler.last;row=self.scheduler.audit[-1]
                if row['legal']>=2 and row['gap']==0:
                    sampled=selected_sample(self.scenario_id,event.tick)
                    self.sample_frame.append(dict(tick=event.tick,sampled=sampled,legal=row['legal']))
                    if sampled:self.snapshot(event,ctx,rejected,decision)
            self.apply_UL(event,ctx,rejected,decision);return
        super()._handle(event)

def metrics(sim):
    rows=[];h=sim.tail_accounting_tick
    for i,c in sorted(sim.observer.contracts.items()):
        v=sim.observer._flows[i];miss=F(v['M'],v['N']);tm=F(v['U'],h) if c.has_time else None
        if c.has_time:assert between(unavailable_segments(sim,i,h),0,h)==v['U']
        rows.append(dict(flow=i,traffic_class=c.traffic_class,N=v['N'],M=v['M'],epsilon=c.epsilon,
            miss_rate=miss,avg_margin=c.epsilon-miss,U_ticks=v['U'],time_ratio=tm,
            time_margin=c.eta-tm if tm is not None else None,Z=v['Z'],Y=v['Y'],
            satisfied=miss<=c.epsilon and (tm is None or tm<=c.eta)))
    n=len(sim.packets);good=sum(p.on_time for p in sim.packets.values());aa=[v for v in rows if v['time_margin'] is not None]
    assert sum(r['N'] for r in rows)==n and sum(r['M'] for r in rows)==n-good
    return dict(generated=n,on_time=good,on_time_ratio=F(good,n),misses=n-good,
        worst_flow_miss=max(v['miss_rate'] for v in rows),
        average_excess=sum(max(F(0),-v['avg_margin']) for v in rows)/len(rows),
        time_excess=sum(max(F(0),-v['time_margin']) for v in aa)/len(aa) if aa else None,
        satisfied_ratio=F(sum(v['satisfied'] for v in rows),len(rows)),
        undelivered=sum(not p.delivered for p in sim.packets.values()),late=sum(p.delivered and not p.on_time for p in sim.packets.values()),
        attempts=sum(p.attempt_count for p in sim.packets.values()),retries=sum(max(0,p.attempt_count-1) for p in sim.packets.values()),
        cqf_overflow=sum(p.failure_reason in ('cqf_buffer_overflow','cqf_gate_capacity_exceeded') for p in sim.packets.values()),
        flows=rows,accounting_tick=h,final_release_tick=sim.now,decisions=len(sim.decisions))
