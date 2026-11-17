"""New diagnostic wrapper; frozen kernel and observer unchanged."""
import copy,gzip,pickle,hashlib
from fractions import Fraction as F
from .common import OUT
from .sensitivity import scores,sensitivity_action,feature_rows,best
from ..stage8c4j.runtime import Executor as PriorExecutor,Scheduler as PriorScheduler,margin_action,metrics
from ..stage8c4h.runtime import guidance
from ..stage8c4j.pairs import dominates
from ...model.event_engine import EventType
from ...baselines.base_scheduler import choose

def sampled(sid,tick):
    return int.from_bytes(hashlib.sha256(f'{sid}|{tick}|4K-wide-v1'.encode()).digest()[:8],'big')<2**64//8

class Scheduler(PriorScheduler):
    def select(self,ctx):
        dec=super().select(ctx);obs,O,_=self.last;g=guidance(obs,O)
        legal=[j for j,ok in enumerate(O.legal_mask) if ok]
        row=self.audit[-1]
        if self.kind=='B6':
            a=sensitivity_action(obs,O,ctx);row['action']=a
            dec=choose(ctx,next((p for p in ctx.candidates if p.packet_id==a),None),'4K exposure-conditioned diagnostic rule')
        if len(legal)>=2:
            pp={p.packet_id:p for p in ctx.candidates}
            ordered=sorted((O.action_ids[j] for j in legal),key=lambda a:(-g[O.action_ids.index(a)],
                pp[a].deadline_tick if a in pp else 10**30,a))
            oa=best(tuple(sum(x) for x in O.X),O,ctx)
            row.update(features=feature_rows(obs,O,ctx,g),
                menu=dict(structured_top1=ordered[0],structured_top2=ordered[1],
                    margin=margin_action(obs,O,ctx),sensitivity=sensitivity_action(obs,O,ctx),O_protection=oa),
                strict_O_dominance=any(all(i==j or dominates(O,i,j) for j in legal) for i in legal),
                flows=[dict(flow=v.contract.flow_id,N=v.N,M=v.M,Z=v.Z,Y=v.Y,
                    epsilon=v.contract.epsilon,watermark=v.watermark,pending=v.pending_intervals) for v in obs.flows])
        return dec

class Executor(PriorExecutor):
    def __init__(self,*args,census=False,**kwargs):
        super().__init__(*args,sample=False,**kwargs)
        self.scheduler=Scheduler(self.observer,self.config,self.scheduler.kind)
        self.census=census;self.frame=[]

    def snapshot_k(self,event,ctx,rejected,decision):
        attrs=[(self,'log'),(self,'decisions'),(self,'monitor_log'),(self,'captured'),(self,'frame'),(self,'sample_frame'),
            (self.scheduler,'audit'),(self.observer,'cost_ledger'),(self.observer,'report_log'),
            (self.transitions,'transitions'),(self.transitions,'prelude')]
        saved=[(o,k,getattr(o,k)) for o,k in attrs]
        try:
            for o,k,_ in saved:setattr(o,k,[])
            twin=copy.deepcopy(self);twin.census=False;twin.root_targets=[]
        finally:
            for o,k,v in saved:setattr(o,k,v)
        name=f'{self.scenario_id}_{event.tick}.pkl.gz';p=OUT/'private_roots'/name;p.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(p,'wb',compresslevel=1) as f:pickle.dump((twin,event,ctx,rejected,self.scheduler.last,decision),f)
        self.captured.append(name)

    def _handle(self,event):
        if event.kind==EventType.UL_OPPORTUNITY:
            ctx,rejected=self._context(event);dec=self.scheduler.select(ctx);row=self.scheduler.audit[-1]
            if self.census and row['legal']>=2:
                pick=sampled(self.scenario_id,event.tick)
                self.frame.append(dict(tick=event.tick,sampled=pick,legal=row['legal'],G_gap=row['gap'],
                    strict_O_dominance=row['strict_O_dominance'],menu=row['menu']))
                if pick:self.snapshot_k(event,ctx,rejected,dec)
            self.apply_UL(event,ctx,rejected,dec);return
        super()._handle(event)
