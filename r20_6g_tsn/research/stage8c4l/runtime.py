"""Only a successor diagnostic scheduler; G4/report/debt/O all inherited."""
import copy,gzip,pickle,hashlib
from .common import OUT
from .geometry import evaluate,best
from ..stage8c4k.sensitivity import feature_rows
from ..stage8c4j.runtime import Executor as PriorExecutor,Scheduler as PriorScheduler,margin_action,metrics
from ..stage8c4h.runtime import guidance
from ..stage8c4j.pairs import dominates
from ...model.event_engine import EventType
from ...baselines.base_scheduler import choose

def sampled(sid,tick):
    return int.from_bytes(hashlib.sha256(f'{sid}|{tick}|4L-wide-v1'.encode()).digest()[:8],'big')<2**64//8

class Scheduler(PriorScheduler):
    def select(self,ctx):
        dec=super().select(ctx);obs,O,_=self.last;g=guidance(obs,O)
        row=self.audit[-1];legal=[j for j,ok in enumerate(O.legal_mask) if ok]
        cc=evaluate(obs,O,self.rollout.model) if len(legal)>=2 else None
        if self.kind in ('P1','P2') and cc is not None:
            a=best(cc[self.kind],O,ctx);row['action']=a
            dec=choose(ctx,next((p for p in ctx.candidates if p.packet_id==a),None),'4L '+self.kind+' projected SLA excess')
        if len(legal)>=2:
            ff=feature_rows(obs,O,ctx,g)
            for f in ff:
                j=O.action_ids.index(f['action']);f.update(P1=cc['P1'][j],P2=cc['P2'][j],PCI=cc['PCI'][j])
            row.update(features=ff,CC=cc,
                menu=dict(P0=best(g,O,ctx),P1=best(cc['P1'],O,ctx),P2=best(cc['P2'],O,ctx),margin=margin_action(obs,O,ctx)),
                strict_O_dominance=any(all(i==j or dominates(O,i,j) for j in legal) for i in legal),
                flows=[dict(flow=v.contract.flow_id,N=v.N,M=v.M,Z=v.Z,Y=v.Y,epsilon=v.contract.epsilon,
                    period=v.contract.period,watermark=v.watermark,U=v.U,pending=v.pending_intervals) for v in obs.flows])
        return dec

class Executor(PriorExecutor):
    def __init__(self,*args,census=False,**kwargs):
        super().__init__(*args,sample=False,**kwargs)
        self.scheduler=Scheduler(self.observer,self.config,self.scheduler.kind)
        self.census=census;self.frame=[]

    def snapshot_l(self,event,ctx,rejected,decision):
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
                self.frame.append(dict(tick=event.tick,sampled=pick,legal=row['legal'],
                    strict_O_dominance=row['strict_O_dominance'],menu=row['menu']))
                if pick:self.snapshot_l(event,ctx,rejected,dec)
            self.apply_UL(event,ctx,rejected,dec);return
        super()._handle(event)
