from collections import defaultdict
from fractions import Fraction as F
from types import SimpleNamespace as NS
from ..g8_continuation_attribution_v1.public_dp import PublicDP
from ..g8_public_arrival_lookahead_v1.model import Lookahead
from ..stage8c4g.exact import calendar_after


class Window(Lookahead):
    def __init__(self,model,obs,ctx,future,depth,horizon):
        PublicDP.__init__(self,model,obs,ctx)
        assert depth in (8,12)
        self.depth=depth;self.end=min(self.view.end+(depth-4)//2*model.calendar_period_ticks,horizon)
        self.ops=tuple(calendar_after(model,ctx.tick,self.end+2*model.calendar_period_ticks))
        assert model.optimistic_delivery(self.ops[depth-1].end_tick)<=self.end
        self.forecasts=[];self.forecast_sources=[]
        for q in sorted(future,key=lambda q:(q['generation'],q['flow_id'])):
            if ctx.tick<q['generation']<=self.ops[depth-1].start_tick and q['generation']<horizon:
                self.forecasts.append(dict(q,packet_id=f"forecast/{q['flow_id']}/{q['generation']}"))
        self.pp=(*self.pp,*(NS(**q,ready=q['generation']+model.preparation_ticks,attempts=0,
            acknowledged=False,predicted_delivery=None) for q in self.forecasts))
        assert len(self.pp)<=32
        self.delivery=tuple(model.optimistic_delivery(o.end_tick) for o in self.ops)
        self.ready=tuple(o.end_tick+model.decode_ticks+model.feedback_ticks+model.preparation_ticks for o in self.ops)
        self.owner=tuple(self.fids.index(p.flow_id) for p in self.pp)
        self.counted=tuple(p.deadline<=self.end for p in self.pp)
        self.q=tuple(sum(self.owner[j]==i and self.counted[j] for j in range(len(self.pp))) for i in range(len(self.fids)))
        self.eligible=tuple(tuple(k for k,o in enumerate(self.ops) if self.delivery[k]<=p.deadline
            and model.pdu_bits(p.payload)<=o.budget_bits) for p in self.pp)
        self.initial=tuple((p.attempts,p.ready,p.acknowledged,p.predicted_delivery if p.predicted_delivery is not None else -1) for p in self.pp)
        self.ids=tuple(p.packet_id for p in self.pp);self.calls=0

    def canonical(self,k,state):
        out=[]
        for j,(a,r,ok,d) in enumerate(state):
            if ok:
                a=r=0
                if not self.obs.flows[self.owner[j]].contract.has_time or d<self.ctx.tick:d=-1
            elif not any(t>=k and self.ops[t].start_tick>=r for t in self.eligible[j]) or a>=self.model.max_attempts:
                a=self.model.max_attempts;r=0
            elif k<self.depth and r<=self.ops[k].start_tick:r=0
            out.append((a,r,ok,d))
        return tuple(out)

    def actions_at(self,k,state):
        return self.root_actions if k==0 else self.allowed(k,state)

    def tie(self,a):
        return (self.pp[a].deadline,self.pp[a].packet_id) if a is not None else (10**30,'idle')

    def edf_action(self,k,state):
        aa=[a for a in self.actions_at(k,state) if a is not None]
        return min(aa,key=self.tie) if aa else None
