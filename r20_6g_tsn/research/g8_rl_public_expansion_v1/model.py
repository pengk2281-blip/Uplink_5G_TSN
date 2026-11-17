"""Observed public packets and forecasts are separate capabilities."""
from dataclasses import asdict
from fractions import Fraction as F
from itertools import combinations
from types import SimpleNamespace as NS
from time import monotonic

from ..g8_rl_real_interface_v1.runtime import validate
from ..g8_relation_table_v1_2.run import restore
from ..g8_load_drift_v1.runtime import forecast
from ..g8_planning_value_v1.model import Window
from ..g8_planning_value_v1.solver import Graph,Limit
from ..g8_continuation_attribution_v1.public_dp import PublicDP
from ..stage8c4g.exact import calendar_after
from ..stage8c4n.structure import safety
from ..g8_public_contract_rule_v1.run import rational


def independent_H(model,obs,ctx):
    """Enumerate feasible one/two-attempt calendars, independently of safety()."""
    packets={p.packet_id:p for p in obs.packets if not p.feedback_pending}
    latest=max((p.deadline for p in packets.values()),default=ctx.tick)
    ops=list(calendar_after(model,ctx.tick,max(latest,ctx.tick+2*model.calendar_period_ticks)))
    H=[]
    for candidate in ctx.candidates:
        p=packets[candidate.packet_id];eligible=[]
        for k,o in enumerate(ops):
            if o.start_tick>=p.ready and model.pdu_bits(p.payload)<=o.budget_bits and model.optimistic_delivery(o.end_tick)<=p.deadline:
                eligible.append(k)
        values=[]
        for skipped in (False,True):
            avail=[k for k in eligible if not skipped or k>0]
            n=0
            if not p.acknowledged and p.attempts<model.max_attempts:
                n=int(bool(avail))
                if p.attempts+2<=model.max_attempts and any(
                    ops[b].start_tick>=ops[a].end_tick+model.decode_ticks+model.feedback_ticks+model.preparation_ticks
                    for a,b in combinations(avail,2)):
                    n=2
            values.append(n)
        H.append(tuple(values))
    tiers=[0 if n>0 and s==0 else 1 if n==2 and s<2 else 2 for n,s in H]
    tier=min(tiers,default=2)
    mask=tuple(t==tier if tier<2 else True for t in tiers)+(tier==2,)
    return tuple(H)+((0,0),),mask


class PublicExpansion:
    def __init__(self,model):
        self.model=model;self.known={};self.predicted=set();self.last_tick=-1;self.version=0

    def update(self,data,last_control_tick):
        validate(data);obs,ctx=restore(data['observation'],data['context'])
        assert ctx.tick>self.last_tick
        before=set(self.known);old_predictions=set(self.predicted)
        current={(q['flow_id'],q['generation']):q for q in data['history']}
        assert before<=set(current),'public generation history went backwards'
        for signature,q in current.items():
            assert q['generation']<=ctx.tick
            if signature in self.known:assert self.known[signature]['packet_id']==q['packet_id']
            self.known[signature]=dict(q)
        view=safety(self.model,obs,ctx,use_dominance=False)
        hh,mask=independent_H(self.model,obs,ctx)
        assert hh==view.H and mask==view.h_mask
        assert list(view.actions)==data['actions'] and list(mask)==data['legal']
        active={p.packet_id:p for p in obs.packets}
        assert all(c.packet_id in active for c in ctx.candidates)
        assert all((p.flow_id,p.generation) in self.known for p in obs.packets)
        ff,sources=forecast(data['history'],obs.flows,ctx.tick,last_control_tick,
                            data['public_session_end'],'recent')
        self.predicted={(q['flow_id'],q['generation']) for q in ff}
        assert all(q['generation']>ctx.tick for q in ff)
        assert not self.predicted & set(self.known)
        self.last_tick=ctx.tick;self.version+=1
        new=set(current)-before
        return obs,ctx,view,ff,dict(version=self.version,tick=ctx.tick,
            newly_observed=[current[s]['packet_id'] for s in sorted(new)],
            unpredicted_new=[current[s]['packet_id'] for s in sorted(new-old_predictions)] if before else [],
            reified_predictions=[current[s]['packet_id'] for s in sorted(new&old_predictions)],
            known_packets=len(self.known),active_ids=sorted(active),candidate_ids=[c.packet_id for c in ctx.candidates],
            current_H=rational(hh),current_mask=list(mask),forecast_only_count=len(ff),
            pending_ids=sorted(p.packet_id for p in obs.packets if p.feedback_pending),
            candidate_coverage_complete=all(c.packet_id in active for c in ctx.candidates),
            future_templates_in_H=False,independent_H_equal=True)


class RemainingWindow(Window):
    def __init__(self,model,obs,ctx,forecasts,remaining,end):
        PublicDP.__init__(self,model,obs,ctx)
        assert 1<=remaining<=12 and ctx.tick<end
        self.depth=remaining;self.end=end
        self.ops=tuple(calendar_after(model,ctx.tick,end+2*model.calendar_period_ticks))
        assert model.optimistic_delivery(self.ops[remaining-1].end_tick)<=end
        self.forecasts=[dict(q) for q in forecasts if ctx.tick<q['generation']<=self.ops[remaining-1].start_tick]
        self.pp=(*self.pp,*(NS(**q,ready=q['generation']+model.preparation_ticks,attempts=0,
                    acknowledged=False,predicted_delivery=None) for q in self.forecasts))
        assert len(self.pp)<=32
        self.delivery=tuple(model.optimistic_delivery(o.end_tick) for o in self.ops)
        self.ready=tuple(o.end_tick+model.decode_ticks+model.feedback_ticks+model.preparation_ticks for o in self.ops)
        self.owner=tuple(self.fids.index(p.flow_id) for p in self.pp)
        self.counted=tuple(p.deadline<=end for p in self.pp)
        self.q=tuple(sum(self.owner[j]==i and self.counted[j] for j in range(len(self.pp))) for i in range(len(self.fids)))
        self.eligible=tuple(tuple(k for k,o in enumerate(self.ops) if self.delivery[k]<=p.deadline
            and model.pdu_bits(p.payload)<=o.budget_bits) for p in self.pp)
        self.initial=tuple((p.attempts,p.ready,p.acknowledged,p.predicted_delivery if p.predicted_delivery is not None else -1) for p in self.pp)
        self.ids=tuple(p.packet_id for p in self.pp);self.calls=0
        assert all(a=='idle' or a in self.ids for a in self.view.actions)
        assert set(self.ids[j] if j is not None else 'idle' for j in self.root_actions)==set(a for a,b in zip(self.view.actions,self.view.h_mask) if b)


class BoundedGraph(Graph):
    def guard(self):
        if len(self.nodes)>10000:raise Limit('rebuild states>10000')
        if self.actions_count>30000:raise Limit('rebuild actions>30000')
        if monotonic()-self.begin>2:raise Limit('rebuild seconds>2')
