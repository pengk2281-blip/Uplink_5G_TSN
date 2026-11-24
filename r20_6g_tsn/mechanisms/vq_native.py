"""Structured causal observation; all events, H and raw SLA debt remain inherited."""
from dataclasses import dataclass, replace
from fractions import Fraction
import math
from .constraint_active import ActiveEnvironment


@dataclass(frozen=True)
class NativeObservation:
    tick: int
    features: tuple
    action_mask: tuple
    candidate_ids: tuple
    opportunity_id: object
    candidate_features: tuple
    candidate_flows: tuple
    raw_signals: tuple
    repayability: tuple
    flow_order: tuple
    flow_pressures: tuple
    flow_epsilons: tuple

    @property
    def cost_features(self):
        return self.features+self.flow_pressures+self.flow_epsilons


def multiplier(raw):
    raw=float(raw)
    if not math.isfinite(raw) or raw < 0: raise ValueError('nonnegative finite slow signal required')
    return math.log1p(raw)


def structured_observation(original, record, c, targets):
    flows=tuple(sorted(targets))
    if len(flows)>4: raise ValueError('registered four-flow development scope')
    if any(r['flow_id'] not in flows for r in record['candidates']):
        raise ValueError('public flow SLA configuration required')
    x=[]; signals=[]; rho=[]; ids=[]
    for j in range(4):
        if j>=len(record['candidates']):
            x.append((0.,)*17);signals.append(0.);rho.append(0.);ids.append(None);continue
        r=record['candidates'][j]; f=r['flow_id'];deadline=r['deadline_tick']
        delivery=r['current_success_delivery_tick']
        x.append(original.features[:7]+original.features[7+6*j:13+6*j]+
                 (r['H_now']/2.,r['H_skip']/2.,(deadline-delivery)/c.deadline_ticks,
                  float(Fraction(r['epsilon']))))
        signals.append(float(Fraction(r['weight'])));ids.append(f)
        ready=(r['ready_tick']<=original.tick and r['attempt_count']<c.max_attempts
               and r['pdu_bits']<=c.windows[0].budget_bits
               and delivery<=deadline and original.tick in r['nominal_slots'])
        rho.append(float(1-Fraction(str(c.tb_failure_probability))) if ready and record['mask'][j+1] else 0.)
    pressures=[multiplier(Fraction(record['weights'].get(f,'0'))) for f in flows]
    bounded=[p/(1+p) for p in pressures]+[0.]*(4-len(flows))
    eps=[float(Fraction(str(targets[f]))) for f in flows]+[0.]*(4-len(flows))
    return NativeObservation(original.tick,original.features[:31],tuple(record['mask']),
        original.candidate_ids,original.opportunity_id,tuple(x),tuple(ids),tuple(signals),tuple(rho),
        flows,tuple(bounded),tuple(eps))


def with_signals(obs, signals):
    """Counterfactual history only; instantaneous state and mask fixed."""
    if len(signals)!=4:raise ValueError('four padded candidates required')
    for z in signals:multiplier(z)
    return replace(obs,raw_signals=tuple(map(float,signals)))


class NativeEnvironment(ActiveEnvironment):
    def _observe(self,original):
        super()._observe(original)
        obs=structured_observation(original,self.records[-1],self.c,self.targets)
        self.records[-1]['native']=dict(candidate_features=obs.candidate_features,
            candidate_flows=obs.candidate_flows,raw_signals=obs.raw_signals,
            repayability=obs.repayability,flow_order=obs.flow_order,
            cost_features=obs.cost_features)
        self.observation=obs
        return obs

    def report(self):
        r=super().report();r['native_variant']='fast_slow_dual_head'
        return r
