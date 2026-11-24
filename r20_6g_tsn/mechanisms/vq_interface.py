"""Causal pressure/control-variate interface. Debt and H remain unchanged.

The local p**H model is optimistic single-packet opportunity algebra, not a
prediction of joint scheduling outcomes. It never supplies outcome labels.
"""
import math
from fractions import Fraction
from collections import defaultdict
from .constraint_active import ActiveEnvironment
from ..rl.interfaces import Observation


def pressure(raw):
    value = float(raw)
    if not math.isfinite(value) or value < 0: raise ValueError('nonnegative finite pressure required')
    return math.log1p(value)


def classify(record):
    rows=record['candidates']; legal=[r for r in rows if record['mask'][r['action']]]
    if not rows: return '1_empty'
    if len(legal)==1: return '2_single_legal'
    if min(r['tier'] for r in rows)<2: return '3_multiple_critical'
    if len({r['weight'] for r in legal})>1: return '5_multiple_debt_different'
    return '4_multiple_same_debt'


def local_cost_model(record, probability):
    """Only currently known candidate metadata, nominal iid p and H enter q."""
    p=float(probability)
    if not 0 <= p <= 1: raise ValueError('invalid failure probability')
    q=[0.]*len(record['mask'])
    for action,legal in enumerate(record['mask']):
        if not legal: continue
        for r in record['candidates']:
            h=r['H_now'] if action==r['action'] else r['H_skip']
            if not 0 <= h <= 2: raise ValueError('invalid nominal attempt budget')
            q[action] += r['pressure']*(p**h-float(Fraction(r['epsilon'])))
    return tuple(q)


def known_ack_cost(ledger, multipliers, tick):
    """A state baseline for unreported labels already fixed by RETURNED ACKs."""
    value=0.; labels=[]
    for _,f,pid in ledger.pending:
        ack=ledger.acks.get(pid)
        if ack is None: continue
        if ack.tick>tick: raise ValueError('future feedback in baseline')
        deadline=ledger.known[pid].deadline_tick
        entry=ack.tick-ledger.c.feedback_ticks+ledger.c.forwarding_ticks
        delivery=ledger.c.cqf_boundary(entry)+ledger.c.cqf_cycle_ticks
        miss=int(delivery>deadline or ack.tick>deadline)
        g=miss-float(ledger.epsilon(f)); value+=multipliers.get(f,0.)*g
        labels.append(dict(packet_id=pid,flow_id=f,ack_tick=ack.tick,g=g))
    return value,labels


class InterfaceEnvironment(ActiveEnvironment):
    def _observe(self,original):
        obs=super()._observe(original); record=self.records[-1]
        record['raw_weights']=dict(record['weights'])
        mapped={f:pressure(Fraction(w)) for f,w in record['weights'].items()}
        record['weights']={f:str(w) for f,w in mapped.items()}
        for r in record['candidates']: r['pressure']=mapped.get(r['flow_id'],0.)
        history=[r['pressure']/(1+r['pressure']) for r in record['candidates']]
        history += [0.]*(4-len(history))
        features=obs.features[:31]+tuple(history)+obs.features[35:]
        obs=Observation(obs.tick,features,obs.action_mask,obs.candidate_ids,obs.opportunity_id)
        record['features']=list(features); record['decision_class']=classify(record)
        record['q_actions']=list(local_cost_model(record,self.c.tb_failure_probability))
        record['known_fixed_cost'],record['known_fixed_labels']=known_ack_cost(self.ledger,mapped,obs.tick)
        self.observation=obs; return obs

    def report(self):
        r=super().report(); r['interface']='G8-VQ-INTERFACE-v1'
        r['pressure_mapping']='log1p_current_raw_statistic; raw Z recursion unchanged'
        return r


def packet_credit(report):
    """Post-outcome ledger decomposition, without erasing indirect returns.

    An exposure chain proves only which decisions had access to that packet.
    It is not a causal attribution of stochastic failure or of joint congestion.
    Every outcome remains in all preceding residual returns as before.
    """
    chains=defaultdict(list)
    for j,r in enumerate(report['active_observations'][:-1]):
        for p in r['candidates']:
            chains[p['packet_id']].append(dict(step=j,tick=r['tick'],action=p['action'],
                selected=report['active_cost_steps'][j]['action']==p['action'],
                H_now=p['H_now'],H_skip=p['H_skip'],
                reserve_lost_if_skipped=p['H_now']>p['H_skip']))
    rows=[]; totals=defaultdict(Fraction)
    for step,cost in enumerate(report['active_cost_steps']):
        for settlement in report['proxy_settlements'][cost['settlement_start']:cost['settlement_end']]:
            e=Fraction(settlement['epsilon']); f=settlement['flow_id']
            for pid in settlement['packet_ids']:
                miss=int(pid in settlement['proxy_miss_ids']); g=Fraction(miss)-e
                if report['packets'][pid]['on_time']==bool(miss): raise ValueError('ACK label/actual deadline mismatch')
                totals[step,f]+=g
                rows.append(dict(packet_id=pid,flow_id=f,settlement_step=step,
                    deadline_tick=settlement['deadline_tick'],reported_at_tick=settlement['reported_at_tick'],
                    g=str(g),miss=miss,exposure_chain=chains[pid],
                    return_credit='all prior steps retained, including indirect effects'))
    for j,cost in enumerate(report['active_cost_steps']):
        for f,g in cost['increments'].items():
            if totals[j,f]!=Fraction(g): raise ValueError('packet cost does not conserve batch g')
    return rows
