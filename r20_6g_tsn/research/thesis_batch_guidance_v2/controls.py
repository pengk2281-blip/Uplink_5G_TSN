"""Same-information baselines; periodic calendar is public to every arm."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
import hashlib
import math

import numpy as np

from .runtime import (spec, flows, legal_actions, edf, ServiceVQ, PublicPacket, Sent, Ack)


def quantile(*keys):
    raw = hashlib.sha256('|'.join(map(str, ('THESIS_BATCH_GUIDANCE_V2',)+keys)).encode()).digest()
    return ((int.from_bytes(raw, 'big') >> 203)+0.5)/(2**53)


def sample(logits, u):
    if not 0 <= u < 1:
        raise ValueError('fixed quantile outside [0,1)')
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 1 or not len(logits) or not np.isfinite(logits).all():
        raise ValueError('finite nonempty score vector required')
    weights = np.exp(logits-logits.max())
    probabilities = weights/weights.sum()
    return min(int(np.searchsorted(np.cumsum(probabilities), u, side='right')), len(logits)-1)


def next_ops(obs, config):
    # One more public group exists even if current jobs are all about to expire.
    upcoming = tuple(o for o in config.opportunities(obs.tick+30720) if o.start_tick > obs.tick)
    tick = min(o.start_tick for o in upcoming)
    return tuple(o for o in upcoming if o.start_tick == tick)


def registered(obs, tick, cohorts=2):
    known = {p.packet_id for p in obs.packets}
    future = []
    for f in flows(cohorts):
        if f['kind_id'] == 'E1':
            continue
        for i, g in enumerate(range(f['phase'], 1966080, f['period'])):
            pid = f'{f["id"]}:{i:04d}'
            if obs.tick < g <= tick and pid not in known:
                future.append(PublicPacket(pid, f['id'], f['ue'], g, g+f['deadline'], f['payload']))
    return tuple(future)


def public_forecast(obs, config, cohorts=2):
    tick = next_ops(obs, config)[0].start_tick
    future = registered(obs, tick, cohorts)
    counts = [sum(p.flow_id.endswith('/'+f) for p in future)/2 for f in ('A0','A1','B0','B1')]
    hazards = []
    for g in range(2):
        last = max((p.generation for p in obs.packets if p.flow_id == f'g{g}/E1'), default=0)
        exposure = max(0, tick-max(obs.tick, last+307200))
        hazards.append(1-math.exp(-exposure/307200) if g < cohorts else 0.)
    return ((tick-obs.tick)/30720, (obs.tick % 122880)/122880, *counts, *hazards,
            ((obs.tick-config.cqf_phase_ticks) % config.cqf_cycle_ticks)/config.cqf_cycle_ticks)


class ForecastPlanner:
    """Two public windows plus registered periodic arrivals; no oracle E time.

    Not a full random-event planner or a global optimum. No search truncation.
    """
    def __init__(self, config, cohorts=2):
        self.config, self.cohorts = config, cohorts
        self.vq = ServiceVQ(config)

    def __call__(self, obs, actions):
        c = self.config
        upcoming = next_ops(obs, c)
        tick = upcoming[0].start_tick
        future = registered(obs, tick, self.cohorts)
        ack_keys = {(a.packet_id, a.attempt) for a in obs.acks}
        pending = tuple(s for s in obs.sent if (s.packet_id, s.attempt) not in ack_keys)
        scores = []
        for action in actions:
            extra = tuple(Sent(pid, 1+sum(s.packet_id == pid for s in obs.sent), obs.tick,
                               o.end_tick, o.opportunity_id)
                          for o, pid in zip(obs.opportunities, action) if pid is not None)
            uncertain = pending+extra
            if any(s.end+c.decode_ticks+c.feedback_ticks > tick for s in uncertain):
                raise ValueError('planner cannot branch on unobserved next-decision ACK')
            if 2**len(uncertain) > spec()['integration']['planner_branch_limit']:
                raise ValueError('planner branch cap, no truncation')
            score = F(0)
            for bits in product((False, True), repeat=len(uncertain)):
                weight = F(1)
                acks = list(obs.acks)
                for success, sent in zip(bits, uncertain):
                    weight *= (1-c.tb_failure_probability) if success else c.tb_failure_probability
                    acks.append(Ack(sent.packet_id, sent.attempt,
                                    sent.end+c.decode_ticks+c.feedback_ticks, success))
                successor = replace(obs, tick=tick, packets=obs.packets+future,
                                    sent=obs.sent+extra, acks=tuple(acks), opportunities=upcoming)
                candidates = legal_actions(successor, c)
                marginals = self.vq.marginal_table(successor, candidates)
                score += weight*(self.vq.value(successor)+max(sum(m.values(), F(0)) for m in marginals))
            scores.append(score)
        best = max(scores)
        return edf(obs, tuple(a for a, s in zip(actions, scores) if s == best))


def rule(name, config, cohorts=2):
    if name == 'batch_EDF':
        return lambda obs, actions: edf(obs, actions)
    if name == 'paced_EDF':
        return lambda obs, actions: edf(obs, actions, config.cqf_gate_packets)
    if name == 'forecast_two_window':
        return ForecastPlanner(config, cohorts)
    vq = ServiceVQ(config)
    def choose(obs, actions):
        values = [float(sum(m.values(), F(0))) for m in vq.marginal_table(obs, actions)]
        if name == 'myopic_VQ':
            best = max(values)
            return edf(obs, tuple(a for a, value in zip(actions, values) if value == best))
        if name == 'anchor_only':
            cfg = spec()['guidance']
            return actions[sample(np.asarray(values)*cfg['eta']/cfg['temperature'],
                                  quantile('anchor-integration', obs.tick))]
        raise ValueError('unknown fixed rule')
    return choose
