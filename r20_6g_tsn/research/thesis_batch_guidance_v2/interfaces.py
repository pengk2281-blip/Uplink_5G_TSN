"""Forward-only equal-capacity policy and public constraint signal interfaces.

No optimizer, backward pass, learner or training runner is constructed here.
"""
from fractions import Fraction as F
import hashlib
import math

import numpy as np
import torch
from torch import nn

from .runtime import spec, flows, ServiceVQ, eligible, terminal_reward
from .controls import public_forecast, sample


FLOW_IDS = tuple(f['id'] for f in flows())
UE_IDS = tuple(sorted({f['ue'] for f in flows()}))


def features(obs, actions, config, arm, cohorts=2):
    if arm not in spec()['arms']:
        raise ValueError('unknown arm')
    ready = {p.packet_id for p in eligible(obs, config)}
    packets = tuple(p for p in obs.packets if p.deadline >= obs.tick)
    vq = ServiceVQ(config)
    load = {}
    for job, p in vq.jobs(obs):
        batch = config.cqf_boundary(job[1])
        load[batch] = load.get(batch, F(0))+p
    rows = []
    for p in packets:
        sent = tuple(s for s in obs.sent if s.packet_id == p.packet_id)
        acks = tuple(a for a in obs.acks if a.packet_id == p.packet_id)
        common = ((obs.tick-p.generation)/30720, (p.deadline-obs.tick)/30720,
                  p.payload/20, len(sent)/2)
        if arm == 'history':
            extra = (sum(a.success for a in acks), sum(not a.success for a in acks),
                     (obs.tick-sent[-1].start)/30720 if sent else 0., float(p.packet_id in ready))
        else:
            options = tuple(o for o in config.opportunities(p.deadline)
                            if o.start_tick >= max(obs.tick, p.generation+config.preparation_ticks)
                            and config.optimistic_delivery(o.end_tick) <= p.deadline)
            first = min((config.cqf_boundary(o.end_tick+config.decode_ticks+config.forwarding_ticks)
                         for o in options), default=None)
            last = config.cqf_phase_ticks+((p.deadline-config.cqf_cycle_ticks-config.cqf_phase_ticks)
                                         //config.cqf_cycle_ticks)*config.cqf_cycle_ticks
            extra = ((first-obs.tick)/30720 if first is not None else -1.,
                     (last-obs.tick)/30720, float(p.packet_id in ready), float(load.get(first, 0)))
        identity = tuple(float(p.flow_id == f) for f in FLOW_IDS)+tuple(float(p.ue_id == u) for u in UE_IDS)
        rows.append(tuple(np.clip(common+extra, -4, 4))+identity)
    if not rows:
        rows = [(0.,)*26]
    lookup = {p.packet_id: i for i, p in enumerate(packets)}
    selections = np.zeros((len(actions), len(rows)))
    for i, action in enumerate(actions):
        for pid in action:
            if pid is not None:
                selections[i, lookup[pid]] = 1
    rates = []
    for flow in FLOW_IDS:
        reports = tuple(r for r in obs.reports if r.flow_id == flow)
        rates.append(sum(r.on_time for r in reports)/len(reports) if reports else 0.)
    global_x = public_forecast(obs, config, cohorts)+(len(obs.packets)/(102*cohorts),
                                                      len(obs.reports)/(102*cohorts), *rates)
    # Same raw history and same parameter count; only guided receives a fixed
    # score offset. Plain and guided tensors must be exactly equal.
    marginal = (np.asarray([float(sum(m.values(), F(0))) for m in vq.marginal_table(obs, actions)])
                if arm == 'VQ_guided' else np.zeros(len(actions)))
    return (torch.tensor(rows, dtype=torch.float64), torch.tensor(global_x, dtype=torch.float64),
            torch.tensor(selections, dtype=torch.float64), torch.tensor(marginal, dtype=torch.float64))


class Policy(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.encoder = nn.Sequential(nn.Linear(26,32), nn.Tanh(), nn.Linear(32,16), nn.Tanh())
        self.actor = nn.Sequential(nn.Linear(54,32), nn.Tanh(), nn.Linear(32,1))
        self.value = nn.Sequential(nn.Linear(37,32), nn.Tanh(), nn.Linear(32,1))
        self.double()
        nn.init.normal_(self.actor[-1].weight, mean=0., std=.01)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self, data):
        x, g, selections, marginal = data
        embedding = self.encoder(x)
        context = torch.cat((embedding.mean(0), g))
        chosen = selections@embedding
        count = selections.sum(1, keepdim=True)/4
        residual = self.actor(torch.cat((chosen, context.expand(len(selections),-1), count),1)).flatten()
        cfg = spec()['guidance']
        return (residual+cfg['eta']*marginal)/cfg['temperature'], self.value(context).squeeze()


def policy_action(model, data, actions, fixed_quantile):
    with torch.no_grad():
        logits, value = model(data)
    return actions[sample(logits.cpu().numpy(), fixed_quantile)]


def parameter_sha(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def presence_probability(flow):
    if not flow.endswith('/E1'):
        return 1.
    # ceil(Exp) plus minimum interval must be strictly below the 64ms window.
    return -math.expm1(-(1966080-307200-1)/307200)


def terminal_signals(obs, reference, multipliers):
    raw = float(terminal_reward(obs, 1966080))
    ratios, components = {}, {}
    for flow in FLOW_IDS:
        rows = tuple(r for r in obs.reports if r.flow_id == flow)
        ratio = sum(r.on_time for r in rows)/len(rows) if rows else None
        ratios[flow] = ratio
        components[flow] = (0. if ratio is None else
                            (ratio-reference[flow]+.01)/presence_probability(flow))
    lagrangian = raw+sum(multipliers[f]*components[f] for f in FLOW_IDS)
    return {'raw': raw, 'flow': ratios, 'constraint_components': components,
            'lagrangian': lagrangian}


def multiplier_step(old, batch_flow_means, reference, step=.05):
    # Batch means are conditional on N_f>0, exactly as the final protection gate.
    result = dict(old)
    for flow in FLOW_IDS:
        value = batch_flow_means.get(flow)
        if value is not None:
            result[flow] = max(0., old[flow]+step*(reference[flow]-.01-value))
    return result
