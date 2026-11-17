"""Narrow P1 adapter: change only the six registered representation columns."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction as F
from math import log1p
from time import monotonic, perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch

from ..g8_three_arm_mvp_v1 import core as engine
from ..g8_three_arm_value_v1.core import numerical as old_numerical, canonical_flows
from ..g8_three_arm_value_v1_1.core import Learner, aligned_signal
from ..g8_three_arm_mvp_review_v1.run import independent
from ..g8_load_drift_v1.runtime import Scheduler as RecentScheduler
from ..stage8c4h.runtime import LeanReportedSimulator
from ..stage8c4j.runtime import metrics
from ...model.config import load_model_config
from ...structured_rl.opportunity import JointOpportunity
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ..stage8c4g.exact import ExactOpportunity

BASE, ROOT = engine.BASE, engine.ROOT
ORIGINAL_SCHEDULER = engine.Scheduler
ORIGINAL_O = OptimizedJointOpportunity.calculate


def summaries(v, arm):
    if arm == 'A0':
        return F(0), F(0)
    if arm == 'S':
        return (max(F(0), F(v.M) - v.contract.epsilon * v.N),
                max(F(0), F(v.U) - v.contract.eta * v.watermark) / v.contract.period
                if v.contract.has_time else F(0))
    assert arm in ('V', 'B', 'C')
    return v.Z, v.Y / v.contract.period if v.contract.has_time else F(0)


def numerical(model, obs, ctx, arm):
    assert arm in ('A0', 'S', 'V', 'B', 'C')
    data, view = old_numerical(model, obs, ctx, 'A')
    if arm == 'A0':
        return data, view
    clean = replace(obs, flows=tuple(replace(v, Z=F(0), Y=F(0) if v.Y is not None else None)
                                    for v in obs.flows))
    original = {v.contract.flow_id: v for v in obs.flows}
    ordered = canonical_flows(clean)
    values = {}
    for i, v in enumerate(ordered):
        z, y = map(float, summaries(original[v.contract.flow_id], arm))
        data['flow_base'][i, 7:9] = (z, y)
        values[i] = z, y
    for j in range(len(view.actions)):
        f = int(data['candidate_flow'][j])
        z, y = values[f] if f >= 0 else (0., 0.)
        data['x'][j, 18:22] = (z / (1 + z), log1p(z) / 8,
                                  y / (1 + y), log1p(y) / 8)
    return data, view


def audit_inputs(model, records, arm, full=False):
    counts = Counter()
    for r in records:
        obs, ctx, actual = r['obs'], r['ctx'], r['table']
        assert obs.tick == ctx.tick
        assert all(p.generation <= ctx.tick for p in obs.packets)
        assert all(v.watermark <= ctx.tick for v in obs.flows)
        assert actual['mask'].tolist() == actual['present'].tolist()
        assert actual['packet_base'].shape == (16, 16)
        assert actual['flow_base'].shape == (8, 20) and actual['x'].shape == (9, 27)
        assert actual['mask'][r['action_index']]
        counts['states'] += 1
        counts['H_priority_violations'] += int(not r['view'].h_mask[r['action_index']])
        counts['time_rows'] += sum(v.contract.has_time for v in obs.flows)
        counts['positive_time_debt_rows'] += sum(v.Y is not None and v.Y > 0 for v in obs.flows)
        if full:
            aa, _ = numerical(model, obs, ctx, 'A0')
            ss, _ = numerical(model, obs, ctx, 'S')
            vv, _ = numerical(model, obs, ctx, 'V')
            table = {'A0': aa, 'S': ss, 'V': vv, 'C': vv, 'B': vv}[arm]
            assert all(np.array_equal(actual[k], table[k]) for k in actual)
            for other in (ss, vv):
                for k in aa:
                    value = other[k].copy()
                    if k == 'x':
                        value[:, 18:22] = 0.
                    elif k == 'flow_base':
                        value[:, 7:9] = 0.
                    assert np.array_equal(aa[k], value), ('noncontrolled input changed', k)
            old_v, _ = old_numerical(model, obs, ctx, 'B')
            assert all(np.array_equal(old_v[k], vv[k]) for k in vv)
            counts['S_V_different_states'] += int(any(not np.array_equal(ss[k], vv[k]) for k in ss))
            altered = replace(obs, flows=tuple(replace(v, Z=v.Z + 7,
                                  Y=v.Y + v.contract.period if v.Y is not None else None)
                                  for v in obs.flows))
            for kind, source in (('A0', aa), ('S', ss)):
                changed, _ = numerical(model, altered, ctx, kind)
                assert all(np.array_equal(source[k], changed[k]) for k in source)
    return dict(counts)


class TimedScheduler(ORIGINAL_SCHEDULER):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.controller_ns = []

    def select(self, ctx):
        start = perf_counter_ns()
        action = super().select(ctx)
        self.controller_ns.append(perf_counter_ns() - start)
        return action


class TimedRecent(RecentScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.controller_ns = []

    def select(self, ctx):
        start = perf_counter_ns()
        action = super().select(ctx)
        self.controller_ns.append(perf_counter_ns() - start)
        return action


def recent_run(tape):
    model = load_model_config(require_verified_gates=False)
    contracts, packets = engine.public_scenario(tape)
    sim = LeanReportedSimulator(model, contracts, tape['private_TB_outcomes'],
                                horizon=tape['horizon_ticks'])
    sim.scheduler = TimedRecent(sim.observer, model, 'recent', tape['horizon_ticks'],
                               future=None, assignment=None)
    sim.add_trace(packets)
    begin = monotonic()
    with (patch.object(OptimizedJointOpportunity, 'calculate', side_effect=AssertionError('recent O access')),
          patch.object(ExactOpportunity, 'calculate', side_effect=AssertionError('recent O access')),
          patch.object(JointOpportunity, 'calculate', side_effect=AssertionError('recent O access'))):
        sim.run()
    rows = sim.scheduler.rows
    assert len(rows) == 128 and sim.transitions.transitions[-1]['terminal']
    assert all(r['nodes'] <= 20000 for r in rows)
    trace = dict(scenario_id=tape['id'], metrics=engine.plain(metrics(sim)),
                 seconds=monotonic() - begin, decisions=len(rows), exact_O_calls=0, full_FLUSH=True,
                 actions=[dict(tick=r['tick'], action=r['action'],
                               action_index=r['actions'].index(r['action']), logp=0.) for r in rows],
                 public_rule_audit=rows,
                 packet_outcomes=[dict(packet_id=p.packet_id, flow=p.flow_id,
                     generation=p.generation_tick, deadline=p.deadline_tick,
                     delivery=p.delivery_tick, on_time=p.on_time, delivered=p.delivered,
                     failure_reason=p.failure_reason) for p in sim.packets.values()])
    trace['forecast_model_nodes'] = sum(r['nodes'] for r in rows)
    return sim, [], trace


def check_terminal(sim, trace, config):
    assert trace['metrics']['generated'] == 104 and trace['decisions'] == 128
    assert trace['full_FLUSH'] and sim.transitions.transitions[-1]['terminal']
    values, _ = independent(trace)
    values['J'] = values['average_excess'] + values['time_excess']
    cc = sim.observer.contracts
    totals = {fid: dict(N=0, M=F(0), U=F(0), watermark=0) for fid in cc}
    for cost in sim.observer.cost_ledger:
        fid = cost['flow_id']; c = cc[fid]; v = totals[fid]
        start, end = cost['measurement_interval']
        assert start == v['watermark'] and cost['release_tick'] >= end
        dn = len(cost['packet_ids'])
        dm = F(cost['average_channel']) + c.epsilon * dn
        assert dm.denominator == 1 and 0 <= dm <= dn
        v['N'] += dn; v['M'] += dm; v['watermark'] = end
        if c.has_time:
            du = F(cost['time_channel']) + c.eta * (end - start)
            assert du.denominator == 1 and 0 <= du <= end - start
            v['U'] += du
        else:
            assert cost['time_channel'] is None
    h = max(v['watermark'] for v in totals.values())
    assert all(v['watermark'] == h for v in totals.values())
    assert h == sim.tail_accounting_tick == trace['metrics']['accounting_tick']
    for fid, v in totals.items():
        actual = next(x for x in trace['metrics']['flows'] if x['flow'] == fid)
        assert (v['N'], v['M'], v['U']) == (actual['N'], actual['M'], actual['U_ticks'])
    jj = sum(max(F(0), v['M'] / v['N'] - cc[fid].epsilon)
             for fid, v in totals.items()) / len(totals)
    time = [max(F(0), v['U'] / h - cc[fid].eta) for fid, v in totals.items() if cc[fid].has_time]
    jj += sum(time, F(0)) / len(time)
    assert abs(float(jj) - values['J']) < 1e-14
    _, diagnostic = aligned_signal(sim, config['gamma'], config['accounting_horizon_ticks'])
    assert diagnostic['telescoping_error'] <= 1e-12
    assert abs(diagnostic['terminal_business_J'] - values['J']) < 1e-14
    values.update(undelivered=trace['metrics']['undelivered'], late=trace['metrics']['late'],
                  attempts=trace['metrics']['attempts'], retries=trace['metrics']['retries'],
                  controller_mean_ms=float(np.mean(sim.scheduler.controller_ns)) / 1e6,
                  controller_p95_ms=float(np.quantile(sim.scheduler.controller_ns, .95)) / 1e6,
                  trajectory_seconds=trace['seconds'])
    return values, dict(public_terminal_cost_identity=True, time_channel_retained=True,
                        terminal_J=float(jj), accounting_tick=h,
                        potential_identity_error=diagnostic['telescoping_error'])


def run(tape, learner, kind, budget, config, greedy=False, full_audit=False):
    if kind == 'recent':
        sim, records, trace = recent_run(tape)
    else:
        def counted_o(calculator, obs, ctx):
            budget.teacher_query()
            return ORIGINAL_O(calculator, obs, ctx)
        with patch.object(engine, 'numerical', numerical), patch.object(engine, 'Scheduler', TimedScheduler):
            if kind == 'teacher':
                with patch.object(OptimizedJointOpportunity, 'calculate', counted_o):
                    sim, records, trace = engine.run(tape, teacher=True)
            else:
                sim, records, trace = engine.run(tape, learner, greedy=greedy)
        arm = 'V' if kind == 'teacher' else learner.arm
        trace['input_checks'] = audit_inputs(sim.config, records, arm, full=full_audit)
    values, diag = check_terminal(sim, trace, config)
    trace.update(values=values, terminal_checks=diag,
                 controller_total_ns=sum(sim.scheduler.controller_ns),
                 controller_timing_scope='instrumented select including observer; no deployment speedup certificate')
    if kind not in ('teacher', 'recent'):
        assert trace['exact_O_calls'] == 0
    return sim, records, trace


def dataset(tables, targets):
    return dict(data=engine.pack(tables), target=torch.tensor(targets, dtype=torch.long))


def fit(policy, data):
    counts = Counter()
    with torch.no_grad():
        for begin in range(0, len(data['target']), 64):
            batch = {k: v[begin:begin + 64] for k, v in data['data'].items()}
            target = data['target'][begin:begin + 64]
            correct = policy(batch).argmax(-1) == target
            multi = batch['mask'].sum(-1) > 1
            cross = torch.tensor([len(set(row[row >= 0].tolist())) > 1 for row in batch['candidate_flow']])
            for name, selected in (('all', torch.ones_like(multi)), ('multiple', multi), ('cross_flow', cross)):
                counts[name + '_rows'] += int(selected.sum())
                counts[name + '_correct'] += int(correct[selected].sum())
    out = dict(counts)
    for name in ('all', 'multiple', 'cross_flow'):
        out[name + '_accuracy'] = (counts[name + '_correct'] / counts[name + '_rows']
                                   if counts[name + '_rows'] else None)
    return out


def bc_train(learner, demos, budget):
    assert len(demos['target']) == 4096 and learner.arm == 'C'
    before = engine.parameter_hash(learner.policy)
    steps, losses, max_gradient, orders = 0, [], 0., []
    while steps < 400:
        budget.check()
        order = torch.randperm(4096, generator=learner.rng)
        orders.append(order)
        for first in range(0, 4096, 64):
            if steps == 400:
                break
            budget.check()
            idx = order[first:first + 64]
            batch = {k: v[idx] for k, v in demos['data'].items()}
            loss = torch.nn.functional.cross_entropy(learner.policy(batch), demos['target'][idx])
            assert torch.isfinite(loss)
            learner.opt.zero_grad(); loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in learner.policy.parameters())
            grad = float(torch.nn.utils.clip_grad_norm_(learner.policy.parameters(), .5))
            learner.opt.step(); steps += 1; learner.policy_steps += 1; learner.teacher_exposures += 64
            max_gradient = max(max_gradient, grad); losses.append(float(loss.detach()))
    assert learner.policy_steps == 400 and learner.teacher_exposures == 25600
    after = engine.parameter_hash(learner.policy); assert before != after
    return dict(policy_steps=steps, value_steps=0, teacher_exposures=learner.teacher_exposures,
                unique_labels=4096, complete_passes=6, final_pass_rows=1024,
                before=before, after=after, mean_loss=float(np.mean(losses)),
                max_unclipped_gradient_norm=max_gradient,
                shuffled_order_sha256=__import__('hashlib').sha256(torch.cat(orders).numpy().tobytes()).hexdigest())
