"""Frozen-policy diagnostic; true probability stays outside deployable controllers."""
from collections import deque
from dataclasses import asdict, replace
from fractions import Fraction as F
from time import monotonic
from unittest.mock import patch
import hashlib
import numpy as np
import torch
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, plain, read, write, sha, parameter_hash
from ..g8_three_arm_mvp_v2.run import scenario as source_scenario
from ..g8_three_arm_value_v1.core import numerical
from ..g8_relation_table_v1_1.model import Policy, pack
from ..stage8c4h.runtime import LeanReportedSimulator, rule_action, guidance
from ..stage8c4n.structure import safety
from ..stage8c4j.runtime import metrics
from ..stage8c4.common import public_scenario
from ..stage8c4g.exact import ExactOpportunity
from ...model.config import load_model_config
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ...structured_rl.opportunity import JointOpportunity
from ...baselines.base_scheduler import choose

SOURCE = BASE / 'artifacts/g8_three_arm_value_v1_1'
PARENT = BASE / 'artifacts/g8_three_arm_value_delivery_v1'
OUT = BASE / 'artifacts/g8_drift_sensitivity_v1'
PRE = BASE / 'artifacts/g8_drift_sensitivity_preflight_v1'
CONFIG = BASE / 'configs/g8_drift_sensitivity_v1.json'
PROTO = BASE / 'docs/G8_DRIFT_SENSITIVITY_V1_PROTOCOL.md'
METHODS = ('stale', 'oracle', 'adaptive', 'Z_H', 'C42', 'C43', 'C44')


def tapes(config, index):
    base = source_scenario(config, config['phase'], index)
    coordinates = {pid: [int.from_bytes(hashlib.sha256(
        f"G8-MVP-v2|{config['environment_seed']}|{config['phase']}|{index}|{pid}|{a}".encode()
        ).digest()[:8], 'big') for a in (0, 1)] for pid in base['private_TB_outcomes']}
    worlds = {}
    for prob in config['probabilities']:
        p = F(prob)
        threshold = (2**64 * p.numerator) // p.denominator
        outcomes = {pid: [u >= threshold for u in uu] for pid, uu in coordinates.items()}
        worlds[prob] = dict(base, id=f"development/drift_sensitivity_v1/{index}/{prob}",
            private_TB_outcomes=outcomes, classification='development diagnosis only')
    return dict(index=index, private_uniform64=coordinates, worlds=worlds)


class Estimator:
    def __init__(self, config):
        self.c = config['estimator']
        self.window = deque(maxlen=self.c['window'])
        self.cursor = 0

    def observe(self, ctx):
        assert len(ctx.feedback_history) >= self.cursor
        assert all(f.tick <= ctx.tick for f in ctx.feedback_history), 'future ACK'
        new = ctx.feedback_history[self.cursor:]
        self.window.extend(not f.success for f in new)
        self.cursor = len(ctx.feedback_history)
        failures = sum(self.window)
        p = F(self.c['prior_failures'] + failures, self.c['prior_total'] + len(self.window))
        return p, dict(released=self.cursor, window_samples=len(self.window), window_failures=failures,
            numerator=p.numerator, denominator=p.denominator, new_feedback=[asdict(f) for f in new])


def policies():
    result = {}
    for seed in (42, 43, 44):
        policy = Policy(seed, mode='public_table')
        snapshot = torch.load(SOURCE / f'seed{seed}/C/checkpoint100.pt', map_location='cpu', weights_only=True)
        assert snapshot['episode'] == 100 and snapshot['policy_steps'] == 400
        policy.load_state_dict(snapshot['policy'])
        policy.eval()
        result[f'C{seed}'] = policy
    return result


class Scheduler:
    name = 'drift sensitivity frozen controller'
    complexity = 'fixed public H/O rule or frozen BC'

    def __init__(self, observer, nominal, method, config, policy=None, reference_p=None, shadow=False):
        self.observer, self.nominal, self.method = observer, nominal, method
        self.policy, self.reference_p, self.shadow = policy, reference_p, shadow
        assert (reference_p is not None) == (method == 'oracle' or shadow)
        self.estimator = Estimator(config)
        self.logs, self.states = [], []
        self.calls = self.shadow_calls = 0

    def teacher(self, obs, ctx, p):
        model = replace(self.nominal, tb_failure_probability=p)
        O = OptimizedJointOpportunity(model).calculate(obs, ctx)
        self.calls += 1
        return rule_action('B4', obs, O, ctx), O

    def select(self, ctx):
        obs = self.observer.refresh(ctx)
        p_hat, estimate = self.estimator.observe(ctx)
        view = safety(self.nominal, obs, ctx, use_dominance=False)
        if self.method in ('stale', 'oracle', 'adaptive'):
            p_used = self.nominal.tb_failure_probability if self.method == 'stale' else (
                self.reference_p if self.method == 'oracle' else p_hat)
            action, O = self.teacher(obs, ctx, p_used)
            assert O.H == view.H and O.legal_mask == view.h_mask
        elif self.method == 'Z_H':
            p_used = None
            weights = {v.contract.flow_id: v.Z for v in obs.flows}
            cp = {p.packet_id: p for p in ctx.candidates}
            action = min((a for a, ok in zip(view.actions, view.h_mask) if ok), key=lambda a: (
                -weights[cp[a].flow_id] if a != 'idle' else F(0),
                cp[a].deadline_tick if a != 'idle' else 10**30, a))
        else:
            p_used = None
            data, actual = numerical(self.nominal, obs, ctx, 'C')
            assert actual == view
            with torch.no_grad():
                logits = self.policy(pack([data]))[0]
                cp = {p.packet_id: p for p in ctx.candidates}
                winners = [j for j in range(len(view.actions)) if logits[j] == logits.max()]
                index = min(winners, key=lambda j: (
                    cp[view.actions[j]].deadline_tick if view.actions[j] != 'idle' else 10**30,
                    view.actions[j]))
            action = view.actions[index]
        row = dict(tick=ctx.tick, action=action, candidates=len(ctx.candidates), actions=view.actions,
            H=view.H, H_legal=view.h_mask, estimate=estimate,
            model_probability=str(p_used) if p_used is not None else None)
        if self.shadow:
            start = self.calls
            correct, true_O = (action, O) if self.reference_p == p_used else self.teacher(obs, ctx, self.reference_p)
            adaptive, adaptive_O = self.teacher(obs, ctx, p_hat)
            assert true_O.H == adaptive_O.H == O.H
            gg = guidance(obs, true_O)
            row['shadow'] = dict(stale=action, oracle=correct, adaptive=adaptive,
                true_guidance_gap=float(gg[true_O.action_ids.index(correct)] - gg[true_O.action_ids.index(action)]),
                adaptive_true_guidance_gap=float(gg[true_O.action_ids.index(correct)] - gg[true_O.action_ids.index(adaptive)]),
                true_probability=str(self.reference_p), H_equal=True)
            self.shadow_calls += self.calls - start
        self.logs.append(row)
        self.states.append((obs, ctx))
        return choose(ctx, next((p for p in ctx.candidates if p.packet_id == action), None), self.method)


def run_trial(tape, true_p, method, config, policy=None, shadow=False):
    nominal = load_model_config(require_verified_gates=False)
    assert nominal.tb_failure_probability == F(config['nominal_probability'])
    physical = replace(nominal, tb_failure_probability=F(true_p))
    contracts, packets = public_scenario(tape)
    sim = LeanReportedSimulator(physical, contracts, tape['private_TB_outcomes'], horizon=tape['horizon_ticks'])
    # Hide physical p from observer/controller. All other timing/resource fields are identical.
    sim.observer.model = nominal
    sim.scheduler = Scheduler(sim.observer, nominal, method, config, policy,
        F(true_p) if method == 'oracle' or shadow else None, shadow)
    sim.add_trace(packets)
    begin = monotonic()
    if method in ('Z_H', 'C42', 'C43', 'C44'):
        with (patch.object(OptimizedJointOpportunity, 'calculate', side_effect=AssertionError('O-free controller')),
              patch.object(ExactOpportunity, 'calculate', side_effect=AssertionError('O-free controller')),
              patch.object(JointOpportunity, 'calculate', side_effect=AssertionError('O-free controller'))):
            sim.run()
    else:
        sim.run()
    assert len(sim.scheduler.logs) == 128 and sim.transitions.transitions[-1]['terminal']
    assert sim.tail_accounting_tick >= tape['horizon_ticks']
    met = plain(metrics(sim))
    result = dict(scenario_id=tape['id'], method=method, world_probability=str(true_p),
        metrics=met, seconds=monotonic()-begin, decisions=128, full_FLUSH=True,
        exact_O_calls=sim.scheduler.calls, shadow_O_calls=sim.scheduler.shadow_calls,
        actions=sim.scheduler.logs, packet_outcomes=[dict(packet_id=p.packet_id, flow=p.flow_id,
            generation=p.generation_tick, deadline=p.deadline_tick, delivery=p.delivery_tick,
            on_time=p.on_time, delivered=p.delivered, failure_reason=p.failure_reason) for p in sim.packets.values()],
        radio_attempts=[dict(packet_id=p.packet_id, **asdict(a)) for p in sim.packets.values() for a in p.attempts],
        final_released_feedback=[asdict(f) for f in sim._feedback])
    return sim, result
