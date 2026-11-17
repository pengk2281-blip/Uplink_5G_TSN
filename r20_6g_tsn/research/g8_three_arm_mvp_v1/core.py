from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from time import monotonic
import hashlib
import json
import numpy as np
import torch
from ..g8_relation_table_v1_1.model import Policy, Value, pack
from ..g8_relation_table_v1.encoder import encode
from ..stage8c4n.structure import safety
from ..stage8c4n.runtime import teacher_label
from ..stage8c4h.runtime import LeanReportedSimulator
from ..stage8c4j.runtime import metrics
from ..stage8c4.common import public_scenario
from ...model.config import load_model_config
from ...structured_rl.contracts import make_contract
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ...baselines.base_scheduler import choose
from rl_training.stage8c4n_learning import labels
from rl_training.stage8c4_runtime import gae

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE.parent
OUT = BASE / 'artifacts/g8_three_arm_mvp_v1'
PRE = BASE / 'artifacts/g8_three_arm_mvp_preflight_v1'
CONFIG = BASE / 'configs/g8_three_arm_mvp_v1.json'
PROTO = BASE / 'docs/G8_THREE_ARM_MVP_V1_PROTOCOL.md'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, Fraction):
        return float(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(plain(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def parameter_hash(module):
    h = hashlib.sha256()
    for name, p in module.state_dict().items():
        h.update(name.encode())
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def scenario(config, phase, episode):
    model = load_model_config(require_verified_gates=False)
    horizon = config['calendar_cycles'] * model.calendar_period_ticks
    contracts = [dict(flow_id=f, contract=k) for f, k in
                 (('A0', 'A'), ('A1', 'A'), ('B0', 'B'), ('B1', 'B'))]
    packets, noise = [], {}
    for entry in contracts:
        fid, kind = entry['flow_id'], entry['contract']
        contract = make_contract(fid, kind)
        for index, base in enumerate(range(0, horizon, contract.period)):
            releases = [(base - 312 if kind == 'A' and index else base, 'main')]
            if kind == 'A' and fid == 'A' + str(index % 2):
                releases.append((base + 7688, 'peer'))
            for generation, role in releases:
                pid = f'G8-MVP-v1/{fid}/{index}/{role}'
                packets.append(dict(packet_id=pid, generation_tick=generation,
                                    deadline_duration_ticks=contract.deadline,
                                    payload_bytes=contract.payload, flow_id=fid, ue_id=fid))
                noise[pid] = [int.from_bytes(hashlib.sha256(
                    f"G8-MVP-v1|{config['environment_seed']}|{phase}|{episode}|{pid}|{a}".encode()
                ).digest()[:8], 'big') >= 2**64 // 10 for a in (0, 1)]
    return dict(id=f'development/alternating_peer_burst/{phase}/{episode}',
                contracts=contracts, packets=packets, private_TB_outcomes=noise,
                horizon_ticks=horizon, classification='development only; not calibration/confirmation')


def numerical(model, obs, ctx, arm):
    # No debt-dependent dominance. The student can select any physically offered
    # candidate or idle; H is a shared input rather than a hard scheduling rule.
    view = safety(model, obs, ctx, use_dominance=False)
    data = encode(model, obs, ctx, view)
    data['mask'][:] = False
    data['mask'][:len(view.actions)] = True
    if arm == 'A':
        data['x'][:, 18:] = 0.
        for key in ('packet_base', 'flow_base'):
            data[key][:] = 0.
        data['packet_present'][:] = True
        data['flow_present'][:] = True
        for key in ('packet_flow', 'candidate_packet', 'candidate_flow'):
            data[key][:] = -1
    return data, view


class Learner:
    def __init__(self, arm, config):
        self.arm, self.config = arm, config
        mode = 'original_information' if arm == 'A' else 'public_table'
        self.policy = Policy(config['seed'], mode=mode)
        self.value = Value(config['seed'], mode=mode) if arm != 'C' else None
        self.opt = torch.optim.Adam(self.policy.parameters(), lr=config['learning_rate'], eps=config['adam_eps'])
        self.vopt = (torch.optim.Adam(self.value.parameters(), lr=config['learning_rate'], eps=config['adam_eps'])
                     if self.value is not None else None)
        self.rng = torch.Generator().manual_seed(config['seed'] + 840400)
        self.action_rng = torch.Generator().manual_seed(config['seed'] + 840401)
        self.policy_steps = self.value_steps = self.teacher_exposures = 0

    def update(self, records=None, sim=None, demos=None, selected=None):
        c = self.config
        if self.arm == 'C':
            data = {k: v[selected] for k, v in demos['data'].items()}
            targets = demos['target'][selected]
        else:
            data = pack([r['table'] for r in records])
            reward, z, y, time = labels(sim, records)
            signal = reward - z.mean(1)
            if time.any():
                signal -= y[:, time].mean(1)
            with torch.no_grad():
                advantage, target_value = gae(signal, self.value(data), c['gamma'], c['gae_lambda'])
            advantage = (advantage - advantage.mean()) / max(float(advantage.std(unbiased=False)), 1e-8)
            actions = torch.tensor([r['action_index'] for r in records])
            oldlogp = torch.tensor([r['logp'] for r in records], dtype=torch.float64)
        n = len(data['x'])
        before = parameter_hash(self.policy)
        logs, max_gradient = [], 0.
        for _ in range(c['epochs']):
            order = torch.randperm(n, generator=self.rng)
            for first in range(0, n, c['minibatch']):
                idx = order[first:first + c['minibatch']]
                batch = {k: v[idx] for k, v in data.items()}
                logits = self.policy(batch)
                if self.arm == 'C':
                    loss = torch.nn.functional.cross_entropy(logits, targets[idx])
                    value_loss = None
                    self.teacher_exposures += len(idx)
                else:
                    distribution = torch.distributions.Categorical(logits=logits)
                    ratio = (distribution.log_prob(actions[idx]) - oldlogp[idx]).exp()
                    loss = -torch.minimum(ratio * advantage[idx],
                        ratio.clamp(1 - c['clip'], 1 + c['clip']) * advantage[idx]).mean()
                    loss -= c['entropy'] * distribution.entropy().mean()
                    value_loss = c['value_coef'] * (self.value(batch) - target_value[idx]).square().mean()
                assert torch.isfinite(loss)
                self.opt.zero_grad()
                loss.backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in self.policy.parameters())
                gn = float(torch.nn.utils.clip_grad_norm_(self.policy.parameters(), c['max_grad_norm']))
                max_gradient = max(max_gradient, gn)
                self.opt.step()
                self.policy_steps += 1
                if value_loss is not None:
                    assert torch.isfinite(value_loss)
                    self.vopt.zero_grad()
                    value_loss.backward()
                    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in self.value.parameters())
                    torch.nn.utils.clip_grad_norm_(self.value.parameters(), c['max_grad_norm'])
                    self.vopt.step()
                    self.value_steps += 1
                logs.append(float(loss.detach()))
        after = parameter_hash(self.policy)
        assert before != after, 'ordinary training performed no policy update'
        return dict(before=before, after=after, mean_loss=float(np.mean(logs)),
                    max_unclipped_gradient_norm=max_gradient, policy_steps=self.policy_steps,
                    value_steps=self.value_steps, teacher_exposures=self.teacher_exposures,
                    reward_used=self.arm != 'C', teacher_used=self.arm == 'C')

    def save(self, path, episode):
        assert not Path(path).exists()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(schema='G8-three-arm-development-MVP-v1', arm=self.arm, episode=episode,
                        config=self.config, policy=self.policy.state_dict(),
                        value=self.value.state_dict() if self.value else None,
                        optimizer=self.opt.state_dict(),
                        value_optimizer=self.vopt.state_dict() if self.vopt else None,
                        rng=self.rng.get_state(), action_rng=self.action_rng.get_state(),
                        policy_steps=self.policy_steps, value_steps=self.value_steps,
                        teacher_exposures=self.teacher_exposures), path)


class Scheduler:
    name = 'Three-arm development ordinary learner'
    complexity = 'public features and fixed-size network; no safe-update solver'

    def __init__(self, observer, model, learner=None, teacher=False, greedy=False):
        self.observer, self.model, self.learner = observer, model, learner
        self.teacher, self.greedy = teacher, greedy
        self.records = []
        self.exact_calls = 0
        self.calculator = OptimizedJointOpportunity(model) if teacher else None

    def select(self, ctx):
        obs = self.observer.refresh(ctx)
        table, view = numerical(self.model, obs, ctx, 'B' if self.teacher else self.learner.arm)
        target = None
        if self.teacher:
            target, _, _, _, _ = teacher_label(self.model, obs, ctx, view, self.calculator)
            self.exact_calls += 1
            action_index, logp = target, 0.
        else:
            with torch.no_grad():
                logits = self.learner.policy(pack([table]))[0]
                probability = logits.softmax(-1)
                if self.greedy:
                    cp = {p.packet_id: p for p in ctx.candidates}
                    winners = [j for j in range(len(view.actions)) if logits[j] == logits.max()]
                    action_index = min(winners, key=lambda j: (cp[view.actions[j]].deadline_tick
                        if view.actions[j] != 'idle' else 10**30, view.actions[j]))
                else:
                    action_index = int(torch.multinomial(probability, 1, generator=self.learner.action_rng))
                logp = float(torch.distributions.Categorical(logits=logits).log_prob(torch.tensor(action_index)))
        assert table['mask'][action_index]
        self.records.append(dict(obs=obs, ctx=ctx, view=view, table=table,
                                 action_index=action_index, logp=logp, target=target))
        return choose(ctx, next((p for p in ctx.candidates if p.packet_id == view.actions[action_index]), None), self.name)


def run(s, learner=None, teacher=False, greedy=False):
    model = load_model_config(require_verified_gates=False)
    contracts, packets = public_scenario(s)
    sim = LeanReportedSimulator(model, contracts, s['private_TB_outcomes'], horizon=s['horizon_ticks'])
    sim.scheduler = Scheduler(sim.observer, model, learner, teacher, greedy)
    sim.add_trace(packets)
    begin = monotonic()
    if teacher:
        sim.run()
    else:
        from unittest.mock import patch
        from ..stage8c4g.exact import ExactOpportunity
        from ...structured_rl.opportunity import JointOpportunity
        # Reject accidental teacher information or O calls during student execution.
        with (patch.object(OptimizedJointOpportunity, 'calculate', side_effect=AssertionError('student O access')),
              patch.object(ExactOpportunity, 'calculate', side_effect=AssertionError('student O access')),
              patch.object(JointOpportunity, 'calculate', side_effect=AssertionError('student O access'))):
            sim.run()
    records = sim.scheduler.records
    assert sim.transitions.transitions[-1]['terminal']
    assert sim.tail_accounting_tick >= s['horizon_ticks']
    result = plain(metrics(sim))
    assert result['generated'] == len(packets)
    assert len(records) == 2 * (s['horizon_ticks'] // model.calendar_period_ticks)
    delivered = [p for p in sim.packets.values() if p.delivered]
    late = [p for p in delivered if not p.on_time]
    result.update(mean_delivered_delay_ms=float(np.mean([(p.delivery_tick - p.generation_tick) /
                    model.ticks_per_ms for p in delivered])) if delivered else None,
                  mean_late_lateness_ms=float(np.mean([(p.delivery_tick - p.deadline_tick) /
                    model.ticks_per_ms for p in late])) if late else None,
                  delay_denominator='delivered only; failures reported separately, no all-packet mean delay claimed')
    trace = dict(scenario_id=s['id'], metrics=result, seconds=monotonic() - begin,
                 decisions=len(records), exact_O_calls=sim.scheduler.exact_calls, full_FLUSH=True,
                 multiple_physical_decisions=sum(len(r['view'].actions) > 1 for r in records),
                 cross_flow_competition=sum(len(set(p.flow_id for p in r['ctx'].candidates)) > 1 for r in records),
                 nonzero_Z_decisions=sum(any(v.Z > 0 for v in r['obs'].flows) for r in records),
                 nonzero_Y_decisions=sum(any(v.Y is not None and v.Y > 0 for v in r['obs'].flows) for r in records),
                 actions=[dict(tick=r['ctx'].tick, action=r['view'].actions[r['action_index']],
                               action_index=r['action_index'], logp=r['logp']) for r in records],
                 packet_outcomes=[dict(packet_id=p.packet_id, flow=p.flow_id, generation=p.generation_tick,
                     deadline=p.deadline_tick, delivery=p.delivery_tick, on_time=p.on_time,
                     delivered=p.delivered, failure_reason=p.failure_reason) for p in sim.packets.values()])
    return sim, records, trace


def mean_metrics(rows):
    keys = ('on_time_ratio', 'average_excess', 'worst_flow_miss', 'time_excess', 'satisfied_ratio')
    return {k: float(np.mean([r['metrics'][k] for r in rows])) for k in keys}
