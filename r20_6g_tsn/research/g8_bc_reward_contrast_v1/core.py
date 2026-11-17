from pathlib import Path
from fractions import Fraction as F
import numpy as np
import torch
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha, pack, parameter_hash, Learner as BaseLearner
from rl_training.stage8c4n_learning import labels
from rl_training.stage8c4_runtime import gae

OUT = BASE / 'artifacts/g8_bc_reward_contrast_v1'
PRE = BASE / 'artifacts/g8_bc_reward_contrast_preflight_v1'
CONFIG = BASE / 'configs/g8_bc_reward_contrast_v1.json'
PROTO = BASE / 'docs/G8_BC_REWARD_CONTRAST_V1_PROTOCOL.md'
BC = BASE / 'artifacts/g8_three_arm_mvp_v2/C/checkpoint100.pt'


def aligned_signal(sim, gamma, horizon):
    assert sim.tail_accounting_tick == horizon, 'fixed horizon is required for the potential definition'
    contracts = sim.observer.contracts
    state = {fid: dict(N=0, M=F(0), U=F(0)) for fid in contracts}
    def consume(cost):
        fid = cost['flow_id']
        c, v = contracts[fid], state[fid]
        dn = len(cost['packet_ids'])
        dm = F(cost['average_channel']) + c.epsilon * dn
        assert dm.denominator == 1 and 0 <= dm <= dn
        v['N'] += dn
        v['M'] += dm
        if c.has_time:
            start, end = cost['measurement_interval']
            du = F(cost['time_channel']) + c.eta * (end - start)
            assert du.denominator == 1 and 0 <= du <= end - start
            v['U'] += du
    def potential():
        avg = sum((max(F(0), v['M'] / v['N'] - contracts[fid].epsilon) if v['N'] else F(0)
                   for fid, v in state.items()), F(0)) / len(state)
        time = [max(F(0), v['U'] / horizon - contracts[fid].eta)
                for fid, v in state.items() if contracts[fid].has_time]
        return -float(avg + sum(time, F(0)) / len(time))
    for cost in sim.transitions.prelude:
        consume(cost)
    initial = previous = potential()
    pots, signals = [previous], []
    for step in sim.transitions.transitions:
        assert all(step['action_tick'] <= c['release_tick'] <= step['end_tick'] for c in step['vector_costs'])
        for cost in step['vector_costs']:
            consume(cost)
        current = potential()
        signals.append(gamma * current - previous)
        pots.append(current)
        previous = current
    for fid, v in state.items():
        actual = sim.observer._flows[fid]
        assert v['N'] == actual['N'] and v['M'] == actual['M'] and v['U'] == actual['U']
    signal = np.asarray(signals)
    actual_discounted = float((gamma ** np.arange(len(signal))) @ signal)
    expected_discounted = gamma ** len(signal) * previous - initial
    assert abs(actual_discounted - expected_discounted) <= 1e-12
    return torch.tensor(signal, dtype=torch.float64), dict(potentials=pots,
        initial_potential=initial, terminal_business_J=-previous,
        discounted_return=actual_discounted, exact_telescoping_target=expected_discounted,
        telescoping_error=abs(actual_discounted - expected_discounted))


class Learner(BaseLearner):
    def __init__(self, mode, config):
        super().__init__('B', config)
        self.reward_mode = mode
        checkpoint = torch.load(BC, map_location='cpu', weights_only=True)
        self.policy.load_state_dict(checkpoint['policy'])
        assert not self.opt.state and not self.vopt.state
        self.source_hash = sha(BC)

    def update(self, records, sim):
        if self.reward_mode == 'original':
            reward, z, y, time = labels(sim, records)
            signal = reward - z.mean(1) - y[:, time].mean(1)
            extra = dict(original_discounted_return=float((self.config['gamma'] ** np.arange(len(signal))) @ signal.numpy()))
            result = super().update(records, sim)
            return dict(**result, reward_mode=self.reward_mode, signal_diagnostics=extra)
        c = self.config
        signal, extra = aligned_signal(sim, c['gamma'], c['accounting_horizon_ticks'])
        data = pack([r['table'] for r in records])
        with torch.no_grad():
            advantage, targets = gae(signal, self.value(data), c['gamma'], c['gae_lambda'])
        advantage = (advantage - advantage.mean()) / max(float(advantage.std(unbiased=False)), 1e-8)
        action = torch.tensor([r['action_index'] for r in records])
        oldlogp = torch.tensor([r['logp'] for r in records], dtype=torch.float64)
        before = parameter_hash(self.policy)
        losses, max_gradient = [], 0.
        for _ in range(c['epochs']):
            order = torch.randperm(len(records), generator=self.rng)
            for first in range(0, len(records), c['minibatch']):
                idx = order[first:first + c['minibatch']]
                batch = {k: v[idx] for k, v in data.items()}
                dist = torch.distributions.Categorical(logits=self.policy(batch))
                ratio = (dist.log_prob(action[idx]) - oldlogp[idx]).exp()
                loss = -torch.minimum(ratio * advantage[idx],
                    ratio.clamp(1 - c['clip'], 1 + c['clip']) * advantage[idx]).mean() - c['entropy'] * dist.entropy().mean()
                value_loss = c['value_coef'] * (self.value(batch) - targets[idx]).square().mean()
                assert torch.isfinite(loss) and torch.isfinite(value_loss)
                self.opt.zero_grad()
                loss.backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in self.policy.parameters())
                gn = float(torch.nn.utils.clip_grad_norm_(self.policy.parameters(), c['max_grad_norm']))
                max_gradient = max(max_gradient, gn)
                self.opt.step()
                self.policy_steps += 1
                self.vopt.zero_grad()
                value_loss.backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in self.value.parameters())
                torch.nn.utils.clip_grad_norm_(self.value.parameters(), c['max_grad_norm'])
                self.vopt.step()
                self.value_steps += 1
                losses.append(float(loss.detach()))
        after = parameter_hash(self.policy)
        assert before != after
        return dict(before=before, after=after, mean_loss=float(np.mean(losses)),
            max_unclipped_gradient_norm=max_gradient, policy_steps=self.policy_steps,
            value_steps=self.value_steps, teacher_exposures=0, reward_used=True, teacher_used=False,
            reward_mode=self.reward_mode, signal_diagnostics=extra)

    def save(self, path, episode):
        assert not Path(path).exists()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(schema='G8-BC-reward-contrast-v1', reward_mode=self.reward_mode,
            episode=episode, config=self.config, BC_source=self.source_hash,
            policy=self.policy.state_dict(), value=self.value.state_dict(),
            optimizer=self.opt.state_dict(), value_optimizer=self.vopt.state_dict(),
            rng=self.rng.get_state(), action_rng=self.action_rng.get_state(),
            policy_steps=self.policy_steps, value_steps=self.value_steps), path)
