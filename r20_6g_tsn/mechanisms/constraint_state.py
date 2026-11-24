"""Final matched history controls over the frozen event environment.

No shadow feature, outcome peek, fairness reward or copied event physics.
"""
from dataclasses import replace
from fractions import Fraction
from .vq_environment import VQEnvironment
from .reachability_debt import CausalHistory
from .retry_reserve import reserve_profile

VARIANTS = ('L0', 'L1', 'L2_Z', 'L2_E', 'L2_C')


class ConstraintEnvironment:
    def __init__(self, config, variant, settings):
        if variant not in VARIANTS:
            raise ValueError('unregistered final history control')
        self.config, self.variant = config, variant
        # A uses the established ACK-causal label ledger without shaping reward.
        self.ledger = VQEnvironment(config, 'A', settings)
        self.base = self.ledger.base
        self.history = CausalHistory()
        self.records = []
        self.invalid_actions = []

    def _observe(self, original):
        self.history.ingest(self.ledger.vq.settlements, original.tick)
        ctx = self.base._context
        rows, extra, mask = [], [], list(original.action_mask)
        for index, p in enumerate(ctx.candidates if ctx else ()):
            r = reserve_profile(p, ctx, self.config)
            tier = 0 if r['last_nominal_success'] else 1 if r['last_retry_preserving_start'] else 2
            debt = self.ledger.vq.debts.get(p.flow_id, Fraction(0))
            score = (debt/(1+debt) if self.variant == 'L2_Z' else
                     self.history.score(p.flow_id, 'ewma') if self.variant == 'L2_E' else
                     self.history.score(p.flow_id, 'cumulative') if self.variant == 'L2_C' else Fraction(0))
            extra.append(float(score))
            rows.append(dict(packet_id=p.packet_id, flow_id=p.flow_id, action=index+1,
                             tier=tier, history_feature=str(score), raw_Z=str(debt), **r))
        extra += [0.0]*(4-len(extra))
        if rows and self.variant != 'L0':
            best = min(row['tier'] for row in rows)
            mask[0] = best == 2
            for row in rows:
                mask[row['action']] &= row['tier'] == best
        observation = replace(original, features=original.features+tuple(extra), action_mask=tuple(mask))
        if not any(mask) or len(observation.features) != 35:
            raise ValueError('invalid matched observation/mask')
        self.records.append(dict(tick=original.tick, candidate_ids=list(original.candidate_ids),
            original_features=list(original.features), original_mask=list(original.action_mask),
            features=list(observation.features), mask=mask, candidates=rows))
        self._observation = observation
        return observation

    def reset(self, scenario, *, seed=0):
        obs, info = self.ledger.reset(scenario, seed=seed)
        self.history = CausalHistory(); self.records = []; self.invalid_actions = []
        return self._observe(obs), info

    def step(self, action):
        if type(action) is not int or not 0 <= action < 5 or not self._observation.action_mask[action]:
            self.invalid_actions.append(dict(tick=self._observation.tick, raw_action=repr(action)))
            raise ValueError('final-control action rejected atomically; no repair')
        obs, reward, done, truncated, info = self.ledger.step(action)
        return self._observe(obs), reward, done, truncated, info

    def report(self):
        result = self.ledger.report()
        result.update(final_variant=self.variant, constraint_observations=self.records,
            invalid_constraint_actions=self.invalid_actions, shadow_in_actor_or_reward=False,
            history_label_scope='ACK-causal deadline proxy; actual hidden delivery excluded',
            actual_reward_unchanged=True)
        return result
