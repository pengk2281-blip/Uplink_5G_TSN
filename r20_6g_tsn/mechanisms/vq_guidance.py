"""Separate causal deadline-cost channel, with unchanged history/H environment."""
from fractions import Fraction
from .constraint_state import ConstraintEnvironment
from .reachability_debt import CausalHistory

MAPPING = dict(L0='L0', L1='L1', OLD_Z='L2_Z', G_Z='L2_Z', G_E='L2_E', G_C='L2_C')
GUIDED = ('G_Z', 'G_E', 'G_C')


class GuidanceEnvironment:
    def __init__(self, config, variant, settings):
        if variant not in MAPPING:
            raise ValueError('unregistered guidance arm')
        self.variant = variant
        self.inner = ConstraintEnvironment(config, MAPPING[variant], settings)
        self.base, self.ledger = self.inner.base, self.inner.ledger
        self.history = CausalHistory()
        self.cost_rows, self.cost_steps, self.seen = [], [], set()
        self.initial_cost = Fraction(0)

    def _consume(self, tick):
        settlements = self.ledger.vq.settlements
        start = len(self.cost_rows)
        for index in range(self.history.cursor, len(settlements)):
            row = settlements[index]
            if row['reported_at_tick'] > tick or row['deadline_tick'] > tick:
                raise ValueError('future cost settlement forbidden')
            ids = set(row['packet_ids'])
            if ids & self.seen:
                raise ValueError('deadline cost counted twice')
            flow = row['flow_id']
            weight = (self.history.score(flow, 'ewma') if self.variant == 'G_E' else
                      self.history.score(flow, 'cumulative') if self.variant == 'G_C' else
                      Fraction(row['Z_before']))
            increment = Fraction(row['M'])-Fraction(1,10)*row['N']
            self.cost_rows.append(dict(settlement_index=index, reported_at_tick=row['reported_at_tick'],
                deadline_tick=row['deadline_tick'], flow_id=flow, packet_ids=row['packet_ids'],
                N=row['N'], M=row['M'], weight_before=str(weight), increment=str(increment),
                cost=str(weight*increment)))
            self.seen |= ids
            # The weight is PRE-batch. Updating all batches first leaks this outcome.
            self.history.ingest(settlements[:index+1], tick)
        return sum((Fraction(r['cost']) for r in self.cost_rows[start:]), Fraction(0)), start

    def reset(self, scenario, *, seed=0):
        self.history = CausalHistory()
        self.cost_rows, self.cost_steps, self.seen = [], [], set()
        obs, info = self.inner.reset(scenario, seed=seed)
        self.initial_cost, _ = self._consume(obs.tick)
        return obs, dict(info, initial_constraint_cost=float(self.initial_cost))

    def step(self, action):
        before = self.inner._observation.tick
        obs, reward, done, truncated, info = self.inner.step(action)
        cost, start = self._consume(obs.tick)
        self.cost_steps.append(dict(decision_tick=before, next_tick=obs.tick, action=action,
            base_reward=reward, constraint_cost=str(cost), settlement_start=start,
            settlement_end=len(self.cost_rows), terminated=done))
        return obs, reward, done, truncated, dict(info, constraint_cost=float(cost))

    def report(self):
        result = self.inner.report()
        result.update(guidance_variant=self.variant, guidance_cost_rows=self.cost_rows,
            guidance_cost_steps=self.cost_steps, initial_constraint_cost=str(self.initial_cost),
            constraint_cost_total=str(self.initial_cost+sum((Fraction(s['constraint_cost'])
                for s in self.cost_steps), Fraction(0))),
            guidance_changes_base_reward=False, constraint_cost_discount='1',
            cost_scope='ACK-causal pre-batch weights; actual hidden CQF outcome excluded')
        return result
