"""Untrained causal policy prototype; no oracle, packet mutation or RL changes."""
from collections import defaultdict, deque
from fractions import Fraction


def future_windows(config, start, deadline):
    """Public repeating calendar, integer ticks. No events or random outcomes."""
    for cycle in range(start // config.calendar_period_ticks,
                       deadline // config.calendar_period_ticks + 1):
        origin = cycle * config.calendar_period_ticks
        for w in config.windows:
            a, b = origin + w.start_tick, origin + w.end_tick
            if start <= a <= deadline:
                yield a, b, w.budget_bits


def reachability(candidate, context, config):
    if candidate.ready_tick > context.tick or candidate.attempt_count >= config.max_attempts:
        raise ValueError('candidate is not currently ready for a legal attempt')
    if candidate.pdu_bits > context.budget_bits:
        raise ValueError('candidate exceeds current resource capacity')
    completion = config.optimistic_delivery(context.end_tick)
    if completion > candidate.deadline_tick:
        raise ValueError('candidate cannot meet its deadline even on success')
    # Skipping an opportunity is NOT a new transmission: no extra preparation.
    later = [(a, b, config.optimistic_delivery(b))
             for a, b, bits in future_windows(config, context.tick + 1, candidate.deadline_tick)
             if a >= candidate.ready_tick and bits >= candidate.pdu_bits
             and config.optimistic_delivery(b) <= candidate.deadline_tick]
    return {'last_feasible': not later, 'remaining_deadline_ticks': candidate.deadline_tick-context.tick,
            'current_success_delivery_tick': completion,
            'earliest_later_start_tick': later[0][0] if later else None,
            'later_individually_feasible_count': len(later)}


class CausalHistory:
    """All controls consume exactly the same past proxy labels as Z.

    EWMA simultaneous batches use their mean, with effective decay (1-alpha)^N.
    Recent-K batches use packet-ID order, an explicit deterministic convention.
    """
    def __init__(self, k=8, alpha=Fraction(1, 4)):
        if type(k) is not int or k < 1 or not 0 < alpha <= 1:
            raise ValueError('invalid historical statistic configuration')
        self.k, self.alpha, self.cursor = k, Fraction(alpha), 0
        self.recent = defaultdict(lambda: deque(maxlen=k))
        self.count = defaultdict(int)
        self.misses = defaultdict(int)
        self.ewma = defaultdict(Fraction)

    def ingest(self, settlements, tick):
        for row in settlements[self.cursor:]:
            if row['reported_at_tick'] > tick or row['deadline_tick'] > tick:
                raise ValueError('unsettled future history is forbidden')
            flow, n, m = row['flow_id'], row['N'], row['M']
            ids, lost = sorted(row['packet_ids']), set(row['proxy_miss_ids'])
            if n != len(ids) or m != len(lost) or not lost <= set(ids):
                raise ValueError('inconsistent historical proxy denominator')
            self.recent[flow].extend(int(pid in lost) for pid in ids)
            self.count[flow] += n
            self.misses[flow] += m
            self.ewma[flow] += (1-(1-self.alpha)**n)*(Fraction(m, n)-self.ewma[flow])
        self.cursor = len(settlements)

    def score(self, flow, kind):
        if kind == 'recent':
            values = self.recent[flow]
            return Fraction(sum(values), len(values)) if values else Fraction(0)
        if kind == 'ewma':
            return self.ewma[flow]
        if kind == 'cumulative':
            return Fraction(self.misses[flow], self.count[flow]) if self.count[flow] else Fraction(0)
        raise ValueError('unknown historical statistic')


RULES = ('EDF', 'P1_reachability', 'P2_debt', 'P3_reachability_debt',
         'H_recent_guard', 'H_ewma_guard', 'H_cumulative_guard')


def select(context, config, rule, debts, history):
    """Return original candidate action index; caller executes frozen G4 physics."""
    if rule not in RULES:
        raise ValueError('unregistered prototype rule')
    costs, details = [], []
    for i, p in enumerate(context.candidates):
        feasible = reachability(p, context, config)
        score = Fraction(0)
        if rule in ('P2_debt', 'P3_reachability_debt'):
            score = Fraction(debts.get(p.flow_id, 0))
        elif rule.startswith('H_'):
            score = history.score(p.flow_id, rule.split('_')[1])
        guarded = rule not in ('EDF', 'P2_debt')
        cost = ((int(not feasible['last_feasible']),) if guarded else ())
        cost += (-score, p.deadline_tick, p.packet_id)
        costs.append((cost, i+1))
        details.append({'packet_id': p.packet_id, 'flow_id': p.flow_id,
                        'causal_history_score': str(score), 'cost': tuple(map(str, cost)), **feasible})
    action = min(costs)[1] if costs else 0
    return action, {'tick': context.tick, 'rule': rule, 'action': action, 'candidates': details}
