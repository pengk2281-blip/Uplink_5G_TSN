"""Joint fixed-policy stochastic rollout; no DP/oracle imports or trace handle.

Every row is ONE common policy, not independently maximized flow coordinates.
The only randomness here is exact probability integration of the public model.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from time import perf_counter_ns
from .contracts import load_settings


class OpportunityBudgetError(ValueError):
    pass


@dataclass(frozen=True)
class OpportunityView:
    action_ids: tuple
    legal_mask: tuple
    flow_ids: tuple
    X: tuple
    U: tuple
    delta_X: tuple
    delta_U: tuple
    H: tuple
    time_masks: tuple
    nodes: int
    branches: int
    depth: int
    elapsed_ns: int
    pending_packet_ids: tuple


class JointOpportunity:
    def __init__(self, model, settings=None):
        self.model = model; self.settings = settings or load_settings()

    def calculate(self, observation, context, *, window_override=None):
        begin = perf_counter_ns(); m = self.model; limits = self.settings['opportunity']
        flows = tuple(v.contract.flow_id for v in observation.flows)
        if observation.tick != context.tick:
            raise ValueError('stale observation')
        if len(context.candidates) > limits['max_candidates'] or len(observation.packets) > limits['max_known_active_packets']:
            raise OpportunityBudgetError('candidate/active packet budget exceeded; no silent truncation')
        pending = tuple(p.packet_id for p in observation.packets if p.feedback_pending)
        if context.candidates and any(p.route=='gateway' for p in observation.packets):
            raise ValueError('mixed exogenous CQF contention is outside frozen four-UL forecast scope')
        pp = tuple(p for p in observation.packets if not p.feedback_pending and p.route=='radio')
        maxD = max(context.tick, max((p.deadline for p in pp), default=context.tick))
        calendar_end = max(maxD, context.tick+2*m.calendar_period_ticks)
        fullops = tuple(op for op in m.opportunities(calendar_end) if op.start_tick >= context.tick)
        if window_override is not None:
            fullops = tuple(window_override)  # offline exact-reference window, explicitly recorded
        if len(fullops) > limits['max_H_windows']:
            raise OpportunityBudgetError('H calendar budget exceeded')
        if not fullops or fullops[0].start_tick != context.tick:
            raise ValueError('decision must coincide with a public UL opportunity')
        if context.end_tick!=fullops[0].end_tick or context.budget_bits!=fullops[0].budget_bits:
            raise ValueError('current resource view disagrees with public calendar')
        for a, b in zip(fullops, fullops[1:]):
            d = a.end_tick-a.start_tick
            if (a.end_tick+m.decode_ticks+m.feedback_ticks > b.start_tick or
                d+m.decode_ticks+m.forwarding_ticks+2*m.cqf_cycle_ticks > b.start_tick-a.start_tick):
                raise ValueError('pending-feedback/CQF-contention window needs an explicit extended model')
        depth = min(limits['depth'], len(fullops)); ops = fullops[:depth]
        # Include known deadline accounting beyond the final possible success,
        # without inventing a future arrival or extending the four-UL policy.
        end = max(max(m.optimistic_delivery(op.end_tick) for op in ops),
                  min(maxD, ops[-1].start_tick+m.calendar_period_ticks))
        initial = tuple((p.attempts, p.ready, p.acknowledged, p.predicted_delivery or -1) for p in pp)
        ids = {p.packet_id: j for j, p in enumerate(pp)}
        root = tuple(ids[p.packet_id] for p in context.candidates if p.packet_id in ids)
        if len(root) != len(context.candidates):
            raise ValueError('current candidate cannot have pending unobserved feedback')

        def h(k, state, j):
            p = pp[j]; a, ready, ok, _ = state[j]
            if ok or a >= m.max_attempts:
                return (0, 0)
            def maximum(first):
                result = 0
                for l in range(first, len(fullops)):
                    op = fullops[l]
                    if (op.start_tick < ready or m.pdu_bits(p.payload)>op.budget_bits or
                            m.optimistic_delivery(op.end_tick) > p.deadline):
                        continue
                    count = 1
                    next_ready = op.end_tick+m.decode_ticks+m.feedback_ticks+m.preparation_ticks
                    if a+1 < m.max_attempts and any(q.start_tick >= next_ready and m.pdu_bits(p.payload)<=q.budget_bits and
                        m.optimistic_delivery(q.end_tick) <= p.deadline for q in fullops[l+1:]):
                        count = 2
                    result = max(result, count)
                return result
            return maximum(k), maximum(k+1)

        def tier(k, state, j):
            now, skip = h(k, state, j)
            return 0 if now > 0 and skip == 0 else 1 if now == 2 and skip < 2 else 2

        def legal(k, state):
            op = fullops[k]
            return tuple(j for j, (p, (a, ready, ok, _)) in enumerate(zip(pp, state))
                if not ok and a < m.max_attempts and ready <= op.start_tick and
                m.pdu_bits(p.payload) <= op.budget_bits and m.optimistic_delivery(op.end_tick) <= p.deadline)

        def protected(k, state, choices=None):
            candidates = legal(k, state) if choices is None else choices
            if not candidates:
                return (None,)
            level = min(tier(k, state, j) for j in candidates)
            return tuple(j for j in candidates if tier(k, state, j) == level) if level < 2 else (*candidates, None)

        time_masks = tuple(v.contract.has_time and v.time_opportunity_safe and
                           not any(p.flow_id == v.contract.flow_id and p.feedback_pending for p in observation.packets)
                           for v in observation.flows)

        def terminal(state):
            x = tuple(F(sum(ok and p.flow_id == i for p, (_, _, ok, _) in zip(pp, state))) for i in flows)
            u = []
            for view, safe in zip(observation.flows, time_masks):
                if not safe:
                    u.append(F(0)); continue
                first = view.first_missed_deadline; cursor = context.tick; total = 0; events = []
                for p, (_, _, ok, delivery) in zip(pp, state):
                    if p.flow_id != view.contract.flow_id:
                        continue
                    if ok and context.tick <= delivery <= end:
                        events.append((delivery, 0, 'restore'))
                    if context.tick <= p.deadline <= end and not ok:
                        events.append((p.deadline, 1, 'miss'))
                for t, _, kind in sorted(events):
                    if first is not None:
                        total += max(0, t-max(cursor, first+view.contract.survival_ticks+1))
                    cursor = t
                    if kind == 'restore': first = None
                    elif first is None: first = t
                if first is not None:
                    total += max(0, end-max(cursor, first+view.contract.survival_ticks+1))
                u.append(F(total))
            return x, tuple(u)

        nodes = 0; branches = 0
        @lru_cache(None)
        def follow(k, state):
            nonlocal nodes
            nodes += 1
            if nodes > limits['max_nodes']:
                raise OpportunityBudgetError('rollout node budget exceeded')
            if k == depth: return terminal(state)
            choices = [j for j in protected(k, state) if j is not None]
            action = min(choices, key=lambda j: (pp[j].deadline, pp[j].packet_id)) if choices else None
            return forced(k, state, action)

        @lru_cache(None)
        def forced(k, state, action):
            nonlocal branches
            if action is None: return follow(k+1, state)
            branches += 2
            op = fullops[k]; a, _, _, _ = state[action]
            ready = op.end_tick+m.decode_ticks+m.feedback_ticks+m.preparation_ticks
            good, bad = list(state), list(state)
            good[action] = (a+1, ready, True, m.optimistic_delivery(op.end_tick))
            bad[action] = (a+1, ready, False, -1)
            gx, gu = follow(k+1, tuple(good)); bx, bu = follow(k+1, tuple(bad))
            prob = m.tb_failure_probability
            return (tuple((1-prob)*a+prob*b for a, b in zip(gx, bx)),
                    tuple((1-prob)*a+prob*b for a, b in zip(gu, bu)))

        if len(set(root))!=len(root) or any(j not in legal(0,initial) for j in root):
            raise ValueError('current candidates violate public physical/capacity/readiness/deadline constraints')
        options = (*root, None); allowed = protected(0, initial, root)
        rows = [forced(0, initial, a) for a in options]
        X, U = tuple(r[0] for r in rows), tuple(r[1] for r in rows)
        dx = tuple(tuple(a-b for a, b in zip(row, X[-1])) for row in X)
        du = tuple(tuple(a-b for a, b in zip(row, U[-1])) for row in U)
        return OpportunityView(tuple(pp[j].packet_id if j is not None else 'idle' for j in options),
            tuple(a in allowed for a in options), flows, X, U, dx, du,
            tuple(h(0, initial, j) for j in root)+((0, 0),), time_masks, nodes, branches,
            depth, perf_counter_ns()-begin, pending)
