"""Deployable rules on the same public state and industrial grant menu."""
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache

from r20_6g_tsn.research.kj1_industrial_mixed_v1 import CYCLE, SLOT, US, wire_finish


class Rule:
    names = ('oldest', 'last_service', 'newest', 'interval', 'lookahead', 'lookahead_history')

    def __init__(self, name):
        if name not in self.names:
            raise ValueError(name)
        self.name = name
        self.planned_at = None
        self.plan = ()

    def choose(self, state):
        legal = state.legal_actions()
        if not legal:
            return None
        if self.name in ('lookahead', 'lookahead_history'):
            if self.planned_at != state.tick:
                self.plan = two_batch_plan(state, service_ties=self.name == 'lookahead_history')
                self.planned_at = state.tick
            return next((a for a in self.plan if a in legal), None)

        def priority(grant):
            ue = grant.ue
            request = state.pending[ue]
            if self.name == 'interval':
                return request.low_us, request.high_us, request.first_us, ue, grant.slot
            age = -request.first_us if self.name == 'newest' else request.first_us
            service = state.last_rx.get(ue, -1) if self.name == 'last_service' else 0
            return age, service, ue, grant.slot

        return min(legal, key=priority)


def two_batch_plan(state, *, service_ties=False, retry_priority=(), timely_only=()):
    """Match currently known requests to this and the next batch.

    Within a simultaneous arrival FIFO order is UE order. The DP visits UEs in
    that order, so the occupied lane count also gives the exact predicted FIFO
    rank. Each of four slots has at most two lanes. Only the current batch is
    committed; the policy replans when the next public snapshot arrives.
    """
    legal = state.legal_actions()
    ues = sorted(state.pending)
    lanes = state.profile.lanes
    cycle = state.tick // CYCLE
    order = sorted(ues, key=lambda u: (state.pending[u].low_us, state.pending[u].high_us,
                                       state.pending[u].first_us, state.last_rx.get(u, -1) if service_ties else 0, u))
    weights = {ue: 5 ** (len(ues) - 1 - rank) for rank, ue in enumerate(order)}
    probabilities = {}
    for index, ue in enumerate(ues):
        req = state.pending[ue]
        for offset in range(4):
            ready = (cycle + offset // 2 + 1) * CYCLE + offset % 2 * SLOT
            end = ready
            for used in range(lanes):
                end = wire_finish(end, False)
                earliest_timely_birth = (end + US - 1) // US - 20000
                count = max(0, req.high_us - max(req.low_us, earliest_timely_birth) + 1)
                probabilities[index, offset, used] = Fraction(count, req.high_us - req.low_us + 1)

    @lru_cache(maxsize=None)
    def solve(index, used):
        if index == len(ues):
            return (0, 0, 0, 0, 0, 0), ()
        best_score, best_plan = solve(index + 1, used)
        ue = ues[index]
        for offset, occupancy in enumerate(used):
            if occupancy >= lanes:
                continue
            p = probabilities[index, offset, occupancy]
            if ue in timely_only and not p:
                continue
            counts = list(used)
            counts[offset] += 1
            score, plan = solve(index + 1, tuple(counts))
            now = offset < 2
            first = now and ue in retry_priority
            candidate = (score[0] + first, score[1] + (first and offset == 0),
                         score[2] + p, score[3] + (p if now else 0), score[4] + now,
                         score[5] + (4 - offset) * weights[ue])
            if candidate > best_score:
                best_score, best_plan = candidate, ((offset, ue),) + plan
        return best_score, best_plan

    _, assignment = solve(0, (0, 0, 0, 0))
    menu = {(a.ue, a.slot % 2): a for a in legal}
    current = []
    occupied = [0, 0]
    for offset, ue in sorted(assignment):
        if offset < 2:
            action = menu[ue, offset]
            current.append(replace(action, rb=action.rb + occupied[offset] * action.width))
            occupied[offset] += 1
    return tuple(current)
