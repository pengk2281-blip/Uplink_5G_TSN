"""Exact committed-only terminal reductions for the fixed K-J1 predictor.

This mixin changes neither the public action menu nor the forward observation
kernel.  It is specific to ``Kj1PublicModel.branches``: while a due commitment
exists, advance processes that commitment before considering exogenous SR.
Terminal recursion stops once no commitment is due by the fixed end.  Therefore
only the pending grants' UE states, pending order and CQF forecast can affect its
value.  The caller's full population, public history and commitments remain
untouched; the sparse snapshots below are private terminal work objects.

No result with nonzero rewards is algebraically folded.  The delegate retains
the original branch order, probability arithmetic and nested math.fsum order.
Only an all-small, no-due-delivery tail is replaced by its exact zero value.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import OrderedDict
from dataclasses import replace
import math

from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
from r20_6g_tsn.research.standard_nr_kj1_controllers_v1 import Action, PublicSnapshot


def _due(item, end):
    tick, kind, _ = item
    return tick <= end if kind == 'delivery' else tick < end


def sparse_terminal_state(state: PublicSnapshot) -> PublicSnapshot:
    """Project only the fixed predictor's committed-settlement dependency set.

    All pending items (including those beyond end) and their ordering survive.
    The usual generated UE tuples are sorted, permitting a binary membership
    lookup.  A fallback lookup retains the old semantics for an unsorted tuple.
    History, unused UE identities and past commitments affect public actions but
    are not read on the pending-first terminal branch path.
    """
    forecast = state.token[0]
    involved = sorted({dict(payload[0])['ue']
                       for _, kind, payload in forecast.pending
                       if kind == 'grant'})
    cohorts = []
    for ue in involved:
        found = None
        for cohort in state.cohorts:
            at = bisect_left(cohort.ue_ids, ue)
            if at < len(cohort.ue_ids) and cohort.ue_ids[at] == ue:
                found = cohort
                break
        if found is None:
            # Normal public snapshots never need this path.  It avoids making
            # sorted identity tuples an extra semantic assumption of the mixin.
            found = next(cohort for cohort in state.cohorts if ue in cohort.ue_ids)
        cohorts.append(replace(found, ue_ids=(ue,), history_key=()))
    return PublicSnapshot(state.tick, tuple(cohorts), (),
                          (replace(forecast, used=0),))


class TerminalKernelMixin:
    """Put before the frozen public model in an independent successor's MRO.

    ``branches`` must retain K-J1's due-pending-first semantics.  The capacity is
    an implementation memory bound, not an action/horizon or research change.
    A cache eviction can change work performed, never a returned value.
    """

    terminal_kernel_cache_capacity = 1024

    def _terminal_kernel_storage(self):
        if not hasattr(self, '_terminal_kernel_cache'):
            self._terminal_kernel_cache = OrderedDict()
            self._terminal_kernel_counts = {
                'calls': 0, 'zero_shortcuts': 0, 'cache_hits': 0,
                'cache_misses': 0, 'delegate_branch_nodes': 0,
                'evictions': 0, 'maximum_sparse_UEs': 0,
            }
        return self._terminal_kernel_cache, self._terminal_kernel_counts

    def terminal_kernel_statistics(self):
        cache, counters = self._terminal_kernel_storage()
        return dict(counters, cache_entries=len(cache),
                    cache_capacity=self.terminal_kernel_cache_capacity,
                    nonzero_arithmetic_reordered=False,
                    forward_menu_or_kernel_changed=False)

    def terminal_value(self, state, end):
        guard = getattr(self, 'kernel_guard', None)
        if guard is not None:
            guard()
        cache, counters = self._terminal_kernel_storage()
        counters['calls'] += 1
        pending_due = tuple(item for item in state.token[0].pending
                            if _due(item, end))
        if not pending_due:
            return 0.0
        if all(kind == 'grant' and payload[1] == 'small'
               for _, kind, payload in pending_due):
            # No small outcome appends a delivery in the frozen predictor, and
            # terminal evaluation never supplies a new data grant.  Thus every
            # old leaf/reward is exactly zero, even for correlated same-UE work.
            counters['zero_shortcuts'] += 1
            return 0.0

        work = sparse_terminal_state(state)
        counters['maximum_sparse_UEs'] = max(counters['maximum_sparse_UEs'],
                                             len(work.cohorts))
        key = end, work
        if key in cache:
            counters['cache_hits'] += 1
            cache.move_to_end(key)
            return cache[key]
        counters['cache_misses'] += 1
        action = Action('terminal_committed_only', 'advance',
                        payload=(('next_tick', end),))
        counters['delegate_branch_nodes'] += 1
        # Exactly the original recurrence and operation order.  In particular,
        # same-UE pending grants are conditioned sequentially, not independent.
        value = math.fsum(branch.probability * (
            branch.reward + self.terminal_value(branch.next_state, end))
            for branch in self.branches(work, action, end))
        cache[key] = value
        cache.move_to_end(key)
        if len(cache) > self.terminal_kernel_cache_capacity:
            cache.popitem(last=False)
            counters['evictions'] += 1
        return value


def technical_cases():
    """Finite exact-hex comparisons; written for the registered root harness.

    This function is not executed by importing the module.  It generates no
    traffic and makes no business or deployment comparison.
    """
    from r20_6g_tsn.research.standard_nr_kj1_optimized_v1 import OptimizedPublicModel
    from r20_6g_tsn.research.standard_nr_kj1_minimal_preflight_v1 import (
        Grant, MS, EDGES, DECODE)

    class KernelModel(TerminalKernelMixin, OptimizedPublicModel):
        pass

    baseline = M.Kj1PublicModel()
    kernel = KernelModel()
    tau = 401 * MS + EDGES[8]
    end = tau + 61440
    c5 = M.BeliefCohort((5,), birth_support=(400, 401, 402),
                       status='sr', sr_phase=1, last_sr_epoch=401)
    c7 = replace(c5, ue_ids=(7,))
    c9 = replace(c5, ue_ids=(9,))
    irrelevant = M.BeliefCohort((100, 102, 104),
                               history_key=(('audit-only', 7),))

    def grant(ident, ue, symbol, rb=36, width=12):
        return Grant(ident, ue, 401, 1, symbol, rb, width, 1, 0,
                     401, 'middle', 1)

    full5 = grant('terminal-full5', 5, 3)
    full5later = grant('terminal-full5-later', 5, 5)
    full7 = grant('terminal-full7', 7, 3, 24)
    full9 = grant('terminal-full9', 9, 3, 12)
    small5 = grant('terminal-small5', 5, 3, 36, 2)

    def event(g, kind, ready=None):
        return (g.interval[1] + DECODE if ready is None else ready,
                'grant', (tuple(g.__dict__.items()), kind))

    def state(events, cohorts=(c5, c7, c9, irrelevant), load=()):
        return PublicSnapshot(tau, tuple(cohorts),
            (tuple(full5.__dict__.items()),),
            (M._Forecast(used=3, cqf_load=load, pending=tuple(events)),))

    cases = [
        ('small-only-zero', state((event(small5, 'small'),))),
        ('partial-small-skip', state((event(small5, 'small'),),
                                    (replace(c5, status='partial'), irrelevant))),
        ('single-full', state((event(full5, 'full'),))),
        ('same-UE-small-then-full', state((event(small5, 'small'),
                                          event(full5later, 'full')))),
        ('same-UE-two-fulls', state((event(full5, 'full'),
                                    event(full5later, 'full')))),
        ('shared-CQF-competition', state((event(full5, 'full'),
            event(full7, 'full'), event(full9, 'full')), load=((402 * MS, 2),))),
        ('strict-grant-at-end-not-due', state((event(full5, 'full', end),))),
        ('delivery-at-end-is-due', state(((end, 'delivery', (0.375,)),))),
        ('small-with-known-delivery-preserves-arithmetic', state((
            event(small5, 'small'), (end, 'delivery', (0.375,))))),
        ('beyond-end-commitment-retained', state((event(full5, 'full'),
            event(full7, 'full', end + 1), (end + 1, 'delivery', (0.625,))))),
    ]
    rows = []
    for name, current in cases:
        old = baseline.terminal_value(current, end)
        new = kernel.terminal_value(current, end)
        assert old.hex() == new.hex(), (name, old.hex(), new.hex())
        rows.append({'name': name, 'hex_equal': True, 'value_hex': new.hex()})

    reference = state((event(full5, 'full'),))
    changed_history = replace(reference, cohorts=(
        replace(c5, history_key=(('different-audit', 99),)),
        replace(irrelevant, ue_ids=(200, 202), status='complete'),))
    assert sparse_terminal_state(reference) == sparse_terminal_state(changed_history)
    expected = baseline.terminal_value(changed_history, end)
    observed = kernel.terminal_value(changed_history, end)
    assert expected.hex() == observed.hex()
    assert kernel.terminal_kernel_statistics()['cache_hits'] > 0
    return {'case_rows': rows, 'unrelated_population_and_history_projected_only_in_terminal': True,
            'same_UE_correlation_and_shared_CQF_preserved': True,
            'strict_end_boundaries_preserved': True,
            'nonzero_float_recurrence_order_preserved': True,
            'kernel_statistics': kernel.terminal_kernel_statistics(),
            'traffic_draws': 0, 'business_or_deployment_claim': False}
