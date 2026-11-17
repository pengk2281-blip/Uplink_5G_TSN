"""Shared paid small-DG cleanup, using released SR and committed grants only.

This is a scheduling convention, not a standard mandated gNB priority. The
existing full menu, radio ledger, bearer and SR exhaustion boundary remain.
"""
from collections import Counter, defaultdict, deque

from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research.standard_nr_kj1_performance_adapter_v1 import CachedCausalAdapter

OriginalCausalAdapter = A.CausalAdapter
LATEST_ADAPTER = None


class PaidCleanupMixin:
    def __init__(self, **kwargs):
        self._cleanup_SR = defaultdict(deque)
        self._cleanup_new = {}
        self._cleanup_known = set()
        self._cleanup_watermark = {}
        self.cleanup_counts = Counter()
        self.cleanup_audit = deque(maxlen=32)
        super().__init__(**kwargs)

    def _register(self, tick, entries):
        entries = tuple(entries)
        super()._register(tick, entries)
        for grant, mode, _, _ in entries:
            if grant.grant_id in self._cleanup_known:
                continue
            self._cleanup_known.add(grant.grant_id)
            if mode == 'new' and grant.tbs in (5, 32):
                self._cleanup_new[grant.grant_id] = (grant.ue, grant.interval[0])

    def _receive(self, ready, record):
        super()._receive(ready, record)
        if record['kind'] != 'SR':
            return
        ue = record['ue']
        # Conservative receipt watermark: a late pre-TX SR report may lead to
        # one more paid cleanup; it never gets a free cancellation or credit.
        if ready <= self._cleanup_watermark.get(ue, -1):
            self.cleanup_counts['SR_already_covered_by_committed_TX'] += 1
            return
        pending = self._cleanup_SR[ue]
        if not pending or pending[-1] != ready:
            pending.append(ready)
            self.cleanup_counts['released_SR_registered'] += 1

    def _settle_cleanup(self):
        # This retires a PAID ATTEMPT obligation, not actual UE SR state.
        # Assembly can still skip under inherited preparation rules; a later
        # released positive SR reopens the duty. No reception success is used.
        for key, (ue, start) in tuple(self._cleanup_new.items()):
            if start < self.tick:
                self._cleanup_watermark[ue] = max(start, self._cleanup_watermark.get(ue, -1))
                del self._cleanup_new[key]
        for ue, pending in tuple(self._cleanup_SR.items()):
            while pending and pending[0] <= self._cleanup_watermark.get(ue, -1):
                pending.popleft()
                self.cleanup_counts['public_SR_paid_new_attempt_passed'] += 1
            if not pending:
                del self._cleanup_SR[ue]

    def observe(self, *args, **kwargs):
        result = super().observe(*args, **kwargs)
        self._settle_cleanup()
        return result

    def cleanup_action(self, actions):
        covered = {ue for ue, start in self._cleanup_new.values() if start >= self.tick}
        owed = {ue: times[0] for ue, times in self._cleanup_SR.items()
                if times and ue not in covered}
        best = None
        for index, action in enumerate(actions):
            if action.kind != 'small' or len(action.ue_ids) != 1:
                continue
            ue = action.ue_ids[0]
            if ue not in owed:
                continue
            values = dict(action.payload)
            if values.get('mode') != 'new':
                continue
            start, finish = A.span(values['epoch'], values['slot'], values['symbol'])
            rank = (owed[ue], ue, start, finish, index)
            if best is None or rank < best[0]:
                best = rank, action
        return None if best is None else best[1]

    def shared_menu(self, actions=None):
        """Common applied-action contract for rule and any future actor alike."""
        actions = self.menu() if actions is None else actions
        forced = self.cleanup_action(actions)
        return (forced,) if forced is not None else tuple(actions)

    def apply_shared(self, proposal, actions=None):
        actions = self.menu() if actions is None else actions
        if proposal not in actions:
            raise A.CausalScopeExit('cleanup_proposal_not_in_common_physical_menu')
        forced = self.cleanup_action(actions)
        return proposal if forced is None else forced

    def rule_select(self, actions=None, feature_rows=None):
        actions = self.menu() if actions is None else actions
        forced = self.cleanup_action(actions)
        if forced is not None:
            return forced
        return super().rule_select(actions, feature_rows)

    def commit(self, action):
        physical = self.menu()
        forced = self.cleanup_action(physical)
        if action not in self.shared_menu(physical):
            raise A.CausalScopeExit('common_paid_cleanup_contract_bypassed')
        result = super().commit(action)
        if forced is not None:
            self.cleanup_counts['cleanup_small_DG_commits'] += 1
            self.cleanup_counts['cleanup_CCE_reserved'] += 2
            self.cleanup_counts['cleanup_PRB_symbols_reserved'] += 4
            self.cleanup_audit.append(dict(tick=self.tick, ue=action.ue_ids[0],
                                           action_id=action.action_id))
        return result


class PaidCleanupAdapter(PaidCleanupMixin, CachedCausalAdapter):
    def __init__(self, **kwargs):
        global LATEST_ADAPTER
        super().__init__(**kwargs)
        LATEST_ADAPTER = self


class PaidCleanupReference(PaidCleanupMixin, OriginalCausalAdapter):
    pass
