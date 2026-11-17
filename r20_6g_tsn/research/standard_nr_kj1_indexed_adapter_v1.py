"""Exact indexed evaluation of the frozen fine-DG menu and reference rule.

The menu is still completely enumerable. Indexing changes its representation,
not permissions; identical feature dependencies share one binary64 evaluation.
"""
from collections import Counter
from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research.standard_nr_kj1_fine_dg_v1 import FineAdapter


class IndexedMenu:
    def __init__(self, owner):
        self.owner = owner
        self.occasion = A._occasion(owner.tick)
        self.rows = ()
        self.cohorts = ()
        self.by_owner = {}
        if self.occasion and owner.used < 8 and owner.tick < owner.charged_end_tick:
            epoch, name, _ = self.occasion
            self.rows = tuple(row for row in owner._rows(epoch, name, owner.tick+2*A.MS)
                if not any(max(g.interval[0], row[6]) < min(g.interval[1], row[7])
                           and max(g.rb, row[3]) < min(g.rb+g.width, row[3]+row[4])
                           for g in owner._active))
            self.cohorts = tuple(c for c in owner.classes()
                if owner._states.get(c.ue_ids[0]) is None
                or owner._states[c.ue_ids[0]].status != 'complete')
            self.by_owner = {c.ue_ids[0]: c for c in self.cohorts}
        self.advance = A.Action(f'advance:{owner.tick}:{owner.used}', 'advance',
                               payload=(('next_tick', owner._next_control()),))

    def for_cohort(self, cohort):
        if not self.occasion:
            return ()
        epoch, name, _ = self.occasion
        return tuple(action for _, action in self.owner._inc_build_cohort(
            cohort, self.rows, epoch, name))

    def for_ue(self, ue):
        if ue in self.owner._states:
            representative = ue
        else:
            members = self.owner._member_tuples[self.owner._geometry[ue]]
            if not members or members[0] != ue:
                return ()
            representative = members[0]
        cohort = self.by_owner.get(representative)
        return () if cohort is None else self.for_cohort(cohort)

    def __iter__(self):
        for cohort in self.cohorts:
            self.owner._check()
            yield from self.for_cohort(cohort)
        yield self.advance

    def __contains__(self, action):
        if action == self.advance:
            return True
        if len(action.ue_ids) != 1 or action.ue_ids[0] not in self.owner._geometry:
            return False
        return action in self.for_ue(action.ue_ids[0])

    def __len__(self):
        # Explicit full enumeration remains available and is charged to its
        # caller. The indexed reference path never asks for a full length.
        return sum(1 for _ in self)


class IndexedFineAdapter(FineAdapter):
    def __init__(self, **kwargs):
        self.index_counts = Counter()
        self._clear_exact()
        super().__init__(**kwargs)

    def _clear_exact(self):
        self._exact_features = {}
        self._exact_ue = {}

    def observe(self, *args, **kwargs):
        result = super().observe(*args, **kwargs)
        self._clear_exact()
        return result

    def menu(self):
        if self._cached_menu is None:
            self._cached_menu = IndexedMenu(self)
            self.index_counts['views_built'] += 1
        return self._cached_menu

    def _cohort(self, ue):
        if ue in self._states:
            return A.PublicClass((ue,), *self._geometry[ue])
        return A.PublicClass(self._member_tuples[self._geometry[ue]], *self._geometry[ue])

    def _ue_dependencies(self, ue, cohort):
        if ue not in self._exact_ue:
            state = self._states.get(ue)
            status = state.status if state else 'unknown'
            lo, hi = ((state.born_low, state.born_high) if state else
                      (max(0, self._last_negative_SR(cohort)+1), 999))
            history = self._by_ue.get(ue, ())
            # Marginal probability uses both current finish and original start.
            # IDs/PIDs matter only through acknowledgement/origin lookup here.
            full = tuple((g.interval[1], self._tb_origins[g.grant_id].interval[0])
                for g in history if g.grant_id not in self._acknowledged and g.tbs == 32)
            small = tuple(g.interval[1] for g in history
                if g.grant_id not in self._acknowledged and g.tbs == 5)
            pending = sum(g.interval[1]+A.DECODE >= self.tick for g in history)
            self._exact_ue[ue] = (status, lo, hi,
                state.last_sr if state else -1, state.last_report if state else -1,
                state.remaining if state else 23, pending, ue < 4,
                bool(cohort.periodic_role), len(cohort.ue_ids), full, small)
        return self._exact_ue[ue]

    def features(self, actions=None):
        actions = self.menu() if actions is None else actions
        result = []
        for action in actions:
            self._check()
            if action.kind == 'advance':
                result.append(A.CausalAdapter.features(self, (action,))[0])
                continue
            ue = action.ue_ids[0]
            cohort = self._cohort(ue)
            values = dict(action.payload)
            start, finish = A.span(values['epoch'], values['slot'], values['symbol'])
            origin_start = (self._tb_origins[self._by_pid[ue, values['pid']].grant_id].interval[0]
                            if values['mode'] == 'retx' else start)
            key = (action.kind, values['mode'], start, finish, values['width'],
                   origin_start, self._ue_dependencies(ue, cohort))
            if key not in self._exact_features:
                self._action_class[action.action_id] = cohort
                try:
                    self._exact_features[key] = A.CausalAdapter.features(self, (action,))[0]
                finally:
                    self._action_class.pop(action.action_id, None)
                self.index_counts['feature_evaluations'] += 1
            else:
                self.index_counts['feature_reuses'] += 1
            result.append(self._exact_features[key])
        return tuple(result)

    def decision_menu(self, actions=None):
        if actions is not None:
            return super().decision_menu(actions)
        physical = self.menu()
        covered = {ue for ue, start in self._cleanup_new.values() if start >= self.tick}
        ordered = sorted((times[0], ue) for ue, times in self._cleanup_SR.items()
                         if times and ue not in covered)
        for _, ue in ordered:
            self._check()
            options = tuple(a for a in physical.for_ue(ue)
                            if a.kind in ('small', 'full') and dict(a.payload)['mode'] == 'new')
            self.index_counts['cleanup_owners_queried'] += 1
            if options:
                return options
        return physical

    def rule_select(self, actions=None, feature_rows=None):
        if actions is not None:
            return super().rule_select(actions, feature_rows)
        considered = self.decision_menu()
        if not isinstance(considered, IndexedMenu):
            return super().rule_select(considered, self.features(considered))
        # Same full-menu rule, including proactive DG/recovery/advance and its
        # original stable tie order. Stream rather than retain every action.
        best = None
        for i, action in enumerate(considered):
            row = self.features((action,))[0]
            rank = (row[-1], row[21], -row[17], -row[19], -i)
            if best is None or rank > best[0]:
                best = rank, action
        return best[1]

    def commit(self, action):
        result = super().commit(action)
        # Resource/probe opportunities, DCI count and selected UE all change.
        # Conservative whole-decision invalidation prevents stale sharing.
        self._clear_exact()
        return result
