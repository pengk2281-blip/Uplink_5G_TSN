"""Lossless public-computation caches for the frozen K-J1 causal adapter.

No new menu, feature, probability, score, resource or timing semantics. Old
source files remain untouched; each cache key/invalidation follows its inputs.
"""
from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as base


class CachedCausalAdapter(base.CausalAdapter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._member_tuples = dict(self._groups)
        self._class_tuple_cache = None
        self._finish_cache = {}
        self._negative_sr_cache = {}
        self.cache_counts = dict(classes_hits=0, classes_rebuilds=0,
                                 shadow_hits=0, shadow_misses=0, negative_sr_hits=0)

    def _touch(self, ue):
        fresh = ue not in self._states
        result = super()._touch(ue)
        if fresh:
            key = self._geometry[ue]
            self._member_tuples[key] = tuple(x for x in self._member_tuples[key] if x != ue)
            self._class_tuple_cache = None
        return result

    def classes(self):
        if self._class_tuple_cache is not None:
            self.cache_counts['classes_hits'] += 1
            return self._class_tuple_cache
        result = [base.PublicClass(ids, *key) for key, ids in self._member_tuples.items() if ids]
        result.extend(base.PublicClass((ue,), *self._geometry[ue]) for ue in self._states)
        self._class_tuple_cache = tuple(sorted(result, key=lambda c: c.ue_ids[0]))
        self.cache_counts['classes_rebuilds'] += 1
        return self._class_tuple_cache

    def shadow_finish(self, tx_finish, *, book=False):
        if book:
            result = super().shadow_finish(tx_finish, book=True)
            self._finish_cache.clear()
            return result
        if tx_finish in self._finish_cache:
            self.cache_counts['shadow_hits'] += 1
            return self._finish_cache[tx_finish]
        result = super().shadow_finish(tx_finish)
        self._finish_cache[tx_finish] = result
        self.cache_counts['shadow_misses'] += 1
        return result

    def _last_negative_SR(self, cohort):
        key = self.tick, cohort.sr_phase, cohort.sr_slot, cohort.sr_symbol
        if key in self._negative_sr_cache:
            self.cache_counts['negative_sr_hits'] += 1
            return self._negative_sr_cache[key]
        value = super()._last_negative_SR(cohort)
        self._negative_sr_cache[key] = value
        return value

    def observe(self, *args, **kwargs):
        # observe can book completions and retire shadow load. A booking also
        # invalidates immediately so multiple completions in one call are exact.
        self._finish_cache.clear()
        self._negative_sr_cache.clear()
        result = super().observe(*args, **kwargs)
        self._finish_cache.clear()
        return result
