"""One bounded repair of v3: encode all root cache misses in one v1 batch.

Only the cold encoding call shape changes. The hit/miss dependency tests,
binary32 cache format, DCI patch, fresh advance encoding, full ordered byte
grouping and root/conditional/maintenance/sampler contracts remain v3's.
The private _root_packed_rows_v3 field name is retained for cache-format and
the unchanged save/restore probe compatibility; old modules are untouched.

This changes deterministic construction work, never physical permissions,
root witnesses, conditional menus, features, model evaluation or sampling.
Each cold row is encoded by v1. A warm row reuses those exact binary32 bytes
and refreshes only non-advance DCI field 12. Advance is always encoded afresh;
no assumption equates its resource field with any non-advance field.

Dependency proof within an observe interval:
* Original action ID plus UE registration version binds the witness payload,
  PID/NDI, origin, status, pending grants and marginal-probability history.
* Cohort cardinality binds the only remaining class-dependent feature. An
  untouched cohort can only shrink during commit; it cannot exchange members
  while retaining size. Representative changes also change the action ID.
* Tick, VQ mask and explicit public debt content bind timing/debt channels.
  observe clears this cache, including when newly visible records/bookings
  change the public CQF shadow. Full rows have no other resource dependency.
* A report row additionally binds the current original _later_full_finish
  result. That original query is invalidated by commit and sees active radio
  occupancy. Equal returned opportunity plus unchanged UE dependencies gives
  exactly the same probe/efficiency; a changed result forces a cold v1 row.
* used changes the common non-advance DCI field only. It is recomputed at the
  current query and patched as four binary32 bytes before grouping. At the
  control cap, the unchanged physical/root builder exposes only advance.

Rows are grouped by their COMPLETE patched bytes in original logical order;
no normalized grouping shortcut can merge advance with another row. Existing
counted probabilities, first-tie index and the two random draws are untouched.
All cache state is ordinary pickleable data and is disposable on installation.
The intended owner is an independent restored public adapter, never a live
worker from an older frozen package. Counters measure construction work only.
"""
from array import array
from collections import Counter
import struct
import time

import torch

from r20_6g_tsn.research import kj1_bc_incremental_menu_v1 as previous
from r20_6g_tsn.research import kj1_td_vq_public_v1 as public
from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research import standard_nr_kj1_factorized_policy_v1 as factorized
from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import SharedMenu

FEATURE_NAMES = previous.FEATURE_NAMES
_DCI_START = 12 * 4
_DCI_END = _DCI_START + 4
_ZERO_BINARY32 = b'\0\0\0\0'


class RootCacheAdapter(previous.IncrementalAdapter):
    def _root_reset(self):
        self._root_packed_rows_v3 = {}
        if not hasattr(self, 'root_cache_cost'):
            self.root_cache_cost = Counter()

    def _bc_reset(self):
        super()._bc_reset()
        self._root_reset()

    def _root_packed_rows(self, actions, dci_bytes):
        """Identify hits, batch cold v1 work once, then fill original indices."""
        work = self.root_cache_cost
        packed = [None]*len(actions)
        misses = []
        for index, action in enumerate(actions):
            self._check()
            work['logical_rows'] += 1
            if action.kind == 'advance':
                # Always use fresh original encoding, with no DCI patch.
                misses.append((index, action, None))
                continue
            ue = action.ue_ids[0]
            cohort = self._cohort(ue)
            debt = self.debt.entries.get(ue)
            debt_key = (None if debt is None or not debt.active else
                        (debt.confirmed_tick, debt.octet_mask, debt.debt))
            token = (self.tick, self._inc_versions[ue], len(cohort.ue_ids),
                     self.use_vq, debt_key)
            cached = self._root_packed_rows_v3.get(action.action_id)
            if cached is not None and cached[0] == token:
                _, report_ready, later_before, normalized = cached
                if report_ready is None:
                    reusable = True
                else:
                    work['report_opportunity_checks'] += 1
                    reusable = self._later_full_finish(report_ready) == later_before
                    if not reusable:
                        work['report_opportunity_invalidations'] += 1
                if reusable:
                    work['packed_row_hits'] += 1
                    packed[index] = normalized[:_DCI_START] + dci_bytes + normalized[_DCI_END:]
                    continue
            elif cached is not None:
                work['local_dependency_invalidations'] += 1
            misses.append((index, action, token))

        if misses:
            # Preserve original order among misses and restore the original
            # local feature-signature sharing within this ONE menu query.
            # No commit/observe/model/sampler operation occurs between passes.
            rows = previous.IncrementalAdapter.features(
                self, tuple(action for _, action, _ in misses))
            work['batch_feature_calls'] += 1
            work['batch_feature_rows'] += len(misses)
            if len(rows) != len(misses):
                raise ValueError('cold root feature batch cardinality changed')
            for (index, action, token), row in zip(misses, rows):
                if action.kind == 'advance':
                    work['advance_rows_encoded'] += 1
                    packed[index] = struct.pack('<31f', *row)
                    continue
                if len(row) != 31 or row[12] != (8-self.used)/8:
                    raise ValueError('non-advance root DCI/schema contract changed')
                values = dict(action.payload)
                state = self._states.get(action.ue_ids[0])
                status = state.status if state is not None else 'unknown'
                report_ready = None
                later = None
                if values['width'] == 2 and status not in ('partial', 'complete'):
                    _, finish = A.span(values['epoch'], values['slot'], values['symbol'])
                    report_ready = finish + A.DECODE
                    later = self._later_full_finish(report_ready)
                bits = struct.pack('<31f', *row)
                normalized = bits[:_DCI_START] + _ZERO_BINARY32 + bits[_DCI_END:]
                self._root_packed_rows_v3[action.action_id] = (
                    token, report_ready, later, normalized)
                work['packed_row_misses'] += 1
                packed[index] = bits
        return packed


def install(owner):
    """Install on an independent owner; preserve valid v1 warm caches."""
    if type(owner) is RootCacheAdapter:
        return owner
    if not isinstance(owner, public.PublicDebtAdapter):
        raise TypeError('registered public debt adapter required')
    if type(owner) is not previous.IncrementalAdapter:
        previous.install(owner)
    owner.__class__ = RootCacheAdapter
    owner._root_reset()
    return owner


class PackedRootListMenu31(SharedMenu):
    """Identical ordered binary32 grouping; only cold feature work changes."""
    def __init__(self, owner, actions):
        if not isinstance(owner, RootCacheAdapter):
            raise TypeError('install root-cache public adapter first')
        self.owner, self.view = owner, owner.menu()
        self.options = tuple(actions)
        self.feature_bytes, self.members = [], []
        self.counts, self.inverse = array('Q'), array('I')
        ids = {}
        start = time.perf_counter()
        dci_bytes = struct.pack('<f', (8-owner.used)/8)
        packed = owner._root_packed_rows(self.options, dci_bytes)
        for i, bits in enumerate(packed):
            if bits not in ids:
                ids[bits] = len(ids)
                self.feature_bytes.append(bits)
                self.counts.append(0)
                self.members.append(array('I'))
            group = ids[bits]
            self.counts[group] += 1
            self.inverse.append(group)
            self.members[group].append(i)
        owner.root_cache_cost['packed_root_features_and_grouping_seconds'] += time.perf_counter()-start
        self.size = len(self.options)
        if not self.size:
            raise ValueError('empty factorized menu')
        self.features = torch.frombuffer(bytearray(b''.join(self.feature_bytes)),
            dtype=torch.float32).reshape(-1, 31)
        self.multiplicities = torch.tensor(list(self.counts), dtype=torch.int64)
        self.work = Counter(logical_rows=self.size, unique_rows=len(self.features))

    def action(self, index):
        self._live()
        if not 0 <= index < self.size:
            raise IndexError(index)
        return self.options[index]


_root_init = previous._bind(factorized.FreeRoot.__init__,
    ListMenu=PackedRootListMenu31, materialize=previous._materialize)


class FreeRoot31(factorized.FreeRoot):
    def __init__(self, owner):
        install(owner)
        _root_init(self, owner)

    # Complete conditional menus keep the validated v1 implementation.
    conditional = previous.IncrementalFreeRoot31.conditional


# Maintenance remains v1 as well; only the free root uses packed-row reuse.
ListMenu31 = previous.ListMenu31
_select_free = previous._bind(public.select_free, FreeRoot31=FreeRoot31)


def select_free(learner, owner, *, deterministic=False):
    install(owner)
    return _select_free(learner, owner, deterministic=deterministic)


_select = previous._bind(public.select, ListMenu31=ListMenu31,
                         select_free=select_free)


def select(learner, owner, *, deterministic=False):
    install(owner)
    return _select(learner, owner, deterministic=deterministic)
