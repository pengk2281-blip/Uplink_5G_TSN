"""Independent exact menu engineering successor for the bounded BC package.

The factorized policy, first legal root witness, complete conditional ordering,
binary32 feature schema and counted sampler stay unchanged.  Caches hold only
public deterministic queries.  They are cleared on observe; commit-sensitive
UE versions/class sizes bind bases, while global resource fields are refreshed
on every query.  This module neither labels data nor executes training.
"""
from array import array
from collections import Counter
import struct
import time
import types

import torch

from r20_6g_tsn.research import kj1_td_vq_public_v1 as reference
from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research import standard_nr_kj1_factorized_policy_v1 as factorized
from r20_6g_tsn.research.standard_nr_kj1_indexed_adapter_v1 import IndexedFineAdapter
from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import SharedMenu, materialize
from r20_6g_tsn.research.kj1_persistent_service_vq_v1 import action_debt_features

FEATURE_NAMES = reference.FEATURE_NAMES


class IncrementalAdapter(reference.PublicDebtAdapter):
    """Keep exact binary64 bases until final binary32 menu serialization."""
    def __init__(self, **kwargs):
        self._bc_reset()
        super().__init__(**kwargs)

    def _bc_reset(self):
        self._bc_materialized = {}
        self._bc_extra = {}
        # Counters are cumulative, rather than state/permission inputs.
        if not hasattr(self, 'incremental_cost'):
            self.incremental_cost = Counter()

    def observe(self, *args, **kwargs):
        self._bc_reset()
        return super().observe(*args, **kwargs)

    def _bc_rows(self, actions):
        # The existing shared dictionaries are observe-scoped and pickleable.
        # A local signature cache is deliberately per query: DCI/probe fields
        # depend on other UEs' commits and must never survive a query boundary.
        local = {}
        work = self.incremental_cost
        for action in actions:
            self._check()
            if action.kind == 'advance':
                yield tuple(A.CausalAdapter.features(self, (action,))[0]) + (0.,)*7
                continue
            ue = action.ue_ids[0]
            cohort = self._cohort(ue)
            v = dict(action.payload)
            start, finish = A.span(v['epoch'], v['slot'], v['symbol'])
            width, mode = v['width'], v['mode']
            if width not in (2, 12) or mode not in ('new', 'retx'):
                raise ValueError('unbound physical shape')
            origin = (start if mode == 'new' else
                      self._tb_origins[self._by_pid[ue, v['pid']].grant_id].interval[0])
            dependency_key = ue, self._inc_versions[ue], len(cohort.ue_ids)
            if dependency_key not in self._shared_dependencies:
                self._shared_dependencies[dependency_key] = self._ue_dependencies(ue, cohort)
                work['dependency_evaluations'] += 1
            else:
                work['dependency_reuses'] += 1
            deps = self._shared_dependencies[dependency_key]
            base_key = action.kind, mode, start, finish, width, origin, deps
            entry = self.debt.entries.get(ue)
            # No commit mutates debt; only observe does, and clears this cache.
            # Content is still explicit so masking/fixtures cannot alias arms.
            debt_key = (None if entry is None or not entry.active else
                        (entry.confirmed_tick, entry.octet_mask, entry.debt))
            local_key = base_key, debt_key, self.use_vq
            if local_key in local:
                work['full_feature_signature_reuses'] += 1
                yield local[local_key]
                continue
            if base_key not in self._shared_bases:
                self._shared_bases[base_key] = IndexedFineAdapter.features(self, (action,))[0]
                work['base_feature_evaluations'] += 1
            else:
                work['base_feature_reuses'] += 1
            base = list(self._shared_bases[base_key])
            base[12] = (8-self.used)/8
            if width == 2:
                status, lo, hi = deps[:3]
                probe = 0.
                if status not in ('partial', 'complete'):
                    later = self._later_full_finish(finish+A.DECODE)
                    if later is not None:
                        probe = self._marginal_probability(
                            ue, lo, hi, (later-2*A.MS+A.MS-1)//A.MS,
                            (origin-A.PREP)//A.MS)
                    if any(end <= finish for end in deps[-1]):
                        probe = 0.
                base[22] = probe
                base[23] = (probe/(width*2+24*base[20]))*24
                work['resource_probe_refreshes'] += 1
            if debt_key is None:
                extra = (0.,)*7
            else:
                extra_key = (debt_key, self.use_vq, width, mode,
                             base[20], base[21], base[17] > 0)
                if extra_key not in self._bc_extra:
                    self._bc_extra[extra_key] = action_debt_features(
                        entry, protocol_bytes=self.debt.B,
                        deadline_ticks=self.debt.D, tick=self.tick,
                        tbs=5 if width == 2 else 32,
                        readiness_probability=base[20],
                        timely_probability=base[21], mode=mode,
                        pending_same_ue=base[17] > 0, use_vq=self.use_vq)
                    work['debt_extra_evaluations'] += 1
                else:
                    work['debt_extra_reuses'] += 1
                extra = self._bc_extra[extra_key]
            row = tuple(base)+extra
            local[local_key] = row
            work['feature_signatures_evaluated'] += 1
            yield row

    def features(self, actions=None):
        actions = tuple(self.menu() if actions is None else actions)
        start = time.perf_counter()
        values = tuple(self._bc_rows(actions))
        self.incremental_cost['feature_query_seconds'] += time.perf_counter()-start
        self.incremental_cost['logical_feature_rows'] += len(actions)
        return values


def install(owner):
    """Bind an independent restored public object; never mutate old files.

    State is unchanged except disposable deterministic caches and counters.
    Calling this repeatedly is safe, but does not erase warm cache evidence.
    """
    if type(owner) is IncrementalAdapter:
        return owner
    if not isinstance(owner, reference.PublicDebtAdapter):
        raise TypeError('registered public debt adapter required')
    owner.__class__ = IncrementalAdapter
    owner._bc_reset()
    # Restored legacy caches can have different internal reuse histories.
    # Reset only deterministic shared caches, not physical/public state.
    owner._clear_shared()
    return owner


def _materialize(owner, desc):
    if not isinstance(owner, IncrementalAdapter):
        raise TypeError('install incremental public adapter first')
    ue, row, pid, ndi, mode, old = desc
    origin_id = None if old is None else old.grant_id
    key = owner.tick, ue, row, pid, ndi, mode, origin_id, owner._inc_versions[ue]
    if key not in owner._bc_materialized:
        owner._bc_materialized[key] = materialize(owner, desc)
        owner.incremental_cost['witness_materializations'] += 1
    else:
        owner.incremental_cost['witness_materialization_reuses'] += 1
    return owner._bc_materialized[key]


class IncrementalListMenu31(SharedMenu):
    """Original grouping order, binary32 packing and complete logical members."""
    def __init__(self, owner, actions):
        self.owner, self.view = owner, owner.menu()
        self.options = tuple(actions)
        self.feature_bytes, self.members = [], []
        self.counts, self.inverse = array('Q'), array('I')
        ids = {}
        for i, values in enumerate(owner.features(self.options)):
            if len(values) != 31:
                raise ValueError('bound 31-channel schema required')
            bits = struct.pack('<31f', *values)
            if bits not in ids:
                ids[bits] = len(ids)
                self.feature_bytes.append(bits)
                self.counts.append(0)
                self.members.append(array('I'))
            group = ids[bits]
            self.counts[group] += 1
            self.inverse.append(group)
            self.members[group].append(i)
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


def _bind(fn, **changes):
    rebound = types.FunctionType(fn.__code__, dict(fn.__globals__, **changes),
        name=fn.__name__, argdefs=fn.__defaults__, closure=fn.__closure__)
    rebound.__kwdefaults__ = fn.__kwdefaults__
    return rebound


class IncrementalFreeRoot31(factorized.FreeRoot):
    __init__ = _bind(factorized.FreeRoot.__init__,
                    ListMenu=IncrementalListMenu31, materialize=_materialize)
    conditional = _bind(factorized.FreeRoot.conditional,
                        ListMenu=IncrementalListMenu31)


select_free = _bind(reference.select_free, FreeRoot31=IncrementalFreeRoot31)
select = _bind(reference.select, ListMenu31=IncrementalListMenu31,
               select_free=select_free)

# Explicit schema-compatible aliases for callers building supervised labels.
ListMenu31 = IncrementalListMenu31
FreeRoot31 = IncrementalFreeRoot31
