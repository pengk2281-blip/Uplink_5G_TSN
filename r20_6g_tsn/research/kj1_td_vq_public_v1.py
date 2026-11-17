"""Public-only 31-feature adapter for the bound K-J1 TD/VQ successor.

The existing physical menu, cohort convention, conditional factorization and
paid maintenance constraint are reused. This module adds observations, never
permissions or private endpoint feedback. Both experimental arms maintain the
same public state; the no-VQ arm masks only the last three channels.
"""
from array import array
from collections import Counter
import struct
import time
import types
import torch
from r20_6g_tsn.research import standard_nr_kj1_factorized_policy_v1 as original
from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research.standard_nr_kj1_empty_menu_shortcut_v1 import maintenance_options
from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import SharedMenu
from r20_6g_tsn.research.kj1_persistent_service_vq_v1 import (
    PersistentBearerDebt, action_debt_features)

FEATURE_NAMES = A.FEATURE_NAMES + (
    'public_unique_protocol_fraction', 'public_confirmation_age_2ms',
    'payload_progress_upper_fraction', 'complete_payload_fit_upper',
    'persistent_debt_over23', 'debt_progress_timely', 'debt_complete_fit_timely')


class PublicDebtAdapter(original.FactorizedAdapter):
    def __init__(self, *, use_vq, protocol_bytes, deadline_ticks,
                 source_end_tick, **kwargs):
        if type(use_vq) is not bool:
            raise ValueError('explicit VQ experimental arm required')
        self.use_vq = use_vq
        self.debt = PersistentBearerDebt(protocol_bytes=protocol_bytes,
            deadline_ticks=deadline_ticks, source_end_tick=source_end_tick)
        self.debt_cost = Counter()
        super().__init__(**kwargs)

    def observe(self, tick, new_records=(), new_grant_history=()):
        # The runner owns the append cursor. Future records must stay there;
        # accepting them here would change the queue's causal activation time.
        records = tuple(new_records)
        if any(ready >= tick for ready, _ in records):
            raise ValueError('runner must supply only newly visible records')
        result = super().observe(tick, records, new_grant_history)
        start = time.perf_counter()
        self.debt.observe(tick, records)
        self.debt_cost['observe_seconds'] += time.perf_counter()-start
        self.debt_cost['public_records'] += len(records)
        self.debt_cost['observe_calls'] += 1
        return result

    def base_features(self, actions):
        return super().features(actions)

    def features(self, actions=None):
        actions = tuple(self.menu() if actions is None else actions)
        rows = self.base_features(actions)
        start = time.perf_counter()
        out = []
        for action, base in zip(actions, rows):
            if action.kind == 'advance':
                extra = (0.,)*7
            else:
                values = dict(action.payload)
                if values['width'] not in (2, 12):
                    raise ValueError('unbound physical width')
                extra = action_debt_features(
                    self.debt.entries.get(action.ue_ids[0]),
                    protocol_bytes=self.debt.B, deadline_ticks=self.debt.D,
                    tick=self.tick, tbs=5 if values['width'] == 2 else 32,
                    readiness_probability=base[20], timely_probability=base[21],
                    mode=values['mode'], pending_same_ue=base[17] > 0,
                    use_vq=self.use_vq)
            out.append(tuple(base)+extra)
        self.debt_cost['feature_seconds'] += time.perf_counter()-start
        self.debt_cost['feature_rows'] += len(out)
        return tuple(out)

    def rule_select(self, actions=None, feature_rows=None):
        # Some inherited explicit-list rules rank by row[-1]. Never let the
        # new VQ channel silently replace their original one-step efficiency.
        if actions is None:
            return super().rule_select()
        actions = tuple(actions)
        rows = self.base_features(actions) if feature_rows is None else tuple(
            tuple(row[:24]) for row in feature_rows)
        return super().rule_select(actions, rows)


class ListMenu31(SharedMenu):
    """Count equal binary32 rows without losing any original physical index."""
    def __init__(self, owner, actions):
        self.owner, self.view = owner, owner.menu()
        self.options = tuple(actions)
        self.feature_bytes = []
        self.counts, self.inverse = array('Q'), array('I')
        self.members = []
        ids = {}
        for i, values in enumerate(owner.features(self.options)):
            if len(values) != len(FEATURE_NAMES):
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
            dtype=torch.float32).reshape(-1, len(FEATURE_NAMES))
        self.multiplicities = torch.tensor(list(self.counts), dtype=torch.int64)
        self.work = Counter(logical_rows=self.size, unique_rows=len(self.features))

    def action(self, index):
        self._live()
        if not 0 <= index < self.size:
            raise IndexError(index)
        return self.options[index]


def _bind_menu_function(fn):
    # Reuse exact witness discovery and full conditional ordering. Only the
    # feature encoder is replaced; the original module globals stay untouched.
    rebound = types.FunctionType(fn.__code__, dict(fn.__globals__, ListMenu=ListMenu31),
        name=fn.__name__, argdefs=fn.__defaults__, closure=fn.__closure__)
    rebound.__kwdefaults__ = fn.__kwdefaults__
    return rebound


class FreeRoot31(original.FreeRoot):
    __init__ = _bind_menu_function(original.FreeRoot.__init__)
    conditional = _bind_menu_function(original.FreeRoot.conditional)


def _pack(menu):
    from r20_6g_tsn.research.kj1_td_joint_learner_v1 import pack31
    return pack31(menu.features, menu.multiplicities, menu.inverse)


def select_free(learner, owner, *, deterministic=False):
    times = {}
    start = time.perf_counter()
    root = FreeRoot31(owner)
    times['root_build'] = time.perf_counter()-start
    start = time.perf_counter()
    i, lp, value = learner.select_menu(root.menu, deterministic=deterministic, record=False)
    times['root_network_sample'] = time.perf_counter()-start
    start = time.perf_counter()
    child = root.conditional(i)
    times['conditional_build'] = time.perf_counter()-start
    first, second, j = _pack(root.menu), None, None
    if child is None:
        action = root.menu.action(i)
    else:
        start = time.perf_counter()
        j, extra, _ = learner.select_menu(child, deterministic=deterministic, record=False)
        times['conditional_network_sample'] = time.perf_counter()-start
        action = child.action(j)
        lp += extra
        second = _pack(child)
    if action not in owner.menu():
        raise RuntimeError('factorized nonphysical action')
    row = dict(mode='FREE_FACTORIZED', root_payload=first, root_index=i,
        child_payload=second, child_index=j, log_prob=lp, value=value,
        action_id=action.action_id, reward=0., terminated=False)
    return action, row, root, child, times


def select(learner, owner, *, deterministic=False):
    start = time.perf_counter()
    target, options = maintenance_options(owner)
    query = time.perf_counter()-start
    if options:
        start = time.perf_counter()
        menu = ListMenu31(owner, options)
        build = time.perf_counter()-start
        i, lp, value = learner.select_menu(menu, deterministic=deterministic, record=False)
        action = menu.action(i)
        if action not in owner.menu():
            raise RuntimeError('maintenance nonphysical action')
        row = dict(mode='MAINTENANCE', root_payload=_pack(menu), root_index=i,
            child_payload=None, child_index=None, log_prob=lp, value=value,
            action_id=action.action_id, target_ue=target, reward=0., terminated=False)
        return action, row, None, menu, dict(maintenance_query=query, maintenance_build=build)
    result = select_free(learner, owner, deterministic=deterministic)
    result[-1]['maintenance_query'] = query
    return result
