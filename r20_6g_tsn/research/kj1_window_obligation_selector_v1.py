"""Finite public wireless-service obligations grouped by last CQF window.

The queue is a public request proxy, not hidden UE bytes, true application
deadlines, actual CQF feedback, a rate contract, or a stability guarantee.
Each event UE contributes one unit once. Only a visible complete LCID4
protocol clears service; expiry is separately counted failure, never service.
Both learning arms select from the same current WINDOW/SCORE/SCARCITY/MATCH
physical choices and receive the same instantaneous window descriptors.
"""
from array import array
from collections import Counter
import copy
from dataclasses import asdict, dataclass, field
import json
import math
import pickle
import struct
import time

import torch

from r20_6g_tsn.research import kj1_public_demand_window_v1 as Q
from r20_6g_tsn.research import kj1_scenario_padding_bsr_v1 as N
from r20_6g_tsn.research.kj1_persistent_service_vq_v1 import PUBLIC_KEYS

M, R = Q.M, Q.R
L = N.Q.L
IDENTITY = 'KJ1_WINDOW_OBLIGATION_SELECTOR_V1'
FEATURE_NAMES = L.FEATURE_NAMES[:21] + (
    'common_positive_window_count', 'common_target_window_remaining_capacity_fraction',
    'window_wireless_obligation_pressure_times_timely_completion')
DEFAULT_RECIPE = copy.deepcopy(N.DEFAULT_RECIPE)
ORDER = ('WINDOW', 'SCORE', 'SCARCITY', 'MATCH')


@dataclass
class Obligation:
    first_visible_tick: int
    latest_deadline: int
    window: int
    active: bool = True
    closed_reason: str = ''
    closed_tick: int | None = None
    protocol_ids: set = field(default_factory=set)


class WindowObligations:
    def __init__(self, *, deadline_ticks, source_end_tick, cycle, phase):
        if any(type(x) is not int or x <= 0 for x in
               (deadline_ticks, source_end_tick, cycle)) or type(phase) is not int:
            raise ValueError('explicit existing source, deadline and CQF clocks required')
        self.D, self.source_end, self.cycle, self.phase = deadline_ticks, source_end_tick, cycle, phase
        self.tick = 0
        self.entries, self.active, self.seen = {}, set(), set()
        self.queues, self.metrics = Counter(), Counter()
        self.history = []

    def last_window(self, deadline):
        return self.phase + ((deadline-self.phase)//self.cycle)*self.cycle

    def _move_count(self, window, delta):
        self.queues[window] += delta
        if self.queues[window] < 0:
            raise ValueError('negative obligation count')
        if not self.queues[window]:
            del self.queues[window]

    def _close(self, ue, tick, reason):
        e = self.entries[ue]
        if not e.active:
            return
        self._move_count(e.window, -1)
        e.active, e.closed_reason, e.closed_tick = False, reason, tick
        self.active.remove(ue)
        self.metrics[reason] += 1
        self.history.append(dict(kind=reason, tick=tick, ue=ue, window=e.window))

    def observe(self, tick, records, public_latest_deadlines):
        if type(tick) is not int or tick < self.tick:
            raise ValueError('public clock reversal')
        records = tuple(records)
        for ready, row in records:
            if type(ready) is not int or not 0 <= ready < tick:
                raise ValueError('feedback must be strictly before decision')
            if set(row)-PUBLIC_KEYS or row['ue'] not in public_latest_deadlines:
                raise ValueError('nonpublic fields or missing public upper bound')
            if 'receive_tick' in row and row['receive_tick'] != ready:
                raise ValueError('receive timestamp mismatch')
        for ue, upper in public_latest_deadlines.items():
            if type(upper) is not int or upper < 0:
                raise ValueError('invalid public deadline bound')
            e = self.entries.get(ue)
            if e is not None and e.active:
                bound = min(e.latest_deadline, upper)
                window = self.last_window(bound)
                if window != e.window:
                    old = e.window
                    self._move_count(old, -1)
                    self._move_count(window, 1)
                    e.window = window
                    self.metrics['window_migrations'] += 1
                    self.history.append(dict(kind='MIGRATE', tick=tick, ue=ue,
                                             previous_window=old, window=window))
                e.latest_deadline = bound
        for ready, row in sorted(records, key=lambda pair: pair[0]):
            key = json.dumps((ready, row), sort_keys=True, separators=(',', ':'))
            if key in self.seen:
                continue
            self.seen.add(key)
            ue = row['ue']
            ok = row['kind'] == 'PUSCH' and row.get('crc') == 'OK'
            headers = tuple(h for h in row.get('rlc', ()) if h['lcid'] == 4) if ok else ()
            complete = {sn for lcid, sn in row.get('complete_protocols', ()) if lcid == 4} if ok else set()
            positive = ok and any(b['lcg'] == 1 and b['lower_bytes'] > 0 for b in row.get('bsr', ()))
            requested = (row['kind'] == 'SR' and ue >= 4) or positive or headers or complete
            if ue not in self.entries:
                if not requested:
                    continue
                upper = min(public_latest_deadlines[ue], ready+self.D, self.source_end+self.D)
                self.entries[ue] = Obligation(ready, upper, self.last_window(upper))
                self.active.add(ue)
                self._move_count(self.entries[ue].window, 1)
                self.metrics['unique_arrivals'] += 1
                self.history.append(dict(kind='ARRIVAL', tick=ready, ue=ue,
                    window=self.entries[ue].window, public_latest_deadline=upper))
            e = self.entries[ue]
            if not e.active:
                continue
            if len(e.protocol_ids | complete) > 1:
                raise ValueError('one event per UE contract exceeded')
            e.protocol_ids |= complete
            if ready > e.latest_deadline:
                self._close(ue, e.latest_deadline, 'expired_public_upper_bound__not_service')
            elif complete:
                self._close(ue, ready, 'visible_wireless_complete__not_CQF_success')
        for ue in tuple(self.active):
            if tick >= self.entries[ue].latest_deadline:
                self._close(ue, self.entries[ue].latest_deadline,
                            'expired_public_upper_bound__not_service')
        self.tick = tick
        closed = (self.metrics['visible_wireless_complete__not_CQF_success']
                  + self.metrics['expired_public_upper_bound__not_service'])
        if sum(self.queues.values()) != len(self.active) or len(self.active)+closed != len(self.entries):
            raise ValueError('unique obligation conservation failure')
        return self

    def pressure(self, ue, capacity):
        if capacity <= 0:
            raise ValueError('positive common CQF capacity required')
        e = self.entries.get(ue)
        return self.queues[e.window]/capacity if e is not None and e.active else 0.

    def snapshot(self):
        return dict(identity=IDENTITY, tick=self.tick, deadline_ticks=self.D,
            source_end_tick=self.source_end, cycle=self.cycle, phase=self.phase,
            queues={str(w): n for w, n in sorted(self.queues.items())},
            active=sorted(self.active), metrics=dict(self.metrics),
            entries={str(u): dict(first_visible_tick=e.first_visible_tick,
                latest_deadline=e.latest_deadline, window=e.window, active=e.active,
                closed_reason=e.closed_reason, closed_tick=e.closed_tick,
                protocol_ids=sorted(e.protocol_ids)) for u, e in self.entries.items()},
            interpretation='one public wireless-service obligation; no CQF completion credit or true deadline claim')


class PublicState(N.Q.PublicState):
    @classmethod
    def promote(cls, public):
        if isinstance(public, cls):
            return public
        if type(public) is not N.Q.PublicState or public.tick != 0 or public.ues:
            raise ValueError('new observer requires fresh common public state')
        public.__class__ = cls
        public.window_obligations = WindowObligations(deadline_ticks=public.debt.D,
            source_end_tick=public.debt.source_end, cycle=public.shadow.cycle,
            phase=public.endpoint.gateway_phase_ticks)
        return public

    def observe(self, tick, records):
        records = tuple(records)
        super().observe(tick, records)
        upper = {row['ue']: self.ues[row['ue']].hi*R.MS+self.debt.D for _, row in records}
        self.window_obligations.observe(tick, records, upper)


def candidate_choices(public):
    """Same public rule choices, WINDOW first, no private labels or outcomes."""
    view = Q.QueryView.from_public(public)
    baseline = M.CausalPolicy('DEADLINE').choose(view)
    forced = any(len(view.ues[u].request_times) >=
                 view.profile['mac_and_bearer']['sr_trans_max']-1 for u in view.candidates())
    graph = None
    if (baseline is not None and baseline.width == 12 and baseline.ue >= 4
            and view.score(baseline) > 0 and not forced):
        graph = Q.DemandGraph(public, view)
    choices = {kind: baseline if graph is None or kind == 'SCORE'
               else graph.choice(kind, baseline) for kind in ORDER}
    options = []
    for kind in ORDER:
        grant = choices[kind]
        if grant not in options:
            if grant is not None and not public.legal_reference(grant):
                raise ValueError('registered rule proposed illegal action')
            options.append(grant)
    scope = ('common_urgent_SR_maintenance' if forced else
             'shared_WINDOW_SCORE_SCARCITY_MATCH_choices')
    return tuple(options), scope, graph, choices


def public_features(public, options, graph, *, use_vq):
    if type(use_vq) is not bool:
        raise ValueError('explicit arm required')
    base = L.public_features(public, options, use_vq=False)
    capacity = min(public.shadow.frame_cap, public.shadow.bit_cap//(84*8))
    result = []
    for row, grant in zip(base, options):
        windows, remaining, pressure = 0., 0., 0.
        if grant is not None:
            if graph is not None and graph.valid and grant.ue in graph.ues:
                index = graph.ues.index(grant.ue)
                windows = float(len({graph.groups[j] for j, p in enumerate(graph.weights[index]) if p > 0}))
                finish = graph.view.forecast_finish(grant.interval[1])
                remaining = graph.capacities.get(finish, 0)/capacity
            if use_vq:
                pressure = public.window_obligations.pressure(grant.ue, capacity)*row[11]
        feature = row[:21]+(windows, remaining, pressure)
        if len(feature) != 24 or not all(math.isfinite(x) for x in feature):
            raise ValueError('invalid public selector features')
        result.append(feature)
    return tuple(result)


class NumericMenu(L.NumericMenu):
    """One row per distinct physical choice, never group by VQ features.

    Keeping counts/inverse fixed prevents the VQ column from changing the
    multinomial/member-sampling RNG path under identical initial logits.
    """
    def __init__(self, rows):
        self.feature_bytes = [struct.pack('<24f', *row) for row in rows]
        self.size = len(self.feature_bytes)
        if not self.size:
            raise ValueError('empty selector menu')
        self.counts = array('Q', [1]*self.size)
        self.inverse = array('I', range(self.size))
        self.members = [array('I', [i]) for i in range(self.size)]
        self.features = torch.frombuffer(bytearray(b''.join(self.feature_bytes)),
            dtype=torch.float32).reshape(-1, 24)
        self.multiplicities = torch.ones(self.size, dtype=torch.int64)


def build_menu(public, *, use_vq):
    options, scope, graph, _ = candidate_choices(public)
    menu = NumericMenu(public_features(public, options, graph, use_vq=use_vq))
    return options, menu, (public.tick, public.serial), scope


class ScenarioPPO(N.Q.ScenarioPPO):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.feature_names, self.schema_identity = FEATURE_NAMES, IDENTITY
        self.reset_shared_start()

    def reset_shared_start(self):
        if self.updates or self.buffer:
            raise ValueError('only a fresh untrained selector may initialize')
        with torch.no_grad():
            self.model.actor[0].weight[:, 21:24].zero_()
            self.model.critic[0].weight[:, 21:24].zero_()
            self.model.actor[-1].weight.zero_()
            self.model.actor[-1].bias.zero_()

    def select_menu(self, menu, *, deterministic=False, record=False):
        if self.feature_names != FEATURE_NAMES or self.schema_identity != IDENTITY:
            raise ValueError('explicit window selector schema required')
        return L.SharedCandidatePPO.select_menu(self, menu, deterministic=deterministic, record=record)


class ModelPolicy(L.ModelPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.decisions = []

    def choose(self, public):
        start = time.perf_counter()
        options, scope, graph, choices = candidate_choices(public)
        features = public_features(public, options, graph, use_vq=self.learner.use_vq)
        menu = NumericMenu(features)
        stamp = public.tick, public.serial
        self.metrics['menu_and_features_seconds'] += time.perf_counter()-start
        self.metrics['menus'] += 1
        self.metrics['physical_rows'] += menu.size
        self.metrics['unique_rows'] += len(menu.features)
        nonzero = bool(menu.features[:, 23].abs().sum())
        self.metrics['menus_with_nonzero_VQ'] += int(nonzero)
        if menu.size == 1:
            index = 0
            self.metrics['forced_actions'] += 1
        else:
            start = time.perf_counter()
            index, _, _ = self.learner.select_menu(menu,
                deterministic=self.deterministic, record=self.collect)
            self.metrics['actor_and_record_seconds'] += time.perf_counter()-start
            self.metrics['learned_decisions'] += 1
            self.metrics['learned_menus_with_nonzero_VQ'] += int(nonzero)
        if stamp != (public.tick, public.serial):
            raise ValueError('public state changed during selection')
        chosen = options[index]
        self.metrics['non_WINDOW_choices'] += int(chosen != options[0])
        self.decisions.append(dict(tick=public.tick, serial=public.serial, scope=scope,
            forced=scope == 'common_urgent_SR_maintenance', candidate_count=len(options),
            choices={k: asdict(g) if g else None for k, g in choices.items()},
            baseline=asdict(options[0]) if options[0] else None,
            grant=asdict(chosen) if chosen else None, selected_index=index,
            candidate_grants=[asdict(g) if g else None for g in options] if len(options)>1 else None,
            learned=len(options)>1, collect=bool(self.collect and len(options)>1),
            replay_index=len(self.learner.buffer)-1 if self.collect and len(options)>1 else None,
            nonzero_VQ=nonzero))
        return chosen


class LearningEpisode(N.LearningEpisode):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        PublicState.promote(self.public)
        if self.learner is not None:
            self.policy = ModelPolicy(self.learner, collect=self.collect,
                deterministic=kwargs.get('deterministic', True))
            self.name = 'WINDOW_VQ_SELECTOR' if self.learner.use_vq else 'NO_VQ_SELECTOR'

    def result(self):
        result = super().result()
        result.update(identity=IDENTITY, feature_schema=FEATURE_NAMES,
            policy_work=dict(self.policy.metrics) if isinstance(self.policy, ModelPolicy) else {},
            window_obligation_metrics=dict(self.public.window_obligations.metrics),
            window_obligations_remaining=len(self.public.window_obligations.active),
            policy_scope='shared_current_rule_choices_not_full_physical_action_search')
        return result

    def checkpoint_bytes(self):
        return pickle.dumps(dict(format=IDENTITY, wireless=N.W.IDENTITY,
            feature_schema=FEATURE_NAMES, endpoint=asdict(self.runtime.endpoints),
            timing=asdict(self.runtime.law), episode=self), protocol=5)

    @classmethod
    def restore_bytes(cls, data):
        bundle = pickle.loads(data)
        if (bundle.get('format') != IDENTITY or bundle.get('wireless') != N.W.IDENTITY
                or bundle.get('feature_schema') != FEATURE_NAMES):
            raise ValueError('explicit new selector checkpoint required')
        episode = bundle['episode']
        if (not isinstance(episode, cls)
                or bundle['endpoint'] != asdict(episode.runtime.endpoints)
                or bundle['timing'] != asdict(episode.runtime.law)):
            raise ValueError('checkpoint binding mismatch')
        return episode
