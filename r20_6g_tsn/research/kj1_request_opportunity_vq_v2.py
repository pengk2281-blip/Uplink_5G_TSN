"""Causal request debt bound to actionable service, over the frozen BC/PPO core.

An event-only UE's first public SR starts waiting debt, not confirmed bytes.
The existing confirmed-bearer recorder and first 21 features remain unchanged.
Only column 21 is used: normalized request debt times the existing public
timely-completion prediction. Columns 22/23 are reserved zero for BC shape
compatibility. This is a research scheduling proxy, not an end-to-end queue or
a Lyapunov performance guarantee. No new service credit, reward or action.
"""
from collections import Counter
import copy
from dataclasses import asdict, dataclass, field
from fractions import Fraction
import json
import pickle
import time

from r20_6g_tsn.research import kj1_scenario_learning_efficiency_v2 as E
from r20_6g_tsn.research.kj1_persistent_service_vq_v1 import PUBLIC_KEYS

L, M, R = E.L, E.M, E.R
IDENTITY = 'KJ1_REQUEST_OPPORTUNITY_VQ_V2'
FEATURE_NAMES = L.FEATURE_NAMES[:21] + (
    'public_request_debt_times_timely_completion', 'reserved_zero_22', 'reserved_zero_23')
DEFAULT_RECIPE = E.DEFAULT_RECIPE


@dataclass
class RequestEntry:
    request_tick: int
    accrued_tick: int
    latest_deadline: int
    debt: Fraction = Fraction(0)
    octet_mask: int = 0
    active: bool = True
    closed_reason: str = ''
    protocol_ids: set = field(default_factory=set)


class PublicRequestDebt:
    def __init__(self, *, protocol_bytes, deadline_ticks, source_end_tick):
        if any(type(x) is not int or x <= 0 for x in
               (protocol_bytes, deadline_ticks, source_end_tick)):
            raise ValueError('explicit existing bearer and clock binding required')
        self.B, self.D, self.source_end = protocol_bytes, deadline_ticks, source_end_tick
        self.tick = 0
        self.entries, self.active, self.seen = {}, set(), set()

    def _advance(self, entry, tick):
        end = min(tick, entry.latest_deadline)
        elapsed = max(0, end-entry.accrued_tick)
        entry.debt += Fraction(self.B*elapsed, self.D)
        entry.accrued_tick = max(entry.accrued_tick, end)

    def observe(self, tick, records, public_latest_deadlines):
        if type(tick) is not int or tick < self.tick:
            raise ValueError('public clock reversal')
        records = tuple(records)
        for ready, row in records:
            if type(ready) is not int or not 0 <= ready < tick:
                raise ValueError('feedback must be strictly before control time')
            if set(row)-PUBLIC_KEYS:
                raise ValueError('private or unregistered observation fields')
            if 'receive_tick' in row and row['receive_tick'] != ready:
                raise ValueError('public timestamp mismatch')
            if row['ue'] not in public_latest_deadlines:
                raise ValueError('missing public source support')
        for ue, deadline in public_latest_deadlines.items():
            if type(deadline) is not int or deadline < 0:
                raise ValueError('invalid public upper deadline')
            if ue in self.entries:
                entry = self.entries[ue]
                entry.latest_deadline = min(entry.latest_deadline, deadline)
        for ready, row in sorted(records, key=lambda x: x[0]):
            key = json.dumps((ready, row), sort_keys=True, separators=(',', ':'))
            if key in self.seen:
                continue
            self.seen.add(key)
            ue = row['ue']
            crc_ok = row['kind'] == 'PUSCH' and row.get('crc') == 'OK'
            headers = tuple(h for h in row.get('rlc', ()) if h['lcid'] == 4) if crc_ok else ()
            complete = {sn for lcid, sn in row.get('complete_protocols', ()) if lcid == 4} if crc_ok else set()
            positive = crc_ok and any(b['lcg'] == 1 and b['lower_bytes'] > 0 for b in row.get('bsr', ()))
            # UEs 0..3 also carry periodic traffic: their SR alone is ambiguous.
            event_request = row['kind'] == 'SR' and ue >= 4 or positive or headers or complete
            if ue not in self.entries:
                if not event_request:
                    continue
                bound = min(public_latest_deadlines[ue], min(self.source_end, ready)+self.D)
                self.entries[ue] = RequestEntry(ready, ready, bound)
                self.active.add(ue)
            entry = self.entries[ue]
            if not entry.active:
                continue  # One event per UE; repeated reports cannot reopen it.
            self._advance(entry, ready)
            if len(entry.protocol_ids | complete) > 1:
                raise ValueError('one event per UE contract exceeded')
            entry.protocol_ids |= complete
            mask = entry.octet_mask
            for header in headers:
                start, count = header['offset'], header['data_octets']
                if type(start) is not int or type(count) is not int or start < 0 or count < 0 or start+count > self.B:
                    raise ValueError('public RLC interval outside bearer')
                mask |= ((1 << count)-1) << start
            if complete:
                mask = (1 << self.B)-1
            added = mask.bit_count()-entry.octet_mask.bit_count()
            entry.octet_mask = mask
            if ready <= entry.latest_deadline:
                entry.debt = max(Fraction(0), entry.debt-added)
            if complete:
                entry.active = False
                entry.closed_reason = 'public_radio_protocol_complete__not_CQF_success'
                self.active.discard(ue)
        for ue in tuple(self.active):
            entry = self.entries[ue]
            self._advance(entry, tick)
            if tick >= entry.latest_deadline:
                entry.active = False
                entry.closed_reason = 'public_latest_deadline_exhausted__not_success'
                self.active.remove(ue)
        self.tick = tick
        return self

    def normalized(self, ue):
        entry = self.entries.get(ue)
        return float(entry.debt/self.B) if entry is not None and entry.active else 0.

    def snapshot(self):
        return dict(tick=self.tick, protocol_bytes=self.B, deadline_ticks=self.D,
            source_end_tick=self.source_end, active=sorted(self.active),
            entries={str(ue):dict(request_tick=e.request_tick, accrued_tick=e.accrued_tick,
                latest_deadline=e.latest_deadline, debt=[e.debt.numerator,e.debt.denominator],
                octet_mask=e.octet_mask, active=e.active, closed_reason=e.closed_reason,
                protocol_ids=sorted(e.protocol_ids)) for ue,e in self.entries.items()})


class PublicState(M.PublicState):
    @classmethod
    def promote(cls, public):
        if isinstance(public, cls):
            return public
        if type(public) is not M.PublicState or public.tick != 0 or public.ues:
            raise ValueError('successor requires a fresh public state')
        public.__class__ = cls
        public.request_debt = PublicRequestDebt(protocol_bytes=public.debt.B,
            deadline_ticks=public.debt.D, source_end_tick=public.debt.source_end)
        return public

    def observe(self, tick, records):
        records = tuple(records)
        super().observe(tick, records)
        # Bounds come only from the inherited causal SR/BSR posterior.
        bounds = {row['ue']:self.ues[row['ue']].hi*R.MS+self.debt.D for _,row in records}
        self.request_debt.observe(tick, records, bounds)


def opportunity_rows(public, rows, ues, *, use_vq):
    if not use_vq:
        return rows
    cache = {}
    result = []
    for row, ue in zip(rows, ues):
        if ue is None or row[11] <= 0:
            result.append(row[:21]+(0.,0.,0.))
            continue
        if ue not in cache:
            cache[ue] = public.request_debt.normalized(ue)
        result.append(row[:21]+(cache[ue]*row[11],0.,0.))
    return tuple(result)


def public_features(public, options, *, use_vq):
    rows = L.public_features(public, options, use_vq=False)
    return opportunity_rows(public, rows, [g.ue if g is not None else None for g in options], use_vq=use_vq)


def build_menu(public, *, use_vq):
    if type(use_vq) is not bool:
        raise ValueError('explicit arm required')
    if not use_vq:
        return E.build_menu(public, use_vq=False)
    public.candidates()
    view = copy.copy(public)
    view.law = E.E.AssemblyView(public.law)
    options, scope = E.E._physical_menu(view)
    if isinstance(options, E.E.PhysicalMenu):
        rows = E.bucket_features(view, options, False)
        ues = [ue for ue,_,_,_ in options.buckets]+[None]
        rows = opportunity_rows(view, rows, ues, use_vq=True)
        counts = [len(group) for _,_,_,group in options.buckets]+[1]
    else:
        rows = public_features(view, options, use_vq=True)
        counts = [1]*len(options)
    return options, E.NumericMenu(rows, counts), (public.tick,public.serial), scope


class ScenarioPPO(E.ScenarioPPO):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.feature_names = FEATURE_NAMES
        self.schema_identity = IDENTITY

    def select_menu(self, menu, *, deterministic=False, record=False):
        if self.feature_names != FEATURE_NAMES or self.schema_identity != IDENTITY:
            raise ValueError('VQ successor schema mismatch')
        return L.SharedCandidatePPO.select_menu(self,menu,deterministic=deterministic,record=record)


class ModelPolicy(E.ModelPolicy):
    def choose(self, public):
        start = time.perf_counter()
        options, menu, stamp, scope = build_menu(public,use_vq=self.learner.use_vq)
        self.metrics['menu_and_features_seconds'] += time.perf_counter()-start
        self.metrics['menus'] += 1
        self.metrics['physical_rows'] += menu.size
        self.metrics['unique_rows'] += len(menu.features)
        nonzero = bool(menu.features[:,21:].abs().sum())
        self.metrics['menus_with_nonzero_VQ'] += int(nonzero)
        if menu.size == 1:
            index = 0
            self.metrics['forced_actions'] += 1
        else:
            start = time.perf_counter()
            index,_,_ = self.learner.select_menu(menu,deterministic=self.deterministic,record=self.collect)
            self.metrics['actor_and_record_seconds'] += time.perf_counter()-start
            self.metrics['learned_decisions'] += 1
            self.metrics['learned_menus_with_nonzero_VQ'] += int(nonzero)
            group = menu.inverse[index]
            feature = menu.features[group]
            self.metrics['free_'+('end' if feature[0] else 'small' if feature[1] else 'full')] += 1
            self.metrics['free_positive_available'] += int(bool((menu.features[:,11]>0).any()))
            self.metrics['free_zero_score_with_positive_available'] += int(feature[11]<=0 and bool((menu.features[:,11]>0).any()))
        if stamp != (public.tick,public.serial):
            raise ValueError('state changed during policy selection')
        return options[index]


class LearningEpisode(E.LearningEpisode):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        PublicState.promote(self.public)
        if self.learner is not None:
            self.policy = ModelPolicy(self.learner,collect=self.collect,
                deterministic=kwargs.get('deterministic',True))

    def result(self):
        result = super().result()
        result.update(identity=IDENTITY,feature_schema=FEATURE_NAMES,
            request_debt_closures=dict(Counter(e.closed_reason or 'active' for e in self.public.request_debt.entries.values())))
        return result

    def checkpoint_bytes(self):
        return pickle.dumps(dict(format=IDENTITY,feature_schema=FEATURE_NAMES,
            endpoint=asdict(self.runtime.endpoints),timing=asdict(self.runtime.law),episode=self),protocol=5)

    @classmethod
    def restore_bytes(cls, data):
        bundle = pickle.loads(data)
        if bundle['format'] != IDENTITY or bundle['feature_schema'] != FEATURE_NAMES:
            raise ValueError('explicit successor checkpoint required')
        episode = bundle['episode']
        if not isinstance(episode,cls) or bundle['endpoint'] != asdict(episode.runtime.endpoints) or bundle['timing'] != asdict(episode.runtime.law):
            raise ValueError('checkpoint binding mismatch')
        return episode
