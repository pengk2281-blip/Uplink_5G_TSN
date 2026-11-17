"""Exact public-observer and commitment-index successor for fixed K-J1.

No arrivals, channel samples, business runner or controller execution lives here.
The frozen predictive transition kernel is inherited unchanged.  The observer
consumes append-only public deltas; an affected UE is rebuilt from its public
records when a new grant changes the frozen observer's retrospective inference.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from functools import lru_cache
import heapq

from r20_6g_tsn.research import standard_nr_kj1_controllers_v1 as A
from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
from r20_6g_tsn.research.standard_nr_kj1_optimized_v1 import OptimizedPublicModel
from r20_6g_tsn.research.standard_nr_kj1_minimal_preflight_v1 import (
    MS, PREP, DECODE, Grant, span,
)


def _last_sr(template, tick):
    epoch = tick // MS
    return max((e for e in range(max(0, epoch - 2), epoch + 1)
                if e % 2 == template.sr_phase
                and span(e, template.sr_slot, template.sr_symbol, 1)[1] + DECODE < tick),
               default=-1)


def _rebuild_public_ue(template, ue, history, grants, touched):
    """Same arithmetic and record order as frozen snapshot_from_public."""
    support = set(range(1000))
    status, remaining, audit, pid, ndi = 'unknown', 23, [], 1, 0
    for _, ready, record in sorted(history, key=lambda item: item[0]):
        if record['kind'] == 'SR':
            upper = record['epoch_observed']
            support &= set(range(upper + 1))
            status = 'sr'
            if not touched:
                support &= set(range(max(0, upper - 1), 1000))
            audit.append(('SR', ready))
            continue
        g = grants.get(record.get('grant_id'))
        if record['crc'] == 'OK':
            for bsr in record.get('bsr', ()):
                if bsr['lcg'] != 1:
                    continue
                if bsr['lower_bytes'] > 0:
                    status = 'bsr'
                    upper = g.interval[0] // MS if g else (ready - DECODE) // MS
                    support &= set(range(upper + 1))
                elif g and status in ('sr', 'bsr'):
                    status = 'complete'
            for h in record.get('rlc', ()):
                if h['lcid'] == 4 and h['si'] != 0:
                    status = 'partial'
                    remaining = max(0, 23 - (h['offset'] + h['data_octets']))
                    if g:
                        upper = (g.interval[0] - PREP) // MS
                        lower = g.interval[0] // MS - 1 if h['si'] == 1 else 0
                        support &= set(range(max(0, lower), upper + 1))
            if any(lcid == 4 for lcid, _ in record.get('complete_protocols', ())):
                status, remaining = 'complete', 0
        elif g and status != 'complete':
            audit.append(('ambiguous_CRC_or_DTX', g.interval[0], g.tbs))
        if g:
            pid, ndi = g.pid, 1 - g.ndi
        audit.append(('rx', ready, record['crc'], tuple(
            (h['lcid'], h['si'], h['offset'], h['data_octets'])
            for h in record.get('rlc', ()))))
    return replace(template, ue_ids=(ue,), status=status,
                   birth_support=tuple(sorted(support)), pid=pid, ndi=ndi,
                   rlc_remaining=remaining, history_key=tuple(audit))


class PublicEventObserver:
    """Maintain all10000 public UEs, releasing records strictly at ready<tick.

    Pass only new entries, in the same append order as the frozen public tapes.
    Grant history is already-public commitment history, not a future UE queue.
    Out-of-ready-order append is supported: per-UE replay retains tape order.
    No record is silently dropped; unresolved/future records remain queued.
    """
    def __init__(self):
        self.templates = M.initial_cohorts()
        self._template_for = {ue: i for i, c in enumerate(self.templates) for ue in c.ue_ids}
        self._ordinary = [set(c.ue_ids) for c in self.templates]
        self._ordinary_ids = [c.ue_ids for c in self.templates]
        self._ordinary_version = [0] * len(self.templates)
        self._ordinary_cache = {}
        self._derived, self._normalized = {}, {}
        self._histories, self._record_refs, self._grants = {}, {}, {}
        self._touched = Counter()
        self._pending, self._sequence, self._commitments = [], 0, ()
        self.tick = -1
        self.statistics = Counter(population_initialized=10000)

    def advance(self, tick, new_records=(), new_grant_history=(), *, ideal_sr_complete=True):
        if type(tick) is not int or tick < self.tick:
            raise ValueError('public observer requires nondecreasing integer ticks')
        dirty = set()
        commitments = []
        for entry in new_grant_history:
            g = entry[0]
            previous = self._grants.get(g.grant_id)
            if previous is not None:
                self._touched[previous.ue] -= 1
                dirty.add(previous.ue)
            self._grants[g.grant_id] = g
            self._touched[g.ue] += 1
            dirty.add(g.ue)
            dirty.update(self._record_refs.get(g.grant_id, ()))
            commitments.append(tuple(g.__dict__.items()))
            self.statistics['new_grants'] += 1
        if commitments:
            self._commitments += tuple(commitments)
        for ready, record in new_records:
            if record['ue'] not in self._template_for:
                raise ValueError('public UE outside fixed10000 population')
            heapq.heappush(self._pending, (ready, self._sequence, record))
            self._sequence += 1
            self.statistics['records_received'] += 1
        while self._pending and self._pending[0][0] < tick:
            ready, sequence, record = heapq.heappop(self._pending)
            ue = record['ue']
            self._histories.setdefault(ue, []).append((sequence, ready, record))
            if record.get('grant_id') is not None:
                self._record_refs.setdefault(record['grant_id'], set()).add(ue)
            dirty.add(ue)
            self.statistics['records_released'] += 1
        changed_templates = set()
        for ue in dirty:
            if ue not in self._template_for:
                raise ValueError('public grant UE outside fixed10000 population')
            i = self._template_for[ue]
            specific = bool(self._histories.get(ue)) or self._touched[ue] > 0
            was_ordinary = ue in self._ordinary[i]
            if specific:
                self._ordinary[i].discard(ue)
                history = self._histories.get(ue, ())
                self._derived[ue] = _rebuild_public_ue(
                    self.templates[i], ue, history, self._grants, self._touched[ue] > 0)
                self.statistics['affected_UEs_rebuilt'] += 1
                self.statistics['public_records_replayed_for_affected_UEs'] += len(history)
            else:
                self._ordinary[i].add(ue)
                self._derived.pop(ue, None)
            self._normalized.pop(ue, None)
            if was_ordinary != (not specific):
                changed_templates.add(i)
        for i in changed_templates:
            self._ordinary_ids[i] = tuple(u for u in self.templates[i].ue_ids if u in self._ordinary[i])
            self._ordinary_version[i] += 1
        cohorts, last_by_group = [], {}
        for i, template in enumerate(self.templates):
            group = template.sr_phase, template.sr_slot, template.sr_symbol
            if group not in last_by_group:
                last_by_group[group] = _last_sr(template, tick)
            last = last_by_group[group]
            ids = self._ordinary_ids[i]
            if not ids:
                continue
            key = last, self._ordinary_version[i], bool(ideal_sr_complete)
            cached = self._ordinary_cache.get(i)
            if cached is None or cached[0] != key:
                lower = last + 1 if ideal_sr_complete else 0
                cohort = replace(template, ue_ids=ids, birth_support=tuple(range(lower, 1000)),
                                 last_sr_epoch=last)
                self._ordinary_cache[i] = key, cohort
                self.statistics['ordinary_groups_refreshed'] += 1
            cohorts.append(self._ordinary_cache[i][1])
        for ue, base in self._derived.items():
            group = base.sr_phase, base.sr_slot, base.sr_symbol
            if group not in last_by_group:
                last_by_group[group] = _last_sr(base, tick)
            last = last_by_group[group]
            cached = self._normalized.get(ue)
            if cached is None or cached[0] != last:
                self._normalized[ue] = last, replace(base, last_sr_epoch=last)
                self.statistics['specific_SR_groups_refreshed'] += 1
            cohorts.append(self._normalized[ue][1])
        self.tick = tick
        self.statistics['snapshots'] += 1
        return A.PublicSnapshot(tick, tuple(sorted(cohorts, key=lambda c: c.ue_ids[0])),
                                self._commitments, (M._Forecast(),))


@dataclass(frozen=True)
class _CommitmentIndex:
    grants: tuple
    by_ue: dict
    by_pid: dict
    slot_counts: dict

    def append(self, g):
        by_ue, by_pid, counts = self.by_ue.copy(), self.by_pid.copy(), self.slot_counts.copy()
        by_ue[g.ue] = by_ue.get(g.ue, ()) + (g,)
        by_pid[g.ue, g.pid] = by_pid.get((g.ue, g.pid), ()) + (g,)
        key = g.ue, g.epoch, g.slot
        counts[key] = counts.get(key, 0) + 1
        return _CommitmentIndex(self.grants + (g,), by_ue, by_pid, counts)


class IndexedPublicModel(OptimizedPublicModel):
    """Same ordered menu; cached commitment indexes and physical rows only."""
    def __init__(self):
        super().__init__()
        self._commitment_indexes = OrderedDict()
        self.index_statistics = Counter()

    def commitment_index(self, commitments):
        found = self._commitment_indexes.get(commitments)
        if found is not None:
            self._commitment_indexes.move_to_end(commitments)
            self.index_statistics['hits'] += 1
            return found
        prefix = self._commitment_indexes.get(commitments[:-1]) if commitments else None
        if prefix is not None:
            index = prefix.append(Grant(**dict(commitments[-1])))
            self.index_statistics['incremental_extensions'] += 1
        else:
            index = _CommitmentIndex((), {}, {}, {})
            for fields in commitments:
                index = index.append(Grant(**dict(fields)))
            self.index_statistics['full_index_builds'] += 1
        self._commitment_indexes[commitments] = index
        if len(self._commitment_indexes) > 512:
            self._commitment_indexes.popitem(last=False)
        return index

    @lru_cache(maxsize=128)
    def physical_rows(self, epoch, name, end):
        shapes = [(epoch, sl, s, rb, w) for sl, s, rb, w in self.shapes]
        shapes.extend((epoch + 1, 0, 3, rb, w)
                      for rb, w in [(36, 12)] + [(x, 2) for x in range(36, 48, 2)])
        control_end = span(epoch, 0, {'first': 0, 'middle': 8, 'late': 12}[name])[1]
        usable = []
        for te, sl, s, rb, w in shapes:
            start, finish = span(te, sl, s)
            k2 = 2 * te + sl - 2 * epoch
            if finish + DECODE > end or start - control_end < PREP or k2 not in (0, 1, 2):
                continue
            if sl == 1 and s == 2 and (rb == 0 or (rb == 12 and te % 2 == 0)):
                continue
            usable.append((te, sl, s, rb, w, k2, start, finish))
        return tuple(usable)

    def _indexed_legal(self, index, g):
        if g.slot == 1 and g.symbol == 2 and (g.rb == 0 or (g.rb == 12 and g.epoch % 2 == 0)):
            return False
        if g.ue < 4 and g.pid == 0:
            return False
        same = index.by_ue.get(g.ue, ())
        cg = int(g.slot == 1 and any(u == g.ue for u, _, _ in M.periodic_owner(g.epoch)))
        if index.slot_counts.get((g.ue, g.epoch, g.slot), 0) + cg >= 2:
            return False
        for x in same:
            if max(x.interval[0], g.interval[0]) < min(x.interval[1], g.interval[1]):
                return False
            if x.pid == g.pid and g.control[0] < x.interval[1]:
                return False
            if x.control[1] < g.control[1] and g.interval[0] < x.interval[1]:
                return False
        return True

    @lru_cache(maxsize=512)
    def actions(self, state, end):
        if state.tick >= end:
            return ()
        f = state.token[0]
        if self._has_due(state, state.tick):
            return (A.Action(f'drain_public:{state.tick}:{len(f.pending)}', 'advance',
                             payload=(('next_tick', state.tick),)),)
        option, result = self._occasion(state.tick), []
        if option and f.used < 8:
            epoch, name, _ = option
            index = self.commitment_index(state.commitments)
            usable = []
            for row in self.physical_rows(epoch, name, end):
                te, sl, s, rb, w, k2, start, finish = row
                if any(max(x.interval[0], start) < min(x.interval[1], finish)
                       and max(x.rb, rb) < min(x.rb + x.width, rb + w) for x in index.grants):
                    continue
                usable.append(row)
            for c in state.cohorts:
                if c.status == 'complete':
                    continue
                if c.status == 'recovery' and not c.birth_support:
                    raise M.UnsupportedPublicBelief('ambiguous failed TB existence has no registered posterior')
                for te, sl, s, rb, w, k2, _, _ in usable:
                    if c.status == 'recovery' and (5 if w == 2 else 32) != c.recovery_tbs:
                        continue
                    for ue in c.ue_ids:
                        pid = c.pid
                        if c.status != 'recovery':
                            busy = {x.pid for x in index.by_ue.get(ue, ()) if x.interval[1] > state.tick}
                            choices = [p for p in range(1 if ue < 4 else 0, 16) if p not in busy]
                            if not choices:
                                continue
                            pid = choices[0]
                        previous = index.by_pid.get((ue, pid), ())
                        ndi = 1 - previous[-1].ndi if previous and c.status != 'recovery' else c.ndi
                        ident = f'{state.tick}:{ue}:{te}:{sl}:{s}:{rb}:{w}:{pid}'
                        g = Grant(ident, ue, te, sl, s, rb, w, pid, ndi, epoch, name, k2)
                        if self._indexed_legal(index, g):
                            break
                    else:
                        continue
                    mode = 'retx' if c.status == 'recovery' else 'new'
                    payload = tuple((k, v) for k, v in g.__dict__.items() if k != 'ue') + (('mode', mode), ('rv', 0))
                    result.append(A.Action(ident, 'small' if w == 2 else ('recovery' if mode == 'retx' else 'full'),
                                           (g.ue,), payload))
        result.append(A.Action(f'advance:{state.tick}:{f.used}', 'advance',
                               payload=(('next_tick', self._next_event(state, end)),)))
        return tuple(result)


def technical_cases():
    """Technical equivalence cases; the parent preflight decides when to run."""
    from r20_6g_tsn.research.standard_nr_kj1_shared_preflight_v1 import public_cost_root
    tick, records, history = public_cost_root()
    observer = PublicEventObserver()
    # A record exactly at tau is still unavailable; queued records survive.
    before = observer.advance(records[0][0], records, history)
    assert before == M.snapshot_from_public(records[0][0], records, history)
    state = observer.advance(tick)
    assert state == M.snapshot_from_public(tick, records, history)
    assert sum(len(c.ue_ids) for c in state.cohorts) == 10000
    assert observer.advance(tick + 1) == M.snapshot_from_public(tick + 1, records, history)
    # First touched status retrospectively removes the old never-granted lower bound.
    ue = 5
    sr = (401 * MS + 5496, {'ue': ue, 'kind': 'SR', 'epoch_observed': 401})
    later = Grant('later-touch', ue, 401, 1, 4, 0, 12, 1, 0, 401, 'middle', 1)
    other = PublicEventObserver()
    a = other.advance(tick, (sr,))
    b = other.advance(tick + 1, (), ((later, 'new', 0, 'C'),))
    assert a == M.snapshot_from_public(tick, (sr,), ())
    assert b == M.snapshot_from_public(tick + 1, (sr,), ((later, 'new', 0, 'C'),))
    assert next(c for c in a.cohorts if c.ue_ids == (ue,)).birth_support != next(
        c for c in b.cohorts if c.ue_ids == (ue,)).birth_support
    base, indexed = OptimizedPublicModel(), IndexedPublicModel()
    end = tick + A.HORIZON_TICKS
    menu = base.actions(state, end)
    assert menu == indexed.actions(state, end)
    selected = next(a for a in menu if a.kind == 'full')
    child = base.branches(state, selected, end)[0].next_state
    assert base.actions(child, end) == indexed.actions(child, end)
    assert base.branches(state, selected, end) == indexed.branches(state, selected, end)
    return {'append_only_public_delta_exact': True, 'ready_equal_tick_held': True,
            'first_touch_retrospective_SR_rebuild': True, 'full10000_population': True,
            'same_root_and_occupied_menu': True, 'unchanged_transition_kernel': True,
            'observer_statistics': dict(observer.statistics),
            'index_statistics': dict(indexed.index_statistics)}
