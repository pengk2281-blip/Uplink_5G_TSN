"""Independent causal K-J1 menu/rule; never accepts a private runtime or tape.

Untouched iid UEs are quotiented only by public SR geometry/parity and periodic
role. A report or grant permanently splits a member into a singleton. This is
the frozen canonical representative convention, not a top-K; repeated splitting
keeps every member reachable. The rule/shadow are explicit one-step research
approximations, not true CQF occupancy, exact beliefs, or performance bounds.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
import heapq
import json
import math
from r20_6g_tsn.research.standard_nr_kj1_controllers_v1 import Action, beta_grid_prior
from r20_6g_tsn.research.standard_nr_kj1_minimal_preflight_v1 import (
    Grant, PARENT, MS, PREP, DECODE, FORWARD, CYCLE, EDGES, span)
from r20_6g_tsn.research.standard_nr_kj1_runtime_v1 import periodic_owner

CHARGED_END = 1005 * MS
PUBLIC_KEYS = frozenset(('ue', 'kind', 'grant_id', 'crc', 'bsr', 'rlc',
    'complete_protocols', 'receive_tick', 'pid', 'duplicate_HARQ', 'epoch_observed'))
FEATURE_NAMES = (
    'kind_small', 'kind_full', 'kind_recovery', 'kind_wait',
    'status_unknown', 'status_sr', 'status_bsr', 'status_partial',
    'epoch_fraction', 'epoch_phase', 'tx_delay_2ms', 'resource_24',
    'remaining_DCI_fraction', 'public_equivalence_log_fraction',
    'last_SR_age_2ms', 'last_report_age_2ms', 'reported_remaining_fraction',
    'pending_UE_grants_fraction', 'periodic_UE', 'shadow_finish_delay_2ms',
    'public_ready_probability', 'public_complete_probability',
    'public_probe_then_complete_probability', 'one_step_efficiency')

class CausalScopeExit(RuntimeError):
    """Unrepresented event; never a business failure or reward."""

@dataclass
class _UE:
    ue: int
    periodic_role: str = ''
    status: str = 'unknown'
    first_sr: int = -1
    last_sr: int = -1
    last_report: int = -1
    born_low: int = 0
    born_high: int = 999
    remaining: int = 23
    grants: int = 0
    recoveries: dict = field(default_factory=dict)

@dataclass(frozen=True)
class PublicClass:
    ue_ids: tuple[int, ...]
    sr_phase: int
    sr_slot: int
    sr_symbol: int
    periodic_role: str = ''

def control_ticks(charged_end_tick=CHARGED_END):
    for epoch in range((charged_end_tick + MS - 1) // MS):
        for symbol in (0, 8, 12):
            tick = epoch * MS + EDGES[symbol]
            if tick < charged_end_tick and not (epoch % 20 == 0 and symbol == 8):
                yield tick

def _occasion(tick):
    epoch, offset = divmod(tick, MS)
    for name, symbol in (('first', 0), ('middle', 8), ('late', 12)):
        if offset == EDGES[symbol] and not (epoch % 20 == 0 and symbol == 8):
            return epoch, name, symbol
    return None

class CausalAdapter:
    def __init__(self, *, charged_end_tick=CHARGED_END, guard=None):
        self.parent = json.loads(PARENT.read_text(encoding='utf-8'))
        self.charged_end_tick, self.guard = charged_end_tick, guard
        self.shapes = tuple((x['slot'], x['start_symbol'], x['start_PRB'], x['PRBs'])
                            for x in self.parent['late_full_TBs'])
        cells = [(x['slot'], s) for x in self.parent['SR']['ranges'] for s in x['symbols']
                 for _ in range(x['PRB_inclusive'][0], x['PRB_inclusive'][1] + 1)]
        groups = defaultdict(list)
        self._geometry = {}
        for ue in range(10000):
            slot, symbol = cells[(ue // 2) // 12]
            role = ('A0', 'A1', 'B0', 'B1')[ue] if ue < 4 else ''
            key = ue % 2, slot, symbol, role
            groups[key].append(ue)
            self._geometry[ue] = key
        self._groups = {key: tuple(ids) for key, ids in sorted(groups.items())}
        self._untouched = {key: set(ids) for key, ids in self._groups.items()}
        self._states, self._grants, self._entries = {}, {}, {}
        self._tb_origins = {}
        self._by_ue = defaultdict(list)
        self._by_pid = {}
        self._active = []
        self._acknowledged, self._completed_protocols = set(), set()
        self._pending_records, self._sequence = [], 0
        self._shadow_load, self.shadow_audit = {}, []
        self.tick, self.used = -1, 0
        self.statistics = Counter(population_initialized=10000)
        cumulative = [0.0]
        for value in beta_grid_prior():
            cumulative.append(cumulative[-1] + value)
        self._source_cdf = tuple(cumulative)
        self._cached_menu = None
        self._action_class, self._later_cache = {}, {}

    def _check(self):
        if self.guard is not None:
            self.guard()

    def _touch(self, ue):
        if type(ue) is not int or ue not in self._geometry:
            raise CausalScopeExit('public_UE_outside_fixed10000')
        if ue not in self._states:
            key = self._geometry[ue]
            self._untouched[key].discard(ue)
            self._states[ue] = _UE(ue, key[3])
        return self._states[ue]

    def _register(self, tick, entries):
        for entry in entries:
            self._check()
            grant, mode, rv, rnti = entry
            if grant.control[0] > tick or grant.interval[1] > self.charged_end_tick:
                raise CausalScopeExit('future_public_grant_or_outside_charged_end')
            if grant.grant_id in self._entries:
                if self._entries[grant.grant_id] != entry:
                    raise CausalScopeExit('public_grant_identity_changed')
                continue
            if mode not in ('new', 'retx') or rnti != 'C':
                raise CausalScopeExit('unregistered_public_dynamic_grant')
            previous = self._by_pid.get((grant.ue, grant.pid))
            if mode == 'retx':
                if previous is None:
                    raise CausalScopeExit('retransmission_without_public_origin')
                self._tb_origins[grant.grant_id] = self._tb_origins[previous.grant_id]
            else:
                self._tb_origins[grant.grant_id] = grant
            self._entries[grant.grant_id] = entry
            self._grants[grant.grant_id] = grant
            self._by_ue[grant.ue].append(grant)
            self._by_pid[grant.ue, grant.pid] = grant
            self._active.append(grant)
            state = self._touch(grant.ue)
            state.grants += 1
            state.recoveries.pop(grant.pid, None)
            self.statistics['public_grants_registered'] += 1

    def shadow_finish(self, tx_finish, *, book=False):
        """Old public FIFO geometry, separated from expected timely scoring."""
        finish = ((tx_finish + DECODE + FORWARD) // CYCLE + 2) * CYCLE
        while True:
            epoch = finish // MS
            periodic = len(periodic_owner(epoch)) if finish - epoch * MS == 26880 else 0
            if self._shadow_load.get(finish, 0) + periodic < 3:
                break
            finish += CYCLE
        if book:
            self._shadow_load[finish] = self._shadow_load.get(finish, 0) + 1
        return finish

    def _receive(self, ready, record):
        state = self._touch(record['ue'])
        if record['kind'] == 'SR':
            epoch = record['epoch_observed']
            if state.first_sr < 0:
                state.first_sr = ready
                if not state.periodic_role:
                    if state.grants == 0:
                        state.born_low = max(state.born_low, max(0, epoch - 1))
                    state.born_high = min(state.born_high, epoch)
            state.last_sr = ready
            if state.status == 'unknown' and not state.periodic_role:
                state.status = 'sr'
            return
        if record['kind'] != 'PUSCH':
            raise CausalScopeExit('unknown_actual_public_record_kind')
        state.last_report = ready
        grant = self._grants.get(record.get('grant_id'))
        if grant is not None:
            if grant.interval[1] + DECODE != ready:
                raise CausalScopeExit('actual_public_feedback_time_mismatch')
            self._acknowledged.add(grant.grant_id)
        if record.get('crc') != 'OK':
            # Do not infer whether a failed/DTX TB exists. The legal same-TB
            # action retains PID/NDI/TBS and may skip in the actual runtime.
            if grant is not None and self._by_pid.get((grant.ue, grant.pid)) == grant:
                state.recoveries[grant.pid] = grant
            return
        if grant is not None:
            state.recoveries.pop(grant.pid, None)
        for bsr in record.get('bsr', ()):
            if bsr['lcg'] != 1 or state.status == 'complete':
                continue
            if bsr['lower_bytes'] > 0:
                state.status = 'bsr'
                upper = grant.interval[0] // MS if grant else (ready - DECODE) // MS
                state.born_high = min(state.born_high, upper)
            elif grant is not None and state.status in ('sr', 'bsr'):
                state.status = 'complete'
        for header in record.get('rlc', ()):
            if header['lcid'] == 4 and header['si'] != 0:
                state.status = 'partial'
                state.remaining = max(0, 23 - (header['offset'] + header['data_octets']))
                if grant is not None:
                    origin = self._tb_origins[grant.grant_id]
                    state.born_high = min(state.born_high, (origin.interval[0] - PREP) // MS)
                    if header['si'] == 1:
                        state.born_low = max(state.born_low, origin.interval[0] // MS - 1)
        for lcid, sn in record.get('complete_protocols', ()):
            key = record['ue'], lcid, sn
            if key in self._completed_protocols:
                continue
            self._completed_protocols.add(key)
            if lcid != 4:
                self.statistics['periodic_completions_not_double_booked'] += 1
                continue
            state.status, state.remaining = 'complete', 0
            if grant is not None:
                tx_finish = grant.interval[1]
            elif str(record.get('grant_id', '')).startswith('CG:'):
                tx_finish = span(int(record['grant_id'].split(':')[1]), 1, 2)[1]
            else:
                raise CausalScopeExit('public_completion_transmission_time_unknown')
            if tx_finish + DECODE != ready:
                raise CausalScopeExit('public_completion_time_mismatch')
            finish = self.shadow_finish(tx_finish, book=True)
            self.shadow_audit.append({'ue': state.ue, 'lcid': lcid,
                'pdcp_sn': sn, 'receive_tick': ready, 'shadow_finish_tick': finish})
            self.statistics['event_completions_shadow_booked'] += 1

    def observe(self, tick, new_records=(), new_grant_history=()):
        if type(tick) is not int or tick < self.tick:
            raise CausalScopeExit('public_time_reversal')
        self._register(tick, tuple(new_grant_history))
        for ready, record in new_records:
            if set(record) - PUBLIC_KEYS or ready < self.tick:
                raise CausalScopeExit('private_field_or_late_public_append')
            heapq.heappush(self._pending_records, (ready, self._sequence, dict(record)))
            self._sequence += 1
        while self._pending_records and self._pending_records[0][0] < tick:
            ready, _, record = heapq.heappop(self._pending_records)
            self._receive(ready, record)
            self.statistics['actual_public_records_reconciled'] += 1
        for grant in self._active:
            if grant.interval[1] + DECODE < tick and grant.grant_id not in self._acknowledged:
                raise CausalScopeExit('due_actual_public_feedback_missing')
        self._active = [g for g in self._active if g.interval[1] + DECODE >= tick]
        self._shadow_load = {t: n for t, n in self._shadow_load.items() if t > tick}
        self.tick = tick
        occasion = _occasion(tick)
        self.used = (sum((g.dci_epoch, g.occasion) == occasion[:2]
                         for g in self._active) if occasion else 0)
        if self.used > 8:
            raise CausalScopeExit('more_than8_DCI_in_one_occasion')
        self._cached_menu = None
        self._later_cache.clear()
        self.statistics['public_observations'] += 1
        return self

    def classes(self):
        result = []
        for key, original in self._groups.items():
            ids = tuple(ue for ue in original if ue in self._untouched[key])
            if ids:
                result.append(PublicClass(ids, *key))
        for ue in self._states:
            result.append(PublicClass((ue,), *self._geometry[ue]))
        return tuple(sorted(result, key=lambda c: c.ue_ids[0]))

    @lru_cache(maxsize=128)
    def _rows(self, epoch, name, end):
        shapes = [(epoch, sl, sy, rb, width) for sl, sy, rb, width in self.shapes]
        shapes.extend((epoch + 1, 0, 3, rb, width)
                      for rb, width in [(36, 12)] + [(x, 2) for x in range(36, 48, 2)])
        control_end = span(epoch, 0, {'first': 0, 'middle': 8, 'late': 12}[name])[1]
        result = []
        for te, sl, sy, rb, width in shapes:
            start, finish = span(te, sl, sy)
            k2 = 2 * te + sl - 2 * epoch
            if finish + DECODE > end or finish > self.charged_end_tick:
                continue
            if start - control_end < PREP or k2 not in (0, 1, 2):
                continue
            if sl == 1 and sy == 2 and (rb == 0 or (rb == 12 and te % 2 == 0)):
                continue
            result.append((te, sl, sy, rb, width, k2, start, finish))
        return tuple(result)

    def _legal(self, grant):
        if grant.ue < 4 and grant.pid == 0:
            return False
        same = self._by_ue.get(grant.ue, ())
        cg = int(grant.slot == 1 and any(u == grant.ue for u, _, _ in periodic_owner(grant.epoch)))
        if sum(x.epoch == grant.epoch and x.slot == grant.slot for x in same) + cg >= 2:
            return False
        for old in same:
            if max(old.interval[0], grant.interval[0]) < min(old.interval[1], grant.interval[1]):
                return False
            if old.pid == grant.pid and grant.control[0] < old.interval[1]:
                return False
            if old.control[1] < grant.control[1] and grant.interval[0] < old.interval[1]:
                return False
        return True

    def _next_control(self):
        for epoch in range(max(0, self.tick // MS), self.tick // MS + 2):
            for symbol in (0, 8, 12):
                tick = epoch * MS + EDGES[symbol]
                if self.tick < tick < self.charged_end_tick and not (epoch % 20 == 0 and symbol == 8):
                    return tick
        return self.charged_end_tick

    def menu(self):
        if self._cached_menu is not None:
            return self._cached_menu
        occasion, result = _occasion(self.tick), []
        self._action_class = {}
        if occasion and self.used < 8 and self.tick < self.charged_end_tick:
            epoch, name, _ = occasion
            rows = []
            for row in self._rows(epoch, name, self.tick + 2 * MS):
                _, _, _, rb, width, _, start, finish = row
                if not any(max(g.interval[0], start) < min(g.interval[1], finish)
                           and max(g.rb, rb) < min(g.rb + g.width, rb + width) for g in self._active):
                    rows.append(row)
            for cohort in self.classes():
                self._check()
                state = self._states.get(cohort.ue_ids[0])
                if state is not None and state.status == 'complete':
                    continue
                for te, sl, sy, rb, width, k2, _, _ in rows:
                    for ue in cohort.ue_ids:
                        busy = {g.pid for g in self._by_ue.get(ue, ()) if g.interval[1] > self.tick}
                        choices = [p for p in range(1 if ue < 4 else 0, 16) if p not in busy]
                        if not choices:
                            continue
                        pid = choices[0]
                        previous = self._by_pid.get((ue, pid))
                        ndi = 1 - previous.ndi if previous is not None else 0
                        ident = f'{self.tick}:{ue}:{te}:{sl}:{sy}:{rb}:{width}:{pid}'
                        grant = Grant(ident, ue, te, sl, sy, rb, width, pid, ndi, epoch, name, k2)
                        if self._legal(grant):
                            break
                    else:
                        continue
                    payload = tuple((k, v) for k, v in grant.__dict__.items() if k != 'ue') + (('mode', 'new'), ('rv', 0))
                    result.append(Action(ident, 'small' if width == 2 else 'full', (ue,), payload))
                    self._action_class[ident] = cohort
                    if state is None:
                        continue
                    for old in state.recoveries.values():
                        if old.tbs != (5 if width == 2 else 32):
                            continue
                        rid = ident + f':retx:{old.pid}'
                        retry = Grant(rid, ue, te, sl, sy, rb, width, old.pid, old.ndi, epoch, name, k2)
                        if not self._legal(retry):
                            continue
                        rp = tuple((k, v) for k, v in retry.__dict__.items() if k != 'ue') + (('mode', 'retx'), ('rv', 0))
                        result.append(Action(rid, 'recovery', (ue,), rp))
                        self._action_class[rid] = cohort
        result.append(Action(f'advance:{self.tick}:{self.used}', 'advance',
                             payload=(('next_tick', self._next_control()),)))
        self._cached_menu = tuple(result)
        self.statistics['menus_built'] += 1
        self.statistics['menu_candidates_built'] += len(result)
        return self._cached_menu

    def commit(self, action):
        if action.kind == 'advance' or action not in self.menu():
            raise CausalScopeExit('nonmenu_or_wait_commit')
        values = dict(action.payload)
        mode, rv = values.pop('mode'), values.pop('rv')
        values['ue'] = action.ue_ids[0]
        self._register(self.tick, ((Grant(**values), mode, rv, 'C'),))
        self.used += 1
        self._cached_menu = None
        self._later_cache.clear()
        return self

    def _last_negative_SR(self, cohort):
        epoch = self.tick // MS
        return max((e for e in range(max(0, epoch - 2), epoch + 1)
                    if e % 2 == cohort.sr_phase and
                    span(e, cohort.sr_slot, cohort.sr_symbol, 1)[1] + DECODE < self.tick), default=-1)

    def _interval_probability(self, lo, hi, lower, upper):
        # This simple inherited-source interval statistic is public to BOTH
        # policies. It is not a full posterior of buffers/HARQ/mixed-LCG state.
        lo, hi = max(0, lo), min(999, hi)
        denominator = self._source_cdf[hi + 1] - self._source_cdf[lo] if lo <= hi else 0
        left, right = max(lo, lower), min(hi, upper)
        if denominator <= 0 or left > right:
            return 0.0
        return max(0.0, min(1.0, (self._source_cdf[right + 1] - self._source_cdf[left]) / denominator))

    def _marginal_probability(self, ue, lo, hi, lower, upper):
        """Remove public pending service coverage of the same single event.

        Only nonperiodic UEs qualify: mixed-LCG full grants may instead carry
        periodic data. Union intervals avoid counting two promises twice. This
        is conditional one-step ideal-service accounting, not actual delivery.
        """
        result = self._interval_probability(lo, hi, lower, upper)
        if ue < 4 or lower > upper:
            return result
        intervals = []
        for grant in self._by_ue.get(ue, ()):
            if grant.grant_id in self._acknowledged or grant.tbs != 32:
                continue
            origin = self._tb_origins[grant.grant_id]
            left = max(lower, (self.shadow_finish(grant.interval[1]) - 2 * MS + MS - 1) // MS)
            right = min(upper, (origin.interval[0] - PREP) // MS)
            if left <= right:
                intervals.append((left, right))
        merged = []
        for left, right in sorted(intervals):
            if merged and left <= merged[-1][1] + 1:
                merged[-1] = merged[-1][0], max(merged[-1][1], right)
            else:
                merged.append((left, right))
        for left, right in merged:
            result -= self._interval_probability(lo, hi, left, right)
        return max(0.0, result)

    def _later_full_finish(self, report_ready):
        """Unreserved next full opportunity; one-step heuristic, not a plan."""
        if report_ready in self._later_cache:
            return self._later_cache[report_ready]
        answer = None
        for epoch in range(report_ready // MS, report_ready // MS + 3):
            for name, symbol in (('first', 0), ('middle', 8), ('late', 12)):
                control = epoch * MS + EDGES[symbol]
                if control <= report_ready or control >= self.charged_end_tick or (epoch % 20 == 0 and symbol == 8):
                    continue
                for row in self._rows(epoch, name, min(self.charged_end_tick, report_ready + 2 * MS)):
                    _, _, _, rb, width, _, start, finish = row
                    if width != 12 or any(max(g.interval[0], start) < min(g.interval[1], finish)
                        and max(g.rb, rb) < min(g.rb + g.width, rb + width) for g in self._active):
                        continue
                    completed = self.shadow_finish(finish)
                    answer = completed if answer is None else min(answer, completed)
        self._later_cache[report_ready] = answer
        return answer

    def features(self, actions=None):
        actions = self.menu() if actions is None else actions
        result = []
        for action in actions:
            self._check()
            if action.kind == 'advance':
                row = [0.0] * len(FEATURE_NAMES)
                row[3], row[8], row[9] = 1.0, self.tick / (1000 * MS), (self.tick % MS) / MS
                row[12] = (8 - self.used) / 8
                result.append(tuple(row))
                continue
            cohort = self._action_class[action.action_id]
            state = self._states.get(action.ue_ids[0])
            status = state.status if state is not None else 'unknown'
            values = dict(action.payload)
            start, finish = span(values['epoch'], values['slot'], values['symbol'])
            shadow = self.shadow_finish(finish)
            lo, hi = ((state.born_low, state.born_high) if state else
                      (max(0, self._last_negative_SR(cohort) + 1), 999))
            if values['mode'] == 'retx':
                original = self._tb_origins[self._by_pid[action.ue_ids[0], values['pid']].grant_id]
                latest_ready = (original.interval[0] - PREP) // MS
            else:
                latest_ready = (start - PREP) // MS
            ready = self._interval_probability(lo, hi, 0, latest_ready)
            earliest_timely = (shadow - 2 * MS + MS - 1) // MS
            complete = self._marginal_probability(action.ue_ids[0], lo, hi, earliest_timely, latest_ready)
            probe = 0.0
            is_report = (action.kind == 'small' or
                         (action.kind == 'recovery' and values['width'] == 2))
            if is_report and status not in ('partial', 'complete'):
                later = self._later_full_finish(finish + DECODE)
                if later is not None:
                    probe = self._marginal_probability(action.ue_ids[0], lo, hi,
                        (later - 2 * MS + MS - 1) // MS, latest_ready)
                if any(g.grant_id not in self._acknowledged and g.tbs == 5
                       and g.interval[1] + DECODE <= finish + DECODE
                       for g in self._by_ue.get(action.ue_ids[0], ())):
                    probe = 0.0
            resource = values['width'] * 2
            # Probe reserves its 4 units now, and a future 24-unit service only
            # on the positive branch. No future capacity success is guaranteed.
            score = probe / (resource + 24 * ready) if is_report else complete / resource
            pending = sum(g.interval[1] + DECODE >= self.tick for g in self._by_ue.get(action.ue_ids[0], ()))
            last_sr = state.last_sr if state else -1
            last_report = state.last_report if state else -1
            row = (
                float(action.kind == 'small'), float(action.kind == 'full'),
                float(action.kind == 'recovery'), 0.0,
                *(float(status == name) for name in ('unknown', 'sr', 'bsr', 'partial')),
                self.tick / (1000 * MS), (self.tick % MS) / MS,
                (start - self.tick) / (2 * MS), resource / 24,
                (8 - self.used) / 8, math.log1p(len(cohort.ue_ids)) / math.log1p(10000),
                min(1.0, (self.tick - last_sr) / (2 * MS)) if last_sr >= 0 else 1.0,
                min(1.0, (self.tick - last_report) / (2 * MS)) if last_report >= 0 else 1.0,
                (state.remaining if state else 23) / 23, pending / 2,
                float(bool(cohort.periodic_role)), (shadow - self.tick) / (2 * MS),
                ready, complete, probe, score * 24)
            if len(row) != len(FEATURE_NAMES) or not all(math.isfinite(x) for x in row):
                raise CausalScopeExit('invalid_public_feature_row')
            result.append(tuple(row))
        return tuple(result)

    def rule_select(self, actions=None, feature_rows=None):
        """Causal one-step efficiency, then completion, urgency, public order."""
        actions = self.menu() if actions is None else actions
        rows = self.features(actions) if feature_rows is None else feature_rows
        if len(actions) != len(rows) or not actions:
            raise CausalScopeExit('rule_menu_feature_mismatch')
        best = max(range(len(actions)), key=lambda i: (
            rows[i][-1], rows[i][21], -rows[i][17], -rows[i][19], -i))
        return actions[best]


def technical_cases(*, guard=None):
    """Bounded hand-built fixtures; root owns the single package runtime."""
    from r20_6g_tsn.research.standard_nr_kj1_shared_preflight_v1 import public_cost_root
    tick, records, history = public_cost_root()
    adapter = CausalAdapter(guard=guard)
    adapter.observe(tick, records, history)
    menu = adapter.menu()
    assert len(menu) == 817, ('frozen_first_root_menu_count', len(menu))
    assert {a.kind for a in menu} == {'small', 'full', 'advance'}
    # Check every first-root physical grant against the shared actual ledger;
    # reading its already-frozen profile does not adopt a new capability value.
    from r20_6g_tsn.research.standard_nr_kj1_runtime_v1 import PROFILE, SharedLedger
    profile = json.loads(PROFILE.read_text(encoding='utf-8'))
    for action in menu:
        if guard is not None:
            guard()
        if action.kind == 'advance':
            continue
        ledger = SharedLedger(adapter.parent, profile)
        for entry in history:
            ledger.admit(entry[0])
        fields = dict(action.payload)
        fields.pop('mode')
        fields.pop('rv')
        fields['ue'] = action.ue_ids[0]
        ledger.admit(Grant(**fields))
    classes = adapter.classes()
    assert sum(len(c.ue_ids) for c in classes) == 10000
    assert len({u for c in classes for u in c.ue_ids}) == 10000
    assert all(len(c.ue_ids) == 1 for c in classes if c.periodic_role)
    rows = adapter.features(menu)
    assert len(rows) == len(menu) and all(len(r) == len(FEATURE_NAMES) for r in rows)
    assert adapter.rule_select(menu, rows) in menu
    # Equal public records give identical features regardless of any private
    # state (none is accepted by the adapter API).
    copy = CausalAdapter(guard=guard)
    copy.observe(tick, records, history)
    assert copy.menu() == menu and copy.features(menu) == rows
    ordinary = next(c for c in classes if len(c.ue_ids) > 1)
    chosen = next(a for a in menu if a.ue_ids and a.ue_ids[0] == ordinary.ue_ids[0])
    adapter.commit(chosen)
    assert adapter.used == 1
    assert any(c.ue_ids == (chosen.ue_ids[0],) for c in adapter.classes())
    assert any(ordinary.ue_ids[1] in c.ue_ids and chosen.ue_ids[0] not in c.ue_ids
               for c in adapter.classes())
    # Strict observation release, actual cancellation, and same-TB recovery.
    r = CausalAdapter(guard=guard)
    r.observe(0)
    full = next(a for a in r.menu() if a.kind == 'full' and a.ue_ids[0] >= 4)
    r.commit(full)
    assert r._marginal_probability(full.ue_ids[0], 0, 999, 0, 0) == 0.0
    payload = dict(full.payload)
    receipt = span(payload['epoch'], payload['slot'], payload['symbol'])[1] + DECODE
    failure = {'ue': full.ue_ids[0], 'kind': 'PUSCH', 'grant_id': payload['grant_id'],
               'pid': payload['pid'], 'crc': 'FAIL_OR_DTX', 'bsr': (), 'rlc': (), 'complete_protocols': ()}
    r.observe(receipt, ((receipt, failure),))
    assert not r._states[full.ue_ids[0]].recoveries
    r.observe(receipt + 1)
    assert r._states[full.ue_ids[0]].recoveries
    next_tick = next(t for t in control_ticks() if t > receipt)
    r.observe(next_tick)
    retries = [a for a in r.menu() if a.kind == 'recovery' and a.ue_ids == full.ue_ids]
    assert retries
    assert all(dict(a.payload)['pid'] == payload['pid'] and
               dict(a.payload)['ndi'] == payload['ndi'] and
               dict(a.payload)['width'] == payload['width'] for a in retries)
    rejected = False
    try:
        CausalAdapter(guard=guard).observe(0, ((0, {'ue': 8, 'kind': 'SR', 'generation_tick': 0}),))
    except CausalScopeExit:
        rejected = True
    assert rejected
    return {'canonical_frozen_root817': True, 'all10000_public_members': True,
            'all816_root_grants_accepted_by_actual_ledger': True,
            'periodic_distinct_and_touch_split': True, 'complete_small_full_wait_menu': True,
            'same_features_rule_and_learner': True, 'strict_public_ready_boundary': True,
            'ambiguous_failure_retains_legal_same_TB_recovery': True,
            'pending_single_event_service_not_double_counted': True,
            'private_field_rejected': True, 'no_predictive_branch_or_CQF_truth': True}
