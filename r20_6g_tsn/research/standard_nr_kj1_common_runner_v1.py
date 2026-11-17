"""Minimal shared K-J1 episode wiring and persistent public carry state.

No run occurs on import.  ``run`` requires explicit business authorization and
finite limits; the current parent preflight uses finite technical fixtures only.
The public CQF carry is the old causal FIFO approximation, never EDF truth.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import heapq
import math
import time
import tracemalloc

from r20_6g_tsn.research import standard_nr_kj1_controllers_v1 as A
from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
from r20_6g_tsn.research import standard_nr_kj1_optimized_v1 as O
from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
from r20_6g_tsn.research.standard_nr_kj1_incremental_model_v1 import (
    IndexedPublicModel, PublicEventObserver, _last_sr)
from r20_6g_tsn.research.standard_nr_kj1_terminal_kernel_v1 import TerminalKernelMixin

MS, DECODE = M.MS, M.DECODE
CHARGED_END = 1005 * MS
CLASSES = ('A0', 'A1', 'B0', 'B1', 'E2')
EXPECTED_COUNTS = dict(zip(CLASSES, (500, 500, 250, 250, 10000)))
PUBLIC_KEYS = frozenset(('ue', 'kind', 'grant_id', 'crc', 'bsr', 'rlc',
                        'complete_protocols', 'receive_tick', 'pid',
                        'duplicate_HARQ', 'epoch_observed'))


class PublicCarryScopeExit(RuntimeError):
    """A public transition cannot be represented without inventing feedback."""


class CommonPublicModel(TerminalKernelMixin, IndexedPublicModel):
    """Frozen rule predictor plus the common finite physical-budget boundary."""
    def __init__(self, *, charged_end_tick=CHARGED_END):
        super().__init__()
        self.charged_end_tick = charged_end_tick

    def actions(self, state, end):
        if state.tick >= self.charged_end_tick:
            if state.tick >= end:
                return ()
            return (A.Action(f'charged_end:{state.tick}', 'advance',
                             payload=(('next_tick', end),)),)
        result = []
        for action in super().actions(state, end):
            if action.kind == 'advance':
                values = dict(action.payload)
                values['next_tick'] = min(values['next_tick'], self.charged_end_tick)
                result.append(replace(action, payload=tuple(values.items())))
                continue
            fields = dict(action.payload)
            finish = M.span(fields['epoch'], fields['slot'], fields['symbol'])[1]
            if finish <= self.charged_end_tick:
                result.append(action)
        return tuple(result)

    @lru_cache(maxsize=1024)
    def branches(self, state, action, end):
        # A coarse public state which does not use periodic-UE SR as evidence
        # for LCG1. Probability one here means ignoring the ambiguous report,
        # not assuming reception or inventing an LCG-mixture likelihood.
        if action.kind == 'advance':
            tick = dict(action.payload)['next_tick']
            forecast = state.token[0]
            due = any(t <= tick if kind == 'delivery' else t < tick
                      for t, kind, _ in forecast.pending)
            if not due:
                for cohort in state.cohorts:
                    epochs = [e for e in range(max(0, tick//MS-2), tick//MS+1)
                              if e % 2 == cohort.sr_phase and e > cohort.last_sr_epoch
                              and M.span(e, cohort.sr_slot, cohort.sr_symbol, 1)[1] + DECODE < tick]
                    if cohort.status not in ('unknown', 'sr') or not epochs:
                        continue
                    if cohort.periodic_role:
                        self.fresh_branch_computations += 1
                        if self.fresh_branch_computations > self.max_branch_computations:
                            raise A.BudgetExhausted('shared_model_transition_computations')
                        updated = replace(cohort, last_sr_epoch=min(epochs))
                        used = 0 if self._occasion(tick) and tick > state.tick else forecast.used
                        child = replace(state, tick=tick,
                                        cohorts=M._cohort_replace(state, cohort, (updated,)),
                                        token=(replace(forecast, used=used),))
                        return (A.Branch(1.0, child, 0.0, 'periodic_SR_ignored_as_event_evidence'),)
                    break
        return super().branches(state, action, end)


def control_ticks(charged_end_tick=CHARGED_END):
    """Half-open actual control domain; no new control at the final endpoint."""
    for epoch in range((charged_end_tick + MS - 1) // MS):
        for symbol in (0, 8, 12):
            tick = epoch * MS + M.EDGES[symbol]
            if tick < charged_end_tick and not (epoch % 20 == 0 and symbol == 8):
                yield tick


def _control_key(tick):
    epoch = tick // MS
    candidates = [(e, name, e * MS + M.EDGES[s])
                  for e in range(max(0, epoch - 1), epoch + 1)
                  for name, s in (('first', 0), ('middle', 8), ('late', 12))
                  if e * MS + M.EDGES[s] <= tick and not (e % 20 == 0 and s == 8)]
    return max(candidates, key=lambda x: x[2])[:2] if candidates else None


def _common_rebuild_public_ue(template, ue, history, grants, touched):
    """Conservative successor inference; no new observation permission.

    Repeated pending SR is not a new event.  A periodic UE's SR can be LCG0,
    hence it never supplies event-age evidence.  LCG1 BSR/RLC remain evidence.
    """
    support = set(range(1000))
    status, remaining, audit, pid, ndi = 'unknown', 23, [], 1, 0
    seen_sr = False
    for _, ready, record in sorted(history, key=lambda item: item[0]):
        if record['kind'] == 'SR':
            if template.periodic_role:
                audit.append(('SR_ambiguous_periodic_or_event_LCG', ready))
                continue
            upper = record['epoch_observed']
            support &= set(range(upper + 1))
            if not touched and not seen_sr:
                support &= set(range(max(0, upper - 1), 1000))
            seen_sr = True
            if status == 'unknown':
                status = 'sr'
            audit.append(('SR', ready))
            continue
        grant = grants.get(record.get('grant_id'))
        if record.get('crc') == 'OK':
            for bsr in record.get('bsr', ()):
                if bsr['lcg'] != 1:
                    continue
                if bsr['lower_bytes'] > 0:
                    status = 'bsr'
                    upper = grant.interval[0] // MS if grant else (ready - DECODE) // MS
                    support &= set(range(upper + 1))
                elif grant and status in ('sr', 'bsr'):
                    status = 'complete'
            for header in record.get('rlc', ()):
                if header['lcid'] == 4 and header['si'] != 0:
                    status = 'partial'
                    remaining = max(0, 23 - (header['offset'] + header['data_octets']))
                    if grant:
                        upper = (grant.interval[0] - M.PREP) // MS
                        lower = grant.interval[0] // MS - 1 if header['si'] == 1 else 0
                        support &= set(range(max(0, lower), upper + 1))
            if any(lcid == 4 for lcid, _ in record.get('complete_protocols', ())):
                status, remaining = 'complete', 0
        elif grant and status != 'complete':
            audit.append(('ambiguous_CRC_or_DTX', grant.interval[0], grant.tbs))
        if grant:
            pid, ndi = grant.pid, 1 - grant.ndi
        audit.append(('rx', ready, record.get('crc'), tuple(
            (h['lcid'], h['si'], h['offset'], h['data_octets']) for h in record.get('rlc', ()))))
    return replace(template, ue_ids=(ue,), status=status,
                   birth_support=tuple(sorted(support)), pid=pid, ndi=ndi,
                   rlc_remaining=remaining, history_key=tuple(audit))


class CommonPublicEventObserver(PublicEventObserver):
    """Carry the old public tape implementation with explicit safe inference.

    This is a declared successor correction, not bitwise equivalence with the
    frozen cold observer on repeated or periodic-only SR histories.
    """
    def __init__(self):
        super().__init__()
        self._common_cache = {}

    def advance(self, tick, new_records=(), new_grant_history=(), *, ideal_sr_complete=True):
        if not ideal_sr_complete:
            raise PublicCarryScopeExit('nonideal_SR_inference_has_no_registered_likelihood')
        raw = super().advance(tick, new_records, new_grant_history,
                              ideal_sr_complete=ideal_sr_complete)
        ues = set(self._histories) | {u for u, n in self._touched.items() if n > 0} | {0, 1, 2, 3}
        values = [c for c in raw.cohorts if not any(u in ues for u in c.ue_ids)]
        for ue in sorted(ues):
            template = self.templates[self._template_for[ue]]
            history = self._histories.get(ue, ())
            key = len(history), self._touched[ue], _last_sr(template, tick)
            cached = self._common_cache.get(ue)
            if cached is None or cached[0] != key:
                updated = _common_rebuild_public_ue(template, ue, history,
                                                     self._grants, self._touched[ue] > 0)
                updated = replace(updated, last_sr_epoch=key[2])
                self._common_cache[ue] = key, updated
            values.append(self._common_cache[ue][1])
        if any(not c.birth_support and c.status != 'complete' for c in values):
            raise PublicCarryScopeExit('public_birth_belief_empty__technical_scope_exit')
        return replace(raw, cohorts=tuple(sorted(values, key=lambda c: c.ue_ids[0])))


class PublicCarryAdapter:
    """Only append-only public records/grants enter this persistent adapter.

    Decoded event protocol completions book the FIFO shadow once.  Periodic
    LCID3 completions are deliberately not added: _book_cqf already reserves
    their public periodic load.  Raw runtime/evaluator objects are not inputs.
    """
    def __init__(self, model=None, *, charged_end_tick=CHARGED_END):
        self.model = model or CommonPublicModel(charged_end_tick=charged_end_tick)
        self.charged_end_tick = charged_end_tick
        self.observer = CommonPublicEventObserver()
        self.tick = -1
        self.state = None
        self._grants, self._grant_entries = {}, {}
        self._acknowledged, self._complete_protocols = set(), set()
        self._public_history, self._records = {}, []
        self._templates = {u: c for c in M.initial_cohorts() for u in c.ue_ids}
        self._sequence = 0
        self._shadow_load, self._shadow_delivery = (), []
        self.statistics = Counter()
        self.shadow_audit = []

    def _register_grants(self, tick, entries):
        added = []
        for entry in entries:
            g = entry[0]
            if g.control[0] > tick:
                raise PublicCarryScopeExit('future_grant_history_is_not_public')
            if g.interval[1] > self.charged_end_tick:
                raise PublicCarryScopeExit('reservation_exceeds_common_charged_end')
            previous = self._grant_entries.get(g.grant_id)
            if previous is not None:
                if previous != entry:
                    raise PublicCarryScopeExit('public_grant_identity_changed')
                continue
            self._grants[g.grant_id] = g
            self._grant_entries[g.grant_id] = entry
            added.append(entry)
            self.statistics['public_grants_registered'] += 1
        return tuple(added)

    def _book_public_completion(self, ready, record, prior_history):
        if record.get('crc') != 'OK':
            return
        for lcid, sn in record.get('complete_protocols', ()):
            key = record['ue'], lcid, sn
            if key in self._complete_protocols:
                continue
            self._complete_protocols.add(key)
            if lcid != 4:
                self.statistics['periodic_completions_not_double_booked'] += 1
                continue
            ue = record['ue']
            if any(k[0] == ue and k[1] == 4 and k != key for k in self._complete_protocols):
                raise PublicCarryScopeExit('second_event_completion_for_same_UE')
            before = _common_rebuild_public_ue(self._templates[ue], ue, prior_history,
                                               self._grants, any(g.ue == ue for g in self._grants.values()))
            grant = self._grants.get(record.get('grant_id'))
            if grant is not None:
                start, finish_tx = grant.interval
            elif str(record.get('grant_id', '')).startswith('CG:'):
                epoch = int(record['grant_id'].split(':')[1])
                start, finish_tx = M.span(epoch, 1, 2)
            else:
                raise PublicCarryScopeExit('event_completion_has_no_public_transmission_time')
            if finish_tx + DECODE != ready:
                raise PublicCarryScopeExit('public_receipt_time_disagrees_with_transmission')
            support = self.model._ready(before, start)
            mass = self.model._mass(support)
            if mass <= 0:
                raise PublicCarryScopeExit('decoded_event_inconsistent_with_public_birth_belief')
            forecast = M._Forecast(cqf_load=self._shadow_load)
            finish, forecast = self.model._book_cqf(forecast, finish_tx)
            timely = self.model._mass(tuple(b for b in support if (b + 2) * MS >= finish)) / mass
            self._shadow_load = forecast.cqf_load
            self._shadow_delivery.append((finish, 'delivery', (timely,)))
            self.shadow_audit.append({'ue': ue, 'lcid': lcid, 'pdcp_sn': sn,
                                      'public_receive_tick': ready,
                                      'shadow_finish_tick': finish,
                                      'public_belief_expected_timely': timely})
            self.statistics['event_completions_shadow_booked'] += 1

    def observe(self, tick, new_records=(), new_grant_history=()):
        if type(tick) is not int or tick < self.tick:
            raise PublicCarryScopeExit('public_time_reversal')
        additions = self._register_grants(tick, tuple(new_grant_history))
        records = tuple(new_records)
        if tick == self.tick and not additions and not records and self.state is not None:
            return self.state
        for ready, record in records:
            if set(record) - PUBLIC_KEYS:
                raise PublicCarryScopeExit('unregistered_or_private_public_record_field')
            if ready < self.tick:
                raise PublicCarryScopeExit('late_append_requires_unregistered_shadow_replay')
            heapq.heappush(self._records, (ready, self._sequence, dict(record)))
            self._sequence += 1
        raw = self.observer.advance(tick, records, additions)
        while self._records and self._records[0][0] < tick:
            ready, sequence, record = heapq.heappop(self._records)
            history = self._public_history.setdefault(record['ue'], [])
            self._book_public_completion(ready, record, history)
            history.append((sequence, ready, record))
            if record.get('kind') == 'PUSCH' and record.get('grant_id') in self._grants:
                self._acknowledged.add(record['grant_id'])
            self.statistics['actual_public_records_reconciled'] += 1
        pending = []
        for ident, grant in self._grants.items():
            if ident in self._acknowledged:
                continue
            expected = grant.interval[1] + DECODE
            if expected < tick:
                raise PublicCarryScopeExit('due_public_result_missing__no_predicted_branch_selected')
            entry = self._grant_entries[ident]
            kind = 'small' if grant.tbs == 5 else ('recovery' if entry[1] == 'retx' else 'full')
            pending.append((expected, 'grant', (tuple(grant.__dict__.items()), kind)))
        self._shadow_delivery = [x for x in self._shadow_delivery if x[0] > tick]
        self._shadow_load = tuple((t, n) for t, n in self._shadow_load if t > tick)
        pending.extend(self._shadow_delivery)
        current = _control_key(tick)
        used = sum((g.dci_epoch, g.occasion) == current for g in self._grants.values())
        if used > 8:
            raise PublicCarryScopeExit('more_than8_public_DCI_in_one_occasion')
        forecast = M._Forecast(used=used, cqf_load=self._shadow_load,
                               pending=tuple(sorted(pending)))
        self.state = replace(raw, token=(forecast,))
        self.tick = tick
        self.statistics['persistent_public_snapshots'] += 1
        return self.state

    def commit(self, action):
        if self.state is None or self.model._occasion(self.tick) is None:
            raise PublicCarryScopeExit('commit_outside_public_control_occasion')
        if action.kind in A.ADVANCE_KINDS:
            raise PublicCarryScopeExit('close_is_not_a_data_commitment')
        if action not in self.model.actions(self.state, self.tick + A.HORIZON_TICKS):
            raise PublicCarryScopeExit('action_not_in_complete_current_legal_menu')
        values = self.model.branches(self.state, action, self.tick + A.HORIZON_TICKS)
        if len(values) != 1 or values[0].probability != 1 or values[0].reward != 0:
            raise PublicCarryScopeExit('grant_must_be_deterministic_zero_reward_commit')
        fields = dict(action.payload)
        mode, rv = fields.pop('mode', 'new'), fields.pop('rv', 0)
        fields['ue'] = action.ue_ids[0]
        grant = M.Grant(**fields)
        additions = self._register_grants(self.tick, ((grant, mode, rv, 'C'),))
        self.observer.advance(self.tick, (), additions)
        self.state = values[0].next_state
        self.statistics['deterministic_same_occasion_commits'] += 1
        return self.state


@dataclass(frozen=True)
class RunLimits:
    wall_seconds: float
    model_computations: int
    actor_transitions: int
    extra_memory_bytes: int


class CommonRunner:
    """One shared implementation for either frozen rule, with private evaluator.

    Constructing/injecting or stepping a small explicit fixture is technical.
    A complete source episode is guarded separately by ``execution_authorized``.
    """
    def __init__(self, *, runtime=None, model=None, rule_name='R-E',
                 charged_end_tick=CHARGED_END):
        if rule_name not in ('R-E', 'R-H'):
            raise ValueError('only the two registered nonlearning rules')
        self.runtime = runtime or R.Kj1Runtime(mode='IDEAL_STRUCTURE')
        self.model = model or CommonPublicModel(charged_end_tick=charged_end_tick)
        self.public = PublicCarryAdapter(self.model, charged_end_tick=charged_end_tick)
        self.rule_name = rule_name
        self.selector = O.OptimizedRE() if rule_name == 'R-E' else O.OptimizedRH()
        self.charged_end_tick = charged_end_tick
        self._record_cursor = self._grant_cursor = 0
        self._source_rows = {}
        self.costs = Counter()

    def inject_sources(self, rows, guard=None):
        for row in rows:
            if guard is not None:
                guard()
            token = row['token']
            if token in self._source_rows:
                raise PublicCarryScopeExit('duplicate_source_token')
            self.runtime.inject_message(row['ue'], row['class_id'], row['generation_tick'], token,
                                        bytes.fromhex(row['application_hex']))
            if row['deadline_tick'] != row['generation_tick'] + (2 if row['class_id'] == 'E2' else 1) * MS:
                raise PublicCarryScopeExit('source_deadline_changed')
            self._source_rows[token] = dict(row)

    def advance_to(self, tick):
        if tick > self.charged_end_tick:
            raise PublicCarryScopeExit('runtime_advance_exceeds_charged_end')
        before = time.perf_counter()
        self.runtime.advance(tick)
        self.costs['private_runtime_advance_seconds'] += time.perf_counter() - before
        records = self.runtime.public_records(tick)
        grants = self.runtime.public_grant_history()
        if len(records) < self._record_cursor or len(grants) < self._grant_cursor:
            raise PublicCarryScopeExit('public_tape_not_append_only')
        before = time.perf_counter()
        state = self.public.observe(tick, records[self._record_cursor:], grants[self._grant_cursor:])
        self.costs['public_update_seconds'] += time.perf_counter() - before
        self._record_cursor, self._grant_cursor = len(records), len(grants)
        return state

    def commit(self, action):
        if self.runtime.tick >= self.charged_end_tick:
            raise PublicCarryScopeExit('no_new_control_at_charged_end')
        # Validate the public menu before committing actual reserved resources.
        if action not in self.model.actions(self.public.state, self.runtime.tick + A.HORIZON_TICKS):
            raise PublicCarryScopeExit('nonmenu_actual_commit')
        self.runtime.commit_action(action)
        state = self.public.commit(action)
        self.costs['DG_commits'] += 1
        if self.costs['DG_commits'] > 23712:
            raise PublicCarryScopeExit('per_policy_DG_cap')
        return state

    def select_once(self, budget):
        tick = self.runtime.tick
        if tick >= self.charged_end_tick or self.model._occasion(tick) is None:
            raise PublicCarryScopeExit('selection_outside_halfopen_control_domain')
        self.costs['select_close_calls'] += 1
        if self.costs['select_close_calls'] > 26676:
            raise PublicCarryScopeExit('per_policy_select_close_cap')
        before = time.perf_counter()
        result = self.selector.select(self.model, self.public.state, budget=budget)
        self.costs['rule_decision_seconds'] += time.perf_counter() - before
        self.costs['actor_transitions'] += result.statistics.get('expanded_transitions', 0)
        return result

    def evaluate(self, guard=None):
        """Offline only.  Never passed to model, observer or selector."""
        actual = self.runtime.validation()
        classes = {c: {'generated': 0, 'timely': 0, 'late': 0, 'undelivered': 0} for c in CLASSES}
        for token, row in self._source_rows.items():
            if guard is not None:
                guard()
            item = classes[row['class_id']]
            item['generated'] += 1
            finish = actual['deliveries'].get(token)
            item['undelivered' if finish is None else ('timely' if finish <= row['deadline_tick'] else 'late')] += 1
        for item in classes.values():
            assert item['generated'] == item['timely'] + item['late'] + item['undelivered']
        return {'classes': classes, 'generated': sum(x['generated'] for x in classes.values()),
                'timely': sum(x['timely'] for x in classes.values()),
                'runtime_costs': actual['costs'], 'runner_costs': dict(self.costs),
                'public_carry_statistics': dict(self.public.statistics),
                'model_scope': 'ideal computation/reception structural quality only; not deployment'}

    def run(self, rows, limits: RunLimits, *, execution_authorized=False):
        if not execution_authorized:
            raise PermissionError('complete business episode not authorized by technical preflight')
        if self._source_rows or self.runtime.tick != 0:
            raise PublicCarryScopeExit('complete_episode_requires_fresh_common_runner')
        if self.charged_end_tick != CHARGED_END:
            raise PublicCarryScopeExit('full_episode_requires_fixed1005ms_charged_end')
        if not math.isfinite(limits.wall_seconds) or limits.wall_seconds <= 0 or any(
                type(x) is not int or x <= 0 for x in (
                    limits.model_computations, limits.actor_transitions, limits.extra_memory_bytes)):
            raise ValueError('explicit finite positive limits required')
        started = time.perf_counter()
        own_trace = not tracemalloc.is_tracing()
        if own_trace:
            tracemalloc.start()
        baseline = tracemalloc.get_traced_memory()[0]
        self.model.max_branch_computations = limits.model_computations

        def guard():
            if time.perf_counter() - started > limits.wall_seconds:
                raise A.BudgetExhausted('common_episode_wall_seconds')
            if tracemalloc.get_traced_memory()[1] - baseline > limits.extra_memory_bytes:
                raise A.BudgetExhausted('common_episode_memory_bytes')
            if self.costs['actor_transitions'] >= limits.actor_transitions:
                raise A.BudgetExhausted('common_episode_actor_transitions')
        self.model.kernel_guard = guard
        result = None
        try:
            rows = tuple(rows)
            counts = Counter(row['class_id'] for row in rows)
            event_ues = [row['ue'] for row in rows if row['class_id'] == 'E2']
            if counts != Counter(EXPECTED_COUNTS) or sorted(event_ues) != list(range(10000)):
                raise PublicCarryScopeExit('complete_tape_fixed_counts_or_one_event_per_UE')
            if any(type(row['generation_tick']) is not int or
                   not 0 <= row['generation_tick'] < 1000*MS for row in rows):
                raise PublicCarryScopeExit('source_outside_fixed1000ms_domain')
            self.inject_sources(rows, guard)
            for tick in control_ticks(self.charged_end_tick):
                guard(); self.advance_to(tick)
                for _ in range(9):
                    guard()
                    answer = self.select_once(A.SearchBudget(
                        max_transitions=max(1, limits.actor_transitions - self.costs['actor_transitions']),
                        wall_seconds=max(0.000001, limits.wall_seconds - (time.perf_counter() - started)),
                        extra_memory_bytes=max(1, limits.extra_memory_bytes -
                                               max(0, tracemalloc.get_traced_memory()[0] - baseline))))
                    if not answer.complete:
                        raise A.BudgetExhausted(answer.statistics.get('exhaustion_reason', answer.status))
                    if answer.action.kind in A.ADVANCE_KINDS:
                        break
                    self.commit(answer.action)
                else:
                    raise PublicCarryScopeExit('more_than8_commits_without_common_close')
            guard(); self.advance_to(self.charged_end_tick); guard()
            result = {'status': 'COMPLETE_STRUCTURAL_EPISODE', 'complete': True,
                      'evaluation': self.evaluate(guard)}
        except A.BudgetExhausted as error:
            result = {'status': 'INCOMPLETE_ENGINEERING_BUDGET', 'complete': False, 'reason': str(error)}
        except (R.RuntimeScopeExit, PublicCarryScopeExit) as error:
            result = {'status': 'TECHNICAL_SCOPE_EXIT_NO_COMPLETE_EPISODE', 'complete': False, 'reason': str(error)}
        finally:
            extra = max(0, tracemalloc.get_traced_memory()[1] - baseline)
            if own_trace:
                tracemalloc.stop()
        result.update(wall_seconds=time.perf_counter() - started, extra_traced_peak_bytes=extra,
                      runner_costs=dict(self.costs), public_carry_statistics=dict(self.public.statistics),
                      public_model_fresh_computations=self.model.fresh_branch_computations,
                      deployable_baseline_claim=False, scientific_E1_PASS=False)
        return result


def run_materialized_episode(data_folder, limits: RunLimits, *, rule_name='R-E',
                             execution_authorized=False):
    """Future explicit one-policy entrypoint; initialization is charged too.

    The engineering preflight never authorizes or calls this full episode.
    """
    if not execution_authorized:
        raise PermissionError('complete business episode not authorized by technical preflight')
    if not math.isfinite(limits.wall_seconds) or limits.wall_seconds <= 0 or any(
            type(x) is not int or x <= 0 for x in (
                limits.model_computations, limits.actor_transitions, limits.extra_memory_bytes)):
        raise ValueError('explicit finite positive limits required')
    from r20_6g_tsn.research.standard_nr_kj1_development_tape_v1 import load_validated
    started = time.perf_counter()
    own_trace = not tracemalloc.is_tracing()
    if own_trace:
        tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[0]
    def guard():
        if time.perf_counter()-started > limits.wall_seconds:
            raise A.BudgetExhausted('whole_entrypoint_wall_seconds')
        if tracemalloc.get_traced_memory()[1]-baseline > limits.extra_memory_bytes:
            raise A.BudgetExhausted('whole_entrypoint_memory_bytes')
    try:
        rows, manifest = load_validated(data_folder, guard=guard)
        runner = CommonRunner(rule_name=rule_name); guard()
        remaining = limits.wall_seconds-(time.perf_counter()-started)
        memory = limits.extra_memory_bytes-max(0, tracemalloc.get_traced_memory()[0]-baseline)
        if remaining <= 0 or memory <= 0:
            raise A.BudgetExhausted('initialization_consumed_entrypoint_budget')
        inner = RunLimits(remaining, limits.model_computations, limits.actor_transitions, memory)
        result = runner.run(rows, inner, execution_authorized=True)
        guard()
        result['tape_sha256'] = manifest['tape_sha256']
    except A.BudgetExhausted as error:
        result = {'status':'INCOMPLETE_ENGINEERING_BUDGET','complete':False,'reason':str(error)}
    finally:
        peak = max(0, tracemalloc.get_traced_memory()[1]-baseline)
        if own_trace:
            tracemalloc.stop()
    result.update(entrypoint_wall_seconds=time.perf_counter()-started,
                  entrypoint_extra_traced_peak_bytes=peak,
                  data_load_initialization_and_run_all_charged=True,
                  deployable_baseline_claim=False, scientific_E1_PASS=False)
    return result


def technical_cases():
    """Finite explicit cases for the parent's preregistered engineering budget."""
    from r20_6g_tsn.research.standard_nr_kj1_shared_preflight_v1 import public_cost_root
    tau, records, history = public_cost_root()
    carry = PublicCarryAdapter()
    carry.observe(tau, records, history)
    for i in range(8):
        menu = carry.model.actions(carry.state, tau + A.HORIZON_TICKS)
        action = next(a for a in menu if a.kind not in A.ADVANCE_KINDS)
        carry.commit(action)
        assert carry.observe(tau).token[0].used == i + 1
    assert all(a.kind == 'advance' for a in carry.model.actions(carry.state, tau + A.HORIZON_TICKS))
    assert len(carry.state.token[0].pending) == 8

    repeated = CommonPublicEventObserver()
    first_sr = (401 * MS + 5496, {'ue': 5, 'kind': 'SR', 'epoch_observed': 401})
    first = repeated.advance(401 * MS + M.EDGES[8], (first_sr,))
    first_support = next(c.birth_support for c in first.cohorts if c.ue_ids == (5,))
    second_sr = (403 * MS + 5496, {'ue': 5, 'kind': 'SR', 'epoch_observed': 403})
    second = repeated.advance(403 * MS + M.EDGES[8], (second_sr,))
    assert first_support == (400, 401)
    assert next(c.birth_support for c in second.cohorts if c.ue_ids == (5,)) == first_support
    periodic = CommonPublicEventObserver()
    periodic_sr = (401 * MS + 5496, {'ue': 1, 'kind': 'SR', 'epoch_observed': 401})
    observed = periodic.advance(401 * MS + M.EDGES[8], (periodic_sr,))
    pc = next(c for c in observed.cohorts if c.ue_ids == (1,))
    assert pc.status == 'unknown' and pc.birth_support == tuple(range(1000))
    event_report = (401 * MS + 20856, {
        'ue': 1, 'kind': 'PUSCH', 'grant_id': 'CG:401:A1', 'crc': 'OK',
        'bsr': ({'lcg': 1, 'lower_bytes': 23, 'upper_bytes': 23, 'field_bits': 8},),
        'rlc': (), 'complete_protocols': ()})
    qualified = periodic.advance(402 * MS, (event_report,))
    pc = next(c for c in qualified.cohorts if c.ue_ids == (1,))
    assert pc.status == 'bsr' and pc.birth_support == tuple(range(402))
    periodic_belief = M.BeliefCohort((1,), periodic_role='A1', sr_phase=1,
                                    sr_symbol=3, last_sr_epoch=399)
    pred = M.build_snapshot(400*MS, (periodic_belief,))
    advance = A.Action('periodic-information-ignore', 'advance',
                       payload=(('next_tick',401*MS+M.EDGES[8]),))
    branch = CommonPublicModel().branches(pred, advance, 402*MS)
    assert len(branch)==1 and branch[0].probability==1.0
    assert branch[0].next_state.cohorts[0].birth_support==periodic_belief.birth_support
    assert branch[0].next_state.cohorts[0].status=='unknown'

    # One public, deterministic hand case: no full business trajectory or rates.
    runner = CommonRunner()
    runner.runtime.inject_message(5, 'E2', 2 * MS, 'technical-event')
    late = 2 * MS + M.EDGES[12]
    runner.advance_to(late)
    full = next(a for a in runner.model.actions(runner.public.state, late + A.HORIZON_TICKS)
                if a.kind == 'full' and a.ue_ids == (5,) and dict(a.payload)['epoch'] == 3
                and dict(a.payload)['slot'] == 0)
    runner.commit(full)
    expected = M.span(3, 0, 3)[1] + DECODE
    runner.advance_to(3 * MS)
    assert runner.public.state.token[0].used == 0
    assert any(x[1] == 'grant' for x in runner.public.state.token[0].pending)
    runner.advance_to(expected)
    assert any(x[1] == 'grant' for x in runner.public.state.token[0].pending)
    runner.advance_to(3 * MS + M.EDGES[8])
    forecast = runner.public.state.token[0]
    assert not any(x[1] == 'grant' for x in forecast.pending)
    assert forecast.cqf_load and any(x[1] == 'delivery' for x in forecast.pending)
    saved = forecast.cqf_load
    assert runner.public.statistics['event_completions_shadow_booked'] == 1
    runner.advance_to(3 * MS + M.EDGES[12])
    assert runner.public.state.token[0].cqf_load == saved
    assert runner.public.state.token[0].pending
    runner.advance_to(4 * MS)
    assert not runner.public.state.token[0].cqf_load
    assert not runner.public.state.token[0].pending

    missing = PublicCarryAdapter()
    state = missing.observe(late)
    small = next(a for a in missing.model.actions(state, late + A.HORIZON_TICKS)
                 if a.kind == 'small')
    missing.commit(small)
    try:
        missing.observe(3 * MS + M.EDGES[8])
    except PublicCarryScopeExit as error:
        assert 'due_public_result_missing' in str(error)
    else:
        raise AssertionError('missing observation was silently replaced')

    bounded = PublicCarryAdapter(charged_end_tick=3 * MS)
    state = bounded.observe(late)
    for action in bounded.model.actions(state, late + A.HORIZON_TICKS):
        if action.kind not in A.ADVANCE_KINDS:
            fields = dict(action.payload)
            assert M.span(fields['epoch'], fields['slot'], fields['symbol'])[1] <= 3 * MS
    assert len(tuple(control_ticks())) == 2964
    try:
        CommonRunner().run((), RunLimits(1, 1, 1, 1))
    except PermissionError:
        pass
    else:
        raise AssertionError('unapproved business execution')
    return {'same_occasion_used_DCI_survives8_commits': True,
            'ninth_commit_not_in_menu': True, 'pending_crosses_roots_and_ready_equal_tick': True,
            'repeated_pending_SR_does_not_create_new_birth_lower_bound': True,
            'periodic_SR_does_not_identify_or_age_event_LCG': True,
            'future_periodic_SR_prediction_uses_same_conservative_information': True,
            'periodic_UE_LCG1_BSR_is_qualified_event_evidence': True,
            'actual_public_result_reconciles_pending': True,
            'public_event_CQF_shadow_and_expected_delivery_cross_roots': True,
            'no_periodic_double_booking_or_private_deadline': True,
            'missing_public_feedback_exits_without_predicted_observation': True,
            'halfopen_global_budget_and2964occasions': True,
            'business_execution_explicitly_closed': True,
            'public_carry_statistics': dict(runner.public.statistics),
            'public_shadow_audit': runner.public.shadow_audit,
            'formal_business_comparisons': 0, 'traffic_draws': 0, 'training_updates': 0}
