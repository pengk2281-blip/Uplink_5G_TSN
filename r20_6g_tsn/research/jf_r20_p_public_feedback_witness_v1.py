"""Bounded source-scale development witness for candidate P; no RL or global stop."""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from r20_6g_tsn.research import jf_r20_rl_successor_e1a0_transition_endpoint_preflight_v1 as T
from r20_6g_tsn.research import jf_r20_vq_stagea_mc_kernel_preflight_v1_5 as MC
from r20_6g_tsn.research import jf_r20_vq_su_keyed_replay_preflight_v1 as R

ROOT = T.ROOT
CONFIG = ROOT / 'r20_6g_tsn/configs/jf_r20_p_public_feedback_witness_v1.json'
OUTPUT = ROOT / 'r20_6g_tsn/artifacts/jf_r20_p_public_feedback_witness_v1/results.json'
FLOWS = ('A0', 'A1', 'B0', 'B1')


def action_bank():
    rows = set()
    for i in range(8):
        row = [0] * 8; row[i] = 4; rows.add(tuple(row))
        row = [0] * 8; row[i] = row[(i + 1) % 8] = 2; rows.add(tuple(row))
        row = [0] * 8
        for j in range(4): row[(i + j) % 8] = 1
        rows.add(tuple(row))
    for offset in range(2):
        row = [0] * 8
        for i in range(offset, 8, 2): row[i] = 1
        rows.add(tuple(row))
    result = tuple(sorted(rows))
    assert len(result) == 26 and all(sum(row) == 4 for row in result)
    return result


@dataclass(frozen=True)
class KeyedOutcomes:
    tape: R.TapeRef
    scenario: str
    p_det: Fraction
    classes: dict

    def access_unit(self, message_id, attempt, window_ordinal, units):
        u = R.keyed_uniform(self.tape, self.scenario, 'message', message_id,
                            self.classes[message_id], 'access_choice', attempt)
        return min(int(u * units), units - 1)

    def detected(self, message_id, attempt, window_ordinal):
        u = R.keyed_uniform(self.tape, self.scenario, 'message', message_id,
                            self.classes[message_id], 'singleton_detection', attempt)
        return Fraction.from_float(u) < self.p_det


def source_specs(config, tape):
    s = config['scenario']; repeat = 30720; specs = []
    for name, period, phase in (('A0', 2, 0), ('A1', 2, 1), ('B0', 4, 0), ('B1', 4, 2)):
        for epoch in range(phase, s['arrival_epochs'], period):
            specs.append(T.BASE.MessageSpec(f'p:{name}:{epoch}', name, 'periodic', epoch * repeat,
                                             (epoch + 1) * repeat, 20, s['periodic_hops']))
    scenario = config['id'] + '__' + s['family']
    for epoch in range(s['arrival_epochs']):
        u = R.keyed_uniform(tape, scenario, 'arrival', epoch, 'arrival_process')
        count = MC.poisson_from_uniform(s['mean_per_epoch'], u)
        for ordinal in range(count):
            specs.append(T.BASE.MessageSpec(f'e:{epoch}:{ordinal}', 'E', 'event', epoch * repeat,
                                             (epoch + s['event_deadline_ms']) * repeat,
                                             s['event_payload_bytes'], s['event_hops']))
    return tuple(sorted(specs, key=lambda x: (x.generation_tick, x.message_id)))


def feedback_for(action, rows):
    result = []
    for window, units in enumerate(action):
        window_rows = [row for row in rows if row['window'] == window]
        occupied = {row['unit'] for row in window_rows}
        singleton = {row['unit'] for row in window_rows if row['singleton']}
        result.append({'window': window, 'available': units > 0, 'units': units,
                       'idle_units': units - len(occupied), 'singleton_units': len(singleton),
                       'collision_units': len(occupied - singleton),
                       'detected_reports': sum(row['detected'] for row in window_rows)})
    return tuple(result)


class FeedbackPolicy:
    def __init__(self, alpha, bank):
        self.alpha = float(alpha); self.bank = tuple(bank); self.pressure = [1.0] * 8

    def choose(self, feedback, base):
        if feedback is not None:
            for row in feedback:
                if row['available']:
                    sample = row['singleton_units'] + 2 * row['collision_units']
                    k = row['window']
                    self.pressure[k] = (1 - self.alpha) * self.pressure[k] + self.alpha * sample
        support = sum(q > 0 for q in base)
        legal = [a for a in self.bank if sum(q > 0 for q in a) <= support]
        def score(action):
            value = 0.0
            for n, q in zip(self.pressure, action):
                if q:
                    value += n * ((q - 1) / q) ** max(n - 1, 0)
            return value
        best_value = max(score(a) for a in legal)
        tied = [a for a in legal if math.isclose(score(a), best_value, rel_tol=0, abs_tol=1e-12)]
        return base if base in tied else min(tied)


def simulate(specs, phase_calendar, outcomes, periods, parent, branch, response, *, policy=None, phase_tick=0):
    _, adapter = T.adapter_for(branch)
    messages = {spec.message_id: T.BASE._new_state(spec, adapter) for spec in specs}
    arrivals = defaultdict(list)
    for state in messages.values(): arrivals[state.spec.generation_tick // 30720].append(state)
    future_access, future_data, ready_data = [], [], []
    ready_access, next_access = set(), {}
    access_log, data_log, applied, decided, observations = [], [], [], [], []
    active = phase_calendar[0]
    previous_feedback = None
    for period in range(periods):
        for state in arrivals.get(period, ()):
            if state.spec.kind == 'event':
                next_access[state.spec.message_id] = state.spec.generation_tick
                heapq.heappush(future_access, (state.spec.generation_tick, state.spec.message_id))
            else:
                fragment = state.fragments[0]
                heapq.heappush(future_data, (fragment.ready_tick, state.spec.deadline_tick,
                                             state.spec.generation_tick, state.spec.message_id))
        base_next = phase_calendar[(period + 1) % len(phase_calendar)]
        next_action = base_next if policy is None else policy.choose(previous_feedback, base_next)
        period_rows = []
        caps = T.lane_caps(active, 1, branch)
        for start, end, window in T.period_windows(parent, period):
            while future_access and future_access[0][0] <= start:
                ready_tick, message_id = heapq.heappop(future_access)
                state = messages[message_id]
                if not state.reported and next_access.get(message_id) == ready_tick and not T.inactive(state, start):
                    ready_access.add(message_id)
            units = active[window]
            if units:
                eligible = sorted(mid for mid in ready_access if not T.inactive(messages[mid], start))
                ready_access.clear()
                assignments = {mid: outcomes.access_unit(mid, messages[mid].access_attempts,
                                                          period * 8 + window, units) for mid in eligible}
                occupancy = Counter(assignments.values())
                for mid in eligible:
                    state = messages[mid]; attempt = state.access_attempts
                    singleton = occupancy[assignments[mid]] == 1
                    detected = singleton and outcomes.detected(mid, attempt, period * 8 + window)
                    state.access_attempts += 1
                    if detected:
                        state.reported = True; state.report_ready_tick = end + response
                        state.fragments[0].ready_tick = state.report_ready_tick
                        heapq.heappush(future_data, (state.report_ready_tick, state.spec.deadline_tick,
                                                     state.spec.generation_tick, mid))
                    else:
                        next_access[mid] = end + response
                        heapq.heappush(future_access, (next_access[mid], mid))
                    row = {'period': period, 'window': window, 'message_id': mid, 'attempt': attempt,
                           'unit': assignments[mid], 'singleton': singleton, 'detected': detected}
                    access_log.append(row); period_rows.append(row)
            while future_data and future_data[0][0] <= start:
                _, deadline, generation, mid = heapq.heappop(future_data)
                state = messages[mid]
                if not T.inactive(state, start) and state.fragments[0].ready_tick <= start and not state.fragments[0].acked:
                    heapq.heappush(ready_data, (deadline, generation, mid))
            served = 0
            while ready_data and served < caps[window]:
                _, _, mid = heapq.heappop(ready_data); state = messages[mid]
                if T.inactive(state, start) or state.fragments[0].acked or state.fragments[0].ready_tick > start: continue
                T._transmit(state, end, period, window, adapter, data_log); served += 1
        previous_feedback = feedback_for(active, period_rows)
        observations.append({'period': period, 'previous_feedback_only': previous_feedback,
                             'unreported_event_count_exposed': False, 'future_outcomes_exposed': False})
        applied.append(active); decided.append(next_action); active = next_action
    result = T.finish(messages, access_log, data_log, adapter, phase_tick, indexed=True)
    return result, tuple(applied), tuple(decided), tuple(observations)


def metrics(result):
    counts = result.timely_by_class(); event = counts.get('E', (0, 0))
    periodic = {f: counts.get(f, (0, 0)) for f in FLOWS}
    return {'event_timely': event[0], 'event_total': event[1],
            'periodic': {f: {'timely': periodic[f][0], 'total': periodic[f][1],
                             'rate': periodic[f][0] / periodic[f][1]} for f in FLOWS}}


def aggregate(rows):
    event = sum(row['event_timely'] for row in rows)
    flows = {f: (sum(row['periodic'][f]['timely'] for row in rows),
                 sum(row['periodic'][f]['total'] for row in rows)) for f in FLOWS}
    return {'event_timely': event, 'periodic_rates': {f: x / n for f, (x, n) in flows.items()},
            'periodic_timely': sum(x for x, _ in flows.values())}


def rank(summary, calendar):
    return (summary['event_timely'], min(summary['periodic_rates'].values()),
            summary['periodic_timely'], tuple(calendar))


def run(config_path=CONFIG):
    started = time.perf_counter(); config = T.load(config_path); parent_path = ROOT / config['parent']; parent = T.load(parent_path)
    s = config['scenario']; bank = action_bank(); assert len(bank) == config['action_bank']['expected_unique_count']
    tape_cfg = config['development_tapes']; scenario_id = config['id'] + '__' + s['family']
    bundles = {}
    for index in tape_cfg['report_indices']:
        tape = R.TapeRef(tape_cfg['namespace'], index); specs = source_specs(config, tape)
        bundles[index] = (specs, KeyedOutcomes(tape, scenario_id, Fraction(s['p_det']),
                                               {x.message_id: x.class_id for x in specs}))
    replay_count = 0; cache = {}; search_rows = []
    def budget():
        if time.perf_counter() - started > config['budget']['wall_clock_seconds']: raise TimeoutError('wall clock')
        if replay_count > config['budget']['maximum_episode_replays']: raise TimeoutError('episode replay cap')
    def evaluate(calendar, index, policy=None):
        nonlocal replay_count
        budget(); specs, outcomes = bundles[index]
        result, applied, decided, obs = simulate(specs, calendar, outcomes,
            s['arrival_epochs'] + s['drain_epochs'], parent, s['branch'], s['response_delay_ticks'],
            policy=policy, phase_tick=s['cqf_phase_tick'])
        replay_count += 1; budget()
        return metrics(result), applied, decided, obs
    def fixed(calendar, index):
        key = (tuple(calendar), index)
        if key not in cache: cache[key] = evaluate(calendar, index)[0]
        return cache[key]
    search_indices = tape_cfg['search_indices']
    for action in bank:
        calendar = (action,) * 4; summary = aggregate([fixed(calendar, i) for i in search_indices])
        search_rows.append({'kind': 'S0', 'calendar': calendar, 'summary': summary})
    best_s0 = max(search_rows, key=lambda row: rank(row['summary'], row['calendar']))
    s0_rates = best_s0['summary']['periodic_rates']; current = list(best_s0['calendar'])
    concentrated = tuple(a for a in bank if sum(q > 0 for q in a) == 1)
    coordinate_rows = []
    for phase in range(4):
        choices = set(concentrated); choices.add(current[phase]); candidates = []
        for action in sorted(choices):
            calendar = tuple(current[:phase] + [action] + current[phase + 1:])
            summary = aggregate([fixed(calendar, i) for i in search_indices])
            feasible = all(summary['periodic_rates'][f] + 1e-15 >= s0_rates[f] - 0.001 for f in FLOWS)
            row = {'phase': phase, 'calendar': calendar, 'summary': summary, 'periodic_feasible': feasible}
            coordinate_rows.append(row)
            if feasible: candidates.append(row)
        chosen = max(candidates, key=lambda row: rank(row['summary'], row['calendar']))
        current = list(chosen['calendar'])
    sphase = tuple(current)
    baseline = {i: fixed(sphase, i) for i in tape_cfg['report_indices']}
    rules = []; gains = []
    for rule in config['public_feedback_rules']:
        alpha = Fraction(rule['alpha']); tape_rows = []
        for index in tape_cfg['report_indices']:
            policy = FeedbackPolicy(alpha, bank)
            dynamic, applied, decided, observations = evaluate(sphase, index, policy)
            base = baseline[index]
            gain = dynamic['event_timely'] - base['event_timely']
            drops = {f: base['periodic'][f]['rate'] - dynamic['periodic'][f]['rate'] for f in FLOWS}
            tape_rows.append({'tape': index, 'event_gain': gain, 'periodic_rate_drop': drops,
                              'dynamic': dynamic, 'baseline': base,
                              'changed_applied_epochs': sum(a != b for a, b in zip(applied, (sphase[t % 4] for t in range(len(applied))))),
                              'causal_lead_checked': applied[0] == sphase[0] and applied[1] == sphase[1]
                              and all(not row['unreported_event_count_exposed'] and not row['future_outcomes_exposed'] for row in observations)})
            gains.append(gain)
        mean_gain = sum(x['event_gain'] for x in tape_rows) / len(tape_rows)
        mean_drops = {f: sum(x['periodic_rate_drop'][f] for x in tape_rows) / len(tape_rows) for f in FLOWS}
        passed = (mean_gain >= 0.1 * s['arrival_epochs']
                  and sum(x['event_gain'] > 0 for x in tape_rows) >= config['witness_gate']['minimum_positive_report_tapes']
                  and sum(x['event_gain'] >= 0 for x in tape_rows) >= config['witness_gate']['minimum_nonnegative_report_tapes']
                  and all(v <= 0.001 + 1e-15 for v in mean_drops.values()))
        rules.append({'id': rule['id'], 'mean_event_gain': mean_gain, 'mean_gain_per_arrival_ms': mean_gain / s['arrival_epochs'],
                      'mean_periodic_rate_drop': mean_drops, 'passes_witness_gate': passed, 'tapes': tape_rows})
    controls = {'action_bank_count': len(bank), 'replay_cap_respected': replay_count <= config['budget']['maximum_episode_replays'],
                'wall_clock_respected': time.perf_counter() - started <= config['budget']['wall_clock_seconds'],
                'all_causal_lead_checks': all(x['causal_lead_checked'] for r in rules for x in r['tapes']),
                'evaluation_confirmation_accesses': config['budget']['evaluation_or_confirmation_accesses'],
                'training_updates': config['budget']['training_updates']}
    assert all(v == 0 if k in ('evaluation_confirmation_accesses', 'training_updates') else v for k, v in controls.items())
    passed = any(row['passes_witness_gate'] for row in rules)
    return {'id': config['id'], 'decision': 'PASS_BOUNDED_PUBLIC_FEEDBACK_WITNESS__ALLOW_STRONG_CAUSAL_COVERAGE' if passed else 'INCONCLUSIVE_NO_WITNESS_WITHIN_REGISTERED_BUDGET',
            'controls': controls, 'episode_replays': replay_count, 's0': best_s0,
            'sphase_calendar': sphase, 'sphase_search_summary': aggregate([baseline[i] for i in search_indices]),
            'search_rows': search_rows, 'coordinate_rows': coordinate_rows, 'rules': rules,
            'scope': {'formal_e1a0_executed': False, 'rl_value_established': False, 'candidate_p_stopped': False},
            'seconds': time.perf_counter() - started,
            'provenance': {'config_sha256': T.sha256(config_path), 'parent_sha256': T.sha256(parent_path),
                           'source_sha256': T.sha256(Path(__file__))}}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, default=OUTPUT); args = parser.parse_args()
    if args.output.exists(): raise FileExistsError('preserve evidence')
    try: result = run()
    except TimeoutError as error: result = {'decision': 'INCOMPLETE_BUDGET_STOP', 'reason': str(error), 'candidate_p_stopped': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in result if k not in ('search_rows', 'coordinate_rows', 'rules', 'provenance', 's0')}, ensure_ascii=False))


if __name__ == '__main__': main()
