"""Finite technical Bellman/upper-bound checks, NOT the source-scale A0 oracle."""
from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path

from r20_6g_tsn.research import jf_r20_rl_successor_e1a0_cohort_preflight_v2 as C

T = C.T
ROOT = T.ROOT
CONFIG = ROOT / 'r20_6g_tsn/configs/jf_r20_rl_successor_e1a0_bound_preflight_v1.json'
OUTPUT = ROOT / 'r20_6g_tsn/artifacts/jf_r20_rl_successor_e1a0_bound_preflight_v1/results.json'
FLOWS = ('A0', 'A1', 'B0', 'B1')


def specs_for(atom):
    if atom not in ('two_events_at_zero', 'one_event_each_epoch'):
        raise ValueError('unknown technical atom')
    events = [T.BASE.MessageSpec('e0', 'E', 'event', 0, 61440, 20, 2),
              T.BASE.MessageSpec('e1', 'E', 'event', 0 if atom == 'two_events_at_zero' else 30720, 61440, 20, 2)]
    periodic = [T.BASE.MessageSpec(f'p:{name}', name, 'periodic', epoch * 30720,
                                 (epoch + 1) * 30720, 20, 1)
                for name, epoch in (('A0', 0), ('B0', 0), ('A1', 1))]
    return tuple(events + periodic)


class Kernel:
    """Labelled full-history state; no proposed large-population compression."""
    def __init__(self, specs, parent, branch, delay, p, check=lambda: None, limit=20000):
        self.specs = tuple(specs)
        self.parent, self.branch, self.delay, self.p = parent, branch, delay, p
        _, self.adapter = T.adapter_for(branch)
        if any(len(T.BASE._new_state(s, self.adapter).fragments) != 1 for s in specs):
            raise ValueError('technical kernel is single-TB only')
        self.check, self.limit, self.expansions = check, limit, 0
        self.transition = lru_cache(maxsize=None)(self._transition)
        self.endpoint = lru_cache(maxsize=None)(self._endpoint)

    def initial(self):
        prepare = self.adapter['time_adapter']['retained_m0_processing_ticks']['ue_prepare']
        return tuple((s.kind == 'periodic', s.generation_tick + (prepare if s.kind == 'periodic' else 0), -1)
                     for s in self.specs)

    def _transition(self, epoch, state, action, brute=False):
        self.check()
        self.expansions += 1
        if self.expansions > self.limit:
            raise TimeoutError('technical state budget exhausted')
        if len(action) != 8 or sum(action) != 4 or any(q < 0 for q in action):
            raise ValueError('invalid fixed-total template')
        masses = {state: Q(1)}
        caps = T.lane_caps(action, 1, self.branch)
        processing = self.adapter['time_adapter']['retained_m0_processing_ticks']
        for start, end, window in T.period_windows(self.parent, epoch):
            after = defaultdict(Q)
            for current, mass in masses.items():
                eligible = [i for i, (reported, ready, gateway) in enumerate(current)
                            if not reported and gateway == -1 and ready <= start
                            and self.specs[i].generation_tick <= start < self.specs[i].deadline_tick]
                units = action[window]
                law = C.brute_success_law if brute else C.cohort_success_law
                outcomes = law((1,) * len(eligible), units, self.p) if units and eligible else (((), Q(1)),)
                for success, probability in outcomes:
                    nxt = list(current)
                    if units and eligible:
                        for i, detected in zip(eligible, success):
                            nxt[i] = (bool(detected), end + self.delay, -1)
                    available = [i for i, (reported, ready, gateway) in enumerate(nxt)
                                 if reported and gateway == -1 and ready <= start
                                 and self.specs[i].generation_tick <= start < self.specs[i].deadline_tick]
                    available.sort(key=lambda i: (self.specs[i].deadline_tick,
                                                  self.specs[i].generation_tick, self.specs[i].message_id))
                    for i in available[:caps[window]]:
                        reported, ready, _ = nxt[i]
                        nxt[i] = (reported, ready, end + processing['decode'] + processing['radio_to_gateway_forward'])
                    after[tuple(nxt)] += mass * probability
            masses = after
        assert sum(masses.values()) == 1
        return tuple(sorted(masses.items()))

    def _endpoint(self, state):
        messages = {s.message_id: T.BASE._new_state(s, self.adapter) for s in self.specs}
        for spec, (_, _, gateway) in zip(self.specs, state):
            if gateway >= 0:
                messages[spec.message_id].gateway_entry_tick = gateway
        _, deliveries = T.BASE.schedule_cqf(messages, self.adapter, 0)
        totals = [0] * 5
        for spec in self.specs:
            if spec.message_id in deliveries and deliveries[spec.message_id] <= spec.deadline_tick:
                totals[0 if spec.kind == 'event' else 1 + FLOWS.index(spec.class_id)] += 1
        return tuple(totals)

    def calendar(self, actions, brute=False):
        masses = {self.initial(): Q(1)}
        for epoch, action in enumerate(actions):
            after = defaultdict(Q)
            for state, mass in masses.items():
                for nxt, probability in self.transition(epoch, state, action, brute):
                    after[nxt] += mass * probability
            masses = after
        return tuple(sum(mass * self.endpoint(s)[i] for s, mass in masses.items()) for i in range(5))


def weighted(value, multipliers):
    if len(multipliers) != 4 or any(x < 0 for x in multipliers):
        raise ValueError('four nonnegative protection multipliers required')
    return value[0] + sum(x * y for x, y in zip(multipliers, value[1:]))


def solver(kernel, actions, multipliers, memo=True):
    weighted((0, 0, 0, 0, 0), multipliers)
    def immediate(t, state):
        kernel.check()
        if t == 2:
            return weighted(kernel.endpoint(state), multipliers)
        return max(sum(p * immediate(t + 1, nxt) for nxt, p in kernel.transition(t, state, action))
                   for action in actions)

    def delayed(t, state, pending):
        kernel.check()
        if t == 2:
            return weighted(kernel.endpoint(state), multipliers)
        law = kernel.transition(t, state, pending)
        if t == 1:
            return sum(p * weighted(kernel.endpoint(nxt), multipliers) for nxt, p in law)
        # The NEXT action is selected BEFORE the CURRENT transition's noise.
        return max(sum(p * delayed(t + 1, nxt, next_action) for nxt, p in law) for next_action in actions)

    if memo:
        immediate = lru_cache(maxsize=None)(immediate)
        delayed = lru_cache(maxsize=None)(delayed)
    return immediate, delayed


def hierarchy(kernels, probabilities, actions, calendars, multipliers, memo=True):
    values = {calendar: sum(p * weighted(rows[calendar], multipliers)
                            for p, rows in zip(probabilities, calendars))
              for calendar in itertools.product(actions, repeat=2)}
    s0 = max(values[(a, a)] for a in actions)
    sphase = max(values.values())
    solvers = [solver(k, actions, multipliers, memo) for k in kernels]
    lag = max(sum(p * functions[1](0, k.initial(), pending)
                  for k, p, functions in zip(kernels, probabilities, solvers)) for pending in actions)
    relaxed = sum(p * functions[0](0, k.initial()) for k, p, functions in zip(kernels, probabilities, solvers))
    assert s0 <= sphase <= lag <= relaxed
    return s0, sphase, lag, relaxed


def deterministic_endpoint_check(parent, branch):
    spec = (T.BASE.MessageSpec('e', 'E', 'event', 0, 30720, 20, 2),)
    action = (4, 0, 0, 0, 0, 0, 0, 0)
    for delay in (1, 2209):
        k = Kernel(spec, parent, branch, delay, Q(1))
        direct = T.simulate_direct(spec, action, delay, branch, 1, T.TechnicalOutcomes(1), 1, parent, 0)
        law = k.transition(0, k.initial(), action)
        assert len(law) == 1 and law[0][1] == 1
        state = law[0][0]
        assert state[0][2] == direct.messages['e'].gateway_entry_tick
        assert k.endpoint(state)[0] == direct.timely_by_class()['E'][0]


def run():
    started = time.perf_counter()
    config = T.load(CONFIG)
    def check():
        if time.perf_counter() - started > config['wall_clock_cap_seconds']:
            raise TimeoutError('technical wall-clock budget exhausted')
    parent_path = ROOT / config['parent_contract']
    parent = T.load(parent_path)
    actions = tuple(tuple(a) for a in config['templates'])
    probabilities = tuple(Q(x) for x in config['scenario_probabilities'])
    assert sum(probabilities) == 1
    records, references, transitions = [], 0, 0
    for branch in config['branches']:
        deterministic_endpoint_check(parent, branch)
        for delay in config['response_ticks']:
            kernels = [Kernel(specs_for(atom), parent, branch, delay, Q(config['p_det']), check,
                              config['maximum_expanded_states_per_kernel']) for atom in config['scenario_atoms']]
            calendars = [{a: k.calendar(a) for a in itertools.product(actions, repeat=2)} for k in kernels]
            for k in kernels:
                # Independent UE assignment/detection enumeration on each reachable
                # second-epoch state, not merely on the initial state.
                for a in actions:
                    fast = k.transition(0, k.initial(), a)
                    assert fast == k.transition(0, k.initial(), a, True)
                    transitions += 1
                    for state, _ in fast:
                        for b in actions:
                            assert k.transition(1, state, b) == k.transition(1, state, b, True)
                            transitions += 1
            averages = {a: tuple(sum(p * values[a][i] for p, values in zip(probabilities, calendars)) for i in range(5))
                        for a in calendars[0]}
            # Deterministic tie: event then per-flow totals, then first menu calendar.
            anchor = max(averages, key=lambda a: averages[a])
            anchor_value = averages[anchor]
            b = anchor_value[1:]
            rows = []
            for text in config['lagrange_multipliers']:
                weights = (Q(text),) * 4
                values = hierarchy(kernels, probabilities, actions, calendars, weights)
                reference = hierarchy(kernels, probabilities, actions, calendars, weights, memo=False)
                assert values == reference
                references += 1
                upper = values[-1] - sum(x * y for x, y in zip(weights, b))
                feasible = [v for v in averages.values() if all(x >= y for x, y in zip(v[1:], b))]
                assert all(v[0] <= upper for v in feasible)
                rows.append({'lambda_per_flow': text, 's0_sphase_lag_relaxed': values,
                             'protected_upper': upper, 'upper_minus_anchor_events': upper - anchor_value[0]})
            records.append({'branch': branch, 'delay': delay, 'anchor': anchor, 'anchor_totals': anchor_value,
                            'bounds': rows, 'transition_cache_states': [k.transition.cache_info().currsize for k in kernels],
                            'endpoint_cache_states': [k.endpoint.cache_info().currsize for k in kernels]})
    return C.encode({'id': config['id'], 'decision': 'PASS_FINITE_FIXTURE_BOUND_SEMANTICS__NO_SOURCE_SCALE_VALUE_CONCLUSION',
                     'transition_reference_checks': transitions, 'bellman_reference_checks': references,
                     'deterministic_endpoint_checks': 4, 'records': records,
                     'formal_a0_executed': False, 'full_330_action_upper_bound': False,
                     'source_arrival_integration': False, 'training_updates': 0,
                     'evaluation_or_confirmation_accesses': 0,
                     'wall_clock_seconds': time.perf_counter() - started,
                     'provenance': {'config_sha256': T.sha256(CONFIG), 'parent_sha256': T.sha256(parent_path),
                                    'source_sha256': T.sha256(Path(__file__)),
                                    'cohort_source_sha256': T.sha256(Path(C.__file__)),
                                    'endpoint_source_sha256': T.sha256(Path(T.BASE.__file__)),
                                    'trajectory_source_sha256': T.sha256(Path(T.__file__))}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('preserve prior evidence; choose another output path')
    try:
        result = run()
    except TimeoutError as error:
        result = {'decision': 'INCOMPLETE_TECHNICAL_PREFLIGHT', 'reason': str(error), 'formal_a0_executed': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('records', 'provenance')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
