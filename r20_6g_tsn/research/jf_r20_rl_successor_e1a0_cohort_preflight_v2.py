"""Exact conditional CB law and cache-key counterexamples; no policy evaluation.

Only the exchangeable occupancy law is cached. Full trajectories, successful
report readiness, EDF queues and CQF cannot be cached by retry sequences alone.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from r20_6g_tsn.research import jf_r20_rl_successor_e1a0_transition_endpoint_preflight_v1 as T

ROOT = T.ROOT
CONFIG = ROOT / 'r20_6g_tsn/configs/jf_r20_rl_successor_e1a0_cohort_preflight_v2.json'
OUTPUT = ROOT / 'r20_6g_tsn/artifacts/jf_r20_rl_successor_e1a0_cohort_preflight_v2/results.json'


@lru_cache(maxsize=1024)
def singleton_counts(n: int, q: int) -> tuple[tuple[int, int], ...]:
    """Integer assignment counts, with q^n equiprobable labelled assignments."""
    if n < 0 or q < 1:
        raise ValueError('nonnegative population and positive CB units required')
    states = {(q, 0): 1}
    for _ in range(n):
        nxt = defaultdict(int)
        for (empty, single), ways in states.items():
            if empty:
                nxt[empty - 1, single + 1] += ways * empty
            if single:
                nxt[empty, single - 1] += ways * single
            multi = q - empty - single
            if multi:
                nxt[empty, single] += ways * multi
        states = nxt
    by_single = defaultdict(int)
    for (_, single), ways in states.items():
        by_single[single] += ways
    assert sum(by_single.values()) == q ** n
    return tuple(sorted(by_single.items()))


@lru_cache(maxsize=2048)
def success_count_law(n: int, q: int, p: Fraction) -> tuple[tuple[int, Fraction], ...]:
    if not 0 <= p <= 1:
        raise ValueError('invalid detection probability')
    law = defaultdict(Fraction)
    for single, ways in singleton_counts(n, q):
        assignment_mass = Fraction(ways, q ** n)
        for k in range(single + 1):
            mass = assignment_mass * math.comb(single, k) * p ** k * (1 - p) ** (single - k)
            if mass:
                law[k] += mass
    assert sum(law.values()) == 1
    return tuple(sorted(law.items()))


def bounded_vectors(total: int, counts: tuple[int, ...]):
    if not counts:
        if total == 0:
            yield ()
        return
    for first in range(max(0, total - sum(counts[1:])), min(counts[0], total) + 1):
        for rest in bounded_vectors(total - first, counts[1:]):
            yield (first, *rest)


@lru_cache(maxsize=4096)
def cohort_success_law(counts: tuple[int, ...], q: int, p: Fraction) -> tuple[tuple[tuple[int, ...], Fraction], ...]:
    """All UEs independently choose one of q units; common iid detection p.

Conditional on total successes k, exchangeability makes the successful subset
uniform among C(N,k) subsets. Allocate it by multivariate hypergeometric mass.
No class-specific detector, power capture, or persistent assignment is implied.
"""
    if any(n < 0 for n in counts):
        raise ValueError('negative cohort count')
    n = sum(counts)
    result = {}
    for k, mass in success_count_law(n, q, p):
        denominator = math.comb(n, k)
        for vector in bounded_vectors(k, counts):
            weight = math.prod(math.comb(size, chosen) for size, chosen in zip(counts, vector))
            result[vector] = mass * Fraction(weight, denominator)
    assert sum(result.values()) == 1
    return tuple(sorted(result.items()))


def brute_success_law(counts: tuple[int, ...], q: int, p: Fraction):
    """Independent reference: enumerate labelled unit choices and detections."""
    groups = tuple(g for g, n in enumerate(counts) for _ in range(n))
    law = defaultdict(Fraction)
    for assignment in itertools.product(range(q), repeat=len(groups)):
        occupancy = Counter(assignment)
        singles = [i for i, choice in enumerate(assignment) if occupancy[choice] == 1]
        for detections in itertools.product((0, 1), repeat=len(singles)):
            success = [0] * len(counts)
            probability = Fraction(1, q ** len(groups))
            for index, detected in zip(singles, detections):
                probability *= p if detected else 1 - p
                success[groups[index]] += detected
            if probability:
                law[tuple(success)] += probability
    return tuple(sorted(law.items()))


@dataclass(frozen=True, order=True)
class Cohort:
    tag: str
    generation: int
    deadline: int
    ready: int
    reported: bool
    count: int


def canonical(rows):
    counts = defaultdict(int)
    for row in rows:
        if row.count:
            counts[(row.tag, row.generation, row.deadline, row.ready, row.reported)] += row.count
    return tuple(Cohort(*key, n) for key, n in sorted(counts.items()))


def cb_transition(state: tuple[Cohort, ...], start: int, end: int, delay: int, q: int, p: Fraction, *, brute: bool = False):
    """Conditional access step only. Successful reports await end+delay.

    Expired UEs leave the hidden active population but remain in the externally
    maintained arrival denominator. Reported rows are retained for data service.
    """
    if end <= start or delay < 1 or q < 0:
        raise ValueError('invalid timing or CB count')
    retained = [row for row in state if row.reported or row.deadline > start]
    eligible = [row for row in retained if not row.reported and row.generation <= start and row.ready <= start]
    eligible_set = set(eligible)
    other = [row for row in retained if row not in eligible_set]
    if q == 0 or not eligible:
        return ((canonical(retained), Fraction(1)),)
    law = brute_success_law if brute else cohort_success_law
    result = defaultdict(Fraction)
    for successes, mass in law(tuple(row.count for row in eligible), q, p):
        nxt = list(other)
        for row, k in zip(eligible, successes):
            nxt.append(replace(row, count=k, ready=end + delay, reported=True))
            nxt.append(replace(row, count=row.count - k, ready=end + delay))
        result[canonical(nxt)] += mass
    assert sum(result.values()) == 1
    return tuple(sorted(result.items()))


def propagate(initial, windows, delay, p, *, brute=False):
    law = {canonical(initial): Fraction(1)}
    for start, end, q in windows:
        nxt = defaultdict(Fraction)
        for state, mass in law.items():
            for successor, probability in cb_transition(state, start, end, delay, q, p, brute=brute):
                nxt[successor] += mass * probability
        law = nxt
    return dict(law)


def cache_counterexamples(parent):
    q = (4, 0, 0, 0, 0, 0, 0, 0)
    spec = (T.BASE.MessageSpec('e', 'event', 'event', 0, 30720, 20, 2),)
    outcomes = T.TechnicalOutcomes(1)
    rows = []
    for delay in (1, 2209):
        result = T.simulate_direct(spec, q, delay, 'frequency_disjoint_coexistence', 1, outcomes, 6, parent, 0)
        rows.append({'delay': delay, 'report_ready_tick': result.messages['e'].report_ready_tick,
                     'first_data_window': result.data_log[0]['window'], 'delivery_tick': result.messages['e'].delivery_tick})
    retry_equal = T.S.retry_sequence(q, parent, 1) == T.S.retry_sequence(q, parent, 2209)
    same_support = (1, 3, 0, 0, 0, 0, 0, 0), (3, 1, 0, 0, 0, 0, 0, 0)
    return {
        'same_retry_and_lane_different_complete_endpoint': {
            'template': q, 'retry_equal': retry_equal, 'outcomes': rows,
            'counterexample_confirmed': retry_equal and rows[0]['delivery_tick'] != rows[1]['delivery_tick'],
        },
        'same_active_windows_different_contention_law': {
            'templates': same_support,
            'retry_equal': T.S.retry_sequence(same_support[0], parent, 1) == T.S.retry_sequence(same_support[1], parent, 1),
            'lanes_equal': T.S.lane_profile(same_support[0], 1, 'frequency_disjoint_coexistence') == T.S.lane_profile(same_support[1], 1, 'frequency_disjoint_coexistence'),
            'two_ues_first_window_expected_successes': ['0', '4/3'],
            'counterexample_confirmed': success_count_law(2, 1, Fraction(1)) != success_count_law(2, 3, Fraction(1)),
        },
    }


def encode(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {str(k): encode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(v) for v in value]
    return value


def run(config_path=CONFIG):
    started = time.perf_counter()
    config = T.load(config_path)
    parent_path = ROOT / config['parent_contract']
    parent = T.load(parent_path)
    def budget():
        if time.perf_counter() - started > config['wall_clock_cap_seconds']:
            raise TimeoutError('technical preflight cap; no formal conclusion')
    cases = 0
    for n in range(config['direct_population_max'] + 1):
        for left in range(n + 1):
            for q in config['q_grid']:
                for p_text in config['p_grid']:
                    budget()
                    p = Fraction(p_text)
                    assert cohort_success_law((left, n - left), q, p) == brute_success_law((left, n - left), q, p)
                    cases += 1
    windows = [(13168, 15360, 2), (17568, 19760, 2), (43888, 46080, 4)]
    initial = (Cohort('old', 0, 30720, 0, False, 2), Cohort('new', 30720, 92160, 30720, False, 1))
    paths = []
    for delay in config['retry_delays']:
        for p_text in config['p_grid']:
            budget()
            direct = propagate(initial, windows, delay, Fraction(p_text), brute=True)
            cached = propagate(initial, windows, delay, Fraction(p_text))
            assert direct == cached and sum(cached.values()) == 1
            paths.append({'delay': delay, 'p': p_text, 'terminal_states': len(cached), 'exact': True})
    witnesses = cache_counterexamples(parent)
    assert all(row['counterexample_confirmed'] for row in witnesses.values())
    cold = []
    for n in config['conditional_population_costs']:
        for q in config['q_grid']:
            budget()
            success_count_law.cache_clear()
            singleton_counts.cache_clear()
            tick = time.perf_counter()
            law = success_count_law(n, q, Fraction(3, 4))
            elapsed = time.perf_counter() - tick
            assert sum(mass for _, mass in law) == 1
            cold.append({'n': n, 'q': q, 'seconds': elapsed, 'success_count_states': len(law)})
    return encode({
        'id': config['id'],
        'decision': 'PASS_EXACT_CONDITIONAL_COHORT_CB_LAW__REJECT_RETRY_ONLY_ENDPOINT_CACHE__FORMAL_A0_BLOCKED',
        'law_equivalence_cases': cases, 'multi_window_equivalence_cases': len(paths), 'multi_window_rows': paths,
        'cache_counterexamples': witnesses, 'conditional_law_cold_timings': cold,
        'limitations': {
            'full_arrival_retry_probability_integration_implemented': False,
            'full_cqf_cohort_lumping_proved': False,
            'formal_oracle_optimized': False,
            'formal_cost_estimate_seconds': None,
            'prior_400896_units_and_projection_valid_for_formal_launch': False,
            'meaning_of_exact': 'rational conditional law and bounded technical fixtures, not complete E1-A0 expectation',
        },
        'scope': config['scope'],
        'provenance': {'config_sha256': T.sha256(config_path), 'parent_sha256': T.sha256(parent_path),
                       'source_sha256': T.sha256(Path(__file__)),
                       'explicit_fixture_source_sha256': T.sha256(Path(T.__file__))},
        'wall_clock_seconds': time.perf_counter() - started,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('preserve existing run; use a distinct output path')
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('decision', 'law_equivalence_cases', 'multi_window_equivalence_cases', 'wall_clock_seconds', 'limitations')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
