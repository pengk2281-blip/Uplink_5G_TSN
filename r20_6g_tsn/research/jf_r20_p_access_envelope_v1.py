"""Exact within-epoch access envelope for all 330 P templates; no endpoint claim."""
import json, time
from fractions import Fraction as Q
from pathlib import Path
from r20_6g_tsn.research import jf_r20_rl_successor_e1a0_cohort_preflight_v2 as C


def distribution(template, n, delay, p, parent):
    state = (C.Cohort('E', 0, 10**9, 0, False, n),) if n else ()
    windows = [(start, end, template[index]) for start, end, index in C.T.period_windows(parent, 0)]
    law = C.propagate(state, windows, delay, p)
    result = {}
    for final, mass in law.items():
        reported = sum(row.count for row in final if row.reported)
        result[reported] = result.get(reported, Q(0)) + mass
    return result


def run():
    started = time.perf_counter()
    parent_path = C.ROOT / 'r20_6g_tsn/configs/jf_r20_rl_successor_e1a0_temporal_allocation_v1.json'
    parent = C.T.load(parent_path); templates = tuple(C.T.S.weak_compositions(4, 8)); p = Q(3, 4); delay = 2209
    rows = []; winners = {}
    for n in range(31):
        values = []
        for action in templates:
            law = distribution(action, n, delay, p, parent)
            values.append(sum(Q(k) * mass for k, mass in law.items()))
        best = max(values); best_actions = [templates[i] for i, value in enumerate(values) if value == best]
        concentrated = max(value for action, value in zip(templates, values) if sum(q > 0 for q in action) == 1)
        rows.append({'population': n, 'best_expected_reports': str(best),
                     'best_concentrated_expected_reports': str(concentrated),
                     'concentrated_is_optimal': concentrated == best,
                     'best_action_count': len(best_actions), 'first_best_action': best_actions[0]})
        winners[n] = (best, concentrated)
    # Poisson-10 integral with a rigorous tail interval: reports lie in [0,n].
    probability = Q(1)  # encoded below as floats because exp(-10) is transcendental
    import math
    mass = math.exp(-10); fixed = 0.0; oracle = 0.0; covered = 0.0
    for n in range(31):
        if n: mass *= 10 / n
        covered += mass; oracle += mass * float(winners[n][0]); fixed += mass * float(winners[n][1])
    tail = 1 - covered
    return {'decision': 'ACCESS_MECHANISM_ENVELOPE_ONLY__NO_ENDPOINT_OR_RL_VALUE_CONCLUSION',
            'templates': len(templates), 'population_range': [0,30], 'delay_ticks': delay, 'p_det': '3/4',
            'rows': rows, 'poisson10': {'covered_probability': covered, 'tail_probability': tail,
                'population_oracle_minus_best_concentrated_partial_expectation': oracle - fixed,
                'unresolved_gain_upper_bound_from_tail': tail * 31},
            'seconds': time.perf_counter() - started, 'parent_sha256': C.T.sha256(parent_path),
            'source_sha256': C.T.sha256(Path(__file__)), 'formal_a0_executed': False, 'training_updates': 0}


if __name__ == '__main__':
    output = C.ROOT / 'r20_6g_tsn/artifacts/jf_r20_p_access_envelope_v1/results.json'
    if output.exists(): raise FileExistsError('preserve evidence')
    result = run(); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
