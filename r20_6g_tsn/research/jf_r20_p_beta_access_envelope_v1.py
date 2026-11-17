"""Beta-10000 access-count oracle envelope over all 330 candidate-P templates."""
import json, math, time
from functools import lru_cache
from pathlib import Path
from r20_6g_tsn.research import jf_r20_p_access_envelope_v1 as A
from r20_6g_tsn.research import jf_r20_vq_stagea_service_contract_v1_2 as S


def binomial_prefix(devices, p, maximum):
    if p == 0: return [1.0] + [0.0] * maximum, 0.0
    if p == 1: return [0.0] * (maximum + 1), 1.0 if devices > maximum else 0.0
    rows = [(1 - p) ** devices]
    ratio = p / (1 - p)
    for n in range(maximum): rows.append(rows[-1] * (devices - n) / (n + 1) * ratio)
    return rows, max(0.0, 1.0 - sum(rows))


def run():
    started = time.perf_counter(); parent_path = A.C.ROOT / 'r20_6g_tsn/configs/jf_r20_rl_successor_e1a0_temporal_allocation_v1.json'
    parent = A.C.T.load(parent_path); templates = tuple(A.C.T.S.weak_compositions(4, 8)); maximum = 60
    @lru_cache(maxsize=None)
    def value(action, n):
        return float(sum(k * mass for k, mass in A.distribution(action, n, 2209, A.Q(3,4), parent).items()))
    table = [[value(action, n) for n in range(maximum + 1)] for action in templates]
    oracle_by_n = [max(table[a][n] for a in range(len(templates))) for n in range(maximum + 1)]
    probabilities = S.beta_subframe_probabilities(3, 4, 1000)
    rows = []; total_gap = 0.0; total_tail_bound = 0.0
    for epoch, p in enumerate(probabilities):
        masses, tail = binomial_prefix(10000, p, maximum)
        oracle = sum(m * oracle_by_n[n] for n, m in enumerate(masses))
        action_values = [sum(m * table[a][n] for n, m in enumerate(masses)) for a in range(len(templates))]
        static = max(action_values); best = templates[action_values.index(static)]
        gap = oracle - static; total_gap += gap; total_tail_bound += 4 * tail
        rows.append({'epoch': epoch, 'mean_population': 10000 * p, 'oracle_prefix': oracle,
                     'best_precommitted_prefix': static, 'gap_prefix': gap,
                     'tail_probability': tail, 'gap_tail_upper_bound': 4 * tail,
                     'best_precommitted_action': best})
    return {'decision': 'BETA_ACCESS_COUNT_ORACLE_ENVELOPE_ONLY__NO_ENDPOINT_OR_RL_VALUE_CONCLUSION',
            'templates': len(templates), 'population_prefix': [0, maximum], 'epochs': 1000,
            'average_oracle_minus_epochwise_precommitted_reports': total_gap / 1000,
            'average_unresolved_gain_upper_bound': total_tail_bound / 1000,
            'maximum_epoch_gap_prefix': max(row['gap_prefix'] for row in rows),
            'epochs_with_positive_prefix_gap': sum(row['gap_prefix'] > 1e-15 for row in rows),
            'rows': rows, 'seconds': time.perf_counter() - started,
            'parent_sha256': A.C.T.sha256(parent_path), 'source_sha256': A.C.T.sha256(Path(__file__)),
            'formal_a0_executed': False, 'training_updates': 0}


if __name__ == '__main__':
    output = A.C.ROOT / 'r20_6g_tsn/artifacts/jf_r20_p_beta_access_envelope_v1/results.json'
    if output.exists(): raise FileExistsError('preserve evidence')
    result = run(); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
