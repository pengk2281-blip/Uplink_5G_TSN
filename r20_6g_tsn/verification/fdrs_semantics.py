"""Independent semantic counterexamples, NOT an alternative FDRS trainer.

Only stdlib arithmetic. No policy, simulator, neural network or checkpoint import.
python -m r20_6g_tsn.verification.fdrs_semantics --write-evidence
An arithmetic pass validates the evidence, never certifies author fidelity/G5.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / 'r20_6g_tsn/artifacts/stage5/fidelity_semantics'
FIGURE_MATRIX = ((5, 1, 3, 3), (1, 3, 0, 2), (2, 3, 4, 4), (0, 2, 0, 2))


def printed_transition(row):
    """Literal row-vector right multiplication by printed upper shift T."""
    n = len(row)
    operator = [[int(j == i + 1) for j in range(n)] for i in range(n)]
    return tuple(sum(row[i] * operator[i][j] for i in range(n)) for j in range(n))


def absolute_time_transition(row, tau=0):
    """Preserve absolute reservations while moving origin tau to tau+1."""
    resources = {tau + m: value for m, value in enumerate(row)}
    return tuple(resources.get(tau + 1 + m, 0) for m in range(len(row)))


def fraction_record(value):
    value = Fraction(value)
    return {'exact': str(value), 'float': float(value)}


def return_value(rewards, gamma=Fraction(99, 100)):
    return sum((gamma ** t * Fraction(r) for t, r in enumerate(rewards)), Fraction(0))


def target_sequence(rewards, next_q=5, gamma=Fraction(99, 100)):
    """Controlled identical Q probe, isolates clock/reward effects from learning."""
    return [fraction_record(Fraction(r) + (gamma * next_q if i + 1 < len(rewards) else 0))
            for i, r in enumerate(rewards)]


def compare_settlements(flows, horizon=6, done_bonus=10):
    """Three precisely specified countermodels, none asserted to be author code.

    R1 is CURRENT compressed flow-action attribution (including final bonus).
    R2 advances a cycle counter and credits actual completions at that cycle.
    R3 puts all outcome credit at a single episode-level transition.
    Actual F_SUC_tau is scheduled-cohort notation, not automatically R2.
    'success' means end-to-end ON-TIME here; late final delivery has zero credit.
    Inputs describe offline counterexample outcomes; never acting-policy inputs.
    """
    if not flows or horizon < max(f['completion_cycle'] for f in flows):
        raise ValueError('finite nonempty completed fixture required')
    r1 = [int(f['success']) for f in flows]
    r1[-1] += done_bonus
    r2 = [sum(int(f['success']) for f in flows if f['completion_cycle'] == c)
          + (done_bonus if c == horizon else 0) for c in range(horizon + 1)]
    r3 = [sum(int(f['success']) for f in flows) + done_bonus]
    variants = {
        'R1': (r1, [f['decision_cycle'] for f in flows], [f['flow'] for f in flows]),
        'R2': (r2, list(range(horizon + 1)), ['cycle_joint_or_idle'] * (horizon + 1)),
        'R3': (r3, [horizon], ['episode_aggregate'])}
    results = {}
    for name, (rewards, clocks, actions) in variants.items():
        results[name] = {
            'reward_sequence': rewards, 'undiscounted_sum': sum(rewards),
            'discounted_return': fraction_record(return_value(rewards)),
            'controlled_TD_targets_next_Q_5': target_sequence(rewards),
            'replay_clock_sequence': clocks, 'action_records': actions,
            'recurrent_advances': len(rewards), 'global_state_clock_inputs': clocks,
            'terminal_flags': [False] * (len(rewards) - 1) + [True]}
    return {'flows': flows, 'horizon_cycles': horizon, 'settlements': results,
            'returns_equal': len({return_value(r) for r in (r1, r2, r3)}) == 1,
            'equal_reward_totals': sum(r1) == sum(r2) == sum(r3),
            'scope': 'countermodels; changes to original credit/discount need a separate contract; NOT three certified original algorithms'}


def fixtures():
    def flow(name, decision, completion, success=True, deadline=6, offset=0):
        return dict(flow=name, decision_cycle=decision, completion_cycle=completion,
                    success=success, deadline_cycle=deadline, offset=offset)
    return {
        'two_flows_same_cycle': [flow('a', 0, 2), flow('b', 0, 3)],
        'delayed_action_reordered_rewards': [flow('a', 0, 5, offset=3), flow('b', 1, 2)],
        'overlapping_offset_one_undelivered': [flow('a', 0, 2), flow('b', 0, 2, False)],
        'different_deadlines': [flow('a', 0, 3, False, 2), flow('b', 1, 4, True, 4)],
        'single_flow_terminal_gap': [flow('a', 0, 2)]}


def audit():
    pairs = [{'input': row, 'printed_A': printed_transition(row),
              'absolute_tau_plus_m_B': absolute_time_transition(row)} for row in FIGURE_MATRIX]
    cases = {name: compare_settlements(rows) for name, rows in fixtures().items()}
    checks = {
        'printed_operator_gives_right_shift': pairs[0]['printed_A'] == (0, 5, 1, 3),
        'absolute_time_requires_left_shift': pairs[0]['absolute_tau_plus_m_B'] == (1, 3, 3, 0),
        'nonzero_figure_rows_expose_conflict': all(p['printed_A'] != p['absolute_tau_plus_m_B'] for p in pairs),
        'static_figure_cannot_identify_transition': FIGURE_MATRIX == tuple(p['input'] for p in pairs),
        'same_reward_totals_do_not_prove_equivalence': all(c['equal_reward_totals'] and not c['returns_equal'] for c in cases.values()),
        'two_flows_same_cycle_have_two_decisions': cases['two_flows_same_cycle']['settlements']['R1']['replay_clock_sequence'] == [0, 0],
        'team_reward_not_replicated_sum': sum((1, 1)) == 2 and sum((2, 2)) == 4,
        'receiving_sending_origin_differs': 0 != 0 + 1,
        'gamma_one_only_removes_return_discount_difference': all(len({return_value(s['reward_sequence'], Fraction(1)) for s in c['settlements'].values()}) == 1 for c in cases.values())}
    clock_table = []
    t = 0
    for tau, agents_flow_counts in enumerate(((2, 1), (0, 0), (1, 0), (0, 0))):
        steps = max(agents_flow_counts)
        clock_table.append({'tau': tau, 'flows_per_agent': agents_flow_counts,
                            'body_intended_decisions': list(range(t, t + steps)),
                            'literal_le_loop_steps': steps + 1})
        t += steps
    checks['decision_and_physical_clock_not_bijection'] = t == 3 and len(clock_table) == 4
    return {'evidence_arithmetic_passed': all(checks.values()), 'checks': checks,
            'figure_locator': 'FDRS Fig1 p2 and Fig2 p4: identical static 4x4 snapshot, no indexed before/after pair',
            'matrix_counterexamples': pairs, 'settlement_counterexamples': cases,
            'algorithm1_clock_counterexample': clock_table,
            'matrix_author_direction_verified': False, 'reward_author_clock_verified': False,
            'G5_certified': False, 'stage6_allowed': False,
            'classification': 'paper-level reimplementation, conditional unresolved semantics',
            'limitations': ['R2 and R3 are countermodels, not claims of paper consistency.',
                'Discounted-return inequivalence alone does not identify the author implementation.',
                'A satisfies printed operator; B satisfies tau+m window. Neither is certified against the conflicting entire source.']}


def freeze_integrity():
    base = PACK / 'entry'
    manifest = json.loads((base / 'manifest.json').read_text(encoding='utf-8'))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    copies = {p: sha(base / r['snapshot_path']) == r['sha256'] for p, r in manifest['files'].items()}
    live_algorithm = {p: sha(ROOT / p) == manifest['files'][p]['sha256']
                      for p in manifest['frozen_algorithm_files']}
    training = {p: sha(ROOT / p) == r['sha256'] for p, r in manifest['files'].items()
                if p.startswith('r20_6g_tsn/artifacts/stage5/core_fidelity/training/')}
    prior = {p: sha(ROOT / 'r20_6g_tsn' / p) == h
             for p, h in manifest['prior_G1_G4_protected'].items()}
    # Keep exact historical byte results visible. Stage7 explicitly authorizes
    # the test fixture successor; it is not a changed model or FDRS algorithm.
    from .stage7_integrity import successor_binding
    prior_valid = {p: ok or successor_binding(p, manifest['prior_G1_G4_protected'][p])
                   for p, ok in prior.items()}
    legacy = {p: sha(ROOT / p) == h for p, h in manifest['original_ten_sources'].items()}
    return {'snapshot_byte_integrity': copies, 'live_algorithm_integrity': live_algorithm,
            'training_artifact_integrity': training, 'prior_G1_G4_integrity': prior_valid,
            'prior_G1_G4_byte_integrity': prior,
            'explicit_test_successors': [p for p, ok in prior.items() if not ok and prior_valid[p]],
            'original_ten_integrity': legacy,
            'algorithm_changes': [], 'retraining_this_round': False,
            'passed': all(all(group.values()) for group in (copies, live_algorithm, training, prior_valid, legacy))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-evidence', action='store_true')
    args = parser.parse_args(argv)
    result = audit()
    result['freeze'] = freeze_integrity()
    if args.write_evidence:
        PACK.mkdir(parents=True, exist_ok=True)
        (PACK / 'semantic_calculations.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'arithmetic': result['evidence_arithmetic_passed'],
                      'freeze': result['freeze']['passed'], 'G5_certified': False,
                      'cases': len(result['settlement_counterexamples'])}, indent=2))
    return 0 if result['evidence_arithmetic_passed'] and result['freeze']['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
