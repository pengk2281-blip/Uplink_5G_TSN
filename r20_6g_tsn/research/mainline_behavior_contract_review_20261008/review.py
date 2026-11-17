"""Independent scalar action/score/softmax verification of all saved states."""
from collections import Counter
from fractions import Fraction
from time import monotonic
import math
import numpy as np
from .common import ROOT, BASE, OUT, CONFIG, PARENT, BOUND, SORT, read, sha, write, rows


def scalar_snapshot(logits, meta):
    domain = tuple(i for i in range(len(meta['mask'])) if meta['mask'][i])
    assert domain and len(logits) == 9
    assert all(math.isfinite(float(logits[i])) if i in domain else math.isinf(float(logits[i])) and logits[i] < 0 for i in range(9))
    winner = sorted(domain, key=lambda i: (-float(logits[i]), meta['deadlines'].get(meta['actions'][i], 10**30), meta['actions'][i]))[0]
    values = {i: Fraction(meta['guidance'][i]) for i in domain}
    top = max(values.values())
    optimal = [i for i in domain if values[i] == top]
    other = [i for i in domain if values[i] < top]
    reference = max(float(logits[i]) for i in domain)
    weights = {i: math.exp(float(logits[i]) - reference) for i in domain}
    denominator = math.fsum(weights.values())
    expected = math.fsum(weights[i] / denominator * float(top - values[i]) for i in domain)
    high = math.fsum(weights[i] / denominator for i in domain if top - values[i] > Fraction(1, 20))
    gap = max(float(logits[i]) for i in optimal) - max(float(logits[i]) for i in other) if other else None
    return dict(action=winner, regret=str(top - values[winner]), optimal=optimal, boundary_gap=gap,
                error_exact_tie=values[winner] < top and gap == 0., expected_regret=expected,
                high_regret_probability=high, single_legal=len(domain) == 1, all_legal_G_tied=not other)


def independently_classified(old, new, meta, before, after, numeric):
    legal = [i for i, ok in enumerate(meta['mask']) if ok]
    t = legal[0]
    identical = all(Fraction.from_float(float(old[j])) - Fraction.from_float(float(old[t])) ==
                    Fraction.from_float(float(new[j])) - Fraction.from_float(float(new[t])) for j in legal)
    g = {i: Fraction(meta['guidance'][i]) for i in legal}
    ishigh = [max(g.values()) - g[j] > Fraction(1, 20) for j in legal]
    directions = {}
    for name, key, invariant in (('expected', 'expected_regret', identical or before['all_legal_G_tied']),
                                 ('high_probability', 'high_regret_probability', identical or not any(ishigh) or all(ishigh))):
        x, y = before[key], after[key]
        tol = numeric['absolute'] + numeric['relative'] * max(abs(x), abs(y))
        if invariant:
            directions[name] = 'unchanged_identity'
        elif y - x > tol:
            directions[name] = 'increase'
        elif x - y > tol:
            directions[name] = 'decrease'
        else:
            directions[name] = 'numerically_unresolved'
    return directions


def verify_view(q, old, new, meta, pairs, cfg):
    before, after = scalar_snapshot(old, meta), scalar_snapshot(new, meta)
    maximum_error = 0.
    for name, observed in (('before', before), ('after', after)):
        for key, value in observed.items():
            if key in ('expected_regret', 'high_regret_probability'):
                error = abs(q[name][key] - value)
                maximum_error = max(maximum_error, error)
                assert error <= cfg['absolute'] + cfg['relative'] * max(abs(value), abs(q[name][key]))
            else:
                assert q[name][key] == value, (name, key)
    directions = independently_classified(old, new, meta, before, after, cfg)
    for name, key in (('expected', 'expected_regret'), ('high_probability', 'high_regret_probability')):
        r = q[name]
        assert r['direction'] == directions[name]
        assert r['before'] == q['before'][key] and r['after'] == q['after'][key]
        assert r['delta'] == r['after'] - r['before']
        assert r['raw_sign'] == ('positive' if r['delta'] > 0 else 'negative' if r['delta'] < 0 else 'zero')
        assert r['resolution'] == cfg['absolute'] + cfg['relative'] * max(abs(r['before']), abs(r['after']))
    minus = sum((float(new[t]) - float(new[c])) - (float(old[t]) - float(old[c])) < -1e-10 for t, c in pairs)
    assert minus == q['protected_margin_declines']
    rb, ra = Fraction(before['regret']), Fraction(after['regret'])
    expected_up = directions['expected'] == 'increase'
    prob_up = directions['high_probability'] == 'increase'
    unchanged = before['action'] == after['action']
    flags = dict(action_changed=not unchanged, correct_before=rb == 0, error_before=rb > 0, correct_after=ra == 0,
                 new_error=rb == 0 and ra > 0, corrected=rb > 0 and ra == 0, regret_increased=ra > rb, regret_decreased=ra < rb,
                 expected_increased=expected_up, expected_decreased=directions['expected'] == 'decrease',
                 expected_unresolved=directions['expected'] == 'numerically_unresolved',
                 high_probability_increased=prob_up, high_probability_decreased=directions['high_probability'] == 'decrease',
                 high_probability_unresolved=directions['high_probability'] == 'numerically_unresolved',
                 margin_declined=minus > 0, margin_declined_action_unchanged=minus > 0 and unchanged,
                 action_unchanged_expected_increased=unchanged and expected_up,
                 action_unchanged_high_probability_increased=unchanged and prob_up,
                 margin_declined_expected_increased=minus > 0 and expected_up,
                 margin_declined_high_probability_increased=minus > 0 and prob_up,
                 mask_error=not meta['mask'][after['action']], H_error=not meta['h_mask'][after['action']],
                 last_error=bool(meta['last']) and not meta['h_mask'][after['action']],
                 retry_error=bool(meta['retry']) and not meta['h_mask'][after['action']])
    assert flags == q['flags']
    return before, after, flags, minus, maximum_error


def main():
    start = monotonic()
    cfg = read(CONFIG)
    manifest = read(OUT / 'manifest.json')
    assert not [p for p, h in manifest['bindings'].items() if sha(ROOT / p) != h]
    inp = rows(SORT / 'inputs.jsonl.gz')
    index = {(s['config'], s['record_index']): i for i, s in enumerate(inp)}
    pairlist = read(BASE / 'artifacts/innovation_guard_feasibility/pairs.json')
    bystate = [[] for _ in inp]
    for pair in pairlist:
        assert len(pair['occurrences']) == 1
        o = pair['occurrences'][0]
        i = index[o['config'], o['record_index']]
        assert Fraction(inp[i]['guidance'][pair['target']]) - Fraction(inp[i]['guidance'][pair['competitor']]) == Fraction(o['gap']) > Fraction(1, 20)
        bystate[i].append((pair['target'], pair['competitor']))
    total_counts = {v: Counter() for v in cfg['views']}
    total_margin = Counter()
    maximum_error = 0.
    cells = 0
    for cp in cfg['checkpoints']:
        for v in cfg['variants']:
            for seed in cfg['seeds']:
                assert monotonic() - start < cfg['review_seconds']
                cell = f'{v}_seed{seed}_cp{cp}'
                with np.load(BOUND / f'bundles/{cell}.npz', allow_pickle=False) as z:
                    origold, orignew = z['logits_before'], z['logits_after']
                pool = rows(PARENT / f'states/{cell}.jsonl.gz')
                output = rows(OUT / f'states/{cell}.jsonl.gz')
                assert len(output) == len(pool) == len(inp) == 7680
                grouped = {name: {} for name in cfg['views']}
                baseline = []
                for i, (m, p, r) in enumerate(zip(inp, pool, output)):
                    assert (r['cell'], r['global_index'], r['config'], r['record_index'], r['input_hash'], r['critical'], r['region']) == (cell, i, m['config'], m['record_index'], m['input_hash'], m['critical'], m['region'])
                    pp = [np.asarray([s if s is not None else -np.inf for s in p[key]]) for key in ('logits_before', 'logits_candidate')]
                    for name, scores in zip(cfg['views'], ((origold[i], orignew[i]), pp)):
                        b, a, flags, margins, err = verify_view(r['views'][name], *scores, m, bystate[i], cfg['numeric_resolution'])
                        maximum_error = max(maximum_error, err)
                        if name == cfg['views'][0]:
                            baseline.append(b)
                        keys = ('all', 'config:' + m['config'], 'critical:' + str(m['critical']), 'region:' + m['region'],
                                'legal:' + ('single' if sum(m['mask']) == 1 else 'multiple'),
                                'config:' + m['config'] + '|legal:' + ('single' if sum(m['mask']) == 1 else 'multiple'))
                        for key in keys:
                            q = grouped[name].setdefault(key, dict(n=0, flags=Counter(), margin=0, b=Fraction(0), a=Fraction(0)))
                            q['n'] += 1; q['flags'].update({k: int(val) for k, val in flags.items()}); q['margin'] += margins
                            if flags['error_before']:
                                q['b'] += Fraction(b['regret']); q['a'] += Fraction(a['regret'])
                result = read(OUT / f'cells/{cell}.json')
                assert result['baseline_correct'] == sum(b['regret'] == '0' for b in baseline)
                assert result['baseline_errors'] == sum(b['regret'] != '0' for b in baseline)
                assert result['wrong_exact_ties'] == sum(b['error_exact_tie'] for b in baseline)
                assert result['single_legal'] == sum(b['single_legal'] for b in baseline)
                assert result['all_legal_G_tied'] == sum(b['all_legal_G_tied'] for b in baseline)
                distances = [-b['boundary_gap'] for b in baseline if b['regret'] != '0' and b['boundary_gap'] is not None and b['boundary_gap'] < 0]
                assert result['errors_behind_strict_boundary'] == len(distances)
                assert result['required_strict_crossing_distance_min'] == (min(distances) if distances else None)
                assert result['required_strict_crossing_distance_max'] == (max(distances) if distances else None)
                for name in cfg['views']:
                    for key, q in grouped[name].items():
                        ref = result['views'][name][key]
                        assert ref['states'] == q['n'] and ref['counts'] == dict(q['flags']) and ref['protected_margin_declines'] == q['margin']
                        assert (ref['original_error_G_sum'], ref['after_entry_error_G_sum']) == (str(q['b']), str(q['a']))
                        assert ref['state_error_ratio'] == q['flags']['error_before'] / q['n']
                    total_counts[name].update(grouped[name]['all']['flags'])
                    total_margin[name] += grouped[name]['all']['margin']
                cells += 1
                print('review', cell, 'complete', flush=True)
    summary = read(OUT / 'summary.json')
    assert cells == 18 and summary['comparisons'] == 36 and summary['state_comparisons'] == 276480
    for name in cfg['views']:
        assert dict(total_counts[name]) == summary['totals'][name]['counts']
        assert total_margin[name] == summary['totals'][name]['protected_margin_declines']
    assert not [p for p, h in manifest['bindings'].items() if sha(ROOT / p) != h]
    assert monotonic() - start < cfg['review_seconds']
    write('review.json', dict(passed=True, cells=cells, comparisons=36, state_comparisons=276480,
                             implementation='independent sorted exact argmax, Fraction G, scalar math.exp/math.fsum; no execution metric reuse',
                             max_risk_absolute_difference=maximum_error, seconds=monotonic() - start,
                             numeric_limits='agreement of two floating implementations is not a rigorous probability interval certificate'))
    old_feas = [read(BASE / f'artifacts/mainline_repair_feasibility_v1_1/cells/{v}_seed{s}_cp{cp}.json') for cp in (0, 3) for v in cfg['variants'] for s in cfg['seeds']]
    feasibility = Counter(q['classification'] for q in old_feas)
    write('contract_review.json', dict(
        original_structure_and_observation_preserved=True,
        action_legality_requires_H=True,
        best_set_behavior_differs_from_single_label=True,
        greedy_preservation_not_sufficient_for_stochastic_safety=True,
        all_pair_margin_monotonicity_not_sufficient_for_expected_G_safety=True,
        same_batch_mean_loss_not_sufficient_for_state_behavior=True,
        contract_satisfiable_in_independent_state_logit_space='structural requirements only, by concentrating on each state optimal set; not a shared-network/optimizer feasibility certificate',
        shared_parameter_full_contract_feasibility='UNKNOWN',
        old_local_LP=dict(feasible_and_blocked=dict(feasibility), strict_contradiction_certificates=0,
                          transfer_to_new_contract=False, repeated_solver_calls=0),
        original_exact_alias_audit=read(PARENT / 'information_audit.json'),
        proposed_correction_window=cfg['future_window_proposal'],
        full_window_trajectory_available=False,
        numeric_risk_interval_certificate_implemented=False,
        candidate_constructor_implemented=False,
        learner_transaction_adapter_implemented=False,
        old_acceptance_changed=False,
        next_unique_prerequisite='review and specify whether the prospective behavior contract is adopted; then a single fixed candidate constructor, rigorous numerical treatment, and transaction preflight are needed before any static repair trial',
        interpretation='review complete; no validated repair, solver feasibility or learning result'))
    write('decision.json', dict(status='FRONT_REVIEW_COMPLETE_REPAIR_NOT_READY',
                               diagnosis_review_passed=True, prospective_contract_adopted=False,
                               old_acceptance_changed=False, new_candidate_feasibility_resolved=False,
                               original_learner_modified=False, repair_implemented=False, training_permission=False,
                               G8_original=False, G8_claims_closure=True, V3=False, Stage8C5_allowed=False,
                               Learning_Benefit=False, Amortization_Benefit=False, Closed_loop_Benefit=False,
                               RL_independent_necessity=False))
    files = [p for p in OUT.rglob('*') if p.is_file()]
    write('review_manifest.json', dict(bindings={**manifest['bindings'], **{p.relative_to(ROOT).as_posix(): sha(p) for p in files}}))


if __name__ == '__main__':
    main()
