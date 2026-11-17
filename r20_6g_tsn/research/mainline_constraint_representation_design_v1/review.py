"""Independent design oracle. Does not import primary specification or fixtures."""
import hashlib
import json
import math
from fractions import Fraction
from time import monotonic
import numpy as np
from .common import *


def independent_layout(rows, binding):
    nw = sum(len(r['witness_actions']) for r in rows)
    expected = [r['global_index'] for r in rows if r['critical']]
    high = []
    singleton = {}
    for row in rows:
        values = {int(j): Fraction(v) for j, v in row['regrets'].items()}
        assert set(values) == set(row['legal_actions'])
        assert min(values.values()) == 0 < max(values.values())
        assert all(math.isfinite(float(v)) and v >= 0 for v in values.values())
        high_exists = row['critical'] and min(values.values()) <= Fraction(1, 20) < max(values.values())
        assert row['expected_exists'] == row['critical'] and row['high_exists'] == high_exists
        if high_exists: high.append(row['global_index'])
        positive = [(j, v) for j, v in values.items() if v > 0]
        if high_exists and len(positive) == 1: singleton[row['global_index']] = positive[0]
    emap = {i: nw+j for j, i in enumerate(expected)}
    hmap = {i: nw+len(expected)+j for j, i in enumerate(high)}
    relations = []
    for row in rows:
        i = row['global_index']
        if i not in singleton: continue
        j, regret = singleton[i]
        relations.append(dict(global_index=i, config=row['config'], record_index=row['record_index'], input_hash=row['input_hash'],
                              expected_row=emap[i], retained_high_row=hmap[i], bad_action=j,
                              exact_regret=str(regret), rule='single_bad_implication'))
    m = nw+len(expected)+len(high)+3
    absent = {r['expected_row'] for r in relations}
    keep = sorted(set(range(m))-absent)
    digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return dict(binding=binding, layout_digest=digest, original_rows=m, witnesses=nw, expected=len(expected), high=len(high),
                retained_row_ids=keep, relations=relations, all_states_preserved=7680, all_parameters_preserved=2305,
                full_certificate_required=True, solver_trace_equivalence=False)


def independent_route(case):
    if case['solver_success'] is not True: return 'NO_CERTIFIED_CANDIDATE'
    if case['proxy'] == 'INTEGRITY_STOP': return 'INTEGRITY_STOP'
    if case['proxy'] != 'FULL_PROXY_PASS': return 'REJECT_FULL_PROXY'
    c = case['certificate']; ok = isinstance(c, dict)
    if ok:
        ok = (c.get('status') in ['SAFE_PROGRESS', 'SAFE_CORRECTION'] and c.get('states') == 7680 and
              c.get('norm_safe') is True and c.get('objectives_safe') is True and c.get('closed_loop_SLA') is False and
              c.get('finite_teacher_only') is True)
    try:
        err = ['greedy_regression', 'mask_errors', 'H_errors', 'last_errors', 'retry_errors', 'expected_increase',
               'high_increase', 'unresolved', 'binary_expected_increase', 'binary_high_increase']
        ok = ok and all(type(c['counts'][k]) is int and c['counts'][k] == 0 for k in err)
        ok = ok and type(c['counts']['corrected']) is int and c['counts']['corrected'] >= 0
        ok = ok and type(c['entry_errors']) is int and 0 < c['entry_errors'] <= 7680
        before = Fraction(c['entry_binary_expected_before']); after = Fraction(c['entry_binary_expected_after'])
        g0 = Fraction(c['entry_greedy_regret_before']); g1 = Fraction(c['entry_greedy_regret_after'])
        ok = ok and 0 <= after < before and 0 <= g1 <= g0
        strict = []
        for precision in [80, 160]:
            intervals = c['entry_ideal_expected'][str(precision)]
            old_interval = [Fraction(v) for v in intervals[0]]; new_interval = [Fraction(v) for v in intervals[1]]
            ok = ok and 0 <= old_interval[0] <= old_interval[1] and 0 <= new_interval[0] <= new_interval[1]
            strict.append(new_interval[1] < old_interval[0])
        ok = ok and any(strict)
        is_correction = c['counts']['corrected'] >= 1 and g1 < g0
        ok = ok and is_correction == (c['status'] == 'SAFE_CORRECTION')
    except (KeyError, ValueError, TypeError, ZeroDivisionError): ok = False
    if not ok: return 'REJECT_FULL_CERTIFICATE'
    if case['independent'] is not True: return 'PENDING_OR_FAILED_INDEPENDENT_REVIEW'
    return 'FINITE_EVIDENCE_REVIEW_ELIGIBLE_NO_LIVE_PUBLICATION'


def main():
    begin = monotonic(); cfg = read(CONFIG); end = begin+cfg['review_seconds']; entry = read(OUT/'entry.json')
    checks = []

    def check(name, condition):
        deadline(end); assert condition, name; checks.append(name)

    try:
        verify(entry['bindings'], entry['external'])
        primary = read(OUT/'primary_manifest.json'); verify(primary['bindings'], primary['external'])
        actual = read(OUT/'checks.json'); evidence = read(OUT/'synthetic_evidence.json')
        check('primary_complete_no_failure', actual['passed'] and not (OUT/'checks_failure.json').exists())
        synthetic = independent_layout(evidence['states'], evidence['binding'])
        check('independent_synthetic_layout', synthetic == evidence['representation'])
        check('independent_only_singleton_relations', [r['global_index'] for r in synthetic['relations']] == [0, 4])
        full = np.frombuffer(bytes.fromhex(evidence['original_vector_binary64']), dtype=np.float64)
        ids = synthetic['retained_row_ids']
        check('independent_vector_slice_bitwise', full[ids].tobytes().hex() == evidence['projected_vector_binary64'])
        J = np.arange(synthetic['original_rows']*2305, dtype=np.float64).reshape(synthetic['original_rows'], 2305)
        check('independent_original_J_binding', list(J.shape) == evidence['original_J_shape'] and
              hashlib.sha256(J.tobytes()).hexdigest() == evidence['original_J_sha256'])
        check('independent_complete_column_J_projection', list(J[ids].shape) == evidence['projected_J_shape'] and
              hashlib.sha256(J[ids].tobytes()).hexdigest() == evidence['projected_J_sha256'])
        for at, case in enumerate(evidence['proxy_cases']):
            value = np.frombuffer(bytes.fromhex(case['binary64_bytes']), dtype=np.float64)
            if value.shape != (synthetic['original_rows'],) or not np.isfinite(value).all(): wanted = 'INTEGRITY_STOP'
            elif any(value[r['expected_row']] < 0 <= value[r['retained_high_row']] for r in synthetic['relations']): wanted = 'INTEGRITY_STOP'
            elif np.min(value) < 0: wanted = 'REJECT_FULL_PROXY'
            else: wanted = 'FULL_PROXY_PASS'
            check('independent_full_proxy_case_'+str(at), case['result'] == wanted)
        for at, case in enumerate(evidence['eligibility_cases']):
            check('independent_certificate_route_'+str(at), case['result'] == independent_route(case))
        check('independent_no_live_permission_in_positive_routes', all('NO_LIVE_PUBLICATION' in c['result']
              for c in evidence['eligibility_cases'] if c['result'].startswith('FINITE_EVIDENCE')))
        probabilities = [float.fromhex(v) for v in evidence['probabilities_binary64']]
        pairs = 0
        for regret in map(Fraction, evidence['scalar_regrets']):
            for prior in probabilities:
                for later in probabilities:
                    if later <= prior:
                        assert regret*Fraction(later) <= regret*Fraction(prior)
                        assert float(regret)*later <= float(regret)*prior
                        pairs += 1
        check('independent_real_and_float_singleton_implication', pairs == evidence['scalar_probability_pairs'] == actual['scalar_probability_pairs'])
        product = [.1*.1, .1*math.nextafter(.1, math.inf)]
        check('independent_reverse_plateau', product[0] == product[1] and [v.hex() for v in product] == evidence['reverse_products'])
        # Explicit nine-position evaluation, separate from primary stored summaries.
        old = np.array([.5, .2, .3, 0., 0., 0., 0., 0., 0.]); new = np.array([.5, .1, .4, 0., 0., 0., 0., 0., 0.])
        flags = np.array([0., 1., 1., 0., 0., 0., 0., 0., 0.]); r = np.array([0., .1, .1, 0., 0., 0., 0., 0., 0.])
        values = [float(np.sum(old*flags)), float(np.sum(new*flags)), float(np.sum(old*r)), float(np.sum(new*r))]
        check('independent_multiple_bad_counterexample', values[0] == values[1] and values[2] < values[3] and
              [v.hex() for v in values] == evidence['multiple_bad_products'])
        check('independent_stop_subcondition_not_equivalent', sum([.75e-9, .75e-9]) >= 1e-9 and .75e-9 < 1e-9)
        parent = read(ROOT/cfg['reference_layout']); reference = read(OUT/'reference_design_layout.json')
        rebuilt = independent_layout(parent['active_states'], reference_binding(cfg, entry))
        check('independent_full_parent_layout', rebuilt == reference)
        check('independent_parent_525_relations', len(rebuilt['relations']) == 525 and
              len({(r['config'], r['record_index'], r['input_hash']) for r in rebuilt['relations']}) == 525)
        check('independent_original_row_ids_kept', rebuilt['original_rows'] == 4825 and rebuilt['retained_row_ids'] == parent['retained_row_ids'] and
              len(rebuilt['retained_row_ids']) == 4300)
        for config, wanted in [('prospective-v2/dev-normal', 87), ('prospective-v2/dev-joint', 118), ('prospective-v2/dev-stress', 320)]:
            check('independent_config_relations_'+config, sum(r['config'] == config for r in rebuilt['relations']) == wanted)
        check('no_other_row_rule_adopted', cfg['other_reduction_rules'] == 0 and all(r['rule'] == 'single_bad_implication' for r in rebuilt['relations']))
        frozen = read(ROOT/cfg['frozen_trial_config'])
        expected_cells = [f'{v}_seed{s}_cp{cp}' for cp in [0, 3] for v in ['B4', 'B5', 'B6'] for s in [42, 7, 19]]
        check('independent_original_18_cell_order', actual['cells'] == expected_cells)
        check('independent_budgets_not_changed', frozen['solver_seconds'] == 120 and frozen['cell_seconds'] == 300 and
              frozen['execution_seconds_including_preparation'] == frozen['review_seconds'] == 5400 and frozen['maxiter'] == 20 and
              frozen['ftol'] == 1e-9 and frozen['max_parameter_evaluations'] == 64 and frozen['max_jacobian_evaluations'] == 24 and
              frozen['worker_memory_bytes'] == 2**31 and frozen['output_bytes'] == 2**28)
        check('independent_original_settings_binding', actual['original_trial_config_hash'] == entry['bindings'][cfg['frozen_trial_config']])
        check('design_only_no_research_operations', actual['design_only'] and all(v == 0 for v in actual['operations'].values()) and
              actual['research_bundle_semantic_reads'] == actual['raw_teacher_semantic_reads'] == 0)
        check('no_runtime_trial_or_training_admission', not cfg['implementation_authorized_by_this_design_alone'] and
              not cfg['new_finite_trial_authorized'] and not cfg['training_permission'] and not cfg['window_permission'])
        verify(entry['bindings'], entry['external']); verify(primary['bindings'], primary['external']); deadline(end)
        write('review.json', dict(passed=True, checks=len(checks), names=checks, all_reference_relations_recomputed=525,
              no_primary_spec_or_fixtures_imported=True, primary_function_calls=0, scalar_probability_pairs=pairs,
              proxy_cases=len(evidence['proxy_cases']), certificate_routes=len(evidence['eligibility_cases']),
              research_model_forward_calls=0, research_derivative_calls=0, solver_calls=0, checkpoint_reads=0,
              seconds=monotonic()-begin, limitations='Independent design/recorded synthetic oracle only; no actual adapter/solver/correction verification'))
        print(dict(passed=True, checks=len(checks), parent_relations=525, research_execution=False))
    except Exception as exc:
        write('review_failure.json', dict(type=type(exc).__name__, error=str(exc), checks_completed=checks)); raise


if __name__ == '__main__': main()
