from copy import deepcopy
from fractions import Fraction as F
from time import monotonic
import numpy as np
from .common import *
from .spec import representation, validate, project, full_proxy_gate as proxy_impl, review_eligibility as eligibility_impl
from .fixtures import binding, states, certificate, bad_certificates


def main():
    cfg, entry = enter(); end = monotonic()+cfg['test_seconds']; checks = []
    proxy_cases, eligibility_cases = [], []

    def full_proxy_gate(full, saved, active, bind):
        result = proxy_impl(full, saved, active, bind)
        proxy_cases.append(dict(binary64_bytes=np.asarray(full).tobytes().hex(), result=result))
        return result

    def review_eligibility(success, proxy, cert, independent):
        result = eligibility_impl(success, proxy, cert, independent)
        eligibility_cases.append(dict(solver_success=success, proxy=proxy, certificate=cert,
                                      independent=independent, result=result))
        return result

    def check(name, condition):
        deadline(end)
        assert condition, name
        checks.append(name)

    def reject(name, fn):
        try: fn()
        except (ValueError, KeyError, TypeError, OverflowError): check(name, True)
        else: check(name, False)

    try:
        rows = states(); b = binding(); original = deepcopy(rows); saved = representation(rows, b)
        check('two_singleton_relations_only', len(saved['relations']) == 2)
        check('threshold_equal_noncritical_multiple_positive_retained', [r['global_index'] for r in saved['relations']] == [0, 4])
        check('layout_source_not_changed', rows == original)
        check('all_witness_high_loss_radius_rows_kept', set(range(saved['witnesses'])).issubset(saved['retained_row_ids']) and
              set(range(saved['witnesses']+saved['expected'], saved['original_rows'])).issubset(saved['retained_row_ids']))
        check('empty_active_layout_keeps_three_rows', representation([], b)['retained_row_ids'] == [0, 1, 2])
        one = [states()[0]]; one[0]['global_index'] = 5; one[0]['record_index'] = 5
        check('noncontiguous_global_index_is_preserved', representation(one, b)['relations'][0]['global_index'] == 5)
        for key, value in [('cell', 'OTHER_CP'), ('baseline', 'd'*64), ('inputs', 'e'*64), ('proxy_source', 'f'*64)]:
            changed = dict(b); changed[key] = value
            reject('binding_reject_'+key, lambda: validate(saved, rows, changed))
        for key, value in [('states', 7679), ('parameters', 2304), ('baseline', '')]:
            changed = dict(b); changed[key] = value
            reject('original_contract_reject_'+key, lambda: representation(rows, changed))
        for key, value in [('input_hash', 'd'*64), ('critical', False), ('active_index', 1), ('global_index', 7680)]:
            changed = deepcopy(rows); changed[0][key] = value
            reject('state_reject_'+key, lambda: validate(saved, changed, b))
        changed = deepcopy(rows); changed[0]['regrets']['1'] = '-1/10'
        reject('negative_regret_rejected', lambda: representation(changed, b))
        changed = deepcopy(rows); changed[0]['regrets']['1'] = str(10**400)
        reject('nonfinite_coefficient_rejected', lambda: representation(changed, b))
        changed = deepcopy(rows); changed[0]['high_exists'] = False
        reject('missing_original_high_rejected', lambda: representation(changed, b))
        changed = deepcopy(rows); changed[1]['global_index'] = changed[0]['global_index']
        reject('duplicate_state_rejected', lambda: representation(changed, b))
        changed = deepcopy(saved); changed['relations'][0]['retained_high_row'] += 1
        reject('cross_state_high_relation_rejected', lambda: validate(changed, rows, b))
        changed = deepcopy(saved); changed['retained_row_ids'].pop()
        reject('radius_row_deletion_rejected', lambda: validate(changed, rows, b))
        m = saved['original_rows']; v = np.arange(m, dtype=np.float64)
        J = np.arange(m*2305, dtype=np.float64).reshape(m, 2305)
        vb, jb = v.tobytes(), J.tobytes(); pv = project(v, saved, rows, b); pj = project(J, saved, rows, b)
        check('vector_exact_original_slice', pv.tobytes() == v[saved['retained_row_ids']].tobytes())
        check('J_exact_original_slice_all_columns', pj.tobytes() == J[saved['retained_row_ids']].tobytes())
        check('complete_arrays_unmodified', v.tobytes() == vb and J.tobytes() == jb)
        check('copies_do_not_alias_full_arrays', not np.shares_memory(v, pv) and not np.shares_memory(J, pj))
        check('projection_immutable', not pv.flags.writeable and not pj.flags.writeable)
        for name, a in [('float32', v.astype(np.float32)), ('short_vector', v[:-1]), ('reduced_parameter_J', J[:, :-1]),
                        ('nonfinite', np.full(m, np.nan)), ('three_dimensions', J[:, :, None])]:
            reject('projection_reject_'+name, lambda: project(a, saved, rows, b))
        zero = np.zeros(m, dtype=np.float64)
        check('exact_zero_and_negative_zero_accepted', full_proxy_gate(-zero, saved, rows, b) == 'FULL_PROXY_PASS')
        for name, row in [('witness', 0), ('policy_loss', m-3), ('radius_upper', m-2), ('radius_lower', m-1)]:
            a = zero.copy(); a[row] = -1e-15
            check('full_gate_reject_'+name+'_without_ftol_tolerance', full_proxy_gate(a, saved, rows, b) == 'REJECT_FULL_PROXY')
        a = zero.copy(); relation = saved['relations'][0]; a[relation['expected_row']] = -1e-15
        check('dropped_row_violation_is_integrity_stop', full_proxy_gate(a, saved, rows, b) == 'INTEGRITY_STOP')
        a[relation['retained_high_row']] = -1e-15
        check('retained_and_dropped_violation_rejects', full_proxy_gate(a, saved, rows, b) == 'REJECT_FULL_PROXY')
        check('nonfinite_full_proxy_stops', full_proxy_gate(np.full(m, np.inf), saved, rows, b) == 'INTEGRITY_STOP')
        probabilities = [0., .1, np.nextafter(.1, np.inf), .2, .5, 1.]
        proof_pairs = 0
        for r in [F(1, 19), F(1, 10), F(1), F(7, 3), F(10**200)]:
            for old in probabilities:
                for new in probabilities:
                    if new <= old:
                        check_value = float(r)*new <= float(r)*old and r*F(new) <= r*F(old)
                        assert check_value
                        proof_pairs += 1
            check('singleton_real_and_binary64_monotonicity_'+str(r), True)
        check('reverse_float_plateau_counterexample', .1*.1 == .1*np.nextafter(.1, np.inf) and np.nextafter(.1, np.inf) > .1)
        p0 = np.array([.5, .2, .3, 0, 0, 0, 0, 0, 0]); p1 = np.array([.5, .1, .4, 0, 0, 0, 0, 0, 0])
        flag = np.array([0., 1., 1., 0, 0, 0, 0, 0, 0]); regret = flag*.1
        check('multiple_bad_float_reduction_counterexample', (p0*flag).sum() == (p1*flag).sum() and (p1*regret).sum() > (p0*regret).sum())
        check('changed_stopping_subcondition_explicit_counterexample', 2*.75e-9 >= 1e-9 > .75e-9)
        for correction in (False, True):
            check('full_progress_route_'+str(correction), review_eligibility(True, 'FULL_PROXY_PASS', certificate(correction), True) ==
                  'FINITE_EVIDENCE_REVIEW_ELIGIBLE_NO_LIVE_PUBLICATION')
        check('normal_nonconvergence_has_no_candidate', review_eligibility(False, 'FULL_PROXY_PASS', certificate(), True) == 'NO_CERTIFIED_CANDIDATE')
        for status in ('INTEGRITY_STOP', 'REJECT_FULL_PROXY'):
            check('proxy_failure_never_overridden_'+status, review_eligibility(True, status, certificate(), True) == status)
        for status in ('UNSAFE', 'UNRESOLVED', 'SAFE_NO_PROGRESS', 'UNKNOWN'):
            c = certificate(); c['status'] = status
            check('full_certificate_reject_'+status, review_eligibility(True, 'FULL_PROXY_PASS', c, True) == 'REJECT_FULL_CERTIFICATE')
        check('missing_full_certificate_rejected', review_eligibility(True, 'FULL_PROXY_PASS', None, True) == 'REJECT_FULL_CERTIFICATE')
        for name, c in bad_certificates():
            check('certificate_corruption_reject_'+name, review_eligibility(True, 'FULL_PROXY_PASS', c, True) == 'REJECT_FULL_CERTIFICATE')
        check('independent_review_required', review_eligibility(True, 'FULL_PROXY_PASS', certificate(), False) == 'PENDING_OR_FAILED_INDEPENDENT_REVIEW')
        parent = read(ROOT/cfg['reference_layout']); rb = reference_binding(cfg, entry)
        reference = representation(parent['active_states'], rb)
        check('parent_first_boundary_525_only', len(reference['relations']) == parent['implied_expected_rows'] == 525)
        check('parent_original_layout_4825_to_4300', reference['original_rows'] == 4825 and len(reference['retained_row_ids']) == 4300)
        check('parent_kept_rows_match', reference['retained_row_ids'] == parent['retained_row_ids'])
        stripped = [{k: r[k] for k in ('global_index', 'config', 'record_index', 'input_hash', 'expected_row', 'retained_high_row', 'rule')}
                    for r in reference['relations']]
        check('all_525_parent_relations_match', stripped == parent['relations'])
        write('reference_design_layout.json', reference)
        frozen = read(ROOT/cfg['frozen_trial_config'])
        cells = [f'{v}_seed{s}_cp{cp}' for cp in frozen['checkpoints'] for v in frozen['variants'] for s in frozen['seeds']]
        check('fixed_original_18_cells', len(cells) == 18 and cells[0] == 'B4_seed42_cp0' and cells[-1] == 'B6_seed19_cp3')
        check('original_solver_and_resource_budgets', (frozen['solver_seconds'], frozen['cell_seconds'], frozen['execution_seconds_including_preparation'],
              frozen['review_seconds'], frozen['maxiter'], frozen['ftol'], frozen['max_parameter_evaluations'], frozen['max_jacobian_evaluations'],
              frozen['worker_memory_bytes'], frozen['output_bytes']) == (120, 300, 5400, 5400, 20, 1e-9, 64, 24, 2**31, 2**28))
        check('no_retry_or_solver_change', frozen['solver_calls_per_cell'] == frozen['scientific_attempts'] == 1 and
              frozen['automatic_retries'] == frozen['multistarts_solver_switches_external_backtracking'] == 0)
        check('current_design_no_runtime_permission', not cfg['implementation_authorized_by_this_design_alone'] and not cfg['new_finite_trial_authorized'])
        import hashlib
        write('synthetic_evidence.json', dict(states=rows, binding=b, representation=saved,
            original_vector_binary64=v.tobytes().hex(), projected_vector_binary64=pv.tobytes().hex(),
            original_J_shape=list(J.shape), original_J_sha256=hashlib.sha256(J.tobytes()).hexdigest(),
            projected_J_shape=list(pj.shape), projected_J_sha256=hashlib.sha256(pj.tobytes()).hexdigest(),
            original_arrays_unchanged=(v.tobytes()==vb and J.tobytes()==jb), copies_nonalias=True,
            proxy_cases=proxy_cases, eligibility_cases=eligibility_cases,
            scalar_regrets=['1/19', '1/10', '1', '7/3', str(10**200)],
            probabilities_binary64=[x.hex() for x in probabilities], scalar_probability_pairs=proof_pairs,
            reverse_products=[(.1*.1).hex(), (.1*np.nextafter(.1, np.inf)).hex()],
            multiple_bad_products=[float((p0*flag).sum()).hex(), float((p1*flag).sum()).hex(),
                                   float((p0*regret).sum()).hex(), float((p1*regret).sum()).hex()]))
        operations = {key: 0 for key in ('research_model_forward_calls', 'research_derivative_calls', 'solver_calls', 'checkpoint_reads',
                      'training_updates', 'environment_replays', 'new_teacher_O_queries', 'held_out_semantic_reads')}
        verify(entry['bindings'], entry['external']); deadline(end)
        write('checks.json', dict(passed=True, checks=len(checks), names=checks, scalar_probability_pairs=proof_pairs,
                                  operations=operations, cells=cells, original_trial_config_hash=sha(ROOT/cfg['frozen_trial_config']),
                                  research_bundle_semantic_reads=0, raw_teacher_semantic_reads=0,
                                  design_only=True, seconds=monotonic()-(end-cfg['test_seconds'])))
        files = sorted(p for p in OUT.rglob('*') if p.is_file())
        write('primary_manifest.json', dict(bindings={**entry['bindings'], **{p.relative_to(ROOT).as_posix(): sha(p) for p in files}},
                                            external=entry['external']))
        print(dict(passed=True, checks=len(checks), reference_relations=525, research_execution=False))
    except Exception as exc:
        write('checks_failure.json', dict(type=type(exc).__name__, error=str(exc), checks_completed=checks))
        raise


if __name__ == '__main__': main()
