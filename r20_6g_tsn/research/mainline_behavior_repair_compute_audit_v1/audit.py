"""Saved-array indexing and source arithmetic only; no policy or solver call."""
import ast
from collections import Counter
from fractions import Fraction as F
import gzip
import json
import math
from pathlib import Path
from time import monotonic
import numpy as np
from .io import ROOT, OUT, CONFIG, PROTO, read, sha, verify, write, expired


def arithmetic(node, names):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.BinOp):
        a, b = arithmetic(node.left, names), arithmetic(node.right, names)
        if isinstance(node.op, ast.Add): return a + b
        if isinstance(node.op, ast.Sub): return a - b
        if isinstance(node.op, ast.Mult): return a * b
        if isinstance(node.op, ast.FloorDiv): return a // b
    raise ValueError('Non-arithmetic SciPy workspace expression')


def installed_workspace(source, n, m):
    fn = next(node for node in ast.parse(source).body
              if isinstance(node, ast.FunctionDef) and node.name == '_minimize_slsqp')
    names = dict(n=n, m=m, meq=0)
    evidence = {}
    for node in fn.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in ('n1', 'mineq', 'len_w', 'len_jw'):
            if isinstance(node.value, ast.Call): continue  # Later scalar control variables.
            names[target.id] = arithmetic(node.value, names)
            evidence[target.id] = dict(line=node.lineno, expression=ast.get_source_segment(source, node.value))
    return dict(workspace=(names['len_w'] + names['len_jw']) * 8,
                floating_work_array=names['len_w'] * 8,
                python_jw_array=names['len_jw'] * 8,
                augmented_constraint_jacobian=m * (n + 1) * 8), evidence


def layout(metadata, mask, logits):
    groups = {}
    for i, row in enumerate(metadata):
        assert i == row['global_index']
        legal = [j for j, ok in enumerate(row['mask']) if ok]
        assert legal and all(row['h_mask'][j] for j in legal)
        assert np.array_equal(mask[i, :len(row['mask'])], row['mask']) and not mask[i, len(row['mask']):].any()
        g = {j: F(row['guidance'][j]) for j in legal}
        best = max(g.values())
        a = min(legal, key=lambda j: (-logits[i, j], row['deadlines'].get(row['actions'][j], 10**30), row['actions'][j]))
        risk = {j: best - g[j] for j in legal}
        distinct = len(set(g.values())) > 1
        counts = dict(states=1, legal_actions=len(legal), single_legal=int(len(legal) == 1),
                      multiple_legal=int(len(legal) > 1), active=int(distinct),
                      algebraic_zero_risk=int(not distinct), entry_errors=int(risk[a] > 0),
                      active_legal_actions=len(legal) if distinct else 0,
                      witness=sum(r > risk[a] for r in risk.values()) if distinct else 0,
                      expected=int(distinct and row['critical']),
                      high=int(distinct and row['critical'] and len({r > F(1, 20) for r in risk.values()}) > 1))
        for name in ('all', row['config']):
            groups.setdefault(name, Counter()).update(counts)
    return {k: dict(v) for k, v in groups.items()}


def algebra_checks():
    # These arrays are derivative fixtures, not research-network parameters.
    checks = []
    report = {}
    masks = np.asarray([[1,1,0,0,0], [1,0,1,0,1], [0,0,0,1,0], [1,1,1,1,1]], dtype=bool)
    jac = (np.arange(4 * 5 * 11, dtype=np.float64).reshape(4,5,11) - 73) / 128
    jac[~masks] = 0
    logits = (np.arange(20, dtype=np.float64).reshape(4,5) - 6) / 16
    logits[~masks] = -np.inf
    ex = np.exp(logits - np.max(logits, axis=1)[:,None])
    p = ex / ex.sum(1)[:,None]
    r = np.asarray([[0,1,0,0,0], [2,0,0,0,1], [0,0,0,0,0], [0,1,2,3,4]], dtype=np.float64)
    high = (r > .05).astype(np.float64)
    for tag, values in (('expected', r), ('high', high)):
        mean = np.sum(p * values, axis=1)
        dense = np.stack([np.sum((p[k] * (values[k] - mean[k]))[:,None] * jac[k], axis=0) for k in range(4)])
        # Stream complete states and retain all padded positions/order per state.
        streaming = []
        for k in range(4):
            local = np.zeros((5,11), dtype=np.float64)
            for j in range(5):
                if masks[k,j]: local[j] = jac[k,j]
            streaming.append(np.sum((p[k] * (values[k] - mean[k]))[:,None] * local, axis=0))
        assert np.array_equal(dense, streaming)
        checks.append(tag + '_streaming_same_reduction_float64_equal')
        report[tag + '_max_error'] = float(np.max(np.abs(dense - streaming)))
    assert np.array_equal(jac[1,0] - jac[1,4], np.stack((jac[1,0], jac[1,4]))[0] - np.stack((jac[1,0], jac[1,4]))[1])
    checks.append('witness_row_preserved')
    # At v=0, d[v*tanh(w*x)]/dw=0, but finite nonzero v reactivates w.
    derivative_at_zero_head = 0 * (1 - math.tanh(1)**2)
    finite_hidden_effect = math.tanh(2) - math.tanh(1)
    assert derivative_at_zero_head == 0 and finite_hidden_effect > 0
    checks.append('zero_head_not_finite_hidden_invariance')
    report['zero_head_counterexample'] = dict(old_hidden_derivative=0, finite_hidden_effect=finite_hidden_effect)
    before = np.asarray([2**53, 2**53 + 2], dtype=np.float64)
    after = before + np.float64(2**54)
    assert before[1] - before[0] == 2 and after[1] - after[0] == 0
    checks.append('common_bias_real_symmetry_not_unconditional_binary_symmetry')
    report['bias_rounding_counterexample'] = dict(before_gap=2, after_gap=0, representative_of_old_policy=False)
    assert (1+100)/2 != 1
    checks.append('present_illegal_pool_cannot_be_removed')
    # q fixed to action0; action1 becomes safe winner but q<unsafe action2.
    new_logits = [-1,2,0]
    assert max(range(3), key=lambda j:new_logits[j]) == 1 and new_logits[0] < new_logits[2]
    checks.append('fixed_witness_can_exclude_safe_alternative')
    # A non-strict witness tie can still select unsafe action by earlier deadline.
    assert min((0,1), key=lambda j:([2,1][j],j)) == 1
    checks.append('witness_exact_tie_still_requires_final_greedy_gate')
    assert sum((0,1.5)) < sum((1,1)) and 1.5 > 1
    checks.append('aggregate_risk_does_not_replace_per_state_protection')
    return dict(passed=True, count=len(checks), names=checks, examples=report,
                synthetic_only=True, solver_calls=0, research_model_forward_calls=0)


def main():
    start = monotonic()
    cfg = read(CONFIG); end = start + cfg['audit_seconds']
    parent = ROOT / cfg['source_trial']; manifest = read(parent / 'delivery_manifest.json')
    verify(manifest['bindings'], manifest['external']); expired(end)
    code = sorted(Path(__file__).parent.glob('*.py'))
    sources = {p.relative_to(ROOT).as_posix():sha(p) for p in [CONFIG,PROTO,*code,parent/'delivery_manifest.json']}
    entry = dict(parent_binding_count=len(manifest['bindings']), bindings={**manifest['bindings'],**sources},
                 external=manifest['external'], audit_budget_seconds=cfg['audit_seconds'])
    write('entry.json', entry)
    with gzip.open(ROOT / cfg['metadata'], 'rt', encoding='utf-8') as stream:
        meta = [json.loads(line) for line in stream]
    with np.load(ROOT / cfg['bundle'], allow_pickle=False) as bundle:
        mask = bundle['dm']; logits = bundle['logits_before']
        theta = bundle['theta_before']; delta = bundle['delta_predicted']
    n = len(theta); assert n == cfg['dimensions']['parameters'] and len(meta) == 7680
    assert mask.shape == logits.shape == (7680,9)
    groups = layout(meta, mask, logits); allrows = groups['all']
    setup = read(parent / 'setup' / (cfg['cell'] + '.json'))
    m = allrows['witness'] + allrows['expected'] + allrows['high'] + 3
    assert m == setup['constraints']
    for key in ('witness','expected','high','entry_errors'):
        assert allrows[key] == setup[key]
    assert allrows['active'] == setup['active_structurally_distinct']
    assert allrows['algebraic_zero_risk'] == setup['algebraic_zero_risk_states']
    source = Path(cfg['scipy_source']).read_text(encoding='utf-8')
    memory, expressions = installed_workspace(source,n,m)
    assert memory['workspace'] == setup['memory_bytes']['workspace']
    assert memory['augmented_constraint_jacobian'] == setup['memory_bytes']['jacobian']
    oldjac = allrows['active'] * 9 * n * 8
    streaming_bound = (cfg['dimensions']['legal_derivative_block'] + 9) * n * 8
    memory.update(dense_all_state_action_derivatives=oldjac,
                  legal_only_all_state_derivatives=allrows['active_legal_actions'] * n * 8,
                  output_constraint_jacobian=m*n*8,
                  proposed_streaming_derivative_storage_upper_bound=streaming_bound,
                  proposed_derivative_storage_reduction_lower_bound=oldjac-streaming_bound,
                  input_action_features=allrows['active']*9*54*8,
                  one_analytic_block_output=128*n*8)
    checks = algebra_checks(); write('algebra_checks.json', checks)
    supervision = read(parent / 'supervision' / (cfg['cell'] + '.json'))
    decision = read(parent / 'decision.json')
    assert supervision['stop_reason'] == 'HARD_SOLVER_TIME_LIMIT' and not decision['complete_finite_trial']
    evidence = dict(
        scipy_workspace_assignments=expressions,
        scipy_initial_values_and_jacobian_before_first_backend_call=True,
        scipy_constraint_normal_assembly=['vstack(single inequality Jacobian)', 'vstack(eq,ineq)', 'concatenate(zero column)'],
        scipy_receives_dense_constraint_matrix=True,
        local_backend_is_compiled_binary_source_not_available=True,
        time_breakdown='UNKNOWN; phase is solver entry, not callback completion',
        solver_iteration_evaluation_counts='UNKNOWN; recorded counts are lower bounds',
        archived_stdout_bytes=(ROOT / supervision['stdout']).stat().st_size,
        archived_stderr_bytes=(ROOT / supervision['stderr']).stat().st_size,
        original_zero_head=bool(not theta[2288:2305].any()),
        original_adam_hidden_displacement_zero=bool(not delta[:2288].any()),
        original_adam_readout_displacement_nonzero=bool(delta[2288:2304].any()),
        hidden_parameter_freeze_equivalent=False,
        objective_is_quadratic_but_constraints_are_nonlinear=True,
        repeated_point_cache_only_latest=True,
        greedy_witness_conservative=True,
        storage_formula_not_measured_peak=True,
        time_gain_from_streaming='UNVERIFIED',
        global_feasibility='UNKNOWN')
    expired(end); verify(entry['bindings'],entry['external']); expired(end)
    result = dict(status='STATIC_COMPUTE_AUDIT_COMPLETE_RUNTIME_BOTTLENECK_UNRESOLVED',
                  cell=cfg['cell'], n=n,m=m,groups=groups,memory_bytes=memory,evidence=evidence,
                  archived_measurements=dict(peak_working_set_bytes=supervision['peak_working_set_bytes'],
                      worker_seconds=supervision['seconds'], solver_limit_seconds=120,
                      original_memory_limit_bytes=2147483648, completed_numeric_cells=0,expected_numeric_cells=18),
                  checks_passed=checks['passed'],check_count=checks['count'],
                  engineering_recommendation='stream complete-state analytic derivatives directly into ALL original constraint rows',
                  real_constructor_modified=False,scientific_trial_retry=False,
                  new_scientific_trial_authorized=False,
                  operation_counts={k:cfg[k] for k in ('research_model_forward_calls','research_derivative_calls','solver_calls',
                      'optimizer_step_calls','Learner_update_calls','environment_replays','teacher_queries','checkpoint_saves','held_out_semantic_reads')},
                  prior_bindings_unchanged=True,historical4N_binding_exception_preserved=True,
                  training_permission=False,window_permission=False,G8_original=False,G8_claims_closure=True,
                  seconds=monotonic()-start)
    write('audit.json',result)
    print(json.dumps(dict(status=result['status'], n=n,m=m,legal_action_rows=allrows['active_legal_actions'],
                     derivative_MiB=oldjac/2**20,synthetic_checks=checks['count'],seconds=result['seconds']),ensure_ascii=False))


if __name__ == '__main__': main()
