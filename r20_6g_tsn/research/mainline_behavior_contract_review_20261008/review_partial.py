"""Review every completed cell after the stopped audit, without repeating it."""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from time import monotonic
import ast
import numpy as np
from .common import ROOT, BASE, OUT, CONFIG, PROTO, PARENT, BOUND, SORT, read, sha, write, rows
from .review import verify_view
from .prepared_reader import fixture_checks


def main():
    if (OUT / 'partial_review_entry.json').exists():
        raise FileExistsError('one partial independent review; no repeat')
    start = monotonic()
    cfg = read(CONFIG)
    e = read(OUT / 'entry.json')
    assert not [p for p, h in e['bindings'].items() if sha(ROOT / p) != h]
    completed = sorted(p.stem for p in (OUT / 'cells').glob('*.json'))
    assert completed == ['B4_seed42_cp0']
    expected = [f'{v}_seed{s}_cp{cp}' for cp in cfg['checkpoints'] for v in cfg['variants'] for s in cfg['seeds']]
    missing = [c for c in expected if c not in completed]
    entrytime = (OUT / 'entry.json').stat().st_mtime
    lasttime = max((OUT / f'cells/{c}.json').stat().st_mtime for c in completed)
    write('execution_failure.json', dict(
        exception='AssertionError: monotonic() - start < execution_seconds at next-cell entry',
        failed_source='run.py:41', completed_cells=completed, missing_cells=missing,
        budget_seconds=cfg['execution_seconds'], budget_overrun_observed=True,
        elapsed_seconds_exact_not_recorded=True,
        entry_to_completed_cell_wall_seconds_lower_bound=lasttime - entrytime,
        entry_file_timestamp=datetime.fromtimestamp(entrytime, timezone.utc).isoformat(),
        completed_cell_file_timestamp=datetime.fromtimestamp(lasttime, timezone.utc).isoformat(),
        cause='np.load NpzFile __getitem__ inside per-state loop repeatedly decompresses dx/dm/dt/dw; each full array should be fetched once',
        budget_enforcement_defect='timer checked between cells rather than inside preparation; overrun is disclosed, not treated as within-budget',
        retained_frozen_source=True, original_learner_or_model_changed=False,
        automatic_retry=False, extra_execution_budget=False, quantitative_full_review_complete=False))
    direct = [CONFIG, PROTO, *Path(__file__).parent.glob('*.py'), *[p for p in OUT.rglob('*') if p.is_file()]]
    bindings = {**e['bindings'], **{p.relative_to(ROOT).as_posix(): sha(p) for p in direct}}
    write('partial_review_entry.json', dict(bindings=bindings, scope='all one completed cells and archived baseline catalogue; no new or repeated policy view',
                                           new_metric_comparison_cells=0, review_completed_cells=completed,
                                           review_seconds=cfg['review_seconds'], missing_cells=missing))
    inp = rows(SORT / 'inputs.jsonl.gz')
    index = {(s['config'], s['record_index']): i for i, s in enumerate(inp)}
    pairlist = read(BASE / 'artifacts/innovation_guard_feasibility/pairs.json')
    bystate = [[] for _ in inp]
    for pair in pairlist:
        o = pair['occurrences'][0]
        i = index[o['config'], o['record_index']]
        assert Fraction(inp[i]['guidance'][pair['target']]) - Fraction(inp[i]['guidance'][pair['competitor']]) == Fraction(o['gap']) > Fraction(1, 20)
        bystate[i].append((pair['target'], pair['competitor']))
    max_error = 0.
    verified = []
    for cell in completed:
        with np.load(BOUND / f'bundles/{cell}.npz', allow_pickle=False) as z:
            old, new = z['logits_before'], z['logits_after']
        pool = rows(PARENT / f'states/{cell}.jsonl.gz')
        output = rows(OUT / f'states/{cell}.jsonl.gz')
        assert len(output) == len(pool) == len(inp) == 7680
        group = {name: {} for name in cfg['views']}
        for i, (m, p, r) in enumerate(zip(inp, pool, output)):
            if i % 64 == 0:
                assert monotonic() - start < cfg['review_seconds']
            assert (r['global_index'], r['input_hash'], r['critical'], r['region']) == (i, m['input_hash'], m['critical'], m['region'])
            pp = [np.asarray([s if s is not None else -np.inf for s in p[key]]) for key in ('logits_before', 'logits_candidate')]
            for name, scores in zip(cfg['views'], ((old[i], new[i]), pp)):
                b, a, flags, margins, err = verify_view(r['views'][name], *scores, m, bystate[i], cfg['numeric_resolution'])
                max_error = max(max_error, err)
                for key in ('all', 'config:' + m['config'], 'critical:' + str(m['critical']), 'region:' + m['region'],
                            'legal:' + ('single' if sum(m['mask']) == 1 else 'multiple'),
                            'config:' + m['config'] + '|legal:' + ('single' if sum(m['mask']) == 1 else 'multiple')):
                    q = group[name].setdefault(key, dict(n=0, flags=Counter(), margins=0, rb=Fraction(0), ra=Fraction(0)))
                    q['n'] += 1; q['flags'].update({k: int(v) for k, v in flags.items()}); q['margins'] += margins
                    if flags['error_before']:
                        q['rb'] += Fraction(b['regret']); q['ra'] += Fraction(a['regret'])
        result = read(OUT / f'cells/{cell}.json')
        for name in cfg['views']:
            for key, q in group[name].items():
                ref = result['views'][name][key]
                assert (ref['states'], ref['counts'], ref['protected_margin_declines'], ref['original_error_G_sum'], ref['after_entry_error_G_sum']) == (q['n'], dict(q['flags']), q['margins'], str(q['rb']), str(q['ra']))
        verified.append(dict(cell=cell, states=7680, comparisons=2, state_comparisons=15360))
    catalogue = []
    for cell in expected:
        c = read(BOUND / f'cells/{cell}.json')
        a = c['behavior']['all']
        multiple = c['behavior']['multiple']
        assert a['states'] == 7680 and multiple['states'] == 1636
        catalogue.append(dict(cell=cell, source=(BOUND / f'cells/{cell}.json').relative_to(ROOT).as_posix(),
                              source_sha=sha(BOUND / f'cells/{cell}.json'), correct=a['optimal_before'], errors=7680 - a['optimal_before'],
                              multiple_correct=multiple['optimal_before'], multiple_errors=1636 - multiple['optimal_before'],
                              status='restored archived exact-G baseline, not newly recomputed stochastic risk'))
    write('baseline_catalogue.json', dict(cells=18, rows=catalogue, primary_metric_audit_completed_cells=1,
                                         baseline_only_from_existing_evidence=True))
    write('prepared_reader_checks.json', fixture_checks())
    # Source inspection, not a replay of the failed data loop.
    tree = ast.parse((Path(__file__).parent / 'run.py').read_text(encoding='utf-8'))
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == 'enumerate':
            repeated = [n for n in ast.walk(node) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == 'z']
            if repeated:
                hits.append(dict(loop_line=node.lineno, archive_access_lines=sorted({n.lineno for n in repeated})))
    assert hits
    write('reader_root_cause.json', dict(repeated_compressed_array_access_confirmed_by_source=hits,
                                       old_source_changed=False, cached_read_helper_tested=True,
                                       new_real_array_reads_for_helper=0, repaired_full_runner_executed=False,
                                       deadline_check_inside_preparation_required=True))
    old = [read(BASE / f'artifacts/mainline_repair_feasibility_v1_1/cells/{c}.json') for c in expected]
    write('contract_review.json', dict(
        logic_and_metric_semantics_review_complete=True,
        full_quantitative_audit_complete=False, completed_cells=completed, missing_cells=missing,
        design_cases=read(OUT / 'design_checks.json'),
        deploy_and_sample_behavior_must_be_distinguished=True,
        teacher_optimal_set_not_single_label=True,
        existing_protected_pair_monotonicity_not_sufficient_for_sampling_safety=True,
        independent_state_logit_structural_contract_consistent=True,
        independent_state_logits_not_shared_network_feasibility=True,
        full_shared_parameter_feasibility='UNKNOWN',
        old_LP=Counter(c['classification'] for c in old), old_strict_contradiction_certificates=0,
        old_LP_transfers_to_new_contract=False, new_solver_calls=0,
        proposed_window=cfg['future_window_proposal'], full_window_trajectory_available=False,
        candidate_constructor_implemented=False, learner_transaction_adapter_implemented=False,
        rigorous_probability_interval_implemented=False, prospective_contract_adopted=False,
        old_acceptance_changed=False,
        immediate_preparation='integrate cached array reads and in-loop hard deadline checks into a separately bound audit entry; original attempted run and budget remain stopped',
        scientific_next_step='a unique behavior-constrained update specification and numerical/transaction preflight; no reopening old projection or automatic training'))
    assert not [p for p, h in bindings.items() if sha(ROOT / p) != h]
    assert monotonic() - start < cfg['review_seconds']
    write('partial_review.json', dict(passed_for_completed_cells=True, full_audit_passed=False, verified=verified,
                                     max_risk_absolute_difference=max_error, seconds=monotonic() - start,
                                     implementation='independent exact scalar action and Fraction G; math.exp/math.fsum probabilities',
                                     limits='floating agreement is not a rigorous interval certificate; no extrapolation from 1 to 18 cells'))
    write('decision.json', dict(status='CONTRACT_LOGIC_REVIEWED_FULL_METRIC_AUDIT_BLOCKED',
                               reason='preparation repeated decompression and time budget overrun; stopped without retry',
                               completed_cells=1, expected_cells=18, completed_state_comparisons=15360, expected_state_comparisons=276480,
                               independent_partial_review=True, full_quantitative_review=False,
                               scientific_infeasibility_proved=False, prospective_contract_adopted=False,
                               old_gate_changes=0, original_learner_modified=False, repair_implemented=False, training_permission=False,
                               G8_original=False, G8_claims_closure=True, V3=False, Stage8C5_allowed=False,
                               Learning_Benefit=False, Amortization_Benefit=False, Closed_loop_Benefit=False, RL_independent_necessity=False))
    files = [p for p in OUT.rglob('*') if p.is_file()]
    write('partial_review_manifest.json', dict(bindings={**bindings, **{p.relative_to(ROOT).as_posix(): sha(p) for p in files}}))
    print('PARTIAL INDEPENDENT REVIEW', len(verified), '/18 cells; contract logic reviewed; full audit BLOCKED', flush=True)


if __name__ == '__main__':
    main()
