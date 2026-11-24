"""Certify evidence integrity separately from author-semantic fidelity.

Exit 0: fidelity verified; 2: unresolved source semantics; 1: evidence invalid.
Current public-source conflicts deliberately prevent fidelity approval.
No gate definition, policy, training clock or original receipt is rewritten.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from .fdrs_semantics import PACK, ROOT, audit, freeze_integrity


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assess_fidelity():
    evidence = audit()
    freeze = freeze_integrity()
    ledger = json.loads((PACK / 'source_ledger.json').read_text(encoding='utf-8'))
    counter = json.loads((PACK / 'current_reward_counterexample.json').read_text(encoding='utf-8'))
    source_checks = {s['source_id']: sha(Path(s['path'])) == s['sha256']
                     for s in ledger['sources']}
    source_checks.update({batch['snapshot']: sha(PACK / batch['snapshot']) == batch['sha256']
                          for batch in ledger['query_batches']})
    checkpoint = ROOT / 'r20_6g_tsn/artifacts/stage5/core_fidelity/training/interpretation_B/last.pt'
    dataset = checkpoint.parents[1] / 'dataset.json'
    counter_checks = {
        'checkpoint_bound': counter['checkpoint_sha256'] == sha(checkpoint),
        'dataset_bound': counter['dataset_sha256'] == sha(dataset),
        'settlement_code_bound': counter['training_records_source_sha256'] == sha(ROOT / 'baseline_training/train_fdrs.py'),
        'done_credit_precedes_source_condition': Fraction(counter['last_action_tick'], counter['cycle_ticks']) < counter['T_cycles'],
        'known_credit_difference_not_claimed_equivalent': counter['done_bonus'] == 10
            and not counter['source_mu_done_condition_at_st']}
    technical = evidence['evidence_arithmetic_passed'] and freeze['passed'] and all(source_checks.values()) and all(counter_checks.values())
    # Scientific review, not inference from training/test success. No author
    # source correcting these conflicts has been obtained in the bound ledger.
    unresolved = [
        'Matrix: printed right shift conflicts with tau+m left-shift window; sending/receiving slot origin and actual author transition remain unverified.',
        'Clock/credit: current R1 terminal redistribution is not proven equivalent to Eq8/Eq9; iteration/target-step units, idle/terminal replay and author reward maturity remain unverified.']
    bound = {'verification/fdrs_semantics.py', 'verification/validate_fdrs_fidelity.py',
             'tests/test_stage5_fdrs_semantics.py', 'docs/FDRS_FIDELITY_EVIDENCE.md',
             'docs/FDRS_REPRODUCIBILITY_LIMITATION.md'}
    workspace = ROOT / 'r20_6g_tsn'
    bound.update(str(p.relative_to(workspace)).replace('\\', '/') for p in PACK.glob('*')
                 if p.is_file() and p.name != 'fidelity_review.json')
    bound.add('artifacts/stage5/fidelity_semantics/entry/manifest.json')
    return {'family': 'FDRS', 'date': '2026-10-01', 'certified': False,
            'outcome': 'B: publicly defined components verified; author implementation not uniquely determined',
            'classification': 'paper-level reimplementation (conditional unresolved A/B and R1)',
            'fidelity_status': 'paper-consistent but author-implementation-unverified',
            'paper_consistency_scope': 'listed verified components only; neither A nor B certified against mutually conflicting whole source; R1 credit equivalence unresolved',
            'evidence_checks_passed': technical, 'arithmetic_checks': evidence['checks'],
            'source_integrity': source_checks, 'current_reward_counterexample_checks': counter_checks,
            'freeze_summary': {k: {'count': len(v), 'passed': all(v.values())}
                               for k, v in freeze.items() if isinstance(v, dict)},
            'matrix_textual_intent_left_shift_verified': True,
            'matrix_author_implementation_verified': False,
            'shared_global_reward_explicit': True, 'discount_uses_decision_t_explicit': True,
            'iteration_steps_equal_CQF_cycles_verified': False,
            'current_R1_instantaneous_done_condition_matches': False,
            'current_R1_terminal_credit_equivalence_verified': False,
            'R2_R3_are_certified_paper_interpretations': False,
            'semantic_blockers': unresolved, 'author_source_found': False,
            'author_weights_found': False, 'evidence_of_no_public_release': False,
            'algorithm_changed': False, 'retrained_this_round': False,
            'old_weights_scope': 'frozen conditional R1 experiment; not certified source-reward training',
            'retrain_if_contract_changes': True,
            'G5_definition_issue': 'original plan does not demand unique author code/weights; current certification requires semantic closure; clarify acceptance of declared erratum/clock assumptions explicitly before any gate change',
            'G5_threshold_changed': False, 'G5_passed': False, 'stage6_allowed': False,
            'input_hashes': {p: sha(workspace / p) for p in sorted(bound)},
            'report': 'docs/FDRS_FIDELITY_EVIDENCE.md',
            'limitation_report': 'docs/FDRS_REPRODUCIBILITY_LIMITATION.md'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-evidence', action='store_true')
    args = parser.parse_args(argv)
    result = assess_fidelity()
    if args.write_evidence:
        (PACK / 'fidelity_review.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('input_hashes', 'source_integrity')}, ensure_ascii=False, indent=2))
    return 1 if not result['evidence_checks_passed'] else (0 if result['certified'] else 2)


if __name__ == '__main__':
    raise SystemExit(main())
