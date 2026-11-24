"""Versioned paper-level acceptance, separate from unchanged author-fidelity audit.

No policy, training configuration, reward settlement or checkpoint is modified.
Only CPU decision timing is excluded from deterministic replay comparison.
"""
import hashlib
import json
from pathlib import Path
from .fdrs_semantics import freeze_integrity
from .validate_fdrs_fidelity import assess_fidelity
from ..experiments.run_core_baseline import replay_all

WORKSPACE = Path(__file__).resolve().parents[1]
PACK = WORKSPACE / 'artifacts/stage5/g5_definition_revision'
RULE = 'G5-PAPER-v2'
ASSUMPTIONS = frozenset(('matrix_direction', 'queue_origin_phase_mapping',
    'reward_credit_terminal', 'episode_clock', 'target_update_counter',
    'recurrent_replay', 'framework_defaults', 'normalization', 'early_termination',
    'training_traffic_and_agent_adapter', 'seed'))
REQUIREMENTS = frozenset(('full_core_control', 'FIFO_EDF_shared_kernel',
    'source_traceability', 'explicit_assumptions_and_known_deviations',
    'both_matrix_branches_retained', 'independent_reward_clock_countermodels',
    'no_performance_based_semantic_selection', 'no_future_information',
    'all_generated_packet_denominator', 'fixed_trace_repeated_replay',
    'frozen_recipe_and_weights', 'G1_G4_and_original_sources_preserved',
    'all_regression_tests'))
LABEL = 'FDRS (paper-level reimplementation; R20 adapter; R1 timing assumption)'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def declaration_checks(policy, declaration, inventory, fidelity):
    """Negative-testable contract; declarations alone never certify live execution."""
    no_claims = ('official_implementation', 'author_faithful_claimed',
        'source_results_reproduced', 'reward_timing_equivalent',
        'performance_branch_selection', 'claims_robust_to_reward_clock',
        'R2_R3_trained_or_certified', 'future_information_allowed')
    traceable = ('state_field_definitions_traceable', 'action_definition_traceable',
        'network_family_dimensions_traceable', 'reward_algebra_traceable',
        'unknown_hyperparameters_registered', 'full_control_executable')
    assumptions = declaration.get('assumptions', {})
    return {
        'explicit_version_route_authorization': policy.get('rule_id') == RULE
            and declaration.get('rule_id') == RULE and policy.get('route') == 'A'
            and bool(policy.get('authorization')),
        'all_hard_requirements_retained': set(policy.get('requirements', {})) == REQUIREMENTS
            and all(v is True for v in policy.get('requirements', {}).values()),
        'author_axis_separate_stage6_not_authorized': policy.get('author_equivalence_required') is False
            and policy.get('stage6_start_authorized_this_round') is False,
        'full_core_policy_not_components': declaration.get('family') == 'FDRS'
            and any(b.get('name') == 'FDRS' and b.get('core_literature') is True
                and b.get('active_shared_kernel') is True and b.get('full_policy') is True
                for b in inventory.get('baselines', [])),
        'public_component_traceability': all(fidelity.get(k) is True for k in traceable),
        'conditional_identity_and_no_overclaims': declaration.get('label') == LABEL
            and all(declaration.get(k) is False for k in no_claims),
        'both_source_conflict_branches': declaration.get('matrix_branches')
            == ['interpretation_A', 'interpretation_B'],
        'frozen_R1_last_checkpoint_not_performance_selected': declaration.get('reward_clock') == 'R1'
            and declaration.get('checkpoint_selection') == 'last_for_both_branches_not_selected_by_performance'
            and declaration.get('current_algorithm_unchanged') is True,
        'known_non_equivalent_credit_disclosed': declaration.get('known_reward_deviation_acknowledged') is True
            and bool(declaration.get('reward_counterexample')),
        'all_assumptions_registered': set(policy.get('required_assumptions', [])) == ASSUMPTIONS
            and set(assumptions) == ASSUMPTIONS
            and all(isinstance(v, str) and bool(v.strip()) for v in assumptions.values()),
        'limitation_and_countermodel_scope_declared': all(isinstance(declaration.get(k), str)
            and declaration[k].strip() for k in ('limitation_report', 'fidelity_evidence',
                'clock_branches_scope', 'academic_scope')),
    }


def replay_projection(value):
    """Compare every policy/physics/accounting field; omit measured CPU costs only."""
    if isinstance(value, dict):
        return {k: replay_projection(v) for k, v in value.items()
                if k not in ('cpu_ns', 'decision_cost', 'gateway_decision_cost')}
    if isinstance(value, list):
        return [replay_projection(v) for v in value]
    return value


def assess_paper_readiness():
    policy = read(WORKSPACE / 'configs/g5_acceptance_v2.json')
    declaration = read(WORKSPACE / 'configs/g5_paper_baseline_declaration.json')
    inventory = read(WORKSPACE / 'baselines/inventory.json')
    fidelity = read(WORKSPACE / 'artifacts/stage5/core_fidelity/fidelity_review.json')
    checks = declaration_checks(policy, declaration, inventory, fidelity)
    author = assess_fidelity()
    freeze = freeze_integrity()
    entry = read(PACK / 'entry/manifest.json')
    history = {p: sha(PACK / 'entry' / item['snapshot_path']) == item['sha256']
               for p, item in entry['files'].items()}
    checks['prior_receipt_and_rule_snapshot_intact'] = bool(history) and all(history.values())
    checks['policy_config_weights_and_prior_gates_frozen'] = freeze['passed']
    checks['source_semantics_evidence_integrity'] = author['evidence_checks_passed']
    checks['author_uncertainty_not_relabelled_verified'] = author['certified'] is False
    checks['known_R1_condition_deviation_still_reported'] = (
        author['current_R1_instantaneous_done_condition_matches'] is False
        and author['current_R1_terminal_credit_equivalence_verified'] is False)
    checks['declaration_bound_to_frozen_contract'] = (
        declaration['contract'] == 'baselines/fdrs_reimplementation.json'
        and sha(WORKSPACE / declaration['contract']) == declaration['contract_sha256'])
    checks['declared_evidence_paths_match_audited_sources'] = (
        declaration['fidelity_evidence'] == author['report']
        and declaration['limitation_report'] == author['limitation_report']
        and declaration['reward_counterexample'] == 'artifacts/stage5/fidelity_semantics/current_reward_counterexample.json')
    reference_path = WORKSPACE / 'artifacts/stage5/fidelity_semantics/shared_trace_replay.json'
    reference = read(reference_path)
    # Compare persisted JSON representations: immutable tuple contexts become
    # JSON arrays and str-valued State enums become their serialized values.
    # This changes representation only; no physics/action fields are omitted.
    current = json.loads(json.dumps(replay_all(), ensure_ascii=False))
    replay_checks = {f'{case}/{name}': replay_projection(report) ==
        replay_projection(current.get('reports', {}).get(case, {}).get(name))
        for case, policies in reference['reports'].items() for name, report in policies.items()}
    checks['all_44_fixed_trace_replays_repeat'] = (len(replay_checks) == 44
        and all(replay_checks.values()) and replay_projection(reference) == replay_projection(current))
    checks['all_11_scenarios_and_4_policies_legal'] = (current['passed'] is True
        and current['scenario_count'] == 11 and current['replay_count'] == 44
        and all(set(policies) == {'FIFO', 'EDF', 'FDRS_A', 'FDRS_B'}
                for policies in current['reports'].values()))
    checks['profile_and_trace_identical'] = all(current[k] == reference[k]
        for k in ('profile_sha256', 'scenario_trace_sha256'))
    return {
        'rule_id': RULE, 'passed': all(checks.values()), 'checks': checks,
        'classification': declaration['label'], 'author_fidelity_certified': False,
        'official_implementation': False, 'accepted_limitations': author['semantic_blockers'],
        'assumptions': declaration['assumptions'], 'replay_count': 44,
        'replay_match_checks': replay_checks, 'comparison_exclusions':
            ['cpu_ns', 'decision_cost', 'gateway_decision_cost'],
        'full_physics_policy_and_metrics_comparison': True,
        'replay_reference_sha256': sha(reference_path),
        'replay_projection_sha256': hashlib.sha256(json.dumps(replay_projection(current),
            sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest(),
        'profile_sha256': current['profile_sha256'],
        'scenario_trace_sha256': current['scenario_trace_sha256'],
        'history_integrity': history,
        'freeze_summary': {k: {'count': len(v), 'passed': all(v.values())}
                           for k, v in freeze.items() if isinstance(v, dict)},
        'algorithm_changed': False, 'baseline_retrained': False,
        'reward_clock_robustness_verified': False, 'original_performance_reproduced': False,
        'stage6_start_authorized_this_round': False, 'stage6_entered': False,
        'scope': policy['scope'], 'revision_record': policy['revision_record'],
    }
