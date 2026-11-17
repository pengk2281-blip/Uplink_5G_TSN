"""Design and budget audit only. This module cannot train or run a scenario."""
import json
from hashlib import sha256
from fractions import Fraction as F
from pathlib import Path
from time import monotonic

BASE=Path(__file__).resolve().parents[2];ROOT=BASE.parent
PARENT=BASE/'artifacts/g8_rl_unified_acceptance_v1'
OUT=BASE/'artifacts/g8_rl_terminal_comparison_plan_v1'
PROTO=BASE/'docs/G8_RL_TERMINAL_FAIR_COMPARISON_V1_PROTOCOL.md'
PARENT_SHA='4cc0eac11ebf2bcfcbabec63917a25ca9c03e3b15359d355dea4771f3b94145b'
SEEDS=(42,43,44);ARMS=('noVQ','VQ');ROWS=('O','R')

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return sha256(p.read_bytes()).hexdigest()
def save(name,value):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)

def verify_parent():
    p=PARENT/'delivery_manifest.json';receipt=read(PARENT/'final_receipt.json')
    assert sha(p)==PARENT_SHA==receipt['manifest_sha256'] and receipt['passed']
    bindings=dict(read(p)['bindings']);assert len(bindings)==7550
    for name,digest in bindings.items():assert sha(ROOT/name)==digest,name
    return bindings

def main():
    started=monotonic();assert not OUT.exists();bindings=verify_parent()
    paths=[PROTO,*Path(__file__).parent.glob('*.py'),PARENT/'decision.json',PARENT/'deployment_qualification.json',
        BASE/'research/g8_rl_unified_acceptance_v1/core.py',
        BASE/'artifacts/g8_rl_public_candidate_review_v1/candidate_specification.json',
        BASE/'research/g8_rl_public_feedback_mechanism_v2/run.py',
        BASE/'research/g8_rl_exploratory_learning_v2/common.py',BASE/'research/g8_rl_exploratory_learning_v2/learn.py',
        BASE/'research/g8_rl_exploratory_learning_v2/runtime.py',BASE/'research/g8_rl_exploratory_learning_v2/run.py',
        BASE/'artifacts/g8_rl_exploratory_learning_v2/decision.json',
        BASE/'research/g8_within_run_drift_v1/runtime.py',BASE/'research/g8_public_contract_rule_v1/leaves.py',
        BASE/'research/g8_load_drift_v1/runtime.py',BASE/'structured_rl/adapter.py',
        BASE/'structured_rl/observer.py',BASE/'configs/stage8c3c.json']
    sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    prior=read(PARENT/'decision.json')
    assert prior['repaired_RL_business_performance'] is None and prior['public_report_ingress_verified'] is None
    rl=[dict(id=f'{row}_{arm}_seed{seed}',method=row,arm=arm,seed=seed,episodes=64,batch=8,
        actor_proposals=8,critic_updates=8,
        coefficients='current batch Phi' if row=='O' else 'e_T first, Phi(previous settled batch) precommitted',
        proposal_gate='original max-positive-side restoration' if row=='O' else 'frozen component caps and strict positive-sum progress',
        public_terminal_costs='same unified public ingress and terminal cost core',
        deployment='same fixed sampled/greedy empirical feasibility predicate')
        for seed in SEEDS for row in ROWS for arm in ARMS]
    bc=[dict(id=f'BC_VQ_seed{seed}',method='BC',arm='VQ',seed=seed,teacher='EC4-W12',
        teacher_trajectories=32,unique_teacher_rows=384,epochs=64,batch=96,actor_updates=256,
        exposures=24576,critic_updates=0,checkpoint='final256',multi_H_fit_diagnostic_threshold=.95) for seed in SEEDS]
    assert len(rl)==12 and len(bc)==3
    gate=4;training_cases=32;confirm_cases=32;retest_cases=8;sample_reps=2
    train_refs=training_cases;teacher_demos=training_cases
    rl_episodes=sum(m['episodes'] for m in rl)
    learned_models=len(rl)+len(bc)
    train_eval=learned_models*retest_cases*(sample_reps+1)
    confirmation_eval=learned_models*confirm_cases*(sample_reps+1)
    confirmation_rules=2*confirm_cases
    items=dict(public_ingress_gate=gate,train_recent_references=train_refs,teacher_demonstrations=teacher_demos,
        RL_training=rl_episodes,fixed_training_subset_evaluations=train_eval,
        fixed_confirmation_evaluations=confirmation_eval,confirmation_rule_evaluations=confirmation_rules)
    total=sum(items.values())
    assert (rl_episodes,train_eval,confirmation_eval,confirmation_rules,total)==(768,360,1440,64,2700)
    assert len(rl)*16==192 and 4+32+32+192==260
    actor=sum(m['actor_proposals'] for m in rl);critic=sum(m['critic_updates'] for m in rl)
    bc_steps=sum(m['actor_updates'] for m in bc)
    assert (actor,critic,bc_steps)==(96,96,768) and actor+critic+bc_steps==960
    assert sum(m['exposures'] for m in bc)==73728
    historical=read(BASE/'artifacts/g8_rl_exploratory_learning_v2/decision.json')
    historical_rate=F(str(historical['cumulative_elapsed_seconds']))/historical['counts']['new_started']
    assert historical['counts']['cumulative_started']==578
    save('method_matrix.json',dict(status='DESIGN_ONLY_NOT_EXECUTION_AUTHORIZATION',RL=rl,BC=bc,
        primary='R_VQ',public_rules=['recent','EC4-W12'],seeds=list(SEEDS),training_order=list(range(32))*2,
        paired_initialization_and_external_realizations=True,repair_package_attribution_only=True,
        no_extra_component_ablations=True,no_old_checkpoint_continuation=True))
    save('budget.json',dict(status='PROPOSED_NOT_AUTHORIZED',complete_execution_items=items,
        proposed_new_execution_cap=total,proposed_new_wall_seconds=7200,no_new_work_after_seconds=7140,
        historical_starts=578,proposed_total_historical_starts=578+total,
        gate_and_first16_cumulative_starts=260,first16_is_included_in64=True,
        RL_actor_proposal_attempts=actor,RL_critic_updates=critic,BC_actor_updates=bc_steps,
        max_optimizer_steps_or_attempts=960,max_RL_proxy_backtracking_checks=4*actor,
        unique_teacher_labels=384,BC_row_exposures=73728,
        learned_models=learned_models,greedy_repeats=1,sampled_action_repeats=2,
        train_retest_indices=list(range(8)),fresh_confirmation_cases=32,
        confirmation_generated_this_turn=False,old_confirmation_not_reused=True,
        historical_seconds_per_execution_proxy=float(historical_rate),
        rough_runtime_minutes_before_new_ingress_overhead=float(historical_rate*total/60),
        sufficient_statistical_power_proven=False,failures_count_and_no_automatic_retries=True,
        actual_new_executions_this_turn=0,actual_training_this_turn=0))
    save('public_ingress_and_evaluation_contract.json',dict(
        gate_episodes=[dict(case=0,mode='initial_greedy',repeat=1),dict(case=0,mode='initial_greedy',repeat=2),
            dict(case=0,mode='initial_sampled',repeat=1),dict(case=31,mode='initial_sampled',repeat=1)],
        required_chain='receiver -> serialized already released reports -> independent causal consumer -> terminal public DTO -> unified costs',
        metric_projection_alone_is_not_integration=True,
        judge_private_outcomes_must_not_return_training_rewards=True,
        generated_packet_registration_only_after_actual_arrival=True,
        final_watermarks_counts_report_sequence_and_costs_exact=True,
        no_prerequisite_positive_reward_or_policy_action_change=True,
        confirmation_namespace='terminal-fair-v1/confirmation/0..31',
        generate_confirmation_only_after_all_15_models_and_sources_sealed=True,
        fixed_evaluation_modes=['greedy','sampled_repeat1','sampled_repeat2'],
        every_path_full_FLUSH_then_per_path_costs_then_within_case_MC_average=True,
        unknowns_are_not_zero_or_pass=True,actual_policy_actor_hash_required=True,
        physical_scenario_and_H_unchanged=True,control_window_opportunities=12,full_session_decisions=128,
        physical_report_source_assumption_unchanged=True))
    contrasts=['R_VQ-recent','R_VQ-EC4-W12','R_VQ-BC_VQ','R_VQ-R_noVQ','R_VQ-O_VQ']
    save('success_and_stop_rules.json',dict(
        empirical_qualification='same four side mean cost differences <=1e-8 pp for sampled and greedy, per seed',
        main_deployment_time_gain_pp='at least 0.01 relative to recent for every seed',
        delete_every_confirmation_case='side-feasible and positive greedy time benefit retained',
        RL_independent_increment='primary qualification plus robust advantage over declared rule and supervised controls; BC underfit limits claim',
        VQ_increment='R_VQ versus R_noVQ all seeds same improving direction and adjusted interval below zero',
        main_greedy_time_contrasts=contrasts,bootstrap_replicates=10000,
        bootstrap_units='3 paired seeds and 32 paired external realizations, never packets or MC replicas',
        one_sided_time_interval_level=1-.05/len(contrasts),multiplicity='Bonferroni across five predeclared contrasts',
        small_seed_and_rare_event_power_limit_explicit=True,
        absolute_population_SLA_or_RL_optimality_claim=False,
        first16_checks='technical correctness only, no gain or accepted-update count gate',
        immediate_stop=['public ingress/causality/cost/H/FLUSH/nonfinite/identity error','count or runtime cap'],
        incomplete_run='UNKNOWN / NOT_COMPLETED; no favorable-subset conclusion',
        completed_without_stable_increment='conclude this branch; no new mechanism, scenario, seed or episode extension',
        sampling_gain_without_greedy_gain_does_not_meet_deployment_target=True,
        no_confirmation_feedback_to_training_and_no_best_checkpoint_selection=True))
    save('admission_audit.json',dict(
        previous_text_explicitly_denied_requiring_prior_RL_win=True,
        nevertheless_operational_cycle_risk=True,
        problematic_condition='Using missing repaired rewards and fixed-policy evaluation as vetoes although this comparison is intended to produce them.',
        correction='Keep technical checks as phase A of one capped study; treat repaired rewards and dual-policy effects as outcomes, not prior admission conditions.',
        old_negative_results_remain_valid_prior_evidence=True,prior_recommendation_revised_by_stronger_reasoning_not_new_reward_data=True,
        scientifically_worth_one_bounded_terminal_test=True,execution_authorized=False,
        current_live_training_integration_ready=False,no_new_local_mechanism_experiments=True,
        performance_conclusion_unchanged='RL/VQ independent advantage and real-task near-optimality remain unestablished'))
    save('decision.json',dict(design_complete=True,execution_authorized=False,
        proposed_minimum_new_executions=2700,proposed_wall_minutes=120,
        future_admission_depends_on='explicit budget authorization and phase-A technical gate; not a prior positive reward',
        old_branch_stopped=True,real_v2_stopped=True,H_unchanged=True,G8_original=False,BOUNDARY_executed=False,
        historical_starts=578,new_paths=0,new_real_tasks=0,new_training=0,new_optimizer_updates=0,
        new_policy_evaluations=0,new_graph_propagations=0,new_confirmation_cases_generated=0,
        no_automatic_execution_or_followup=True))
    verify_parent()
    for name,digest in sources.items():assert sha(ROOT/name)==digest,name
    bindings.update(sources)
    for p in (PARENT/'delivery_manifest.json',PARENT/'final_receipt.json',*OUT.glob('*.json')):
        bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    save('delivery_manifest.json',dict(bindings=bindings,parent_manifest_sha256=PARENT_SHA,
        design_only=True,historical_inputs_unchanged=True))
    for name,digest in bindings.items():assert sha(ROOT/name)==digest,name
    save('final_receipt.json',dict(passed=True,verified_bindings=len(bindings),
        manifest_sha256=sha(OUT/'delivery_manifest.json'),planning_and_hash_seconds=monotonic()-started,
        budget_arithmetic_verified=True,proposed_executions=2700,actual_new_executions=0,
        actual_new_training=0,new_paths=0,new_policy_evaluations=0,execution_authorized=False))
    print(json.dumps(read(OUT/'final_receipt.json'),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
