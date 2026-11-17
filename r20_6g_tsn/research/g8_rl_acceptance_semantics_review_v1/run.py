"""Read-only classification of saved proxies; no policy or proposed guard run."""
import argparse
import json
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from time import monotonic

BASE=Path(__file__).resolve().parents[2]; ROOT=BASE.parent
PARENT=BASE/'artifacts/g8_rl_public_feedback_mechanism_v2'
REAL=BASE/'artifacts/g8_rl_exploratory_learning_v2'
OUT=BASE/'artifacts/g8_rl_acceptance_semantics_review_v1'
REPORT=BASE/'docs/G8_RL_ACCEPTANCE_SEMANTICS_REVIEW_20261016.md'
PARENT_SHA='c4581c4b1f83bab1aad5641c2171858a37d4fbb6d6cd2859c30e31c8c4323435'
KEYS=('time_excess','average_excess','worst_flow_miss','negative_on_time_ratio','negative_satisfied_ratio')
TOL=1e-8

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return sha256(p.read_bytes()).hexdigest()
def save(name,data):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as stream:json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)

def parent_bindings():
    p=PARENT/'delivery_manifest.json'; receipt=read(PARENT/'final_receipt.json')
    assert receipt['passed'] and sha(p)==PARENT_SHA==receipt['manifest_sha256']
    bindings=dict(read(p)['bindings']);assert len(bindings)==7526
    for name,digest in bindings.items():assert sha(ROOT/name)==digest,name
    return bindings

def review():
    started=monotonic();assert not OUT.exists();parent_bindings()
    files=[REAL/'model_results.json',REAL/'sample_results.json',REAL/'decision.json',
        BASE/'docs/G8_RL_EXPLORATORY_LEARNING_V2_PROTOCOL.md',
        BASE/'docs/G8_RL_EXPLORATORY_LEARNING_V2_CLOSURE_20261015.md',
        BASE/'docs/G8_RL_GREEDY_ATTRIBUTION_FINDINGS_20261015.md',
        BASE/'docs/G8_RL_PUBLIC_FEEDBACK_MECHANISM_FINDINGS_20261016.md',
        PARENT/'acceptance_invariance.json',PARENT/'precommit_and_time_signal.json',
        *(BASE/'research/g8_rl_exploratory_learning_v2'/f'{name}.py' for name in ('learn','finish','run','runtime','common')),
        *Path(__file__).parent.glob('*.py')]
    sources={p.relative_to(ROOT).as_posix():sha(p) for p in files}
    models=read(REAL/'model_results.json'); rows=[]; summaries=[]; total=Counter()
    for model in models:
        count=Counter()
        for log in model['logs']:
            mean=log['mean_cost_delta_pp'];proxy=log['proxy_cost_delta_pp'];accepted=log['accepted']
            active=any(v>TOL for v in mean[1:])
            assert active==log['restoration']
            old_ok=(max(0,*proxy[1:])<=max(0,*mean[1:])+TOL) if active else (max(proxy[1:])<=TOL and proxy[0]<=mean[0]+TOL)
            assert bool(old_ok and log['sampled_state_KL']<=.01)==accepted
            increases=[j for j in range(1,5) if proxy[j]>mean[j]+TOL]
            crossings=[j for j in range(1,5) if mean[j]<=TOL<proxy[j]]
            growing=[j for j in range(1,5) if mean[j]>TOL and proxy[j]>mean[j]+TOL]
            slack=[j for j in increases if proxy[j]<=TOL]
            caps=[mean[j] if mean[j]>TOL else 0 for j in range(1,5)]
            cap_fail=[j for j in range(1,5) if proxy[j]>caps[j-1]+TOL]
            row=dict(seed=model['seed'],arm=model['arm'],update=log['update'],accepted=accepted,
                restoration=active,current_mean_pp=mean,saved_final_proxy_pp=proxy,
                side_increases=[KEYS[j] for j in increases],new_violations=[KEYS[j] for j in crossings],
                existing_violations_growing=[KEYS[j] for j in growing],
                feasible_slack_increases=[KEYS[j] for j in slack],
                component_cap_failures=[KEYS[j] for j in cap_fail],
                original_max_side_change_pp=max(0,*proxy[1:])-max(0,*mean[1:]),
                new_candidate_or_backtracking_evaluated=False)
            rows.append(row);count['updates']+=1;count['repair_updates' if active else 'time_updates']+=1
            if accepted:
                count['accepted']+=1
                count['accepted_repair' if active else 'accepted_time']+=1
                count['any_side_increase']+=bool(increases)
                count['new_violation_updates']+=bool(crossings)
                count['existing_violation_worse_updates']+=bool(growing)
                count['within_slack_increase_updates']+=bool(slack)
                count['slack_only_increase_updates']+=bool(increases) and not crossings and not growing
                count['crossing_and_slack_updates']+=bool(crossings) and bool(slack)
                count['same_saved_proxy_fails_component_cap']+=bool(cap_fail)
                count['same_saved_proxy_all_side_feasible']+=all(v<=TOL for v in proxy[1:])
            else:count['rejected']+=1
        summary=dict(seed=model['seed'],arm=model['arm'],counts=dict(count),
            train_subset_delta_pp=model['train_subset']['mean_cost_delta_pp'],
            validation_delta_pp=model['validation']['mean_cost_delta_pp'],
            relative_generalization_gap_pp=model['generalization']['relative_cost_gap_pp'])
        assert all(F(v)==0 for key in ('train_subset_delta_pp','validation_delta_pp','relative_generalization_gap_pp') for v in summary[key])
        summaries.append(summary);total.update(count)
    samples=read(REAL/'sample_results.json')
    assert len(rows)==48 and len(samples)==144
    assert all(all(F(v)==0 for v in sample['cost_delta_pp']) for sample in samples)
    assert total['accepted']==46 and total['rejected']==2 and total['repair_updates']==22 and total['time_updates']==26
    assert total['any_side_increase']==14 and total['new_violation_updates']==4
    assert total['slack_only_increase_updates']==10 and total['existing_violation_worse_updates']==0
    assert total['same_saved_proxy_fails_component_cap']==4 and total['crossing_and_slack_updates']==2
    previous=read(PARENT/'acceptance_invariance.json')
    assert len(previous['original_accepted_proxies_with_some_individual_side_worse'])==total['any_side_increase']
    save('saved_proxy_review.json',dict(tolerance_pp=TOL,total=dict(total),models=summaries,rows=rows,
        final_sample_cost_vectors_all_zero=True,final_samples=144,
        crossings_range_pp=[min(row['saved_final_proxy_pp'][2] for row in rows if row['new_violations']),
                            max(row['saved_final_proxy_pp'][2] for row in rows if row['new_violations'])],
        classification_only=True,not_new_policy_performance_or_counterfactual_acceptance=True))
    save('minimal_repair_specification.json',dict(status='PROPOSAL_ONLY_NOT_IMPLEMENTED_NOT_ADMITTED',
        scope='acceptance semantics and deployment eligibility only; no optimizer, support, H or reward change',
        common_feasibility='F(d) := all(d[j] <= tau for j in 1..4)',tau_pp='1/100000000',
        units='signed terminal cost differences versus previously settled recent, in percentage points',
        feasible_mode='current batch F(mean): require F(proxy), proxy_T <= mean_T + tau and existing KL/backtracking',
        repair_mode='if not F(mean): cap_j=mean_j when mean_j>tau else 0; require proxy_j<=cap_j+tau for every side; require F(proxy) OR sum(max(proxy_j,0))<sum(max(mean_j,0))-tau; keep existing KL/backtracking',
        repair_is_not_deployable_or_new_feasible_incumbent=True,
        negative_slack_may_be_consumed_within_F=True,
        deployment='sampled and actual deterministic-greedy policy separately satisfy the same F on predeclared development assessment before promotion; no inference from sampled proxy to greedy',
        actual_reports_and_full_FLUSH_required=True,unobserved_new_policy_status='UNKNOWN / NOT_DEPLOYABLE',
        strict_per_episode_or_absolute_SLA_guarantee=False,
        original_business_upgrade='time delta <= -0.01pp, all seeds side-feasible and deletion sensitivity retained; no threshold relaxation',
        precommitted_gradient_coefficients='previous proposal remains separately identified; no combined-effect claim',
        no_new_VQ_rule_or_shield_or_penalty_parameter=True,
        no_new_training_or_evaluation_authorized=True))
    save('decision.json',dict(read_only=True,
        finding='An actual proxy-level feasibility inconsistency exists in four accepted updates; ten other increase updates remain within feasible slack.',
        effect_on_RL='Plausible indirect optimization effect, not established as cause of zero deployed gain.',
        strict_componentwise_no_increase_recommended=False,
        minimal_specification_only=True,training_admitted=False,full_fair_comparison_admitted=False,
        recommendation='Conclude local refinement; retain one shared-feasibility/projection-validation specification without new experiments.',
        missing=['real public terminal-report ingress','candidate parameter updates and all backtracking proposals',
            'fixed-policy sampled and greedy full-session matched assessment','feasible stochastic-policy class / support evidence',
            'nonconcentrated feasible time gains and independent VQ increment','real-task tight bound'],
        old_branch_stopped=True,real_v2_stopped=True,H_unchanged=True,G8_original=False,
        BOUNDARY_executed=False,old_real_task_starts=578,new_paths=0,new_real_tasks=0,new_training=0,
        new_optimizer_updates=0,new_policy_evaluations=0,new_graph_propagations=0))
    parent_bindings()
    for name,digest in sources.items():assert sha(ROOT/name)==digest,name
    save('source_bindings.json',sources)
    save('review_receipt.json',dict(passed=True,read_only_seconds=monotonic()-started,
        parent_bindings_unchanged=7526,saved_update_logs=48,saved_final_sample_summaries=144,
        new_paths=0,new_training=0,new_optimizer_updates=0,new_policy_evaluations=0))
    print(json.dumps(dict(passed=True,total=dict(total),final_sample_vectors=144,new_training=0),ensure_ascii=False),flush=True)

def seal():
    started=monotonic();bindings=parent_bindings()
    assert read(OUT/'review_receipt.json')['passed'] and REPORT.exists()
    for name,digest in read(OUT/'source_bindings.json').items():
        assert sha(ROOT/name)==digest,name
        bindings[name]=digest
    for p in (PARENT/'delivery_manifest.json',PARENT/'final_receipt.json',REPORT,*Path(__file__).parent.glob('*.py'),*OUT.glob('*.json')):
        bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    save('delivery_manifest.json',dict(bindings=bindings,parent_manifest_sha256=PARENT_SHA,historical_inputs_unchanged=True,read_only=True))
    for name,digest in bindings.items():assert sha(ROOT/name)==digest,name
    save('final_receipt.json',dict(passed=True,verified_bindings=len(bindings),
        manifest_sha256=sha(OUT/'delivery_manifest.json'),seal_seconds=monotonic()-started,
        old_real_task_starts=578,new_paths=0,new_training=0,new_optimizer_updates=0,new_policy_evaluations=0))
    print(json.dumps(read(OUT/'final_receipt.json'),ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seal',action='store_true');args=parser.parse_args()
    if args.seal:seal()
    else:review()
