from collections import Counter
from fractions import Fraction as F
from .common import *


def main():
    review=read(OUT/'review.json');assert review['passed']
    records=read(OUT/'records.json');source=read(SOURCE/'records.json')
    baselines={(r['group'],r['index']):r for r in source if r['method']=='recent' and r['group'] in ('old','fresh')}
    means={};coordinate=[];planning=Counter();examples=[];forecast_missed=forecast_false=0
    tapes=read(BASE/'artifacts/g8_load_drift_preflight_v1/tapes.json');fresh=read(SOURCE/'fresh_tapes.json')
    for group in ('old','fresh'):
        rr=[r for r in records if r['group']==group];n=len(rr)
        means[group]={method:{k:sum(F((r if method=='rolling' else baselines[group,r['index']])['values'][k]) for r in rr)*100/n
                             for k in KEYS} for method in ('recent','rolling')}
        for rec in rr:
            base=baselines[group,rec['index']]
            delta={k:100*(F(rec['values'][k])-F(base['values'][k])) for k in KEYS}
            coordinate.append(dict(group=group,index=rec['index'],delta_pp=delta))
    for rec in records:
        tr=load(ROOT/rec['path']);tape=fresh[rec['index']] if rec['group']=='fresh' else tapes[rec['index']]
        for plan in tr['planning_records']:
            now=plan['tick'];last=plan['last_control_tick']
            actual={(q['flow_id'],q['generation_tick']) for q in tape['packets'] if now<q['generation_tick']<=last}
            forecast={(q['flow_id'],q['generation']) for q in plan['forecasts']}
            forecast_missed+=len(actual-forecast);forecast_false+=len(forecast-actual)
            planning[plan['status']]+=1
            if plan.get('new_candidates_outside_initial_model') and len(examples)<8:
                examples.append(dict(group=rec['group'],index=rec['index'],decision=plan['decision'],tick=now,
                    candidate_ids=plan['event']['candidate_ids'],new_candidate_ids=plan['new_candidates_outside_initial_model'],
                    selected=plan['selected'],status=plan['status'],current_H=plan['event']['current_H']))
    root_comparisons=[]
    for rec in (r for r in records if r['group'].startswith('root')):
        pid=int(rec['group'][4:]);i=rec['index']
        source_pair=next(r for r in read(SOURCE/'model_gap.json') if r['index']==i and r['plan_id']==pid)
        frozen=source_pair['methods']['candidate']['values'];reference=source_pair['methods']['reference']['values']
        root_comparisons.append(dict(index=i,plan_id=pid,
            rolling_minus_frozen_pp={k:100*(F(rec['values'][k])-F(frozen[k])) for k in KEYS},
            rolling_minus_reference_pp={k:100*(F(rec['values'][k])-F(reference[k])) for k in KEYS},
            frozen_H_fallbacks=source_pair['methods']['candidate']['gap']['selection_reasons'].get('actual_H_fallback',0),
            rolling_H_fallbacks=0))
    technical=(review['all_negative_tests_passed'] and review['current_H_mismatches']==0 and review['expanded_candidate_gaps']==0
               and review['illegal_executed_actions']==0 and review['frozen_graph_reuse']==0)
    informative=(review['observed_unpredicted_packet_instances']>0 and review['multi_H_roots']>0
                 and read(SOURCE/'review.json')['live_changed_state_exercised'])
    oldgate=read(SOURCE/'decision.json')
    decision=dict(state_expansion_verified=technical,exploratory_small_learning_recommended=technical and informative,
        advantage_established=False,large_training_recommended=False,real_task_headroom='unknown',
        no_applicable_verified_global_bound_excludes_gain=True,
        previous_probe_gate=dict(old_decision=oldgate['small_RL_training_admitted'],
            retained_as_general_RL_exclusion=False,reason='finite probe envelope is not a bound for the full causal policy class'),
        revision_basis=['independent current-state/H verification','observed newly arrived candidates included',
            'stronger policy-class scope reasoning; no new performance win assumed'],
        objective_of_pilot='causal full-terminal-feedback learning feasibility and explicit VQ representation effect',
        new_training_updates=0,old_branch_remains_stopped=True,new_complete_executions=68,G8_original=False,
        proposed_budget=dict(seeds=[42,43,44],arms=['without_explicit_VQ','with_explicit_VQ'],
            max_episodes_per_model=64,mechanics_check_episodes_per_model=16,training_executions=384,
            max_total_complete_executions=580,max_wall_seconds=1800,
            new_training_and_validation_namespaces=True,confirmation_access=False,
            model_solver_in_actor_required=False,do_not_claim_near_real_global_optimum=True))
    summary=dict(planning_statuses=dict(planning),forecast_missed_query_instances=forecast_missed,
        forecast_false_query_instances=forecast_false,
        future_forecast_errors_remain_possible=True,current_packet_coverage_complete=True,
        illustrative_expansion_decisions=examples)
    write(OUT/'means.json',rational(means));write(OUT/'coordinate_effects.json',rational(coordinate))
    write(OUT/'root_comparisons.json',rational(root_comparisons));write(OUT/'model_scope.json',summary)
    write(OUT/'decision.json',decision);print(decision,flush=True)


if __name__=='__main__':main()
