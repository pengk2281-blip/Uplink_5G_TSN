"""Separate source-to-claim consistency checks; not another numerical experiment."""
import ast
from .common import *


def main():
    assert not (OUT/'review.json').exists()
    check_bindings()
    chain=read(OUT/'evidence_chain.json');con=read(OUT/'contribution_review.json');ready=read(OUT/'readiness.json');decision=read(OUT/'decision.json')
    original=read(ROOT/'artifacts/innovation_behavior_risk/contribution_matrix.json')
    assert [r['original_claim'] for r in con['claims']]==original
    assert len({r['original_claim']['id'] for r in con['claims']})==len(original)==14
    assert all(r['reviewed_status']==r['original_claim']['status'] and not r['status_changed'] for r in con['claims'])
    refs=0
    for claim in con['claims']:
        for legacy,ref in zip(claim['original_claim']['evidence'],claim['resolved_evidence']):
            assert ref['legacy_path']==legacy and ref['repository_path']==source(legacy).relative_to(REPO).as_posix()
            assert ref['sha256']==sha(REPO/ref['repository_path']);refs+=1
    assert len(con['layers'])==3 and all(not x['independent_original_innovation_certified'] for x in con['layers'])
    assert con['new_independent_innovation_routes']==0 and not con['new_originality_or_literature_certification']
    entry=read(TRIAL/'entry.json');execution=read(TRIAL/'execution_complete.json');tr=read(TRIAL/'review.json');td=read(TRIAL/'decision.json')
    assert execution['complete'] and tr['passed'] and tr['exact_action_and_regret_and_gate_agreement']
    assert len(execution['cells'])==18 and td['passing_boundaries']==0 and td['decision']=='No-Go'
    sums={0:{'boundaries':0,'regret_increased':0,'corrected_to_zero':0,'proposed_objective_nonincrease':0,'all_margins_protected':0},
          3:{'boundaries':0,'regret_increased':0,'corrected_to_zero':0,'proposed_objective_nonincrease':0,'all_margins_protected':0}}
    for name in execution['cells']:
        row=read(TRIAL/f'cells/{name}.json');q=sums[row['checkpoint']];q['boundaries']+=1
        for k in ('regret_increased','corrected_to_zero'):q[k]+=row['state_groups']['all']['counts'][k]
        q['proposed_objective_nonincrease']+=int(row['objectives']['proposed_after']['total']<=row['objectives']['proposed_before']['total'])
        q['all_margins_protected']+=int(row['pair_groups']['all']['margin_violations']==0)
        assert not row['scientific_pass']
    assert {str(k):v for k,v in sums.items()}==chain['links'][3]['by_checkpoint']
    assert sums[0]=={'boundaries':9,'regret_increased':3670,'corrected_to_zero':691,'proposed_objective_nonincrease':9,'all_margins_protected':0}
    assert sums[3]=={'boundaries':9,'regret_increased':0,'corrected_to_zero':2,'proposed_objective_nonincrease':5,'all_margins_protected':0}
    summary=read(TRIAL/'summary.json');assert chain['links'][3]['counts']==summary['overall_counts']
    assert chain['links'][3]['protected_margin_violations']==summary['protected_margin_violations']==25946
    historical=read(ROOT/'artifacts/mainline_boundary_attribution_v1/completion.json')
    assert chain['links'][2]['coverage']=={'restored_boundaries':18,'unrestored_updates':2142,'original_updates':[1,121]}
    assert not historical['full_historical_failure_cause_proved'] and historical['cells']==18 and historical['unrestored_updates']==2142
    sample=read(ROOT/'artifacts/mainline_sample_guidance_v1/summary.json')
    assert chain['links'][2]['sample_diagnosis']['categories']==sample['new_worse']['categories']
    assert read(ROOT/'artifacts/mainline_sample_guidance_v1/decision.json')['local_diagnosis_closed']
    repair=read(ROOT/'artifacts/mainline_repair_feasibility_v1_1/decision.json');rc=chain['stopped_candidates']['final_displacement']
    assert not repair['first_gate_passed'] and rc['numerically_feasible_cells']==repair['numerically_feasible_cells']==8
    assert rc['blocked_cells']==repair['blocked_or_missing_cells']==10 and not rc['strict_infeasibility_proven'] and repair['strictly_infeasible_cells']==0
    a=read(ROOT/'artifacts/stage8c4n/analysis.json');f=read(ROOT/'artifacts/stage8_final_rl/decision.json')
    for k in ('Learning_Benefit','Closed_loop_Benefit','RL_independent_necessity'):assert chain['links'][4][k]==a[k]==False
    assert not any(a['Amortization_Benefit'].values()) and not a['observed_final_safety_B4'] and not a['paired_seed_CI_NI_B4']
    assert not f['Conditional_RL_Necessity'] and not any(f['routes'].values()) and not f['Level3'] and not f['Level4']
    assert chain['links'][4]['Amortization_Benefit']==a['Amortization_Benefit']
    assert ready['requirements'][0]['satisfied'] and not any(q['satisfied'] for q in ready['requirements'][1:])
    assert not ready['method_development_ready'] and not ready['training_ready']
    assert len(decision['steps'])==4 and decision['steps'][2]['status']=='完成；条件不满足' and decision['steps'][3]['status']=='未启动；前置条件不成立'
    closure=read(ROOT/'artifacts/g8_claims_adjudication/decision.json');state=decision['state']
    assert closure['G8_original']==state['G8_original']==False and closure['G8_claims_closure']==state['G8_claims_closure']==True
    assert closure['three_independent_original_innovations_certified']==state['three_independent_original_innovations_certified']==False
    assert all(not state[k] for k in ('Learning_Benefit','Amortization_Benefit','Closed_loop_Benefit','RL_independent_necessity','training_permission','V3','Stage8C5','held_out_development'))
    assert read(OUT/'entry.json')['historical_exceptions']==entry['historical_exceptions']==closure['historical_exceptions']
    account=read(OUT/'execution_accounting.json')
    for key in ('new_experiments','model_forward_calls','gradient_calls','environment_replays','teacher_score_queries','solver_calls',
                'parameter_updates','optimizer_step_calls','checkpoint_saves','training_env_steps','certification_semantic_reads','old_file_writes'):assert account[key]==0
    # This audit's import graph is confined to stdlib plus its own data helpers.
    imports=[]
    for p in Path(__file__).parent.glob('*.py'):
        tree=ast.parse(p.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):imports.extend(x.name for x in node.names)
            if isinstance(node,ast.ImportFrom):imports.append(node.module or '')
    assert all(x in ('hashlib','json','pathlib','sys','datetime','ast','common') for x in imports),imports
    check_bindings()
    write('review.json',{'passed':True,'type':'source-to-claim consistency review; inherited numerical review not rerun',
        'original_claims_checked':14,'resolved_claim_references_checked':refs,'trial_cell_summaries_checked':18,
        'stage_separation_checked':True,'old_matrix_statuses_unchanged':True,'restoration_requirements_not_satisfied':True,
        'old_bindings_checked':True,'historical_exception_unchanged':True,'training_permission':False,
        'new_model_or_gradient_calculations':0,'new_independent_numerical_experiments':0})
    print('Source-to-claim consistency review passed; no method or training admission.')


if __name__=='__main__':main()
