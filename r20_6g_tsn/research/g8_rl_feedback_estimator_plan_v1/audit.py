"""Audit existing evidence and register a future protocol without executing it."""
from pathlib import Path
from fractions import Fraction as F
from hashlib import sha256
from time import monotonic
import json

BASE=Path(__file__).resolve().parents[2]
ROOT=BASE.parent
OLD=BASE/'artifacts/g8_rl_primary_event_audit_v1'
FACTOR=BASE/'artifacts/g8_rl_frozen_replay_factor_v1'
OUT=BASE/'artifacts/g8_rl_feedback_estimator_plan_v1'
REPORT=BASE/'docs/G8_RL_FEEDBACK_ESTIMATOR_ANALYSIS_20261016.md'
PROTO=BASE/'docs/G8_RL_FEEDBACK_ESTIMATOR_V1_PROTOCOL.md'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return sha256(p.read_bytes()).hexdigest()
def rational(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,dict):return {k:rational(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [rational(v) for v in x]
    return x
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(rational(x),f,ensure_ascii=False,indent=2)


def main():
    started=monotonic();assert not OUT.exists()
    manifest=OLD/'delivery_manifest.json';receipt=OLD/'final_receipt.json'
    assert read(receipt)['passed'] and read(receipt)['manifest_sha256']==sha(manifest)
    bindings=dict(read(manifest)['bindings']);assert len(bindings)==7237
    for name,h in bindings.items():assert sha(ROOT/name)==h,name
    before={p.relative_to(ROOT).as_posix():sha(p) for p in (manifest,receipt,REPORT,PROTO,*Path(__file__).parent.glob('*.py'))}
    e=read(OLD/'event_dependency.json');decision=read(OLD/'decision.json')
    assert e['success_lost'] and e['original']['success'] and not e['censored']['success']
    assert e['original_root_action']==0 and e['censored_root_action']==1
    assert decision['old_branch_stopped'] and decision['real_v2_stopped'] and not decision['real_training_admitted']
    assert decision['old_real_task_starts']==578
    counts={}
    for k in (1,2):
        for seed in (42,43,44):
            table=read(FACTOR/'tables'/f'g{k}_s{seed}_I1_M_seen.json')
            counts[f'{k}_{seed}']=sum(row[2]>0 for r in table['rows'] for row in r['actions'])
            assert sum(row[2] for r in table['rows'] for row in r['actions'])==1536
    assert counts=={'1_42':155,'1_43':133,'1_44':127,'2_42':242,'2_43':266,'2_44':251}
    support=[]
    for z in read(OLD/'zero_attribution.json'):
        for s in z['competitive_states']:
            if s['chosen_differs'] and F(s['occupancy']):
                j=3 if z['seed']==43 else 1
                values={a:F(d['terminal_mean'][j]) for a,d in s['label_support'].items()}
                assert values['2']<values['0']
                if z['seed']==43:
                    assert all(F(s['estimated_rows'][a][0][j])==v for a,v in values.items())
                support.append(dict(seed=z['seed'],node=s['node'],component=j,chosen=s['chosen'],
                    sample_means=values,visit_counts={a:d['count'] for a,d in s['label_support'].items()},
                    comparison_caveat='logged behaviour continuations are not generally reference/optimal continuations'))
    assert len(support)==3
    total=sum(counts.values());batch_updates=2*total+counts['2_43'];online_updates=6*128*12
    assert total==1174 and batch_updates==2614 and batch_updates+online_updates==11830
    graph_allocation=dict(reference_and_existing_full_forward_backward=8,
        estimator_policy_evaluations=19*2,side_controls=3*2,
        batch_build_and_independent_scan=13*2,residual_scans_and_independent_check=6*2,
        existing_full_bellman_double_check=2*2)
    assert sum(graph_allocation.values())==94
    save(OUT/'evidence_audit.json',dict(passed=True,parent_bindings_verified=len(bindings),
        event_intervention=e,active_zero_sample_support=support,visited_state_action_counts=counts,
        no_new_value_tables=True,no_new_model_propagations=True,new_paths=0,new_real_executions=0,
        new_real_training=0,old_real_task_starts=578,seconds=monotonic()-started))
    save(OUT/'protocol_registration.json',dict(status='REGISTERED_NOT_EXECUTED',
        protocol=PROTO.relative_to(ROOT).as_posix(),protocol_sha256=sha(PROTO),
        report=REPORT.relative_to(ROOT).as_posix(),report_sha256=sha(REPORT),
        main_candidate='B_D',diagnostic_controls=['O_M','B_M','zero_exact_sides'],
        baseline='O_D=existing_I1_M_seen',seeds=[42,43,44],plans=[1,2],
        new_estimator_tables_max=19,side_control_tables_max=3,
        expected_target_replays_max=6,batch_tables_max=13,
        estimator_backups_max=11830,independent_audit_backups_max=11830,
        side_control_rows=18,independent_side_control_rows=18,
        graph_scans_allocated=graph_allocation,graph_scans_planned=94,graph_scans_max=96,
        wall_seconds_max=600,closure_reserve_starts_seconds=590,
        new_paths_max=0,new_real_tasks_max=0,new_real_training_max=0,new_full_optimal_or_LP_solves_max=0,
        model_feedback_stage='only_if_phase1_correct_and_not_joint_main_and_label_success',
        no_best_variant_selection=True,no_automatic_real_training_admission=True,
        old_stops_preserved=True,G8_original=False))
    for name,h in bindings.items():assert sha(ROOT/name)==h,name
    for name,h in before.items():assert sha(ROOT/name)==h,name
    final=dict(bindings);final.update(before)
    for p in OUT.glob('*.json'):final[p.relative_to(ROOT).as_posix()]=sha(p)
    save(OUT/'delivery_manifest.json',dict(bindings=final,parent_manifest_sha256=sha(manifest),
        historical_inputs_unchanged=True,plan_only=True))
    for name,h in final.items():assert sha(ROOT/name)==h,name
    save(OUT/'receipt.json',dict(passed=True,registered_not_executed=True,
        manifest_sha256=sha(OUT/'delivery_manifest.json'),verified_bindings=len(final),
        seconds=monotonic()-started,new_estimator_tables=0,new_Q_updates=0,new_graph_passes=0,
        new_paths=0,new_real_tasks=0,new_real_training=0,old_real_task_starts=578))
    print(dict(passed=True,registered_not_executed=True,verified_bindings=len(final),
               read_only_seconds=monotonic()-started,new_Q_updates=0,new_graph_passes=0),flush=True)


if __name__=='__main__':main()
