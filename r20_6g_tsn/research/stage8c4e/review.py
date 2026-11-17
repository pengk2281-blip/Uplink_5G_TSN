from datetime import datetime,timezone
from r20_6g_tsn.check_migration import verified_gate,load_stage_status,validate,load_profile
from .common import *

def main():
    changed=changes();entry=read(OUT/'entry.json');status=load_stage_status()
    gates={f'G{i}':verified_gate(i,status) for i in range(1,9)};errors=validate(load_profile())
    tests=read(OUT/'tests.json');receipt=read(OUT/'replay_receipt.json');s=read(OUT/'summary.json')
    p=read(OUT/'residual_probe.json');v=read(OUT/'vector_pair_probe.json');o=read(OUT/'opportunity_probe.json')
    om=o['development']['metrics'];tm=o['teacher']['metrics']
    causal=read(OUT/'credit_actual_A5.json');joint=read(OUT/'joint_SLA_scope.json')
    ranking=[r for r in v['results'] if r['continuation']=='P1_rule']
    res_rank_go=any(r['after_cut']['nonzero_sign_accuracy'] is not None and
        r['after_cut']['nonzero_sign_accuracy']>=.70 and
        r['after_cut']['nonzero_sign_accuracy']>=r['after_cut']['majority_sign_baseline']+.10 for r in ranking)
    op_go=all(m['X_MAE']<=.05 and m['U_over_T_MAE']<=.05 and m['top1_tie_aware']>=.95 and
        m['nontrivial_sign_accuracy'] is not None and m['nontrivial_sign_accuracy']>=.9 for m in (om,tm))
    latency=o['development']['inference_ns']['median']<read(OUT/'O_fresh_timing.json')['summary']['median']
    checks=dict(historical_identity=not changed,G1_G7=all(gates[f'G{i}'] for i in range(1,8)),
        G8_false=not gates['G8'],profile_valid=not errors,tests=tests['passed'],
        protocol_unchanged=sha(ROOT/'docs/STAGE8C4E_PROTOCOL.md')==entry['protocol_sha'],
        root_equality=receipt['root_equality_checks']==receipt['executor_replays']==1248,
        H_valid=receipt['H_valid'],no_policy_updates=receipt['policy_updates']==0,
        development_only={r['trace'] for r in read(OUT/'roots.json')}=={r['id'] for r in read(DEV)},
        causal_credit_baselines=causal['executor_replays']==103,
        matched_endpoint=all(r['QO_reference_end']==r['cut'] for r in read(OUT/'roots.json')),
        O_probe_no_exact_targets=o['input_excludes_exact_X_U_delta_G'],
        joint_SLA_scope_checked=not joint['average_vs_joint_sat_mismatches'])
    result=dict(id='STAGE8C4E-CAUSAL-TARGET-v1',utc=datetime.now(timezone.utc).isoformat(),
        evidence_complete=all(checks.values()),checks=checks,protected_changes=changed,protected_files=len(entry['hashes']),
        gates=gates,G8=False,stage8c4='No-Go',policy_updates=0,additional_policy_seeds=0,
        additional_training_episodes=0,certification_semantic_access=False,official_checkpoint_created=False,
        diagnostic_only_estimators=['ridge_alpha1','5NN'],fresh_tests=tests['tests'],new_tests=22,
        historical_regression_receipt=693,total_test_inventory=735,full_735_fresh_executed=False,
        primary_CRN_executor_replays=1248,credit_executor_replays=103,root_states=35,action_pairs=121,paired_realization_labels=1452,
        routes={'C-R':dict(training_go=False,nonzero_residual=True,rank_qualification=res_rank_go,
            safe_long_objective_improvement_certified=False,
            reason='Cross-trace nonzero per-flow after-window ordering does not exceed the preregistered threshold/majority baseline; no safe long correction qualification'),
            'C-O':dict(training_go=False,compression_precision_qualification=op_go,
            diagnostic_median_speed_potential=latency,real_time_deployment_certified=False,
            reason='Development X MAE .13035 and nontrivial sign .80 fail fixed thresholds; no scale/safety certification')},
        selected_next_direction='C-O offline approximation error diagnosis ONLY; no next policy training',
        title_unchanged=True,innovative_mechanism_preserved=True,independent_performance_certified=False,
        limitations=['Only four conditional offline noise completions and six development families',
            'Original stochastic pre-update training policy genealogy unavailable; known-cohort potential is not actual attribution',
            'P1 and P3 finite-drift continuation coincide in this sample',
            'Nonlinear objective increment cannot be substituted for additive Z/Y residual',
            'Supervised opportunity approximation is not itself reinforcement learning',
            'Negative probe EV does not prove no learner could predict the target'])
    sources={}
    for pth in (ROOT/'research/stage8c4e').glob('*.py'):sources[pth.relative_to(REPO).as_posix()]=sha(pth)
    for pth in [REPO/'rl_training/stage8c4e_probe.py',*sorted((ROOT/'docs').glob('STAGE8C4E*.md'))]:sources[pth.relative_to(REPO).as_posix()]=sha(pth)
    files={pth.relative_to(REPO).as_posix():sha(pth) for pth in OUT.rglob('*') if pth.is_file() and pth.name not in ('review.json','evidence_manifest.json')}
    write('evidence_manifest.json',dict(files=files,source_bindings=sources,protected_entry_sha=sha(OUT/'entry.json')))
    write('review.json',result)
    print('4E evidence complete:',result['evidence_complete'],'protected changes:',len(changed),
        'fresh tests:',tests['tests'],'G1-G7:',checks['G1_G7'],'G8=false; no policy training',flush=True)
    if not result['evidence_complete']:raise SystemExit(2)

if __name__=='__main__':main()
