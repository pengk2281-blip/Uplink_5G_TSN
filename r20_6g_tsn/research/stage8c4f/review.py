from datetime import datetime,timezone
from r20_6g_tsn.check_migration import verified_gate,load_stage_status,validate,load_profile
from .common import *

def ranking_gate(m):
    def meets(x,level):return x is not None and x>=level
    return dict(nontrivial=meets(m['strata']['nontrivial']['top1'],.9),
        opportunity_sensitive=meets(m['strata']['opportunity_sensitive']['top1'],.9),
        pairwise=meets(m['pairwise_sign_accuracy'],.9),
        high_regret_error=m['strata']['high_regret']['selected_high_regret_error'] is not None and m['strata']['high_regret']['selected_high_regret_error']<=.01)

def main():
    changed=changes();entry=read(OUT/'entry.json');status=load_stage_status()
    gates={f'G{i}':verified_gate(i,status) for i in range(1,9)};errors=validate(load_profile())
    comp=read(OUT/'comparison.json');best=next(r for r in comp['results'] if r['target']=='O1' and r['model']==comp['selected_architecture'])
    timing=read(OUT/'label_free_timing.json');mech=read(OUT/'mechanism.json');ext=read(OUT/'externality_audit.json');tests=read(OUT/'tests.json')
    v2=read(OUT/'prospective_v2_final_freeze.json');engineering=read(OUT/'engineering_addendum.json')
    gate={k:ranking_gate(v) for k,v in best['corpora'].items()}
    gate.update(core_raw=mech['core_raw_optimal']==mech['named_case_count'],
        core_hybrid=mech['core_hybrid_optimal']==mech['named_case_count'],
        externality=ext['externality_fidelity_passed'],
        hybrid_efficiency=timing['mean_hybrid_reduction']>=.2,
        H_legal=mech['H_legal_100'],causal_input=timing['approximate_forward_requires_no_teacher_labels'],
        VQ_O_separation=mech['O_debt_invariant'])
    CO=all(all(v.values()) if isinstance(v,dict) else v for v in gate.values())
    checks=dict(history=not changed,G1_G7=all(gates[f'G{i}'] for i in range(1,8)),G8_false=not gates['G8'],
        profile_valid=not errors,tests=tests['passed'],
        preregistration_unchanged=sha(ROOT/'docs/STAGE8C4F_PROTOCOL.md')==entry['protocol_sha'],
        dataset_unchanged_since_fit=sha(OUT/'dataset.json')==read(OUT/'supervised_entry.json')['dataset_sha'],
        diagnostic_weights_unchanged_since_final_fit=sha(OUT/'supervised_O1_diagnostic.pt')==mech['diagnostic_sha']==engineering['diagnostic_weights_sha_unchanged'],
        prospective_contract_frozen=sha(REPO/v2['path'])==v2['sha256'],
        calibration_uses_no_validation_labels=all(f['geometry_overlap']==0 and not(set(f['fit_groups'])&set(f['validation_groups'])) for r in comp['results'] for f in r['fits']),
        forward_save_load=mech['checkpoint_save_load_equal'])
    result=dict(id='STAGE8C4F-SUPERVISED-O-RESOLUTION-v1',utc=datetime.now(timezone.utc).isoformat(),
        evidence_complete=all(checks.values()),checks=checks,protected_changes=changed,protected_files=len(entry['hashes']),
        gates=gates,G8=False,C_O='Go' if CO else 'No-Go',C_O_gate=gate,
        official_policy_training_allowed=False,certification_semantic_access=False,
        policy_optimizer_steps=0,additional_policy_seeds=0,additional_policy_episodes=0,
        completed_grouped_supervised_fits=comp['fits'],final_supervised_fit=1,nonlinear_refits=0,
        supervised_updates_per_nonlinear_fit=240,diagnostic_weights_not_policy_checkpoint=True,
        primary_target='O1 retains physical/debt separation; no target/model jointly qualified',selected_diagnostic_model='O1/'+comp['selected_architecture'],
        tests_fresh=tests['tests'],new_tests=tests['new_tests'],inventory=tests['total_inventory'],full_inventory_fresh_executed=False,
        next_direction='C-O causal structural/corner preservation and usable error-bound diagnosis only; no new policy training',
        prospective_V2=dict(config_frozen=True,generated=False,trained=False,horizon_ms=1280,steady_A_packets=640,steady_B_packets=320,transient_B_packets=128,
            independent_certification_review_required_for_any_certification_change=True),
        limitations=['Six developer families; 21 nonzero-G development conflict states, no Debt+H/exact-G ranking separation in those dev states',
            'Teacher geometry grouped CV is not independent held-out certification',
            'Fallback selects exact O in every multi-action validation state; a 100% hybrid ranking is not an approximation success',
            'Empirical error envelope is not a universal deterministic/conformal bound',
            'Cross-flow numerical response is not fidelity; both nonzero counterfactual coordinates have reversed predicted signs',
            'Coordinate MAE conventions differ from 4E; direct aggregate MAE ratios are not comparable',
            'CPU latency is a diagnostic estimate, not RAN real-time deployment certification',
            'Longer prospective horizon improves grid resolution, not SLA feasibility or automatic statistical power',
            'Supervised opportunity approximation is not itself reinforcement learning'])
    sources={}
    for p in (ROOT/'research/stage8c4f').glob('*.py'):sources[p.relative_to(REPO).as_posix()]=sha(p)
    for p in [REPO/'rl_training/stage8c4f_approximator.py',*sorted((ROOT/'docs').glob('STAGE8C4F*.md')),*sorted((ROOT/'configs').glob('STAGE8C4F*.json'))]:sources[p.relative_to(REPO).as_posix()]=sha(p)
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ('review.json','evidence_manifest.json')}
    write('evidence_manifest.json',dict(files=files,source_bindings=sources,protected_entry_sha=sha(OUT/'entry.json')))
    write('review.json',result)
    print('4F complete:',result['evidence_complete'],'C-O:',result['C_O'],'G1-G7:',checks['G1_G7'],'G8=false; protected changes:',len(changed),'fresh tests:',tests['tests'],flush=True)
    if not result['evidence_complete']:raise SystemExit(2)

if __name__=='__main__':main()
