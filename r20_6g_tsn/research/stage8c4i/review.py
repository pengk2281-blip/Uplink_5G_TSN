from datetime import datetime,timezone
from .common import *
from ...check_migration import verified_gate,load_stage_status,validate,load_profile

def main():
    entry=read(OUT/'entry.json');changed=changes();status=load_stage_status()
    gates={f'G{i}':verified_gate(i,status) for i in range(1,9)}
    a=read(OUT/'analysis.json');h=read(OUT/'horizon_summary.json');t=read(OUT/'terminal_summary.json');tests=read(OUT/'tests.json')
    checks=dict(protected_history=not changed,G1_G7=all(gates[f'G{i}'] for i in range(1,8)),G8_false=not gates['G8'],
        profile_valid=not validate(load_profile()),tests=tests['passed'],
        protocol_unchanged=sha(ROOT/'docs/STAGE8C4I_PROTOCOL.md')==entry['protocol_sha'],
        V2_config_unchanged=sha(V2)==entry['V2_sha'],V2_trace_unchanged=sha(PRE/'development_V2_traces.json')==entry['V2_trace_sha'],
        causal_inner_and_outer_classifications=len(read(OUT/'feasibility.json')['rows'])==6,
        all_multi_horizon_states=h['states']==2773,
        four_O_and_H_preserved=all(v['H_and_four_O_exact'] for v in h['scenarios']),
        exact_B4_G4_reproduction=all(v['G4_events_identical'] and v['actions_identical'] and v['metrics_identical'] for v in h['scenarios']),
        all_action_two_tape_oracle=t['roots']==36 and t['suffix_runs']==224,
        terminal_public_information=all(v['terminal']['actor_visible_only'] for r in t['rows'] for v in r['branches']),
        no_predictor_before_oracle_gate=not a['all_action_oracle']['predictor_gate'] and not a['terminal_probe']['executed'],
        no_policy_updates=entry['policy_updates']==t['policy_updates']==a['policy_updates']==0,
        no_held_out_access=not entry['certification_semantic_access'] and not t['certification_access'] and not a['held_out_used'],
        ELR_sample_scope_explicit=a['ELW']['all_decision_ELR'] is None)
    result=dict(id='STAGE8C4I-FEASIBILITY-HORIZON-TERMINAL-v1',utc=datetime.now(timezone.utc).isoformat(),
        evidence_complete=all(checks.values()),checks=checks,gates=gates,G8=False,
        protected_files=len(entry['hashes']),protected_changes=changed,
        policy_reopening='No-Go',Stage8C5_allowed=False,terminal_predictor_trained=False,
        no_terminal_predictability_claim=True,policy_updates=0,formal_policy_checkpoints=0,
        new_policy_seeds=0,new_policy_episodes=0,certification_semantic_access=False,
        tests_fresh=tests['tests'],new_tests=tests['new_tests'],test_inventory=tests['total_inventory'],
        full_inventory_fresh_executed=False,reopening_checks=a['reopening'])
    docs=['STAGE8C4I_PROTOCOL.md','STAGE8C4I_RESULTS.md','STAGE8C4I_EXECUTION_INDEX.md']
    bindings={p.relative_to(REPO).as_posix():sha(p) for p in (ROOT/'research/stage8c4i').glob('*.py')}
    bindings.update({(ROOT/'docs'/d).relative_to(REPO).as_posix():sha(ROOT/'docs'/d) for d in docs})
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ('review.json','evidence_manifest.json')}
    write('evidence_manifest.json',dict(files=files,source_bindings=bindings,protected_entry_sha=sha(OUT/'entry.json')))
    write('review.json',result)
    print('4I evidence complete',result['evidence_complete'],'history changes',len(changed),
        'fresh tests',tests['tests'],'No-Go; G8=false',flush=True)
    if not result['evidence_complete']:raise SystemExit(2)

if __name__=='__main__':main()
