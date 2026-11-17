from datetime import datetime,timezone
from .common import *
from ...check_migration import verified_gate,load_stage_status,validate,load_profile

def main():
    entry=read(OUT/'entry.json');changed=changes();status=load_stage_status()
    gates={f'G{i}':verified_gate(i,status) for i in range(1,9)}
    tests=read(OUT/'tests.json');identity=read(OUT/'online_identity.json');pairs=read(OUT/'paired_summary.json')
    probes=read(OUT/'probes.json');analysis=read(OUT/'analysis.json');rep=read(OUT/'replay_integrity.json')
    freeze=read(OUT/'optimized_O_freeze.json');rules=read(OUT/'rule_summary.json')
    trace=read(OUT/'development_V2_traces.json');long=analysis['long_diagnostics']
    numeric=lambda x:float(__import__('fractions').Fraction(x)) if isinstance(x,str) else float(x)
    predictor={}
    for model in ('ridge','kNN5'):
        predictor[model]={}
        for target in ('Z','Y','excess','availability'):
            r=next(r for r in probes['results']['pairwise'] if r['model']==model and r['target']==target)['pooled']
            predictor[model][target]=(r['EV'] is not None and r['EV']>=0 and r['sign_accuracy'] is not None and
                r['sign_accuracy']>=.7 and r['sign_accuracy']>=r['train_majority_accuracy']+.1)
    reopen=dict(resolution_accounting=True,actual_debt_evolution=True,
        computation_budget=max(r['collection_ns'] for r in rules if r['rule']=='B4')<=120e9 and
            sum(r['collection_ns'] for r in rules)<=3600e9,
        stable_headroom=numeric(long['stable_beneficial_fraction'])>=.2 and long['stable_beneficial_families']>=3,
        cross_trace_pairwise_predictability=any(all(rr.values()) for rr in predictor.values()),
        G1_G7=all(gates[f'G{i}'] for i in range(1,8)))
    gate=all(reopen.values())
    checks=dict(protected_history=not changed,G1_G7=reopen['G1_G7'],G8_false=not gates['G8'],
        profile_valid=not validate(load_profile()),tests=tests['passed'],
        preregistration_unchanged=sha(ROOT/'docs/STAGE8C4H_PROTOCOL.md')==entry['protocol_sha'],
        V2_config_unchanged=sha(V2)==entry['V2_config_sha'],
        V2_trace_unchanged=sha(OUT/'development_V2_traces.json')==read(OUT/'generation.json')['trace_sha'],
        frozen_O_bindings=all(sha(REPO/path)==h for path,h in freeze['bindings'].items()),
        official_O_reference_exact=identity['passed'] and identity['states']==36,
        old_public_projection_and_kernel_identical=all(r['event_trace_equal'] and r['VQ_equal'] and r['actions_equal'] for r in read(OUT/'projection_equivalence.json')),
        same_five_rule_environment=all(len({r['trace_hash'] for r in rules if r['scenario']==s['id']})==1 and
            len({r['outcome_hash'] for r in rules if r['scenario']==s['id']})==1 for s in trace),
        full_UL_horizon=all(r['metrics']['decisions']==2560 for r in rules),
        all_deadline_labels_flushed=all(sum(v['N'] for v in r['metrics']['flows'])==r['metrics']['generated'] for r in rules),
        original_suffix_reproduced=rep['original_suffix_reproduces_B4']==36,
        deterministic_full_V2_replay=read(OUT/'deterministic_replay.json')['passed'],
        two_CRN_tapes_complete=pairs['roots']==36 and pairs['suffix_runs']==144,
        whole_trace_probe_split=all(f['valid_trace'] not in f['train_traces'] for rr in probes['results'].values() for r in rr for f in r['folds']),
        no_policy_updates=pairs['policy_updates']==probes['policy_updates']==entry['policy_updates']==0,
        no_certification_access=not pairs['held_out_access'] and not entry['certification_semantic_access'])
    result=dict(id='STAGE8C4H-EXACT-O-V2-LONG-HEADROOM-v1',utc=datetime.now(timezone.utc).isoformat(),
        evidence_complete=all(checks.values()),checks=checks,gates=gates,G8=False,
        protected_files=len(entry['hashes']),protected_changes=changed,
        C_O1='closed mainline / negative result / future work',C_O2='formally frozen',
        V2_generated=True,V2_config_revised=False,
        policy_reopening='Go' if gate else 'No-Go',reopening_checks=reopen,predictor_gate=predictor,
        selected_RL_target='L4: no stable incremental target' if not gate else 'requires explicit next-stage protocol',
        Stage_8C5_allowed=gate,policy_training_this_turn=False,policy_updates=0,
        additional_policy_seeds=0,additional_policy_episodes=0,formal_policy_checkpoints=0,
        certification_semantic_access=False,tests_fresh=tests['tests'],new_tests=tests['new_tests'],
        test_inventory=tests['total_inventory'],full_inventory_fresh_executed=False,
        limitation=['36 roots/two tapes are finite continuation-specific diagnostic evidence, not long oracle or independent certification',
            'Long-minus-expectation residual includes radio noise and O H-EDF versus actual B4 short-continuation mismatch',
            'Nonlinear SLA metrics cannot be subtracted from packet/tick short O in different units',
            'Fixed aggregate-feature probes are not a predictability ceiling',
            'Four pressure families are jointly average-SLA infeasible even under perfect-radio relaxation',
            'No near-boundary flows at B4 terminal state; finer grid does not ensure threshold-objective headroom',
            'B4 is not shown to dominate B3 or satisfy fairness; stress B flows starve under the frozen rule',
            'Y-positive windows and old cost batches use different denominators',
            'O time share applies to explicitly timed baseline collection; CRN O component is unmeasured',
            'C-O2 is experiment-compute support, not main novelty or real RAN deployment proof'])
    docs=['STAGE8C4H_PROTOCOL.md','OPTIMIZED_EXACT_O_FROZEN_CONTRACT.md','STAGE8C4H_RESULTS.md','STAGE8C4H_EXECUTION_INDEX.md']
    bindings={p.relative_to(REPO).as_posix():sha(p) for p in (ROOT/'research/stage8c4h').glob('*.py')}
    for path in [*(ROOT/'docs'/x for x in docs),ROOT/'structured_rl/optimized_opportunity.py',REPO/'rl_training/stage8c4h_probes.py']:
        bindings[path.relative_to(REPO).as_posix()]=sha(path)
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ('review.json','evidence_manifest.json')}
    write('evidence_manifest.json',dict(files=files,source_bindings=bindings,protected_entry_sha=sha(OUT/'entry.json')))
    write('review.json',result)
    print('4H complete',result['evidence_complete'],'C-O2 frozen; policy',result['policy_reopening'],
        'G8=false; protected changes',len(changed),'fresh tests',tests['tests'],flush=True)
    if not result['evidence_complete']:raise SystemExit(2)

if __name__=='__main__':main()
