from datetime import datetime,timezone
from fractions import Fraction as F
from .common import *
from ...check_migration import verified_gate,load_stage_status,validate,load_profile

def main():
    e=read(OUT/'entry.json');bad=changes();a=read(OUT/'analysis.json');p=read(OUT/'paired_summary.json');r=read(OUT/'rule_summary.json');t=read(OUT/'tests.json')
    status=load_stage_status();gates={f'G{i}':verified_gate(i,status) for i in range(1,9)}
    configs=strict_configs();by={x['scenario']:x for x in r['rows'] if x['rule']=='B4'}
    frames={(x['scenario'],v['tick']) for x in r['rows'] if x['rule']=='B4' for v in x['frame'] if v['sampled']}
    roots={(x['scenario'],x['tick']) for x in p['rows']}
    original_ok=0
    for x in p['rows']:
        m=next(b['metrics'] for b in x['branches'] if b['tape']==0 and b['action']==x['original'])
        expected=read(PRE/'rules'/f"{x['scenario']}_B4_r0.json")['metrics']
        assert all(m[k]==expected[k] for k in m if k!='decisions');original_ok+=1
    checks=dict(history_unchanged=not bad,G1_G7=all(gates[f'G{i}'] for i in range(1,8)),G8_false=not gates['G8'],profile_valid=not validate(load_profile()),
        protocol_registered=sha(PROTOCOL)==e['protocol_sha'],derivation_registered=sha(ROOT/'docs/STAGE8C4K_SENSITIVITY_DERIVATION.md')==e['derivation_sha'],
        strict_FNT_only=len(configs)==7 and set(by)=={s['id'] for s in configs},
        no_I=sum(v['decisions'] for v in a['regional'].values())==17920,
        complete_structural_frame=r['multi']==2808,probability_sample_complete=frames==roots,
        root_count=p['roots']==r['roots']==len(roots),all_candidates_and_CRN=all({(b['tape'],b['action']) for b in x['branches']}=={(z,act) for z in range(3) for act in x['legal']} for x in p['rows']),
        prefix_causal=all(x['prefix_preserved'] and not x['actor_future_access'] and x['continuation']=='frozen B4' for x in p['rows']),
        original_business_exact=original_ok==len(roots),no_H_break=all(x['H_illegal_idle']==0 for x in r['rows']),
        no_online_final_exposure=all(v['contract_exposure'] is None for x in p['rows'] for v in x['features']),
        all_B6_seven_three_tapes=sum(x['rule']=='B6' for x in r['rows'])==21,
        no_false_DER_census=all(v['exact_population_DER'] is None for v in a['regional'].values()),
        startup_not_assumed=a['startup']['hypothesis_not_presupposed'],redteam_B6_retained=read(OUT/'geometry_counterexamples.json')['cases'][1]['rank']['B6']!=read(OUT/'geometry_counterexamples.json')['cases'][1]['optimum']['J_S'],
        fresh_nontraining_tests=t['passed'],no_V3=not a['V3_allowed'],no_RL_learning_region_overclaim=not a['Learning_Region_certified'],
        no_policy_training=e['policy_updates']==a['policy_updates']==p['policy_updates']==0,no_certification_semantic_access=not e['certification_access'] and not a['held_out_access'] and not p['certification_access'])
    receipt=dict(id='STAGE8C4K-EXPOSURE-GEOMETRY-v1',utc=datetime.now(timezone.utc).isoformat(),evidence_complete=all(checks.values()),checks=checks,
        gates=gates,G8=False,protected_files=len(e['hashes']),protected_changes=bad,roots=p['roots'],suffix_runs=p['suffix_runs'],
        ALW=a['ALW_count'],DAW=a['DAW_count'],same_OT_DAW=a['same_throughput_DAW'],Route_S_supported=a['Route_S_supported'],
        Route_R_admitted=False,V3_created=False,formal_policy_training=False,formal_policy_checkpoints=0,held_out_semantic_access=False,
        startup_lag=a['startup']['lag_count'],startup_tapes=a['startup']['session_tapes'],fresh_tests=t['tests'],new_tests=t['new_tests'],
        test_inventory=t['total_inventory'],full_inventory_fresh_executed=False,RL_admissibility=a['RL_admissibility'])
    docs=['STAGE8C4K_PROTOCOL.md','STAGE8C4K_SENSITIVITY_DERIVATION.md','STAGE8C4K_EXPOSURE_BOUND.md','FNT_DISTRIBUTIONAL_ACTIONABILITY.md',
        'SENSITIVITY_GUIDANCE_DIAGNOSTIC.md','VQ_STARTUP_LAG_REVIEW.md','CONSTRAINT_GEOMETRY_GAP.md','STAGE8C4K_RESULTS.md','STAGE8C4K_EXECUTION_INDEX.md']
    bindings={v.relative_to(REPO).as_posix():sha(v) for v in (ROOT/'research/stage8c4k').glob('*.py')}
    bindings.update({(ROOT/'docs'/v).relative_to(REPO).as_posix():sha(ROOT/'docs'/v) for v in docs})
    files={v.relative_to(REPO).as_posix():sha(v) for v in OUT.rglob('*') if v.is_file() and v.name not in ('review.json','evidence_manifest.json')}
    write('evidence_manifest.json',dict(files=files,source_bindings=bindings,entry_sha=sha(OUT/'entry.json')))
    write('review.json',receipt)
    print('4K evidence complete',receipt['evidence_complete'],'old changes',len(bad),'Gates',gates,'ALW/DAW',a['ALW_count'],a['DAW_count'],'tests',t['tests'],flush=True)
    if not receipt['evidence_complete']:
        print({k:v for k,v in checks.items() if not v});raise SystemExit(2)
if __name__=='__main__':main()
