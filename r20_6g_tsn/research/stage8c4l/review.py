"""Final evidence audit; scientific No-Go is distinct from audit completeness."""
from datetime import datetime,timezone
import re
from .common import *
from .runtime import sampled
from ...check_migration import verified_gate,load_stage_status,validate,load_profile

DOCS=('STAGE8C4L_PROTOCOL.md','STAGE8C4L_CC_DERIVATION.md',
    'STAGE8C4L_CONTRACT_SEMANTICS.md','STAGE8C4L_CONSTRAINT_GEOMETRY_MATRIX.md',
    'STAGE8C4L_NEAREST_WORK_REVIEW.md','STAGE8C4L_CC_RULE_DIAGNOSTIC.md',
    'STAGE8C4L_CC_RESIDUAL_REVIEW.md','STAGE8C4L_RESULTS.md','STAGE8C4L_EXECUTION_INDEX.md')

def main():
    e=read(OUT/'entry.json');a=read(OUT/'analysis.json');p=read(OUT/'paired_summary.json')
    r=read(OUT/'rule_summary.json');t=read(OUT/'tests.json');co=read(OUT/'conclusions.json')
    probe=read(OUT/'predictability.json');joint=read(OUT/'joint_recoverability.json')
    bad=changes();status=load_stage_status()
    gates={f'G{i}':verified_gate(i,status) for i in range(1,9)}
    by={(x['scenario'],x['rule'],x['tape']):x for x in r['rows']}
    frames={(x['scenario'],v['tick']) for x in r['rows'] if x['rule']=='P2' and x['tape']==0 for v in x['frame'] if sampled(x['scenario'],v['tick'])}
    roots={(x['scenario'],x['tick']) for x in p['rows']}
    original_ok=0
    for x in p['rows']:
        mm=next(b['metrics'] for b in x['branches'] if b['tape']==0 and b['action']==x['original'])
        ref=by[x['scenario'],'P2',0]['metrics']
        assert all(mm[k]==ref[k] for k in mm if k!='decisions')
        original_ok+=1
    fair=True
    for x in r['rows']:
        for old in ('B1','B4','B5'):
            ref=read(J/'rules'/f"{x['scenario']}_{old}_r{x['tape']}.json")
            fair &= x['trace_hash']==ref['trace_hash'] and x['outcome_hash']==ref['outcome_hash']
    g=read(OUT/'geometry_counterexamples.json');j=read(OUT/'joint_counterexample.json')
    code_dir=ROOT/'research/stage8c4l'
    artifacts=[q for q in OUT.rglob('*') if q.is_file()]
    all_features=[v for x in p['rows'] for v in x['features']]
    checks=dict(history_unchanged=not bad,G1_G7=all(gates[f'G{i}'] for i in range(1,8)),
        G8_false=not gates['G8'],profile_valid=not validate(load_profile()),
        protocol_hash_frozen=sha(PROTOCOL)==e['protocol_sha'],derivation_hash_frozen=sha(DERIVATION)==e['derivation_sha'],
        seven_registered_FNT={x['scenario'] for x in r['rows']}==set(e['config_ids']) and len(e['config_ids'])==7,
        new_rule_matrix=set(by)=={(sid,k,z) for sid in e['config_ids'] for k in ('P1','P2') for z in (0,1,2)},
        same_traffic_and_TB_hashes=fair,
        H_idle_valid=all(x['H_illegal_idle']==0 for x in r['rows']),
        full_frame=all(len(x['frame'])==x['multi'] for x in r['rows'] if x['rule']=='P2' and x['tape']==0),
        broad_hash_frame_complete=frames==roots,
        no_old_B4_roots=all(x['root_policy']==x['continuation']=='P2' for x in p['rows']),
        root_count=p['roots']==r['roots']==len(roots),
        all_actions_three_CRN=all({(b['tape'],b['action']) for b in x['branches']}=={(z,act) for z in range(3) for act in x['legal']} for x in p['rows']),
        suffix_count=p['suffix_runs']==sum(len(x['branches']) for x in p['rows']),
        causal_prefix=all(x['prefix_preserved'] and not x['actor_future_access'] for x in p['rows']),
        original_endpoint_recovered=original_ok==len(roots),
        final_exposure_not_online=all(v['contract_exposure'] is None for v in all_features) and all(x['CC']['final_contract_exposure'] is None and x['CC']['final_session_recoverability'] is None for x in p['rows']),
        no_population_census_overclaim=all(v['exact_population_ELR'] is None and v['exact_population_DER'] is None for v in a['regional'].values()),
        geometry_redteam_kept=g['cases']['B_same_margin_different_exposure']['rank']['P2']!=g['cases']['B_same_margin_different_exposure']['optimum']['J_M'],
        Jensen_redteam_kept=g['Jensen_counterexample']['mean_positive']!=g['Jensen_counterexample']['expected_positive'],
        strict_O_preference_excludes_H_and_ties=j['strict_H_unchanged'] and j['strict_unique_top_changed'] and not j['future_truth_input'] and not j['DP_Q_input'],
        joint_common_mixture=joint['LP_offline_only'] and not joint['independent_maxima_counterexample']['joint_check'],
        no_weak_probe_certification=all(not v['passed'] or v['eligible'] for m in probe['metrics'].values() for models in m.values() for v in models.values()),
        scientific_NoGo_matches_pre_registration=not a['rule_analysis']['numeric_Go'] and co['Route_S']==co['Route_R']=='No-Go' and not all(co['admission'].values()),
        full_39_answers=[int(v) for v in re.findall(r'^### (\d+)\.',(ROOT/'docs/STAGE8C4L_RESULTS.md').read_text(encoding='utf-8'),re.M)]==list(range(1,40)),
        all_reports_present=all((ROOT/'docs'/n).exists() for n in DOCS),
        fresh_nontraining_tests=t['passed'] and t['failures']==t['errors']==0 and t['new_tests']==41,
        no_full_inventory_fresh_overclaim=not t['full_inventory_fresh_executed'],
        no_V3=not co['V3_allowed'] and not a['V3_allowed'],
        no_policy_training=all(x['policy_updates']==0 for x in r['rows']) and e['policy_updates']==p['policy_updates']==probe['policy_updates']==t['policy_optimizer_steps']==0,
        no_policy_checkpoints=probe['checkpoints']==0 and not any(q.suffix in ('.pt','.pth','.ckpt','.onnx') for q in artifacts),
        no_certification_semantic_access=not e['certification_access'] and not p['certification_access'] and not co['held_out_semantic_access'] and not probe['held_out_access'])
    receipt=dict(id='STAGE8C4L-CC-GEOMETRY-RESIDUAL-v1',utc=datetime.now(timezone.utc).isoformat(),
        evidence_complete=all(checks.values()),checks=checks,gates=gates,G8=False,
        protected_files=len(e['hashes']),protected_changes=bad,full_replays=len(r['rows']),
        natural_decisions=sum(v['decisions'] for v in a['regional'].values()),multi_windows=r['multi'],
        roots=p['roots'],suffix_runs=p['suffix_runs'],ALW_CC=a['ALW_count'],DAW_CC=a['DAW_count'],
        Route_S=co['Route_S'],Route_R=co['Route_R'],Outcome=co['Outcome'],RL_target=co['RL_target'],
        RL_admissibility=co['admission'],V3_created=False,formal_policy_training=False,
        formal_policy_checkpoints=0,held_out_semantic_access=False,
        new_tests=t['new_tests'],fresh_nontraining_tests=t['tests'],test_inventory=t['total_inventory'],full_inventory_fresh_executed=False)
    bindings={q.relative_to(REPO).as_posix():sha(q) for q in code_dir.glob('*.py')}
    bindings.update({(ROOT/'docs'/n).relative_to(REPO).as_posix():sha(ROOT/'docs'/n) for n in DOCS})
    pp=REPO/'rl_training/stage8c4l_probe.py';bindings[pp.relative_to(REPO).as_posix()]=sha(pp)
    files={q.relative_to(REPO).as_posix():sha(q) for q in artifacts if q.name not in ('review.json','evidence_manifest.json')}
    write('evidence_manifest.json',dict(files=files,source_bindings=bindings,entry_sha=sha(OUT/'entry.json')))
    write('review.json',receipt)
    print('4L evidence_complete',receipt['evidence_complete'],'changes',len(bad),'gates',gates,
        'S/R',co['Route_S'],co['Route_R'],'ALW/DAW',a['ALW_count'],a['DAW_count'],flush=True)
    if not receipt['evidence_complete']:
        print({k:v for k,v in checks.items() if not v});raise SystemExit(2)

if __name__=='__main__':main()
