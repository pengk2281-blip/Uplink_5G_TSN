"""Protection, matched counterfactual matrix and final scientific decision audit."""
from datetime import datetime,timezone
from fractions import Fraction as F
import re
from .common import *
from .analyze import numbers,KEYS
from .grid import probability
from ...check_migration import verified_gate,load_stage_status,validate,load_profile

DOCS=('STAGE8C4M_PROTOCOL.md','STAGE8C4M_INFORMATION_AND_SOURCE_REVIEW.md',
      'STAGE8C4M_HISTORY_PROBE_PROTOCOL.md','STAGE8C4M_RESULTS.md',
      'STAGE8C4M_ADAPTATION_GAP_REVIEW.md','STAGE8C4M_HISTORY_RECOVERY_REVIEW.md',
      'STAGE8C4M_RL_ADMISSIBILITY_REVIEW.md','STAGE8C4M_EXECUTION_INDEX.md')

def main():
    e=read(OUT/'entry.json');s=read(OUT/'grid.json');a=numbers(read(OUT/'analysis.json'))
    t=read(OUT/'tests.json');co=read(OUT/'conclusions.json');h=read(OUT/'history_probe.json')
    z=read(OUT/'structure_audit.json')['totals'];summary=read(OUT/'run_summary.json')
    print('Auditing original protections and G1..G7...',flush=True)
    bad=changes();status=load_stage_status();gates={f'G{i}':verified_gate(i,status) for i in range(1,9)}
    core={p:sha(REPO/p)==v for p,v in e['preregistered_sources'].items()}
    flags=dict(oracle_current_only=True,fixed_nominal=True,estimators_use_released_summary=True,
        actual_TX_probability_locked=True,uniform_outcome_consistent=True,decode_once=True,
        full_FLUSH=True,same_uniform_and_arrivals=True,no_H_violation=True,
        stationary_and_traffic_oracle_identity=True,all_adaptive_endpoints_equal=True,
        no_policy_updates=True)
    nlock=0;keys=set()
    for config in s:
        refs={}
        for tape in e['CRN']:
            for kind in e['controllers']:
                r=numbers(read(OUT/f"runs/{config['id']}_{kind}_{tape}.json"))
                keys.add((config['id'],tape,kind));refs[tape,kind]=r
                flags['full_FLUSH'] &= r['metrics']['accounting_tick']>=config['horizon_ticks']
                flags['full_FLUSH'] &= sum(f['N'] for f in r['metrics']['flows'])==r['metrics']['generated']
                flags['full_FLUSH'] &= r['metrics']['final_release_tick']>=r['metrics']['accounting_tick']
                flags['no_policy_updates'] &= r['policy_updates']==0 and not r['certification_access']
                identities={(q['packet'],q['attempt']) for q in r['locked']}
                flags['decode_once'] &= len(identities)==len(r['locked'])==r['metrics']['attempts']
                nlock+=len(r['locked'])
                for q in r['locked']:
                    flags['actual_TX_probability_locked'] &= q['p']==probability(config['regimes'],q['tick'])
                    flags['uniform_outcome_consistent'] &= q['success']==(q['uniform']*q['p'].denominator>=q['p'].numerator*2**64)
                for q in r['audit']:
                    flags['no_H_violation'] &= q['mask'][q['actions'].index(q['action'])]
                    if kind=='C1': flags['oracle_current_only'] &= q['p_hat']==q['p_true']
                    if kind in ('C0','H'): flags['fixed_nominal'] &= q['p_hat']==F(1,10)
                    if kind=='C2W': flags['estimators_use_released_summary'] &= q['p_hat']==q['p_window']
                    if kind=='C2E': flags['estimators_use_released_summary'] &= q['p_hat']==q['p_ewma']
            ref=refs[tape,'C0']
            for kind in ('C1','C2W','C2E','H'):
                r=refs[tape,kind]
                flags['same_uniform_and_arrivals'] &= r['trace_sha']==ref['trace_sha'] and r['uniform_sha']==ref['uniform_sha']
                if kind!='H':
                    flags['all_adaptive_endpoints_equal'] &= r['metrics']==ref['metrics']
                    flags['all_adaptive_endpoints_equal'] &= all(x['action']==y['action'] for x,y in zip(r['audit'],ref['audit']))
    artifacts=[p for p in OUT.rglob('*') if p.is_file()]
    checks=dict(flags,history_unchanged=not bad,G1_G7=all(gates[f'G{i}'] for i in range(1,8)),
        G8_false=not gates['G8'],profile_valid=not validate(load_profile()),
        frozen_protocol=sha(PROTOCOL)==e['protocol_sha'],frozen_grid=sha(OUT/'grid.json')==e['grid_sha'],
        frozen_executor_grid_run=all(core.values()),
        full_matrix=keys=={(q['id'],t,k) for q in s for t in e['CRN'] for k in e['controllers']} and len(keys)==225,
        paired_variability_actually_tested=z['p_diff']>0 and z['g_values_changed']>0,
        no_sorting_flip_observed=z['rank_sign_changes']==z['mask_changes']==z['actual_actions_changed']==0,
        all_signed_gaps_zero=all(d is None or d==0 for c in a['comparisons'] if c['old']!='H' for vv in c['deltas'].values() for d in vv),
        NoGo_consistent=not a['stable_AG_configs'] and not a['ALR'] and co['Stage8C4M']=='No-Go' and co['RL_role']=='E4',
        no_global_oracle_overclaim=not a['oracle_is_global_upper_bound'] and co['global_oracle_AH'] is None,
        no_coefficient_target_search=not a['coefficient_probe_started'] and not a['adaptive_target_probe_started'],
        history_probe_split_disjoint=all(q['trace_disjoint'] for q in h['rows']),
        history_probe_posthoc_flag=h['posthoc_diagnostic'] and not h['adaptive_action_target_probe'],
        history_probe_no_clock_ID=not h['absolute_clock_input'] and not h['regime_ID_input'],
        no_policy_checkpoint=not any(p.suffix in ('.pt','.pth','.ckpt','.onnx') for p in artifacts) and h['policy_checkpoints']==0,
        all_docs=all((ROOT/'docs'/p).exists() for p in DOCS),
        all_29_answers=[int(x) for x in re.findall(r'^### (\d+)\.',(ROOT/'docs/STAGE8C4M_RESULTS.md').read_text(encoding='utf-8'),re.M)]==list(range(1,30)),
        nontraining_tests=t['passed'] and t['errors']==t['failures']==0 and t['new_tests']==30 and t['tests']==446,
        no_inventory_fresh_overclaim=not t['full_inventory_fresh_executed'],
        no_V3_or_training=not co['V3_created'] and not co['Stage8C5_allowed'] and co['policy_updates']==0 and h['policy_updates']==0 and t['policy_optimizer_steps']==0,
        no_certification_semantics=not e['certification_access'] and not a['held_out_access'] and not h['held_out_access'] and not co['held_out_access'])
    receipt=dict(id='STAGE8C4M-ADAPTATION-ADMISSION-v1',utc=datetime.now(timezone.utc).isoformat(),
        evidence_complete=all(checks.values()),checks=checks,gates=gates,G8=False,
        protected_files=len(e['hashes']),protected_changes=bad,core_preregistration_integrity=core,
        full_replays=225,actual_TX_locks=nlock,decisions=576000,matched_C0_C1_decisions=z['decisions'],
        AG=0,RAG=0,reference_AH=0,global_oracle_AH=None,ALR=0,Stage8C4M='No-Go',RL_role='E4',
        V3_created=False,formal_policy_training=False,formal_policy_checkpoints=0,held_out_semantic_access=False,
        new_tests=t['new_tests'],fresh_nontraining_tests=t['tests'],test_inventory=t['total_inventory'],full_inventory_fresh_executed=False)
    bindings={p.relative_to(REPO).as_posix():sha(p) for p in Path(__file__).parent.glob('*.py')}
    bindings.update({(ROOT/'docs'/p).relative_to(REPO).as_posix():sha(ROOT/'docs'/p) for p in DOCS})
    pp=REPO/'rl_training/stage8c4m_history_probe.py';bindings[pp.relative_to(REPO).as_posix()]=sha(pp)
    files={p.relative_to(REPO).as_posix():sha(p) for p in artifacts if p.name not in ('review.json','evidence_manifest.json')}
    write('evidence_manifest.json',dict(files=files,source_bindings=bindings,entry_sha=sha(OUT/'entry.json')))
    write('review.json',receipt)
    print('4M evidence_complete',receipt['evidence_complete'],'gates',gates,'protected',len(e['hashes']),'changes',len(bad),flush=True)
    if not receipt['evidence_complete']:
        print({k:v for k,v in checks.items() if not v});raise SystemExit(2)

from pathlib import Path
if __name__=='__main__':main()
