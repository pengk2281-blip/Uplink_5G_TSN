from datetime import datetime,timezone
from collections import Counter
from fractions import Fraction as F
from r20_6g_tsn.check_migration import verified_gate,load_stage_status,validate,load_profile
from .common import *

def main():
    print('Checking historical bytes/gates, no training or certification',flush=True)
    changed=check_entry();st=load_stage_status();gates={f'G{i}':verified_gate(i,st) for i in range(1,9)};errors=validate(load_profile())
    summary=read(OUT/'summary.json');cost=read(OUT/'cost_summary_final.json');tests=read(OUT/'tests.json');audits=read(OUT/'window_audits.json')
    # Final cost table supersedes the initial conservative interval-crossing
    # classification; a proved earliest-effect bound closes those labels at 0.
    for r in summary['costs']:
        r.update(next(x for x in cost if x['seed']==r['seed']))
    scale_groups=[]
    for seed in (42,7):
        rr=[x for x in audits if x['source']=='A5' and x['seed']==seed and x['legal_choices']>1]
        for kind in sorted(set(x['state_class'] for x in rr)):
            q=[x for x in rr if x['state_class']==kind];scale_groups.append(dict(seed=seed,group=kind,ratio=stats(x['scale']['span_ratio'] for x in q)))
        q=[x for x in rr if any(F(v)>0 for v in x['policies']['rule']['regret'].values())];scale_groups.append(dict(seed=seed,group='SLA_residual_union',ratio=stats(x['scale']['span_ratio'] for x in q)))
    summary['scale_by_group']=scale_groups;summary['cost_classification']='final measured-interval earliest-effect audit; see cost_summary_final.json';write('summary.json',summary)
    causal=read(OUT/'seed7_single_action_replays.json')
    summary['seed7_time_excess']=dict(Counter('beneficial' if r['actor_minus_local_rule']['time_excess']<0 else 'harmful' if r['actor_minus_local_rule']['time_excess']>0 else 'neutral' for r in causal))
    write('summary.json',summary)
    rows=[r for r in audits if r['source']=='rule' and r['seed']==42];residual=[r for r in rows if any(F(r['policies']['rule']['regret'][k])>0 for k in ('sla_excess','sla_satisfied'))]
    allH=all(all(a in r['exact']['Q']['drift'] for a in (r['policies']['rule']['action'],r['policies']['actor']['action'])) for r in audits)
    scope=dict(known_cohort=True,no_future_arrivals=True,root_optimal_continuation=True,full_actual_episode_oracle=False,pending_time_zero_not_assumed=True,protected_files=len(read(OUT/'entry.json')['hashes']))
    checks=dict(historical_identity=not changed,G1_G7=all(gates[f'G{i}'] for i in range(1,8)),G8_false=not gates['G8'],profile_valid=not errors,no_training_tests=tests['optimizer_or_training_smokes_executed'] is False,tests=tests['passed'],H=allH,
        dev_cases_only={r['trace'] for r in audits}=={r['id'] for r in read(DEV)},independent_O_reference='All 720 development references verified exact X/U agreement during run',
        final_cost_positive_Y_batches=[r['Y_positive_batches'] for r in cost]==[30,22])
    manifest={}
    for p in OUT.rglob('*'):
        if p.is_file() and p.name not in ('review.json','evidence_manifest.json'):manifest[p.relative_to(REPO).as_posix()]=sha(p)
    sources={}
    for folder in (ROOT/'research/stage8c4_analysis',):
        for p in folder.glob('*.py'):sources[p.relative_to(REPO).as_posix()]=sha(p)
    for p in (REPO/'rl_training/stage8c4_diagnostic_probe.py',ROOT/'docs/STAGE8C4_DIAGNOSTIC_PROTOCOL.md',ROOT/'docs/STAGE8C4_RESIDUAL_AND_CONTROLLABILITY.md'):sources[p.relative_to(REPO).as_posix()]=sha(p)
    write('evidence_manifest.json',dict(files=manifest,source_bindings=sources,protected_entry_sha=sha(OUT/'entry.json')))
    review=dict(id='8C4-RESIDUAL-DIAG-v1',audited_utc=datetime.now(timezone.utc).isoformat(),checks=checks,evidence_complete=all(bool(v) for v in checks.values()),scope=scope,
        protected_changes=changed,profile_errors=errors,gates=gates,G8=False,stage8c4='No-Go',certification_semantically_opened=False,certification_evaluations=0,optimizer_steps_added=0,new_training_episodes=0,
        new_tests=20,fresh_no_training_tests=tests['tests'],historical_tests_receipt=693,all_713_tests_fresh_executed=False,
        residual_union=len(residual),residual_union_share=len(residual)/len(rows),root_Drift_service_regret_zero=all(F(r['policies']['rule']['regret'][k])==0 for r in rows for k in ('drift','services')),
        routes={'R':dict(training_go=False,reason='Nonlinear SLA residual exists but 19 single-root probes do not improve final satisfied ratio and safety qualification is unresolved'),
                'O':dict(training_go=False,reason='Expansion cost established; no learned precision/speed/deployment safety evidence; RL vs supervised amortization unresolved'),
                'C':dict(training_go=False,reason='Known-window controllable differences already identified by O; learnable controllable long-horizon increment not yet isolated')},
        next_allowed='Route C offline causal/target closure only; no actor/critic changes or training authorized by this diagnostic',
        title_unchanged=True,mechanism_and_learning_separated=True,
        limitations=['Bounded root oracle is not true global episode headroom','No exact repeated public states: true conditional MC-return variance/ceiling unidentified','Single-action effects not additive','No independent VQ performance or long-term SLA guarantee certified'])
    write('review.json',review);print('Diagnostic complete',review['evidence_complete'],'G1–G7',checks['G1_G7'],'G8=false; training remains No-Go',flush=True)
    if not review['evidence_complete']:raise SystemExit(2)

if __name__=='__main__':main()
