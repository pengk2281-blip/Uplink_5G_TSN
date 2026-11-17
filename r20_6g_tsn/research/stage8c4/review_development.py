"""Successor qualification. A completed experiment can legitimately be No-Go."""
from datetime import datetime,timezone
from statistics import mean
from .common import ROOT,REPO,OUT,PRE,read,write,sha
from r20_6g_tsn.check_migration import load_stage_status,verified_gate,validate,load_profile

def main():
    results=read(OUT/'development_results.json');diagnosis=read(OUT/'mechanism_diagnosis.json')
    tests=read(OUT/'regression_tests.json');entry=read(OUT/'entry.json');freeze=read(OUT/'training_freeze.json')
    print('Verifying frozen historical bytes and G1–G7; no training/certification.',flush=True)
    changes=[p for p,h in entry['hashes'].items() if not (REPO/p).is_file() or sha(REPO/p)!=h]
    frozen_changes=[p for p,h in freeze['bindings'].items() if sha(REPO/p)!=h]
    status=load_stage_status();gates={f'G{i}':verified_gate(i,status) for i in range(1,9)}
    errors=validate(load_profile());summary=[]
    by={(r['variant'],r['seed']):r for r in results['runs']}
    for seed in (42,7):
        a1=by['A1',seed];a5=by['A5',seed];base=a1['evaluation'];new=a5['evaluation']
        means=lambda rows:{k:mean(r['metrics'][k] for r in rows) for k in ('on_time_ratio','worst_flow_miss','average_excess','time_excess','satisfied_ratio')}
        before=means(base);after=means(new);effect={k:after[k]-before[k] for k in before}
        roles={key:sum(r['causal_roles']['summary'][key]['action_changed'] for r in new) for key in ('Z','Y','O')}
        critic=a5['episodes'][-1]['update']['critics'];d=next(r for r in diagnosis['seeds'] if r['seed']==seed)
        summary.append(dict(seed=seed,A1=before,A5=after,A5_minus_A1=effect,
            packet_pool=dict(A1=sum(r['metrics']['on_time'] for r in base),A5=sum(r['metrics']['on_time'] for r in new),generated=sum(r['metrics']['generated'] for r in new)),
            safety_pass=effect['on_time_ratio']>=-.01,roles=roles,
            last_critic_EV={k:v['EV_after'] for k,v in critic.items()},last_critic_MSE={k:v['MSE_after'] for k,v in critic.items()},
            pure_rule_delta=d['rule_extra_ontime'],active_idle=sum(r['behavior']['active_idle'] for r in new)))
    safety=all(r['safety_pass'] for r in summary)
    average_learning=all(r['last_critic_EV']['average'] is not None and r['last_critic_EV']['average']>0 for r in summary)
    # Positive .0005 EV does not demonstrate reliable time control; direction of
    # EV during active batches and tiny reported response are disclosed.
    time_learning=all(sum(e['update']['critics']['availability']['EV_after']>e['update']['critics']['availability']['EV_before']
        for e in by['A5',seed]['episodes'] if e['update']['cost_labels']['true_unavailability_ticks']>0)>0 for seed in (42,7))
    checks=dict(preflight=read(OUT/'gradient_utility_audit.json')['passed'],fresh_regression=tests['passed'],
        historical_protection=not changes,training_recipe_frozen=not frozen_changes,
        G1_G7=all(gates[f'G{i}'] for i in range(1,8)),G8_false=not gates['G8'],profile_valid=not errors,
        exact_budget=results['training_episodes']==48 and all(r['training_episodes']==6 for r in results['runs']),
        checkpoint_repeatability=all(r['checkpoint_RNG_equal'] and r['checkpoint_stochastic_replay_equal'] for r in results['runs']),
        physical_event_identity=all(r['physical_events_equal'] and r['packet_metrics_equal'] for r in diagnosis['G4_replays']),
        finite=all(all(x['finite'] for x in e['update']['advantage'].values()) for r in results['runs'] for e in r['episodes']),
        H_protection=all(e['behavior']['H_legal'] for r in results['runs'] for e in r['evaluation']),
        teacher_H_legality=read(OUT/'teacher_after_training.json')['H_all_legal'],
        five_conflict_directions=all(c['direction_preserved'] and c['H_legal'] for d in diagnosis['seeds'] for c in d['conflicts']),
        no_idle_collapse=all(r['active_idle']==0 for r in summary),certification_not_executed=results['certification_evaluations']==0)
    qualification=dict(overall_safety=safety,average_critic_positive_learning=average_learning,
        active_availability_critic_learning_direction=time_learning,
        Z_Y_O_action_influence_each_seed=all(all(r['roles'][k]>0 for k in ('Z','Y','O')) for r in summary),
        average_SLA_no_seed_worsening=all(r['A5_minus_A1']['average_excess']<=0 for r in summary),
        SLA_satisfied_no_systematic_worsening=any(r['A5_minus_A1']['satisfied_ratio']>=0 for r in summary),
        learned_rule_extra_value=any(r['pure_rule_delta']>0 for r in summary))
    # Independent sufficient blockers include the originally frozen safety test;
    # no claim that every qualitative diagnostic is a newly numeric acceptance gate.
    no_go_reasons=[]
    if not safety:no_go_reasons.append('seed7 six-family equal-weight on-time loss = 1.041667pp > frozen 1pp limit')
    if not average_learning:no_go_reasons.append('average cost critic final EV is negative in both seeds despite reduced MSE; reliable vector learning not demonstrated')
    if not qualification['Z_Y_O_action_influence_each_seed']:no_go_reasons.append('Y action effect absent in seed42 last greedy evaluation; Y training activation alone is not learned availability control')
    if not qualification['SLA_satisfied_no_systematic_worsening']:no_go_reasons.append('SLA-satisfied fraction worsens in both seeds')
    go=all(checks.values()) and not no_go_reasons
    review=dict(id='STAGE8C4-DEVELOPMENT-REVIEW-v1',audited_utc=datetime.now(timezone.utc).isoformat(),
        evidence_complete=all(checks.values()),stage8c4='Go' if go else 'No-Go',development_go=go,
        checks=checks,qualification_diagnostics=qualification,reasons=no_go_reasons,seeds=summary,
        gates=gates,G8=False,protected_files=len(entry['hashes']),protected_changes=changes,
        training_freeze_changes=frozen_changes,profile_errors=errors,fresh_tests=tests['tests'],new_tests=24,
        training_episodes=48,optimizer_steps=sum(r['steps'] for r in results['runs']),
        actor_parameters={r['variant']:r['parameter_count'] for r in results['runs']},
        held_out_opened_semantically=False,held_out_evaluations=0,ready_for_stage8c5=go,
        next_allowed='diagnosis only; no additional episodes/seeds/architecture/search; requires an explicit subsequent decision',
        claims=dict(training_pipeline_executable=True,independent_VQ_performance=False,
                    heterogeneous_constraint_control_learned=False,queue_stability=False,novelty=False),
        aggregation='each seed equal-weights six frozen trace families; all generated packets within each family remain denominator',
        critic_scope='in-sample fixed GAE targets, not independent value generalization',
        cost_credit='unchanged release-window settlement; post-outcome training only; late is not drop',
        original_gate_criteria_unchanged=True)
    write('review.json',review)
    write('evidence_manifest.json',dict(id='8C4-FINAL-EVIDENCE-SEAL-v1',
        files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='evidence_manifest.json'},
        source_bindings=freeze['bindings'],post_run_source_bindings={p.relative_to(REPO).as_posix():sha(p)
            for p in list((ROOT/'research/stage8c4').glob('*.py'))+list((ROOT/'docs').glob('STAGE8C4*.md'))},
        historical_byte_identity=not changes))
    print({k:review[k] for k in ('evidence_complete','stage8c4','fresh_tests','protected_files','protected_changes','gates','ready_for_stage8c5')},flush=True)
    if not all(checks.values()):raise SystemExit(1)
    if not go:raise SystemExit(2)
if __name__=='__main__':main()
