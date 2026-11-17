"""Independent aggregation from immutable records; no training or simulation."""
from pathlib import Path
from fractions import Fraction as F
from hashlib import sha256
from ..g8_rl_real_interface_v1.common import BASE,ROOT,read,write,sha

OUT=BASE/'artifacts/g8_rl_greedy_attribution_v1_checked'
SOURCE=BASE/'artifacts/g8_rl_exploratory_learning_v2'
REPORT=BASE/'docs/G8_RL_GREEDY_ATTRIBUTION_FINDINGS_20261015.md'


def main():
    parent=OUT/'analysis_manifest.json';bindings=dict(read(parent)['bindings'])
    for n,h in bindings.items():assert sha(ROOT/n)==h
    models=read(OUT/'models.json');batches=read(OUT/'batches.json');summary=read(OUT/'summary.json')
    records=read(SOURCE/'records.json');baseline=read(BASE/'artifacts/g8_rl_exploratory_learning_v1/training_baselines.json')
    positive=negative=zero=0;time_label_count=0
    for m in read(SOURCE/'model_results.json'):
        arm,seed=m['arm'],m['seed']
        rr={r['metadata']['episode']:r for r in records if r['metadata']['kind']=='training'
            and r['metadata']['arm']==arm and r['metadata']['seed']==seed}
        for e,r in rr.items():
            delta=100*(F(r['values']['time_excess'])-F(baseline[str((e-1)%32)]['time_excess']))
            positive+=delta<0;negative+=delta>0;zero+=delta==0
        for log in m['logs']:
            if log['coefficients'][0]:
                for e in range(log['ending_episode']-7,log['ending_episode']+1):
                    delta=100*(F(rr[e]['values']['time_excess'])-F(baseline[str((e-1)%32)]['time_excess']))
                    time_label_count+=delta!=0
    assert (positive,negative,zero)==(0,10,374) and time_label_count==0
    scores=[]
    for m in models:
        rows=read(OUT/f"fixed_state_scores_{m['arm']}_{m['seed']}.json");assert len(rows)==85
        scores.extend(rows)
        assert all(r['raw_margin']>0 and abs(r['with_prior_margin']-r['raw_margin']-.1)<1e-14 for r in rows)
        assert all(r['recent_probability']>r['initial_recent_probability'] for r in rows)
    assert len(scores)==510
    assert sum(m['training_exposure']['sampled_nonrecent'] for m in models)==644
    assert sum(m['training_exposure']['multi_H'] for m in models)==1342
    assert sum(m['training_exposure']['single_H'] for m in models)==3266
    tb=[b for b in batches if b['mode']=='time']
    assert len(tb)==26 and all(b['terminal_logit_gradient_l2']==0 and b['baseline_logit_gradient_l2']>0 for b in tb)
    assert all(b['step_fraction']==1 for b in batches if b['accepted'])
    assert sum(b['accepted'] for b in batches)==46
    graphs=read(OUT/'certified_graphs.json')
    assert len(graphs)==6 and all(g['mixed_policy_nodes']==0 and g['greedy_projection_feasible'] for g in graphs)
    assert sum(F(g['feasible_gain_pp'])>0 for g in graphs)==2
    # Preserve the initial failed read-only source as well as its recorded hash.
    failed=BASE/'artifacts/g8_rl_greedy_attribution_v1'
    runpath=Path(__file__).parent/'run.py';oldtext=runpath.read_text(encoding='utf-8')
    oldtext=oldtext.replace("OUT=BASE/'artifacts/g8_rl_greedy_attribution_v1_checked'","OUT=BASE/'artifacts/g8_rl_greedy_attribution_v1'")
    oldtext=oldtext.replace("torch.tensor(row['behavior_probabilities'],dtype=torch.float64)","torch.tensor(row['behavior_probabilities'])")
    expected=read(failed/'entry.json')['bindings'][runpath.relative_to(ROOT).as_posix()]
    assert sha256(oldtext.encode()).hexdigest()==expected
    (failed/'failed_run_source.py').write_text(oldtext,encoding='utf-8')
    result=dict(passed=True,prior_bindings_checked=len(bindings),training_time_benefits=positive,
        training_time_deteriorations=negative,training_time_equal=zero,time_mode_nonzero_labels=time_label_count,
        fixed_states_no_prior_still_recent=510,time_batches_baseline_only=26,
        sampled_nonrecent_actions=644,multi_H_training_states=1342,single_H_training_states=3266,
        new_environment_executions=0,new_optimizer_updates=0,old_branch_remains_stopped=True,
        old_weights_unchanged=True,original_v2_started_count=read(SOURCE/'decision.json')['counts']['cumulative_started'],
        original_v2_stop_unchanged=True,minimum_small_graph_plan_executed=False,G8_original=False)
    write(OUT/'review.json',result)
    for n,h in bindings.items():assert sha(ROOT/n)==h
    bindings[parent.relative_to(ROOT).as_posix()]=sha(parent)
    for p in (REPORT,*Path(__file__).parent.glob('*.py'),*failed.rglob('*'),*OUT.rglob('*')):
        if p.is_file():bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'delivery_manifest.json',dict(bindings=bindings,new_environment_executions=0,new_optimizer_updates=0,review_passed=True))
    print(result,flush=True)


if __name__=='__main__':main()
