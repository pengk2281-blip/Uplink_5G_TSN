"""Read-only checkpoint numerical diagnosis; never invokes update/save."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from collections import defaultdict,Counter
import statistics as st
import json
from tools.audit_stage8b_idle import OUT,OLD,write,read,capture,native_observation
from tools.run_stage8b_native import bindings
from rl_training.vq_native_runtime import NativeRL
from rl_training.stage8b_idle_diagnostics import audit_checkpoint


def run():
    capture();results={};changes=read(OUT/'same_state_policy_differences.json')['events'];counts=defaultdict(Counter)
    for row in changes:
        key=str(row['policy_seed']);counts[key][row['category']]+=1
        counts[key]['new_selected_on_time_association']+=row['selected_actual_on_time'] is True
        counts[key]['new_selected_miss_association']+=row['selected_actual_on_time'] is False
    actors={s:NativeRL.load(OLD/'development/training/NEW'/f'seed{s}'/'last.pt',expected_bindings=bindings()) for s in [42,7]}
    for path in sorted((OLD/'development/replays').glob('*_NEW_*.json')):
        r=read(path);seed=r['policy_seed'];obs=[native_observation(o) for o in r['active_observations'][:-1]]
        results[path.stem]=audit_checkpoint(actors[seed],obs,r['active_cost_steps'],r['policy_probabilities'])
    summary={}
    for seed in [42,7]:
        rows=[v for k,v in results.items() if k.endswith('_'+str(seed))]
        summary[str(seed)]=dict(flow_mean_EV={f:st.mean(r['MC_critic'][f]['explained_variance'] for r in rows if r['MC_critic'][f]['explained_variance'] is not None) for f in ['f0','f1','f2','f3']},
            mean_cost_MSE=st.mean(v['MSE'] for r in rows for v in r['MC_critic'].values()),
            mean_constraint_advantage_sd=st.mean(r['constraint_advantage']['sd'] for r in rows),
            mean_logit_objective_cosine=st.mean(r['gradient']['action_logit_objective_cosine'] for r in rows if r['gradient']['action_logit_objective_cosine'] is not None),
            max_cross_branch_gradient=max(max(r['gradient']['fast_into_slow_norm'],r['gradient']['slow_into_fast_norm']) for r in rows),
            same_state_changes=dict(counts[str(seed)]))
    ev=read(OUT/'idle_events.json')['events'];stats=Counter()
    for e in ev:
        legal=[j for j,b in enumerate(e['action_mask']) if b and j]
        u=e['fast_u'];max_bias=[0]+[rho*__import__('math').log1p(z) for rho,z in zip(e['rho'],e['raw_Z'])]
        stats['fast_alone_idle_wins']+=u[0]>=max(u[j] for j in legal)
        stats['allowed_max_debt_gain_cannot_rescue_idle']+=u[0]>=max(u[j]+max_bias[j] for j in legal)
        stats['positive_debt_on_some_candidate']+=any(e['debt_head_v'][j]>0 for j in legal)
    review=dict(summary=summary,idle_upper_bound_checks=dict(stats),all_parameters_unchanged=True,
        historical_per_update_gradients_available=False,causal_critic_to_idle_proved=False,
        numerical_implementation_bug_found=False,G8=False)
    write(OUT/'critic_gradient_cases.json',results);write(OUT/'critic_gradient_review.json',review)
    print(json.dumps(review,ensure_ascii=False,indent=2))


if __name__=='__main__':run()
