from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from time import monotonic
import numpy as np
import torch
from ..g8_rl_real_interface_v1.common import BASE,ROOT,read,write,sha,load
from ..g8_rl_exploratory_learning_v2.common import Networks,COST_KEYS,SIGNS
from ..g8_rl_frontier_v1 import exact
from ..g8_public_contract_rule_v1.run import rational

OUT=BASE/'artifacts/g8_rl_greedy_attribution_v1_checked'
SOURCE=BASE/'artifacts/g8_rl_exploratory_learning_v2'
PRIOR=BASE/'artifacts/g8_rl_exploratory_learning_v1'
S0=BASE/'artifacts/g8_rl_frontier_v1'
PROTO=BASE/'docs/G8_RL_GREEDY_ATTRIBUTION_V1_PROTOCOL.md'


def summary(xs):
    x=np.asarray(xs,dtype=float)
    return dict(n=len(x),min=float(x.min()),mean=float(x.mean()),max=float(x.max())) if len(x) else None


def flat(model):return torch.cat([p.detach().flatten() for p in model.parameters()])


def weights(seed,arm,label):
    data=torch.load(SOURCE/'weights'/f'{arm}_seed{seed}_{label}.pt',map_location='cpu',weights_only=False)
    n=Networks(seed);n.actor.load_state_dict(data['actor']);n.critic.load_state_dict(data['critic']);return n


def main():
    assert not OUT.exists();torch.set_num_threads(1);started=monotonic()
    parent=BASE/'artifacts/g8_rl_exploratory_learning_v2_closure/delivery_manifest.json'
    bindings=dict(read(parent)['bindings'])
    for p in (parent,PROTO,*Path(__file__).parent.glob('*.py')):bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    for n,h in bindings.items():assert sha(ROOT/n)==h
    write(OUT/'entry.json',dict(bindings=bindings,new_environment_executions=0,new_optimizer_updates=0,read_only=True))
    models=read(SOURCE/'model_results.json');records=read(SOURCE/'records.json')
    baseline=read(PRIOR/'training_baselines.json');outputs=[];batches=[]
    for m in models:
        arm=m['arm'];seed=m['seed'];initial=Networks(seed);at16=weights(seed,arm,'episode16');final=weights(seed,arm,'final64')
        parameter={}
        for name,net in (('episode16',at16),('final64',final)):
            delta=flat(net.actor)-flat(initial.actor)
            layer=[]
            for (n,a),(n0,b) in zip(net.actor.named_parameters(),initial.actor.named_parameters()):
                assert n==n0;d=a.detach()-b.detach()
                layer.append(dict(name=n,l2=float(d.norm()),max_abs=float(d.abs().max())))
            parameter[name]=dict(actor_delta_l2=float(delta.norm()),actor_initial_l2=float(flat(initial.actor).norm()),
                actor_delta_relative_l2=float(delta.norm()/flat(initial.actor).norm()),layers=layer)
        selected=[r for r in records if r['metadata']['kind']=='final' and r['metadata']['arm']==arm and r['metadata']['seed']==seed]
        measures={k:[] for k in ('raw_margin','with_prior_margin','recent_p_initial','recent_p_final','recent_p_at16',
            'recent_p_change','TV_initial_final','KL_initial_final','TV_16_final','centered_score_max_abs','raw_score_mean_shift')}
        decision_counts=Counter();removed=[];argmin=[]
        with torch.no_grad():
            for rec in selected:
                tr=load(ROOT/rec['path'])
                for row in tr['learning']:
                    action=tr['actions'][row['decision']];x=torch.tensor(row['x'],dtype=torch.float64);mask=torch.tensor(row['mask'],dtype=torch.bool)
                    legal=torch.nonzero(mask).flatten();r=action['actions'].index(action['baseline_action'])
                    assert x[r,34]==1 and sum(x[j,34] for j in legal)==1
                    decision_counts['callbacks']+=1
                    if len(legal)==1:decision_counts['single_H']+=1;continue
                    decision_counts['multi_H']+=1
                    z=final.actor(x).squeeze(-1);others=[int(j) for j in legal if int(j)!=r]
                    raw=float(z[r]-max(z[j] for j in others));prior=float(.1*x[r,34]-.1*max(x[j,34] for j in others))
                    p=final.probabilities(x,mask);p0=initial.probabilities(x,mask);p16=at16.probabilities(x,mask)
                    assert torch.allclose(p,torch.tensor(row['behavior_probabilities'],dtype=torch.float64),atol=1e-14,rtol=1e-12)
                    centered=z[legal]-z[legal].mean();rawmax=float(z[legal].max());ties=[j for j in legal if float(z[j])==rawmax]
                    decision_counts['no_prior_recent_strictly_best']+=raw>0
                    decision_counts['no_prior_recent_tied']+=raw==0
                    decision_counts['no_prior_alternative_strictly_best']+=raw<0
                    measures['raw_margin'].append(raw);measures['with_prior_margin'].append(raw+prior)
                    measures['recent_p_initial'].append(float(p0[r]));measures['recent_p_final'].append(float(p[r]));measures['recent_p_at16'].append(float(p16[r]))
                    measures['recent_p_change'].append(float(p[r]-p0[r]));measures['TV_initial_final'].append(float((p-p0).abs().sum()/2))
                    measures['KL_initial_final'].append(float((p0[legal]*(p0[legal].log()-p[legal].log())).sum()))
                    measures['TV_16_final'].append(float((p-p16).abs().sum()/2));measures['centered_score_max_abs'].append(float(centered.abs().max()))
                    measures['raw_score_mean_shift'].append(float(z[legal].mean()))
                    removed.append(dict(split=rec['metadata']['split'],index=rec['metadata']['index'],decision=row['decision'],raw_margin=raw,
                        with_prior_margin=raw+prior,recent_probability=float(p[r]),initial_recent_probability=float(p0[r])))
        trainrecs={r['metadata']['episode']:r for r in records if r['metadata']['kind']=='training' and r['metadata']['arm']==arm and r['metadata']['seed']==seed}
        exposure=Counter();train_metrics=[];beh_probs=[];final_probs_on_train=[];entropies=[]
        for log in m['logs']:
            end=log['ending_episode'];c=np.asarray(log['coefficients']);cost_vectors=[];terminal_g2=baseline_g2=total_g2=0.;time_baselines=[]
            for episode in range(end-7,end+1):
                rec=trainrecs[episode];idx=(episode-1)%32
                delta=np.asarray([float(100*s*(F(rec['values'][k])-F(baseline[str(idx)][k]))) for k,s in zip(COST_KEYS,SIGNS)])
                cost_vectors.append(delta);train_metrics.append(delta)
                tr=load(ROOT/rec['path']);exposure['episodes']+=1;exposure['positive_time_benefit_episodes']+=delta[0]<0
                exposure['time_deterioration_episodes']+=delta[0]>0;exposure['time_equal_episodes']+=delta[0]==0
                for row in tr['learning']:
                    p=np.asarray(row['behavior_probabilities']);q=np.zeros_like(p);q[row['chosen']]=1;score=(q-p)/96
                    target=float(delta@c);base=float(np.asarray(row['critic_before_batch_update'])@c)
                    terminal_g2+=float(((target*score)**2).sum());baseline_g2+=float(((base*score)**2).sum());total_g2+=float((((target-base)*score)**2).sum())
                    if c[0]:time_baselines.append(float(row['critic_before_batch_update'][0]))
                    act=tr['actions'][row['decision']];ri=act['actions'].index(act['baseline_action']);legal=np.asarray(row['mask'])
                    exposure['callbacks']+=1;exposure['sampled_nonrecent']+=row['chosen']!=ri
                    if legal.sum()>1:
                        exposure['multi_H']+=1;beh_probs.append(float(p[ri]));entropies.append(float(-(p[legal]*np.log(p[legal])).sum()))
                        with torch.no_grad():
                            fp=final.probabilities(torch.tensor(row['x'],dtype=torch.float64),torch.tensor(legal))
                        final_probs_on_train.append(float(fp[ri]))
                    else:exposure['single_H']+=1
            arr=np.asarray(cost_vectors);assert np.allclose(arr.mean(0),log['mean_cost_delta_pp'],atol=1e-13)
            violated=arr[:,1:].mean(0)>1e-8
            assert bool(violated.any())==log['restoration']
            proxy=np.asarray(log['proxy_cost_delta_pp']);proxy_side=proxy[1:].max()<=1e-8
            if log['restoration']:
                proxy_rule=float(np.maximum(proxy[1:],0).max())<=float(np.maximum(arr.mean(0)[1:],0).max())+1e-8
            else:proxy_rule=proxy_side and proxy[0]<=arr.mean(0)[0]+1e-8
            if not log['accepted']:assert log['sampled_state_KL']<=.01 and not proxy_rule
            batches.append(dict(seed=seed,arm=arm,update=log['update'],mode='restoration' if log['restoration'] else 'time',
                accepted=log['accepted'],step_fraction=log['step_fraction'],KL=log['sampled_state_KL'],KL_fraction_of_limit=log['sampled_state_KL']/.01,
                coefficients=log['coefficients'],time_cost_deltas_pp=arr[:,0].tolist(),
                nonzero_time_labels=int((arr[:,0]!=0).sum()),beneficial_time_labels=int((arr[:,0]<0).sum()),
                terminal_logit_gradient_l2=float(np.sqrt(terminal_g2)),baseline_logit_gradient_l2=float(np.sqrt(baseline_g2)),
                total_logit_gradient_l2=float(np.sqrt(total_g2)),mean_time_baseline=(float(np.mean(time_baselines)) if time_baselines else None),
                recorded_parameter_gradient_norm=log['actor_gradient_norm'],last_proxy_rule_passed=bool(proxy_rule),
                last_proxy_side_feasible=bool(proxy_side)))
        outputs.append(dict(seed=seed,arm=arm,parameter_change=parameter,evaluation_counts=dict(decision_counts),
            evaluation_scores={k:summary(v) for k,v in measures.items()},training_exposure=dict(exposure),
            behavior_recent_probability=summary(beh_probs),final_recent_probability_on_train_states=summary(final_probs_on_train),
            behavior_entropy=summary(entropies),online_training_mean_cost_pp=np.mean(train_metrics,0).tolist(),
            optimizer=dict(accepted=m['accepted_updates'],candidate=8,restoration=m['restoration_updates'],time=8-m['restoration_updates'])))
        write(OUT/f'fixed_state_scores_{arm}_{seed}.json',removed)
        print(dict(arm=arm,seed=seed,no_prior_alternative_strictly_best=decision_counts['no_prior_alternative_strictly_best'],
            raw_margin=summary(measures['raw_margin']),training_exposure=dict(exposure)),flush=True)
    graphs=[]
    for c in read(S0/'cases.json'):
        i,k=c['index'],c['plan_id'];path=BASE/f'artifacts/g8_causal_planning_v1/causal_joint12/plan_graphs/tape{i}_plan{k}.json.gz'
        g=exact.load(path);policy={int(n):[(a,F(w)) for a,w in aa] for n,aa in c['selected_policy'].items()}
        v=exact.evaluate(g,policy);assert v==exact.forward(g,policy)==tuple(map(F,c['selected']))
        ref=tuple(map(F,c['reference']));lower=F(c['certified_lower_time']);cert=c['certificate']
        dual={int(n):[(a,F(w)) for a,w in aa] for n,aa in cert['dual_policy'].items()}
        dv=exact.evaluate(g,dual);ww=tuple(map(F,cert['weights']))
        assert sum(w*x for w,x in zip(ww,dv))-sum(ww[j]*ref[j] for j in exact.SIDE)==lower
        greedy={n:[(min(aa,key=lambda aw:(-aw[1],str(aw[0])))[0],F(1))] for n,aa in policy.items()}
        gv=exact.evaluate(g,greedy)
        h=100*(ref[1]-lower);gain=100*(ref[1]-v[1]);gap=100*(v[1]-lower)
        assert h==gain+gap and all(v[j]<=ref[j] for j in exact.SIDE)
        graphs.append(dict(index=i,plan_id=k,states=len(g['nodes']),mixed_policy_nodes=sum(len(aa)>1 for aa in policy.values()),
            headroom_upper_pp=h,feasible_gain_pp=gain,certified_gap_pp=gap,
            greedy_projection_gain_pp=100*(ref[1]-gv[1]),greedy_projection_feasible=all(gv[j]<=ref[j] for j in exact.SIDE),
            information_scope=c['information_scope'],reference_scope='recent first action plus EDF tail; not full recent'))
    time_batches=[b for b in batches if b['mode']=='time']
    overall=dict(models=6,candidate_updates=48,accepted_updates=sum(b['accepted'] for b in batches),
        time_updates=len(time_batches),accepted_time_updates=sum(b['accepted'] for b in time_batches),
        restoration_updates=sum(b['mode']=='restoration' for b in batches),
        time_batches_with_nonzero_terminal_time_labels=sum(b['nonzero_time_labels']>0 for b in time_batches),
        time_batches_with_nonzero_terminal_logit_gradient=sum(b['terminal_logit_gradient_l2']>0 for b in time_batches),
        time_batches_with_nonzero_baseline_logit_gradient=sum(b['baseline_logit_gradient_l2']>0 for b in time_batches),
        maximum_recorded_KL=max(b['KL'] for b in batches),
        accepted_fraction_counts=dict(Counter(str(b['step_fraction']) for b in batches if b['accepted'])),
        training_positive_time_episodes=sum(x['training_exposure']['positive_time_benefit_episodes'] for x in outputs),
        training_time_deterioration_episodes=sum(x['training_exposure']['time_deterioration_episodes'] for x in outputs),
        fixed_states_no_prior_alternative_modes=sum(x['evaluation_counts']['no_prior_alternative_strictly_best'] for x in outputs),
        new_environment_executions=0,new_optimizer_updates=0,old_branch_remains_stopped=True,G8_original=False,
        real_RL_headroom='unknown',prior_only_explanation_supported=False,
        optimization_sufficiency_established=False,seconds=monotonic()-started)
    write(OUT/'models.json',outputs);write(OUT/'batches.json',batches);write(OUT/'certified_graphs.json',rational(graphs));write(OUT/'summary.json',overall)
    for n,h in bindings.items():assert sha(ROOT/n)==h
    for p in OUT.rglob('*'):
        if p.is_file():bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'analysis_manifest.json',dict(bindings=bindings,new_environment_executions=0,new_optimizer_updates=0))
    print(overall,flush=True)


if __name__=='__main__':main()
