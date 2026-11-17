from collections import defaultdict
from fractions import Fraction as F
from rl_training.stage8c4_diagnostic_probe import cross_validate,current_features
from .common import *

def returns(signals,gamma=F(9,10)):
    last=F(0);out=[]
    for v in reversed(signals):last=F(v)+gamma*last;out.append(last)
    return list(reversed(out))

def ev(y,p):
    var=stats(y).get('variance',0)
    return None if var<1e-14 else 1-stats(a-b for a,b in zip(y,p))['variance']/var

def main():
    all_rows=[];probes=[]
    for seed in (42,7):
        data=[]
        for num in range(1,7):
            episode=read(OLD/f'runs/A5/{seed}/episode_{num}.json');flows=episode['decisions'][0]['observation']['flows'];Fnum=len(flows)
            index={f['contract']['flow_id']:j for j,f in enumerate(flows)}
            targets={'reward':[F(t['on_time_reward']) for t in episode['transitions']],'Z':[[F(0) for _ in range(Fnum)] for t in episode['transitions']],'Y':[[F(0) for _ in range(Fnum)] for t in episode['transitions']]}
            for t,step in enumerate(episode['transitions']):
                for label in step['vector_costs']:
                    j=index[label['flow_id']];targets['Z'][t][j]+=F(label['average_channel'])
                    if label['time_normalized'] is not None:targets['Y'][t][j]+=F(label['time_normalized'])
            R=returns(targets['reward']);Z=[returns([v[j] for v in targets['Z']]) for j in range(Fnum)];Y=[returns([v[j] for v in targets['Y']]) for j in range(Fnum)]
            for t,row in enumerate(episode['decisions']):
                obs,ctx,O=restore(row);feat=current_features(obs,O,ctx);stored=row['critic']
                item=dict(seed=seed,trace=episode['trace'],step=t,features=feat,signature=canonical(feat).decode(),targets=dict(reward=float(R[t]),Z=float(sum(Z[j][t] for j in range(Fnum))),Y=float(sum(Y[j][t] for j,v in enumerate(obs.flows) if v.contract.has_time))),
                    stored_predictions=dict(reward=stored['reward'],Z=sum(stored['average']),Y=sum(stored['availability'])))
                data.append(item)
        all_rows += data
        groups=defaultdict(list)
        for r in data:groups[r['signature']].append(r)
        for channel in ('reward','Z','Y'):
            y=[r['targets'][channel] for r in data];pred=[r['stored_predictions'][channel] for r in data]
            knn=cross_validate([r['features'] for r in data],y,[r['trace'] for r in data])
            repeats=[rs for rs in groups.values() if len(rs)>1]
            repeated_variance=sum(stats(r['targets'][channel] for r in rs)['variance']*len(rs) for rs in repeats)/sum(map(len,repeats)) if repeats else None
            probes.append(dict(seed=seed,channel=channel,returns=stats(y),pre_update_critic_MC_EV=ev(y,pred),fixed_knn_leave_family_out=knn,exact_state_repeat_groups=len(repeats),repeat_covered_rows=sum(map(len,repeats)),singleton_rows=sum(len(rs)==1 for rs in groups.values()),conditional_variance_on_repeats=repeated_variance,
                scope='actual discounted Monte Carlo release-window return, gamma=.9. Probe CV EV is empirical, not a theoretical predictability ceiling. No policy/critic trained.'))
    write('return_predictability.json',dict(probes=probes,feature_dimension=len(all_rows[0]['features']),sample_count=len(all_rows),targets='summed channels with Class B time masked; not normalized/pooled with reward',training_steps_added=0))
    write('return_probe_samples.json',all_rows)
    # Law of total variance under UNIFORM legal root choices and fixed H-EDF
    # thereafter. It is a diagnostic intervention, not the actor distribution.
    audits=read(OUT/'window_audits.json');variance=[];pairs=[]
    for r in audits:
        if r['source']!='A5':continue
        mo=r['exact']['moments'];choices=r['exact']['Q']['drift'];size=len(r['flow_state']);mom=[mo[a] for a in choices]
        for ch,offset in (('Z',2*size),('Y',3*size)):
            for j,flow in enumerate(r['flow_state']):
                if ch=='Y' and (flow['Y'] is None or flow['id'] in r['exact']['time_unknown']):continue
                means=[F(v[0][offset+j]) for v in mom];within=[F(v[1][offset+j])-m*m for v,m in zip(mom,means)]
                mean=sum(means)/len(means);between=sum((v-mean)**2 for v in means)/len(means);noise=sum(within)/len(within)
                variance.append(dict(seed=r['seed'],trace=r['trace'],tick=r['tick'],channel=ch,flow=flow['id'],action_mean_variance=between,stochastic_variance=noise,total_variance=between+noise,unavoidable_expected_excess=max(F(0),min(means)),
                    scope='known cohort, uniform legal root action, H-EDF continuation; not additive components of historical full return'))
                if len(means)>1:
                    aa=list(choices)
                    for k in range(len(means)):
                        for l in range(k+1,len(means)):
                            pairs.append(dict(seed=r['seed'],trace=r['trace'],tick=r['tick'],channel=ch,flow=flow['id'],actions=[aa[k],aa[l]],difference=means[k]-means[l],
                                independent_realization_noise=within[k]+within[l],exact_sign=(means[k]>means[l])-(means[k]<means[l]),debt=flow[ch]))
    vs=[]
    for seed in (42,7):
        for ch in ('Z','Y'):
            rr=[v for v in variance if v['seed']==seed and v['channel']==ch];ps=[v for v in pairs if v['seed']==seed and v['channel']==ch]
            noise=sum(F(r['stochastic_variance']) for r in rr);total=sum(F(r['total_variance']) for r in rr)
            vs.append(dict(seed=seed,channel=ch,coordinates=len(rr),action_sensitive=sum(F(r['action_mean_variance'])>0 for r in rr),within_variance_sum=noise,between_variance_sum=total-noise,within_fraction=float(noise/total) if total else None,
                unavoidable_positive_expected_cost=sum(F(r['unavoidable_expected_excess'])>0 for r in rr),pairs=len(ps),nonzero_pair_differences=sum(F(r['difference'])!=0 for r in ps),pair_difference=stats(F(r['difference']) for r in ps),sampled_pair_noise=stats(F(r['independent_realization_noise']) for r in ps)))
    write('variance_decomposition.json',dict(summary=vs,coordinates=variance,pairwise=pairs,
        limitation='No algebraic decomposition of historical G into independent controllable/stochastic/infeasible parts is identified. Above is a finite-window conditional variance law. Exact expected DeltaQ removes sampled radio noise by model integration, not by learning; this is NOT evidence of a high precision learned approximator.'))
    print('Predictability probes and known-cohort variance law complete')

if __name__=='__main__':main()
