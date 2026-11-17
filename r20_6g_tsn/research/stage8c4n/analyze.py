"""Registered multi-metric, seed-paired learning and necessity decisions."""
from collections import defaultdict
from fractions import Fraction as F
import statistics as st
import math
from .common import *

KEYS=('on_time_ratio','average_excess','worst_flow_miss','time_excess','satisfied_ratio')
LOW={'average_excess','worst_flow_miss','time_excess'}
def num(x):return float(F(x)) if isinstance(x,str) else float(x)
def avg(xs):
    xs=[num(x) for x in xs if x is not None]
    return st.mean(xs) if xs else None
def endpoint(rows):return {k:avg(r['metrics'][k] for r in rows) for k in KEYS}
def interval(xs):
    xs=[num(v) for v in xs];m=st.mean(xs);sd=st.stdev(xs) if len(xs)>1 else 0.
    return dict(mean=m,std=sd,min=min(xs),max=max(xs),CI95=[m-4.302652729911275*sd/math.sqrt(len(xs)),m+4.302652729911275*sd/math.sqrt(len(xs))])
def adverse(row,ref,key):
    if row[key] is None or ref[key] is None:return None
    return (num(row[key])-num(ref[key]))*(1 if key in LOW else -1)
def ni(row,ref,c):return all(adverse(row,ref,k) is None or adverse(row,ref,k)<=m+1e-12 for k,m in c['non_inferiority'].items())
def tv(p,q):
    sp=sum(p.values());sq=sum(q.values())
    return sum(abs(p.get(k,0)/max(1,sp)-q.get(k,0)/max(1,sq)) for k in set(p)|set(q))/2

def main():
    if integrity():raise ValueError('frozen inputs changed')
    c=read(CONFIG);teacher={sid:read(OUT/'teacher'/f'{sid.split("/")[-1]}.json') for sid in c['train']+c['validation']}
    refs={s:r['metrics'] for s,r in teacher.items()}
    runs={}; finals=[];curves=[];safety=[];costs=[];nirecords=[];shift=[];cat=[];regressions=[]
    for v in c['variants']:
        for seed in c['seeds']:
            prefix=OUT/v/f'seed{seed}';comp=read(prefix/'complete.json')
            for ep in c['evaluation_episodes']:
                rows=[read(prefix/f'eval{ep}_{s.split("/")[-1]}.json') for s in c['train']+c['validation']]
                for r in rows:runs[v,seed,ep,r['config']]=r
                point=dict(variant=v,seed=seed,episode=ep,all=endpoint(rows),
                    train=endpoint([r for r in rows if r['split']=='train']),
                    validation=endpoint([r for r in rows if r['split']=='validation']),
                    N_env=rows[0]['total_training_env_steps'],own_N_env=rows[0]['own_training_env_steps'],
                    validation_NI=all(ni(r['metrics'],refs[r['config']],c) for r in rows if r['split']=='validation'))
                curves.append(point)
                for r in rows:
                    ref=refs[r['config']];m=r['metrics'];cfg=r['config']
                    catastrophe=(adverse(m,ref,'on_time_ratio')>c['catastrophic']['OT_drop'] or
                                 adverse(m,ref,'worst_flow_miss')>c['catastrophic']['worst_flow_increase'] or
                                 (adverse(m,ref,'time_excess') or 0)>c['catastrophic']['time_excess_increase'])
                    if catastrophe:cat.append(dict(variant=v,seed=seed,episode=ep,config=cfg))
                    if ep>0:
                        prev_ep=c['evaluation_episodes'][c['evaluation_episodes'].index(ep)-1]
                        prev=runs[v,seed,prev_ep,cfg]['metrics']
                        collapse=any((adverse(m,prev,k) or 0)>lim for k,lim in
                            [('on_time_ratio',.05),('worst_flow_miss',.05),('time_excess',.001)])
                        if collapse:regressions.append(dict(variant=v,seed=seed,config=cfg,from_episode=prev_ep,to_episode=ep))
                    if ep==c['episodes']:
                        finals.append(r);safety.append(dict(variant=v,seed=seed,config=cfg,**r['structure']))
                        q=teacher[cfg]
                        thirds=[tv(a,b) for a,b in zip(r['state_distribution_thirds'],q['state_distribution_thirds'])]
                        shift.append(dict(variant=v,seed=seed,config=cfg,
                            state_distribution_TV=tv(r['state_distribution'],q['state_distribution']),thirds_TV=thirds,
                            unseen_teacher_mass=sum(n for k,n in r['state_distribution'].items() if k not in q['state_distribution'])/max(1,sum(r['state_distribution'].values())),
                            debt=r['debt'],critical_errors=r['structure'].get('critical_errors',0)))
            trajectories=[] if v=='B5' else [read(prefix/f'trajectory{j+1}.json') for j in range(c['episodes'])]
            costs.append(dict(variant=v,seed=seed,own_N_env=comp['own_training_env_steps'],
                teacher_N_env=comp['teacher_collection_env_steps'],optimizer_steps=comp['optimizer_steps'],
                teacher_queries=comp['on_policy_teacher_queries'],teacher_exposures=comp['teacher_exposures'],
                sum_t_Z=sum(r['debt']['sum_t_Z'] for r in trajectories),
                sum_t_Y_ticks=sum(r['debt']['sum_t_Y_ticks'] for r in trajectories),
                positive_average_cost=sum(r['exploration']['positive_average_cost'] for r in trajectories),
                positive_time_cost_ticks=sum(r['exploration']['positive_time_cost_ticks'] for r in trajectories),
                mean_training_SLA_excess=avg(r['metrics']['average_excess'] for r in trajectories),
                mean_training_availability_excess=avg(r['metrics']['time_excess'] for r in trajectories),
                stochastic_training_catastrophes=sum(any((adverse(r['metrics'],refs[r['config']],k) or 0)>lim for k,lim in
                    [('on_time_ratio',.05),('worst_flow_miss',.05),('time_excess',.001)]) for r in trajectories),
                no_own_exploration=v=='B5'))
    auc=[];samples=[];seedstats=[];methodrows=[]
    for v in c['variants']:
        for seed in c['seeds']:
            cc=[q for q in curves if q['variant']==v and q['seed']==seed]
            aucvalues={k:sum((a['validation'][k]+b['validation'][k])/2*(b['episode']-a['episode'])/c['episodes']
                for a,b in zip(cc,cc[1:])) for k in KEYS}
            auc.append(dict(variant=v,seed=seed,validation=aucvalues,axis='normalized registered update budget; not BC environment-steps AUC'))
            reached=next((p for p in cc if p['validation_NI']),None)
            samples.append(dict(variant=v,seed=seed,threshold='all validation config endpoints inside registered teacher NI margins',
                achieved=reached is not None,N_env=reached['N_env'] if reached else None,
                checkpoint_episode=reached['episode'] if reached else None,censored_at=cc[-1]['N_env'] if not reached else None,
                BC_Nenv_constant=v=='B5'))
        for split in ('train','validation','all'):
            vals=[q[split] for q in curves if q['variant']==v and q['episode']==c['episodes']]
            seedstats.append(dict(variant=v,split=split,metrics={k:interval([r[k] for r in vals if r[k] is not None]) for k in KEYS}))
        methodrows.append(dict(variant=v,all=endpoint([r for r in finals if r['variant']==v]),
            validation=endpoint([r for r in finals if r['variant']==v and r['split']=='validation']),
            observed_NI_all_seed_config=all(ni(r['metrics'],refs[r['config']],c) for r in finals if r['variant']==v),
            H_errors=sum(r['structure'].get('H_errors',0) for r in finals if r['variant']==v),
            critical_errors=sum(r['structure'].get('critical_errors',0) for r in finals if r['variant']==v)))
        for cfg in c['train']+c['validation']:
            intervals={}
            for k in KEYS:
                ds=[adverse(runs[v,s,c['episodes'],cfg]['metrics'],refs[cfg],k) for s in c['seeds']]
                intervals[k]=interval(ds) if ds[0] is not None else None
            nirecords.append(dict(variant=v,config=cfg,paired_adverse=intervals,
                upper_CI_pass=all(d is None or d['CI95'][1]<=c['non_inferiority'][k]+1e-12 for k,d in intervals.items())))
    # Strict RL-versus-supervision test includes reward-free on-policy labels.
    comparisons=[];qualified={}
    for other in ('B5','B6'):
        configs=[]
        for cfg in c['validation']:
            deltas=[num(runs[other,s,c['episodes'],cfg]['metrics']['average_excess'])-
                    num(runs['B4',s,c['episodes'],cfg]['metrics']['average_excess']) for s in c['seeds']]
            safe=all(ni(runs['B4',s,c['episodes'],cfg]['metrics'],runs[other,s,c['episodes'],cfg]['metrics'],c) for s in c['seeds'])
            correction=[]
            for seed in c['seeds']:
                a=runs['B4',seed,c['episodes'],cfg];b=runs[other,seed,c['episodes'],cfg]
                q=teacher[cfg]['state_distribution_thirds'][2]
                natural=tv(b['state_distribution_thirds'][2],q)>0
                debt=b['debt']['sum_t_Z']>0 and a['debt']['sum_t_Z']<=.75*b['debt']['sum_t_Z']
                error=a['structure_thirds'][2].get('high_regret_disagreement',0)<=b['structure_thirds'][2].get('high_regret_disagreement',0)
                correction.append(natural and debt and error)
            good=min(deltas)>=c['closed_loop_benefit']['primary_excess_improvement'] and safe and all(correction)
            comparisons.append(dict(other=other,config=cfg,paired_SLA_excess_improvement=interval(deltas),
                natural_shift_debt_error_correction=correction,qualified=good))
            if good:configs.append(cfg)
        qualified[other]=configs
    common=set(qualified['B5'])&set(qualified['B6'])
    closed=len(common)>=c['closed_loop_benefit']['repeated_validation_configs']
    # Check learning-process gains with equal student feature architecture.
    learningcomparisons=[]
    for other in ('B1','B2','B3F'):
        a=[q for q in auc if q['variant']=='B4'];b=[q for q in auc if q['variant']==other]
        aucdelta=[x['validation']['on_time_ratio']-y['validation']['on_time_ratio'] for x,y in zip(a,b)]
        ca=[q for q in costs if q['variant']=='B4'];cb=[q for q in costs if q['variant']==other]
        ratios=[1-x['positive_average_cost']/y['positive_average_cost'] if y['positive_average_cost']>0 else None for x,y in zip(ca,cb)]
        stdA=next(q for q in seedstats if q['variant']=='B4' and q['split']=='validation')['metrics']['on_time_ratio']['std']
        stdB=next(q for q in seedstats if q['variant']==other and q['split']=='validation')['metrics']['on_time_ratio']['std']
        sdgain=1-stdA/stdB if stdB>0 else None
        samplegain=[]
        for seed in c['seeds']:
            x=next(q for q in samples if q['variant']=='B4' and q['seed']==seed)
            y=next(q for q in samples if q['variant']==other and q['seed']==seed)
            den=y['N_env'] if y['achieved'] else y['censored_at']
            samplegain.append(1-x['N_env']/den if x['achieved'] and den else None)
        anygain=(min(aucdelta)>=c['learning_benefit']['OT_AUC_increase'] or
                 all(x is not None and x>=c['learning_benefit']['exploration_cost_reduction'] for x in ratios) or
                 (sdgain is not None and sdgain>=c['learning_benefit']['seed_std_reduction']) or
                 all(x is not None and x>=c['learning_benefit']['sample_reduction'] for x in samplegain))
        learningcomparisons.append(dict(other=other,OT_AUC_deltas=aucdelta,average_exploration_reductions=ratios,
            OT_seed_std_reduction=sdgain,total_sample_reductions=samplegain,process_gain=anygain))
    safe4=all(q['observed_NI_all_seed_config'] for q in methodrows if q['variant']=='B4')
    confidence4=all(q['upper_CI_pass'] for q in nirecords if q['variant']=='B4')
    learning=safe4 and all(q['process_gain'] for q in learningcomparisons)
    bench=read(OUT/'benchmark.json')
    amort={v:all(q['upper_CI_pass'] for q in nirecords if q['variant']==v) and
        all(r['mean_speedup']>=c['amortization']['mean_speedup'] and r['p95_speedup']>=c['amortization']['p95_speedup'] for r in bench['rows'] if r['variant']==v)
        and bench['exact_O_online_student_calls']==0 for v in ('B4','B5','B6')}
    independent=closed and safe4
    admitted=safe4 and independent and (learning or amort['B4'] or closed)
    write('analysis.json',dict(teacher_all=endpoint(list(teacher.values())),teacher_validation=endpoint([teacher[s] for s in c['validation']]),
        methods=methodrows,learning_curves=curves,AUC=auc,sample_efficiency=samples,seed_stability=seedstats,
        severe_teacher_regressions=cat,checkpoint_catastrophic_regressions=regressions,training_costs=costs,structural_errors=safety,non_inferiority=nirecords,
        natural_distribution_shift=shift,RL_supervision_comparisons=comparisons,learning_comparisons=learningcomparisons,
        observed_final_safety_B4=safe4,paired_seed_CI_NI_B4=confidence4,Learning_Benefit=learning,
        Amortization_Benefit=amort,Closed_loop_Benefit=closed,RL_independent_necessity=independent,
        mechanism_admission='Go' if admitted else 'No-Go',
        G8=False,Stage8C5_allowed=False,V3_allowed=False,
        stop_new_RL_role_search=not admitted,
        scope='fixed development tapes; three policy seeds; no stochastic-distribution/held-out certification',
        registered_criteria_followed=True))
    print('Mechanism', 'Go' if admitted else 'No-Go','Learning',learning,'Amortization',amort,'Closed-loop',closed,'RL necessity',independent,flush=True)

if __name__=='__main__':main()
