"""Additional finite-window values / residual outcome probes, no learning."""
from collections import Counter
from fractions import Fraction as F
from rl_training.stage8c4_runtime import torch
from r20_6g_tsn.research.stage8c4.common import simulate,metrics
from r20_6g_tsn.model.config import load_model_config
from .common import *
from .exact import Window
from .run import load,RuleActor,cost_audit

def main():
    torch.set_num_threads(1);model=load_model_config(require_verified_gates=False);scenarios=read(DEV);audits=read(OUT/'window_audits.json');values=[];outcomes=[];bounds=[]
    a,c=load('A5',42);rule=RuleActor('A5',42)
    for scenario in scenarios:
        trace=scenario['id'];forward=read(OUT/f'forward/42/{trace}.json');baseline=forward['rule_metrics']
        for row in forward['rule']:
            old=next(r for r in audits if r['seed']==42 and r['source']=='rule' and r['trace']==trace and r['tick']==row['tick'])
            obs,ctx,O=restore(row);w=Window(model,obs,ctx,O);root=old['policies']['rule']['action']
            result={objective:w.frozen_pressure_rule_value(objective,root) for objective in old['exact']['Q']}
            values.append(dict(trace=trace,tick=ctx.tick,value=result,full_window_regret={k:max(F(v) for v in old['exact']['Q'][k].values())-r for k,r in result.items()},
                scope='frozen initial debt/timer; finite terminal boundary; receding H-EDF drift rule; NOT actual future report/VQ evolution'))
            residual=any(F(old['policies']['rule']['regret'][k])>0 for k in ('sla_excess','sla_satisfied'))
            if residual:
                for objective in ('sla_excess','sla_satisfied'):
                    qs={k:F(v) for k,v in old['exact']['Q'][objective].items()}
                    if max(qs.values())==qs[root]:continue
                    selected=max(qs,key=qs.get)
                    sim,_,_=simulate(scenario,rule,c,greedy=True,forced={ctx.tick:selected});cf=metrics(sim)
                    outcomes.append(dict(trace=trace,tick=ctx.tick,objective=objective,rule_action=root,oracle_root_action=selected,root_regret=max(qs.values())-qs[root],
                        effect={k:cf[k]-baseline[k] for k in ('on_time','average_excess','time_excess','worst_flow_miss','satisfied_ratio')},
                        flow_margins=[dict(flow=f['flow'],M_before=next(g['M'] for g in baseline['flows'] if g['flow']==f['flow']),M_after=f['M'],N=f['N']) for f in cf['flows']],
                        scope='causal known-info root oracle, actual shared outcome executor, actual closed-loop rule continuation; no future-policy oracle'))
                gs=[row['actor']['guidance'][j] for j,ok in enumerate(O.legal_mask) if ok];top=sorted(gs,reverse=True);gap=top[0]-top[1]
                bounds.append(dict(trace=trace,tick=ctx.tick,guidance_gap=gap,strict_symmetric_correction_cap=gap/2,
                    tie=gap==0,scope='|delta_a|<gap/2 protects a UNIQUE rule maximizer; ties require explicit tie protection. To switch it requires exceeding that cap.'))
        print('Residual probes',trace,flush=True)
    refreshed=[]
    for seed in (42,7):
        for num in range(1,7):
            episode=read(OLD/f'runs/A5/{seed}/episode_{num}.json')
            refreshed.append(dict(seed=seed,episode=num,trace=episode['trace'],**cost_audit(model,episode,seed)))
    write('cost_controllability.json',refreshed)
    summary=[]
    for seed in (42,7):
        zr=[r for q in refreshed if q['seed']==seed for r in q['Z']];yr=[r for q in refreshed if q['seed']==seed for r in q['Y']];yb=[r for q in refreshed if q['seed']==seed for r in q['Y_batches']]
        zbatch=Counter((r['trace'],r['step']) for r in zr)
        summary.append(dict(seed=seed,Z_positive_labels=len(zr),Z_positive_windows=len(zbatch),Z_status=dict(Counter(r['status'] for r in zr)),Y_positive_labels=len(yr),Y_status=dict(Counter(r['status'] for r in yr)),
            Y_positive_batches=len(yb),Y_sensitive_batches=sum(r['action_sensitive'] for r in yb),Y_unknown_batches=sum(r['unknown'] for r in yb),Y_earlier_potential_batches=sum(r['earlier_potential'] for r in yb)))
    write('cost_summary_final.json',summary)
    write('finite_window_rule_values.json',dict(rows=values,summary={k:stats(F(r['full_window_regret'][k]) for r in values) for k in ('drift','services','sla_excess','sla_satisfied')}))
    write('residual_root_outcome_probes.json',dict(rows=outcomes,finite_bound_diagnostics=bounds,
        summary={k:dict(Counter('improve' if (r['effect'][k]<0 if k in ('average_excess','time_excess','worst_flow_miss') else r['effect'][k]>0) else 'neutral' if r['effect'][k]==0 else 'worsen' for r in outcomes)) for k in ('on_time','average_excess','time_excess','worst_flow_miss','satisfied_ratio')},
        timing='all oracle preferences computed before replay from public known-state model. Outcome replay is offline only. Individual effects are not additive; no chained new policy implemented.'))
    # Capacity lower bound using only currently known outstanding cohort. This
    # diagnoses impossibility of all current deadline successes, not future SLA.
    known_capacity=[]
    for row in audits:
        if row['source']=='rule' and row['seed']==42:
            q=row['exact']['Q']['services'];known_capacity.append(dict(trace=row['trace'],tick=row['tick'],known_packets=len(row['exact']['known_packets']),max_expected_services=max(F(v) for v in q.values()),
                pending_excluded=len(row['exact']['pending'])))
    write('known_service_capacity.json',known_capacity)

if __name__=='__main__':main()
