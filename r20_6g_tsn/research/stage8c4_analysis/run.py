"""No optimizer is instantiated. Only frozen forward passes / offline diagnosis."""
from dataclasses import replace
from fractions import Fraction as F
from collections import Counter,defaultdict
from time import perf_counter_ns
from rl_training.stage8c4_runtime import DevelopmentActor,VectorCritic,torch,parameter_hash
from r20_6g_tsn.research.stage8c4.common import simulate,metrics
from r20_6g_tsn.research.stage8c4.run_development import audit_rows
from r20_6g_tsn.model.config import load_model_config
from .common import *
from .exact import Window


def load(variant,seed):
    state=torch.load(OLD/f'checkpoints/{variant}_{seed}_last.pt',weights_only=False)
    a=DevelopmentActor(variant,seed);a.load_state_dict(state['actor'])
    c=VectorCritic(seed);c.load_state_dict(state['critic'])
    if parameter_hash(a)!=state['actor_hash'] or parameter_hash(c)!=state['critic_hash']:raise ValueError('checkpoint parameter identity')
    a.eval();c.eval();return a,c

class RuleActor(DevelopmentActor):
    def action(self,out,O,greedy=False):return O.action_ids[int(out['guidance'].masked_fill(~out['action_mask'],-torch.inf).argmax())]

def rule_action(row):
    allowed=[j for j,ok in enumerate(row['O']['legal_mask']) if ok]
    return row['O']['action_ids'][max(allowed,key=lambda j:row['actor']['guidance'][j])]

def state_class(row):
    op=row['O'];active=[j for j,ok in enumerate(op['legal_mask']) if ok and op['action_ids'][j]!='idle']
    if not active:return 'empty'
    if len(active)==1:return 'single_or_H_locked'
    z=[F(v['Z']) for v in row['observation']['flows']]
    return 'multi_debt_different' if max(z)!=min(z) else 'multi_equal_debt'

def regret_summary(rows,policy):
    res={}
    for objective in ('drift','services','sla_excess','sla_satisfied'):
        rr=[F(r['policies'][policy]['regret'][objective]) for r in rows]
        multi=[r for r in rows if r['legal_choices']>1]
        res[objective]=dict(windows=len(rr),optimal=sum(v==0 for v in rr),small=sum(0<v<=F(1,1000) for v in rr),large=sum(v>F(1,1000) for v in rr),stats=stats(rr),
            residual_share=sum(v>0 for v in rr)/len(rr),multi_windows=len(multi),multi_residual=sum(F(r['policies'][policy]['regret'][objective])>0 for r in multi))
    return res

def window_audits(model,rows,trace,seed,source):
    result=[]
    for row in rows:
        obs,ctx,O=restore(row);a=row['action'];rule=rule_action(row)
        w=Window(model,obs,ctx,O);d=w.analyse(rule)
        policies={}
        hchoice=next(x for x,ok in zip(O.action_ids,O.legal_mask) if ok)
        for name,act in (('H_only_first_legal',hchoice),('rule',rule),('actor',a)):
            policies[name]=dict(action=act,regret={k:max(v.values())-v[act] for k,v in d['Q'].items()})
        u=[row['actor']['utility'][j] for j,ok in enumerate(O.legal_mask) if ok];g=[row['actor']['guidance'][j] for j,ok in enumerate(O.legal_mask) if ok]
        ur=max(u)-min(u);gr=max(g)-min(g)
        tags=[]
        if policies['rule']['regret']['drift']>0:tags.append('R2_fixed_rollout_externality')
        if any(policies['rule']['regret'][k]>0 for k in ('sla_excess','sla_satisfied')):tags.append('R3_linear_drift_vs_SLA_boundary')
        if O.pending_packet_ids or any(v.contract.has_time and not s for v,s in zip(obs.flows,O.time_masks)):tags.append('R6_report_uncertainty_scope')
        if any(h[0]>h[1] for h,ok in zip(O.H,O.legal_mask) if ok):tags.append('R5_retry_or_last_opportunity')
        # At most a descriptive mechanism flag, not unique causal attribution.
        extended=None
        if any(v>0 for v in policies['rule']['regret'].values()):
            ex=Window(model,obs,ctx,O,depth=6);extended={k:ex.root_q(k) for k in ('drift','services')}
            if extended!= {k:d['Q'][k] for k in extended}:tags.append('R1_extended_known_cohort_window')
        result.append(dict(trace=trace,seed=seed,source=source,tick=ctx.tick,legal_choices=sum(O.legal_mask),state_class=state_class(row),
            policies=policies,exact=d,taxonomy=tags,extended_Q=extended,
            scale=dict(span_ratio=gr/(ur+1e-12),absolute_ratio=max(abs(x) for x in g)/(max(abs(x) for x in u)+1e-12),u_span=ur,G_span=gr),
            flow_state=[dict(id=v.contract.flow_id,Z=v.Z,Y=v.Y,N=v.N,M=v.M,epsilon=v.contract.epsilon,pending=v.pending_intervals) for v in obs.flows]))
    return result

def cost_audit(model,episode,seed):
    zrows=[];yrows=[];batches=[];windows=[]
    for t,(row,step) in enumerate(zip(episode['decisions'],episode['transitions'])):
        obs,ctx,O=restore(row);w=Window(model,obs,ctx,O);mo=w.moments();allowed=w.allowed;n=len(obs.flows);ix={v.contract.flow_id:j for j,v in enumerate(obs.flows)}
        levZ=[max(mo[a][0][2*n+j] for a in allowed)-min(mo[a][0][2*n+j] for a in allowed) for j in range(n)]
        levY=[max(mo[a][0][3*n+j] for a in allowed)-min(mo[a][0][3*n+j] for a in allowed) if O.time_masks[j] or len(allowed)==1 else None for j in range(n)]
        windows.append(dict(tick=ctx.tick,leverage_Z=levZ,leverage_Y=levY))
        ypositive=defaultdict(list)
        for label in step['vector_costs']:
            fid=label['flow_id'];j=ix[fid];avg=F(label['average_channel']);yt=F(label['time_normalized']) if label['time_normalized'] is not None else None
            if avg<=0 and (yt is None or yt<=0):continue
            start,end=label['measurement_interval'];pids=label['packet_ids']
            common=dict(seed=seed,trace=episode['trace'],step=t,action_tick=ctx.tick,flow=fid,measurement_interval=[start,end],release=label['release_tick'],legal_choices=len(allowed))
            if avg>0:
                if end<=ctx.tick or len(allowed)==1:lz=F(0);status='past_measurement' if end<=ctx.tick else 'forced_action'
                elif any(pid not in w.lookup for pid in pids) or end>w.end:lz=None;status='unknown_pending_or_not_yet_generated'
                else:
                    target=lambda s: F(sum(not s[w.lookup[pid]][2] for pid in pids))
                    q=w.expected_target(target);lz=max(q.values())-min(q.values());status='sensitive' if lz else 'insensitive'
                # Earlier observable finite-window opportunity is potential, not replay truth.
                earliest=[]
                for old in windows[:-1]:
                    if old['leverage_Z'][j]>0:earliest.append(old['tick'])
                zrows.append(dict(**common,actual_cost=avg,label_leverage=lz,status=status,future_known_cohort_leverage=levZ[j],earlier_potential_tick=earliest[-1] if earliest else None))
            if yt is not None and yt>0:
                if end<=ctx.tick or len(allowed)==1:ly=F(0);status='past_measurement' if end<=ctx.tick else 'forced_action'
                elif end<=model.optimistic_delivery(ctx.end_tick):ly=F(0);status='before_earliest_action_effect'
                elif not O.time_masks[j] or end>w.end or start<ctx.tick:ly=None;status='unknown_pending_or_interval_crosses_unobserved_past'
                else:
                    q=w.expected_target(lambda s:w.unavailable_interval(s,fid,start,end));ly=max(q.values())-min(q.values());status='sensitive' if ly else 'insensitive'
                earlier=[old['tick'] for old in windows[:-1] if old['leverage_Y'][j] is not None and old['leverage_Y'][j]>0]
                item=dict(**common,actual_cost=yt,label_leverage=ly,status=status,future_known_cohort_leverage=levY[j],earlier_potential_tick=earlier[-1] if earlier else None)
                yrows.append(item);ypositive[fid].append(item)
        if ypositive:
            statuses={r['status'] for rr in ypositive.values() for r in rr}
            batches.append(dict(seed=seed,trace=episode['trace'],step=t,labels=sum(map(len,ypositive.values())),action_sensitive='sensitive' in statuses,
                unknown=any('unknown' in s for s in statuses),statuses=sorted(statuses),earlier_potential=any(r['earlier_potential_tick'] is not None for rr in ypositive.values() for r in rr)))
    return dict(Z=zrows,Y=yrows,Y_batches=batches,window_potential=windows)

def y_roles(rows):
    result=[]
    for row in rows:
        obs,ctx,O=restore(row)
        if not any(v.Y is not None and v.Y>0 for v in obs.flows):continue
        legal=[j for j,ok in enumerate(O.legal_mask) if ok];u=row['actor']['utility'];G=row['actor']['guidance'];dy=[]
        for a in range(len(O.action_ids)):
            dy.append(float(-sum((v.Y or 0)*O.delta_U[a][j]/v.contract.period_ticks**2 for j,v in enumerate(obs.flows))))
        without=[u[j]+G[j]-dy[j] for j in range(len(u))];ga=max(legal,key=lambda j:G[j]);noy=max(legal,key=lambda j:G[j]-dy[j]);actor=max(legal,key=lambda j:u[j]+G[j]);cf=max(legal,key=lambda j:without[j])
        if len(legal)==1:reason='H_locked_or_single_legal'
        elif max(dy[j] for j in legal)==min(dy[j] for j in legal):reason='no_observable_O_time_difference'
        elif ga==noy:reason='Z_ranking_already_same_or_dominant'
        elif actor==cf:reason='utility_overrides_Y_ranking'
        else:reason='Y_independent_action_change'
        result.append(dict(tick=ctx.tick,reason=reason,time_unknown=[v.contract.flow_id for v,s in zip(obs.flows,O.time_masks) if v.Y is not None and v.Y>0 and not s],Y_span=max(dy[j] for j in legal)-min(dy[j] for j in legal)))
    return result

def main():
    torch.set_num_threads(1)
    if check_entry():raise ValueError('protected entry changed')
    model=load_model_config(require_verified_gates=False);scenarios=read(DEV);audits=[];migrations=[];causal=[];costs=[];ys=[]
    for seed in (42,7):
        a,c=load('A5',seed);a1,c1=load('A1',seed);original_hash=parameter_hash(a)
        for scenario in scenarios:
            trace=scenario['id'];saved=read(OLD/f'eval/{seed}/{trace}_A5.json')
            rs,records,runtime=simulate(scenario,RuleActor('A5',seed),c,greedy=True)
            rr=encode(audit_rows(records));m0=metrics(rs)
            ss,r1,cpu=simulate(scenario,a1,c1,greedy=True);m1=metrics(ss)
            write(f'forward/{seed}/{trace}.json',dict(rule=rr,A1=audit_rows(r1),rule_metrics=m0,A1_metrics=m1,rule_cpu_ns=runtime,A1_cpu_ns=cpu))
            # A5 states and rule states both audited; they are not conflated.
            for source,rows in (('rule',rr),('A5',saved['decisions'])):
                audits+=window_audits(model,rows,trace,seed,source)
            for policy,mm in (('A1',m1),('rule',m0),('A5',saved['metrics'])):
                for f in mm['flows']:
                    e=next(v['contract']['epsilon'] for v in saved['decisions'][0]['observation']['flows'] if v['contract']['flow_id']==f['flow'])
                    migrations.append(dict(seed=seed,trace=trace,policy=policy,flow=f['flow'],N=f['N'],M=f['M'],epsilon=e,margin=F(f['M'],f['N'])-F(e),time_excess=f['time_excess'],satisfied=f['satisfied']))
            ys.append(dict(seed=seed,trace=trace,rows=y_roles(saved['decisions'])))
            if seed==7:
                true_rule={r['tick']:r for r in rr}
                for row in saved['decisions']:
                    if true_rule[row['tick']]['action']==row['action']:continue
                    current_rule=rule_action(row)
                    same=canonical(row['observation'])==canonical(true_rule[row['tick']]['observation'])
                    sim,_,_=simulate(scenario,a,c,greedy=True,forced={row['tick']:current_rule})
                    cf=metrics(sim);actual=saved['metrics']
                    causal.append(dict(trace=trace,tick=row['tick'],actual=row['action'],independent_rule_action=true_rule[row['tick']]['action'],same_public_state=same,
                        local_rule_action=current_rule,local_diff=current_rule!=row['action'],
                        actor_minus_local_rule={k:actual[k]-cf[k] for k in ('on_time','worst_flow_miss','average_excess','time_excess','satisfied_ratio')},
                        scope='one forced legal action at actual A5 state; frozen A5 continuation; private outcome executor only'))
            print('Analysed',seed,trace,flush=True)
        for episode in range(1,7):
            old=read(OLD/f'runs/A5/{seed}/episode_{episode}.json');costs.append(dict(seed=seed,episode=episode,trace=old['trace'],**cost_audit(model,old,seed)))
        if parameter_hash(a)!=original_hash:raise ValueError('read-only actor changed')
    write('window_audits.json',audits);write('sla_margins.json',migrations);write('seed7_single_action_replays.json',causal);write('cost_controllability.json',costs);write('Y_role_classification.json',ys)
    summaries=[]
    for source in ('rule','A5'):
        for seed in (42,7):
            rows=[r for r in audits if r['source']==source and r['seed']==seed]
            summaries.append(dict(seed=seed,source=source,policies={k:regret_summary(rows,k) for k in ('H_only_first_legal','rule','actor')},
                scale=stats(r['scale']['span_ratio'] for r in rows if r['legal_choices']>1),absolute_scale=stats(r['scale']['absolute_ratio'] for r in rows if r['legal_choices']>1),
                residual_taxonomy=dict(Counter(t for r in rows if any(F(v)>0 for v in r['policies']['rule']['regret'].values()) for t in r['taxonomy']))))
    transitions=[]
    for seed in (42,7):
        for reference in ('A1','rule'):
            pairs=[]
            for r in migrations:
                if r['seed']==seed and r['policy']=='A5':
                    p=next(q for q in migrations if q['seed']==seed and q['trace']==r['trace'] and q['flow']==r['flow'] and q['policy']==reference)
                    pairs.append(dict(trace=r['trace'],flow=r['flow'],old=p['margin'],new=r['margin'],old_satisfied=p['satisfied'],new_satisfied=r['satisfied']))
            transitions.append(dict(seed=seed,reference=reference,rows=pairs,avg_satisfy_to_violate=sum(r['old']<=0<r['new'] for r in pairs),avg_violate_to_satisfy=sum(r['new']<=0<r['old'] for r in pairs),all_satisfy_to_violate=sum(r['old_satisfied'] and not r['new_satisfied'] for r in pairs),all_violate_to_satisfy=sum(not r['old_satisfied'] and r['new_satisfied'] for r in pairs)))
    cs=[]
    for seed in (42,7):
        z=[r for c in costs if c['seed']==seed for r in c['Z']];y=[r for c in costs if c['seed']==seed for r in c['Y']];yb=[r for c in costs if c['seed']==seed for r in c['Y_batches']]
        cs.append(dict(seed=seed,Z_positive_labels=len(z),Z_status=dict(Counter(r['status'] for r in z)),Y_positive_labels=len(y),Y_status=dict(Counter(r['status'] for r in y)),Y_positive_batches=len(yb),Y_sensitive_batches=sum(r['action_sensitive'] for r in yb),Y_unknown_batches=sum(r['unknown'] for r in yb),Y_earlier_potential_batches=sum(r['earlier_potential'] for r in yb),Y_role_counts=dict(Counter(r['reason'] for q in ys if q['seed']==seed for r in q['rows'])),
            Y_unknown_views=sum(bool(r['time_unknown']) for q in ys if q['seed']==seed for r in q['rows'])))
    write('summary.json',dict(windows=summaries,SLA_migration=transitions,costs=cs,seed7_differences=len(causal),
        seed7_local_differences=sum(r['local_diff'] for r in causal),seed7_same_public_state=sum(r['same_public_state'] for r in causal),
        seed7_ontime=dict(Counter('beneficial' if r['actor_minus_local_rule']['on_time']>0 else 'harmful' if r['actor_minus_local_rule']['on_time']<0 else 'neutral' for r in causal)),
        seed7_constraint=dict(Counter('beneficial' if r['actor_minus_local_rule']['average_excess']<0 else 'harmful' if r['actor_minus_local_rule']['average_excess']>0 else 'neutral' for r in causal)),
        scope='root-Q regret with optimal same-H continuation, known cohort only, NOT full episode headroom',training_steps_added=0,held_out_semantically_opened=False))
    print('Offline diagnostic replay complete',flush=True)

if __name__=='__main__':main()
