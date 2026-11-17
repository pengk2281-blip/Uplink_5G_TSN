"""Post-execution analysis; private trace facts never enter runtime actors."""
from collections import Counter
from fractions import Fraction as F
from types import SimpleNamespace as NS
import numpy as np
from scipy.optimize import linprog
from .common import *
from ..g8_public_contract_rule_v1.run import rational
from ..g8_planning_value_v1.model import Window
from ..g8_planning_value_v1.review import SavedGraph
from ..g8_relation_table_v1_2.run import restore
from ..stage8c4h.replay import unavailable_segments,between
from ...model.config import load_model_config
from ...structured_rl.contracts import make_contract


def joint(values):
    return all(values[k]<=0 for k in ('time_excess','average_excess','worst_flow_miss','business_J')) and all(
        values[k]>=0 for k in ('on_time_ratio','satisfied_ratio'))


def optimistic(records,omit=None):
    ids=sorted({(r['group'],r['index']) for r in records if r['group'] in ('old','fresh') and (r['group'],r['index'])!=omit})
    lookup={(r['group'],r['index'],r['method']):{k:F(v) for k,v in r['values'].items()} for r in records}
    sides=('average_excess','worst_flow_miss','on_time_ratio','satisfied_ratio');signs=(1,1,-1,-1)
    methods=('recent','EDF','coin');n=len(ids);cost=[];side=[]
    for group,i in ids:
        b=lookup[group,i,'recent']
        for method in methods:
            v=lookup[group,i,method]
            cost.append(100*(v['time_excess']-b['time_excess'])/n)
            side.append([100*s*(v[k]-b[k])/n for k,s in zip(sides,signs)])
    eq=np.zeros((n,3*n))
    for i in range(n):eq[i,3*i:3*i+3]=1
    result=linprog(np.asarray([float(v) for v in cost])*1e6,A_ub=np.asarray(side,dtype=float).T*1e6,
        b_ub=np.zeros(4),A_eq=eq,b_eq=np.ones(n),bounds=(0,None),method='highs',options={'time_limit':3.})
    answer=dict(n=n,numerical_status=int(result.status),hindsight_only=True,
        scope='three complete public probes only; not a bound on all multi-action RL',omitted=omit)
    if result.status!=0:return dict(answer,exact_feasible=False,unknown=True)
    masses=[]
    for i in range(n):
        w=[F(float(x)).limit_denominator(10**12) for x in result.x[3*i:3*i+3]]
        assert min(w)>=0 and sum(w)>0
        masses.extend(x/sum(w) for x in w)
    constraint=[sum(masses[j]*side[j][k] for j in range(3*n)) for k in range(4)]
    gain=-sum(w*c for w,c in zip(masses,cost))
    return dict(answer,exact_feasible=all(v<=0 for v in constraint),unknown=False,
        time_gain_pp=gain,constraint_deltas_pp=dict(zip(sides,constraint)),masses=masses,ids=ids)


def actual_prefix(tr,end):
    contracts={fid:make_contract(fid,fid[0]) for fid in ('A0','A1','B0','B1')}
    fake=NS(observer=NS(contracts=contracts),packets={q['packet_id']:NS(flow_id=q['flow'],on_time=q['on_time'],
        delivery_tick=q['delivery'],deadline_tick=q['deadline']) for q in tr['packet_outcomes']})
    avg=time=F(0);rates=[];missed=satisfied=0;counts={}
    for fid,c in contracts.items():
        pp=[q for q in tr['packet_outcomes'] if q['flow']==fid and q['deadline']<=end]
        assert pp
        m=sum(not q['on_time'] for q in pp);r=F(m,len(pp));counts[fid]=len(pp)
        avg+=max(F(0),r-c.epsilon)/4;rates.append(r);missed+=m;ok=r<=c.epsilon
        if c.has_time:
            u=between(unavailable_segments(fake,fid,end),0,end)
            time+=max(F(0),F(u,end)-c.eta)/2;ok=ok and F(u,end)<=c.eta
        satisfied+=ok
    return dict(cost=(avg,time,max(rates),F(missed),1-F(satisfied,4)),counts=counts)


def model_gap(tr,plan,tape):
    model=load_model_config(require_verified_gates=False);obs,ctx=restore(plan['observation'],plan['context'])
    p=Window(model,obs,ctx,plan['forecasts'],12,plan['public_session_end']);g=SavedGraph(ROOT/plan['graph_path'],p)
    signature={q['packet_id']:(q['flow_id'],q['generation_tick']) for q in tape['packets']}
    mapped={(q.flow_id,q.generation):j for j,q in enumerate(p.pp)}
    actual={(q['flow_id'],q['generation_tick']) for q in tape['packets'] if ctx.tick<q['generation_tick']<=p.ops[11].start_tick}
    forecast={(q['flow_id'],q['generation']) for q in plan['forecasts']}
    root=plan['decision'];rows=tr['actions'][root:root+12];n=g.root;matched=0;path_cost=None;reason='complete'
    for k,row in enumerate(rows):
        a=None if row['action']=='idle' else mapped.get(signature[row['action']],'unmodeled')
        if a=='unmodeled':reason='actual_action_on_unmodeled_packet';break
        node=g.nodes[n]
        if a not in dict(node['actions']):reason='actual_action_outside_model_H';break
        options=p.children(k,node['state'],a)
        if a is not None:
            attempt=next(q for q in tr['radio_attempts'] if q['packet_id']==row['action'] and q['tx_start_tick']==row['tick'])
            options=[q for q in options if q[1][a][2]==attempt['success']]
        assert len(options)==1
        _,state=options[0];canon=p.canonical(k+1,state)
        if k+1==12:
            value=p.metrics(canon);n=next(z for _,z in dict(node['actions'])[a] if g.nodes[z]['cost']==value)
            path_cost=value
        else:n=g.index[k+1,canon]
        matched+=1
    actual_at_end=actual_prefix(tr,p.end)
    tail=[r for r in tr['actions'][root+12:] if r['tick']<=p.end and r['action']!='idle']
    return dict(forecasts=len(forecast),actual_arrivals=len(actual),forecast_missed=len(actual-forecast),
        forecast_false_positive=len(forecast-actual),matched_real_action_prefix=matched,model_path_status=reason,
        fixed_path_model_cost=path_cost,model_end=p.end,full_accounting_end=tr['metrics']['accounting_tick'],
        actual_prefix_cost_at_model_end=actual_at_end,
        model_settled_counts={v.contract.flow_id:v.N+p.q[i] for i,v in enumerate(obs.flows)},
        tail_nonidle_before_model_end=len(tail),selection_reasons=dict(Counter(r['selection_reason'] for r in rows)),
        warning='conditional expectation, realized surrogate path and full real task are distinct; no bias estimate from one draw')


def main():
    assert read(OUT/'review.json')['passed']
    records=read(OUT/'records.json');core=[r for r in records if r['group'] in ('old','fresh')]
    means={};improving=[];coordinate=[]
    for group,n in (('old',40),('fresh',16)):
        rr=[r for r in core if r['group']==group]
        lookup={(r['index'],r['method']):{k:F(v) for k,v in r['values'].items()} for r in rr}
        means[group]={method:{k:sum(lookup[i,method][k] for i in range(n))*100/n for k in KEYS} for method in ('recent','EDF','coin')}
        for i in range(n):
            delta={method:{k:100*(lookup[i,method][k]-lookup[i,'recent'][k]) for k in KEYS} for method in ('EDF','coin')}
            best=max(F(0),*(-d['time_excess'] for d in delta.values()))
            row=dict(group=group,index=i,best_time_gain_pp=best,delta_pp=delta,
                any_joint_improvement=any(joint(d) and d['time_excess']<0 for d in delta.values()))
            coordinate.append(row)
            if best>0:improving.append((group,i))
    best=max(coordinate,key=lambda r:r['best_time_gain_pp']);omit=(best['group'],best['index'])
    space=optimistic(core);loo=optimistic(core,omit)
    gaps=[];tapes=read(OLD)
    plans={i:read(BASE/'artifacts/g8_causal_planning_v1/runs/causal_joint12'/f'tape{i}.json')['planning_records'] for i in (0,39)}
    for case in read(S0/'cases.json'):
        i=case['index'];pid=case['plan_id'];plan=plans[i][pid];rr={}
        for method in ('reference','candidate'):
            path=OUT/'runs'/f'model_plan{pid}'/method/f'tape{i}.json.gz'
            tr=load(path);rr[method]=dict(values=from_packets(tr['packet_outcomes'],tr['metrics']),gap=model_gap(tr,plan,tapes[i]))
        gain=100*(rr['reference']['values']['time_excess']-rr['candidate']['values']['time_excess'])
        prefix_gain=100*(rr['reference']['gap']['actual_prefix_cost_at_model_end']['cost'][1]-rr['candidate']['gap']['actual_prefix_cost_at_model_end']['cost'][1])
        gaps.append(dict(index=i,plan_id=pid,model_expected_gain_pp=case['feasible_time_gain_pp'],
            actual_full_gain_pp=gain,actual_prefix_gain_at_model_end_pp=prefix_gain,methods=rr))
    review=read(OUT/'review.json')
    checks=dict(interface_ready=review['passed'] and review['live_changed_state_exercised'] and review['multi_action_exercised'],
        multiple_positive_coordinates=len(improving)>=2,new_positive_coordinate=any(g=='fresh' for g,_ in improving),
        material_joint_space=space.get('exact_feasible',False) and F(space.get('time_gain_pp',0))>=F(1,100),
        survives_best_coordinate_removal=loo.get('exact_feasible',False) and F(loo.get('time_gain_pp',0))>0)
    admitted=all(checks.values())
    costs=[r['seconds'] for r in records if not r['reused']]
    proposed_seconds=580*max(costs)*1.25
    decision=dict(interface_ready=checks['interface_ready'],small_RL_training_admitted=admitted,
        checks=checks,positive_coordinates=improving,fresh_positive_coordinates=sum(g=='fresh' for g,_ in improving),
        best_coordinate=omit,new_training_updates=0,new_complete_runs=146,old_branch_remains_stopped=True,
        model_based_upper_bound_valid_for_real_task=False,model_free_real_terminal_feedback_required=True,
        minimum_conditional_training_budget=dict(seeds=[42,43,44],arms=['no_explicit_VQ','VQ_state'],
            training_episodes_per_model=64,total_training_episodes=384,max_complete_runs=580,
            conservative_wall_seconds=proposed_seconds,max_wall_seconds=1800,
            note='only proposed; not executed; no independent-advantage or near-optimality claim'),G8_original=False)
    write(OUT/'means.json',rational(means));write(OUT/'coordinate_effects.json',rational(coordinate))
    write(OUT/'space_diagnostic.json',rational(dict(all56=space,without_best=loo)))
    write(OUT/'model_gap.json',rational(gaps));write(OUT/'decision.json',rational(decision))
    print(rational(decision),flush=True)


if __name__=='__main__':main()
