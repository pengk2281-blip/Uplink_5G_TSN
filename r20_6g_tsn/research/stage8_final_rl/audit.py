"""Finite forward-only scale, natural-pair and compression census."""
import ast
import copy
import gzip
import hashlib
import math
import pickle
import statistics as st
from collections import Counter, defaultdict
from fractions import Fraction as F
from time import perf_counter_ns
from rl_training.stage8c4n_learning import Learner, pack, torch
from ..stage8c4n.runtime import run
from ..stage8c4n.structure import safety, features
from ..stage8c4n.benchmark import student_forward
from ..stage8c4n.analyze import ni, num, KEYS, adverse, endpoint
from ..stage8c4h.runtime import LeanReportedSimulator, rule_action, guidance
from ..stage8c4h.replay import tape
from ..stage8c4j.runtime import metrics
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ...structured_rl.contracts import load_settings
from ...model.config import load_model_config
from ...model.event_engine import EventType
from ...baselines.base_scheduler import choose
from ..stage8c4.common import public_scenario
from .common import *

def digest(x):return hashlib.sha256(canonical(x)).hexdigest()
def percentile(xs,p):
    xs=sorted(xs);i=(len(xs)-1)*p;k=int(i)
    return xs[k]+(xs[min(k+1,len(xs)-1)]-xs[k])*(i-k)
def stats(xs):return dict(mean_ns=st.mean(xs),p95_ns=percentile(xs,.95),n=len(xs))

def scale_scenarios(c):
    template=next(s for s in read(TRACES) if s['id']==c['scale_source'])
    horizon=c['scale_A_periods']*load_settings()['contracts']['A']['period_ticks']
    sources={k:[p for p in template['packets'] if p['flow_id']==k+'0' and p['generation_tick']<horizon] for k in ('A','B')}
    out=[]
    for n in c['flow_scales']:
        for na in sorted({max(1,min(n-1,round(n*f))) for f in c['A_fractions']}):
            sid=f'final-scale/N{n}-A{na}-B{n-na}';cc=[];pp=[];tb={}
            for kind,count in [('A',na),('B',n-na)]:
                for j in range(count):
                    fid=f'{kind}{j}';cc.append(dict(flow_id=fid,contract=kind))
                    for i,p in enumerate(sources[kind]):
                        pid=f'{sid}/{fid}/{i}';q=dict(p,flow_id=fid,ue_id=fid,packet_id=pid)
                        pp.append(q);tb[pid]=template['private_TB_outcomes'][p['packet_id']]
            out.append(dict(id=sid,contracts=cc,packets=pp,private_TB_outcomes=tb,horizon_ticks=horizon,
                source=template['id'],N=n,A=na,correlated_template_TB=True))
    return out

def matched_timing(records,model,learners,c):
    active=[r for r in records if r['ctx'].candidates]
    chosen=[active[round(j*(len(active)-1)/(c['timing_states']-1))] for j in range(c['timing_states'])]
    calc=OptimizedJointOpportunity(model);tt=[];ss={k:[] for k in learners};fw={k:[] for k in learners};work=[]
    packed={}
    for i,r in enumerate(chosen):
        ob,ct=r['obs'],r['ctx'];O=calc.calculate(ob,ct)
        work.append(dict(nodes=O.nodes,branches=O.branches,flows=len(ob.flows),packets=len(ob.packets),candidates=len(ct.candidates)))
        for key,l in learners.items():
            student_forward(l.policy,model,ob,ct,key[0]);v=safety(model,ob,ct)
            ff,m=features(model,ob,ct,v,key[0]);packed[i,key]=pack([dict(features=ff,mask=m)])
    for _ in range(c['timing_repeats']):
        for i,r in enumerate(chosen):
            ob,ct=r['obs'],r['ctx'];t=perf_counter_ns();O=calc.calculate(ob,ct);rule_action('B4',ob,O,ct)
            tt.append(perf_counter_ns()-t+r['refresh_ns'])
            for key,l in learners.items():
                t=perf_counter_ns();student_forward(l.policy,model,ob,ct,key[0]);ss[key].append(perf_counter_ns()-t+r['refresh_ns'])
                x,p,m=packed[i,key];t=perf_counter_ns()
                with torch.no_grad():l.policy(x,p,m)
                fw[key].append(perf_counter_ns()-t)
    rows=[]
    for key,x in ss.items():
        rows.append(dict(variant=key[0],seed=key[1],teacher=stats(tt),student=stats(x),forward_only=stats(fw[key]),
            mean_speedup=st.mean(tt)/st.mean(x),p95_speedup=percentile(tt,.95)/percentile(x,.95)))
    return dict(rows=rows,work=work,observer_cost_measured_and_added_equally=True,student_online_O_calls=0)

def scale(c,model,learners):
    out=[];timed={k:l for k,l in learners.items() if k[0] in ('B4','B5')}
    scenarios=scale_scenarios(c);write('scale_scenarios.json',scenarios)
    for s in scenarios:
        sim,records,_=run(s,'B0');ref=metrics(sim)
        row=dict(config=s['id'],N=s['N'],A=s['A'],teacher=ref,timing=matched_timing(records,model,timed,c),students=[],
            max_candidates=max(len(r['ctx'].candidates) for r in records),max_public_packets=max(len(r['obs'].packets) for r in records))
        for (v,seed),l in learners.items():
            sim,rr,_=run(s,v,l);met=metrics(sim)
            row['students'].append(dict(variant=v,seed=seed,metrics=met,NI=ni(met,ref,c),online_O_calls=sim.scheduler.online_exact_calls,
                H_errors=sum(not r['view'].h_mask[r['action_index']] for r in rr),full_FLUSH=sim.now>sim.tail_accounting_tick>=s['horizon_ticks']))
        write('scale/'+s['id'].split('/')[-1]+'.json',row);out.append(row)
        print('Scale complete',s['id'],'NI B4',sum(q['NI'] for q in row['students'] if q['variant']=='B4'),'/3',flush=True)
    # Source complexity is stable code size, not an estimate of branch execution count.
    paths=[ROOT/'structured_rl/optimized_opportunity.py',ROOT/'research/stage8c4g/exact.py',ROOT/'research/stage8c4h/runtime.py']
    complexity={p.relative_to(REPO).as_posix():dict(sha=sha(p),AST_branch_nodes=sum(isinstance(n,(ast.If,ast.IfExp,ast.For,ast.While)) for n in ast.walk(ast.parse(p.read_text(encoding='utf-8'))))) for p in paths}
    small=st.mean(q['timing']['rows'][0]['teacher']['mean_ns'] for q in out if q['N']==2)
    large=st.mean(q['timing']['rows'][0]['teacher']['mean_ns'] for q in out if q['N']==8)
    b4ni=all(q['NI'] for r in out for q in r['students'] if q['variant']=='B4')
    cost=lambda v:all(q['mean_speedup']>=c['scalability']['mean_speedup'] and q['p95_speedup']>=c['scalability']['p95_speedup'] for r in out if r['N']==8 for q in r['timing']['rows'] if q['variant']==v)
    bcni=all(q['NI'] for r in out for q in r['students'] if q['variant']=='B5')
    result=dict(rows=out,source_complexity=complexity,rule_hand_designed_tunable_coefficients=0,
        fixed_rule_settings=load_settings()['opportunity'],rule_redesigns=0,policy_parameters=2305,policy_feature_dim_per_action=27,
        pooled_dim=27,max_actions=9,policy_redesigns=0,N2_to_N8_teacher_time_factor=large/small,
        B4_all_NI=b4ni,B4_speed_pass=cost('B4'),BC_all_NI=bcni,BC_speed_pass=cost('B5'),
        Scalability_Benefit=large/small>=c['scalability']['teacher_growth_factor'] and b4ni and cost('B4') and not(bcni and cost('B5')),
        runs=len(out)*(1+len(learners)),not_large_scale_certification=True,load_scale_confounding=True,shared_tape_correlations=True)
    write('N1_scalability.json',result);return result

def generalization(c):
    old=read(PRE/'analysis.json');split=read(ROOT/'configs/stage8c4n.json');rows=[];comparison=[]
    refs={sid:read(PRE/'teacher'/f'{sid.split("/")[-1]}.json')['metrics'] for sid in split['train']+split['validation']}
    rows.append(dict(variant='B0',train=endpoint([dict(metrics=refs[s]) for s in split['train']]),validation=endpoint([dict(metrics=refs[s]) for s in split['validation']])))
    qualified=[]
    for v in c['variants']:
        seedrows=[]
        for seed in c['seeds']:
            rr=[read(PRE/v/f'seed{seed}'/f'eval6_{sid.split("/")[-1]}.json') for sid in split['train']+split['validation']]
            a=endpoint([r for r in rr if r['split']=='train']);b=endpoint([r for r in rr if r['split']=='validation'])
            seedrows.append(dict(seed=seed,train=a,validation=b,validation_minus_train={k:b[k]-a[k] for k in KEYS}))
        rows.append(dict(variant=v,seeds=seedrows,train={k:st.mean(r['train'][k] for r in seedrows) for k in KEYS},validation={k:st.mean(r['validation'][k] for r in seedrows) for k in KEYS}))
    for sid in split['validation']:
        ss=[]
        for seed in c['seeds']:
            rl=read(PRE/'B4'/f'seed{seed}'/f'eval6_{sid.split("/")[-1]}.json')['metrics']
            bc=read(PRE/'B5'/f'seed{seed}'/f'eval6_{sid.split("/")[-1]}.json')['metrics']
            ss.append(dict(seed=seed,RL_teacher_NI=ni(rl,refs[sid],c),RL_BC_NI=ni(rl,bc,c),
                excess_improvement_teacher=num(refs[sid]['average_excess'])-num(rl['average_excess']),
                excess_improvement_BC=num(bc['average_excess'])-num(rl['average_excess'])))
        good=all(q['RL_teacher_NI'] and q['RL_BC_NI'] and min(q['excess_improvement_teacher'],q['excess_improvement_BC'])>=c['generalization']['primary_average_excess_superiority'] for q in ss)
        comparison.append(dict(config=sid,seeds=ss,performance_qualified=good))
        if good:qualified.append(sid)
    result=dict(rows=rows,comparisons=comparison,train=split['train'],validation=split['validation'],
        frozen_rule_redesigns=0,rule_parameter_searches=0,contract_values_are_inputs=True,
        performance_qualified_configs=qualified,Generalization_Benefit=False,
        reason='same frozen F(Z,Y,H,O) applies unchanged; criterion requires actual redesign',
        historical_reanalysis_not_new_prospective_generalization=True,RL_BC_closedloop_pass=old['Closed_loop_Benefit'])
    write('N2_generalization.json',result);return result

def local_signature(ob,ct,O,model):
    ids=sorted({p.flow_id for p in ob.packets});fi={f:j for j,f in enumerate(ids)}
    pk=sorted(ob.packets,key=lambda p:p.packet_id);pi={p.packet_id:j for j,p in enumerate(pk)}
    vv={v.contract.flow_id:v for v in ob.flows};cols=[O.flow_ids.index(f) for f in ids]
    return digest(dict(contracts=[(vv[f].contract.traffic_class,vv[f].contract.period,vv[f].contract.deadline,vv[f].contract.epsilon) for f in ids],
        packets=[(fi[p.flow_id],p.generation-ct.tick,p.deadline-ct.tick,p.ready-ct.tick,p.payload,p.attempts,p.acknowledged,p.feedback_pending,
                  None if p.predicted_delivery is None else p.predicted_delivery-ct.tick,p.route) for p in pk],
        candidates=[pi[p.packet_id] for p in ct.candidates],H=O.H,legal=O.legal_mask,
        dx=[[row[j] for j in cols] for row in O.delta_X],du=[[row[j] for j in cols] for row in O.delta_U],
        phase=(ct.tick-model.cqf_phase_ticks)%model.cqf_cycle_ticks,end=ct.end_tick-ct.tick,bits=ct.budget_bits))

def debts(ob):return [float(q) for v in ob.flows for q in (v.Z, v.Y/v.contract.period if v.Y is not None else 0)]

def census(c,model,learners):
    allrows=[];pairs=[];targets={};threshold=F(c['compression']['near_tie_gap'])
    for s in read(TRACES):
        _,rr,_=run(s,'B0');counter=Counter();entropy={k:[] for k in learners};errors={k:Counter() for k in learners};groups={};found={}
        for r in rr:
            ob,ct,v=r['obs'],r['ctx'],r['view'];O=OptimizedJointOpportunity(model).calculate(ob,ct);g=guidance(ob,O)
            raw=len(v.actions);hm=sum(v.h_mask);dm=sum(v.mask);best=max(g[j] for j,ok in enumerate(v.mask) if ok)
            reasonable=sum(ok and best-g[j]<=threshold for j,ok in enumerate(v.mask))
            assert 1<=reasonable<=dm<=hm<=raw
            counter['decisions']+=1;counter['raw_slots']+=raw;counter['H_slots']+=hm;counter['dominance_slots']+=dm;counter['reasonable_slots']+=reasonable
            counter['raw_log2']+=math.log2(raw);counter['H_log2']+=math.log2(hm);counter['reasonable_log2']+=math.log2(reasonable)
            counter['nonempty']+=bool(ct.candidates);counter['raw_multiple']+=raw>1;counter['H_multiple']+=hm>1;counter['reasonable_multiple']+=reasonable>1
            counter['critical']+=v.critical;counter['high_confidence']+=not v.critical and r['gap']>threshold;counter['free']+=not v.critical and r['gap']<=threshold
            if not ct.candidates:continue
            joint=any(any(fid!=p.flow_id and (dx or du) for fid,dx,du in zip(O.flow_ids,O.delta_X[j],O.delta_U[j])) for j,a in enumerate(O.action_ids) if a!='idle' for p in ct.candidates if p.packet_id==a)
            for key,l in learners.items():
                j,logits=student_forward(l.policy,model,ob,ct,key[0]);pr=logits.softmax(-1);finite=pr>0
                entropy[key].append(float(-(pr[finite]*pr[finite].log()).sum()))
                e=errors[key];e['nonempty']+=1;e['H_error']+=not v.h_mask[j];e['last_error']+=any(n>0 and sk==0 for n,sk in v.H[:-1]) and not v.h_mask[j]
                e['O_joint_states']+=joint;e['O_joint_disagreement']+=joint and j!=r['target'];e['teacher_disagreement']+=j!=r['target']
                e['illegal_probability']+=float(sum(pr[k] for k,ok in enumerate(v.h_mask) if not ok))
            legal=[j for j,a in enumerate(O.action_ids) if a!='idle' and O.legal_mask[j]]
            if len(legal)<2:continue
            key=local_signature(ob,ct,O,model);dv=debts(ob)
            if key not in groups:groups[key]=(r,O,dv)
            elif key not in found:
                a,OA,da=groups[key]
                if sum(abs(x-y) for x,y in zip(da,dv))>=c['state_pairs']['debt_L1_min']:
                    found[key]=(a,OA,r,O)
        candidates=sorted(found.items(),key=lambda x:(x[1][0]['ctx'].tick,x[0]))[:c['state_pairs']['max_pairs_per_config']]
        targets[s['id']]=[]
        for key,(a,OA,b,OB) in candidates:
            legal=[j for j,x in enumerate(OA.action_ids) if x!='idle' and OA.legal_mask[j]][:2]
            assert OA.legal_mask==OB.legal_mask
            row=dict(config=s['id'],key=key,ticks=[a['ctx'].tick,b['ctx'].tick],actions_slots=legal,states=[])
            for r,ov in [(a,OA),(b,OB)]:
                state=dict(tick=r['ctx'].tick,debt=debts(r['obs']),public_observation_sha=digest(r['obs']),teacher_slot=r['target'],predicted_slots={})
                for k,l in learners.items():state['predicted_slots'][f'{k[0]}/seed{k[1]}']=student_forward(l.policy,model,r['obs'],r['ctx'],k[0])[0]
                row['states'].append(state);targets[s['id']].append(r['ctx'].tick)
            pairs.append(row)
        total=dict(counter);total['slot_reduction']=1-total['reasonable_slots']/total['raw_slots']
        total['compression_pass']=total['slot_reduction']>=c['compression']['significant_reduction_fraction']
        allrows.append(dict(config=s['id'],census=total,natural_pair_geometries=len(found),selected_pairs=len(candidates),
            policies=[dict(variant=k[0],seed=k[1],mean_action_entropy_nats=st.mean(v),**dict(errors[k])) for k,v in entropy.items()]))
        print('Census',s['id'], 'raw/H/G',total['raw_slots'],total['H_slots'],total['reasonable_slots'],'pairs',len(candidates),flush=True)
    write('compression.json',dict(rows=allrows,finite_census=True,not_ELR=True));write('state_pairs.json',pairs)
    write('state_targets.json',targets);return pairs,targets

class CaptureExecutor(LeanReportedSimulator):
    def __init__(self,*args,targets=(),**kwargs):
        super().__init__(*args,**kwargs);self.targets=set(targets)
    def _handle(self,event):
        if event.kind!=EventType.UL_OPPORTUNITY:return super()._handle(event)
        ctx,rejected=self._context(event);decision=self.scheduler.select(ctx)
        if event.tick in self.targets:
            attrs=[(self,k) for k in ('log','decisions','monitor_log','captured')]+[(self.scheduler,'audit'),(self.observer,'cost_ledger'),(self.observer,'report_log'),(self.transitions,'transitions'),(self.transitions,'prelude')]
            saved=[(o,k,getattr(o,k)) for o,k in attrs]
            try:
                for o,k,_ in saved:setattr(o,k,[])
                twin=copy.deepcopy(self);twin.targets=set();twin.root_targets=[]
            finally:
                for o,k,v in saved:setattr(o,k,v)
            path=OUT/'private_roots'/f'{self.scenario_id.split("/")[-1]}_{event.tick}.pkl.gz';path.parent.mkdir(parents=True,exist_ok=True)
            with gzip.open(path,'wb') as f:pickle.dump((twin,event,ctx,rejected,self.scheduler.last),f)
        self.apply_UL(event,ctx,rejected,decision)

def stable_winner(branches,c):
    winners=[]
    for rr in branches:
        a,b=rr['metrics'];d=num(a['average_excess'])-num(b['average_excess'])
        if abs(d)<c['state_pairs']['switch_primary_average_excess_margin']:return None
        w=0 if d<0 else 1
        if not ni((a,b)[w],(a,b)[1-w],c):return None
        winners.append(w)
    return winners[0] if len(set(winners))==1 else None

def predictability(pairs):
    samples=[(p['config'],s['debt'],s['winner']) for p in pairs if p['stable_switch'] for s in p['states']]
    configs=sorted({x[0] for x in samples});correct=total=0;folds=[]
    for cfg in configs:
        tr=[x for x in samples if x[0]!=cfg];te=[x for x in samples if x[0]==cfg]
        if set(x[2] for x in tr)!={0,1}:continue
        dim=max(len(x[1]) for x in samples);vec=lambda x:x+[0.]*(dim-len(x))
        means=[]
        for label in (0,1):
            xx=[vec(x[1]) for x in tr if x[2]==label]
            means.append([st.mean(v[j]/(1+abs(v[j])) for v in xx) for j in range(dim)])
        hit=0
        for _,v,y in te:
            vv=[a/(1+abs(a)) for a in vec(v)];pred=min((0,1),key=lambda k:sum((a-b)**2 for a,b in zip(vv,means[k])))
            hit+=pred==y
        correct+=hit;total+=len(te);folds.append(dict(config=cfg,correct=hit,total=len(te)))
    return dict(accuracy=correct/total if len(configs)>=2 and total else None,folds=folds,labels=total,
        scheduler_policy_updates=0,limited_diagnostic_classifier=True)

def coordination(c,model,pairs,targets):
    traces={s['id']:s for s in read(TRACES)}
    for sid,ticks in targets.items():
        if not ticks:continue
        s=traces[sid];cc,pp=public_scenario(s)
        sim=CaptureExecutor(model,cc,s['private_TB_outcomes'],horizon=s['horizon_ticks'],targets=ticks);sim.scenario_id=sid;sim.add_trace(pp);sim.run()
    completed=[];runs=0
    for pair in pairs:
        for state in pair['states']:
            path=OUT/'private_roots'/f'{pair["config"].split("/")[-1]}_{state["tick"]}.pkl.gz'
            with gzip.open(path,'rb') as f:root,event,ctx,rejected,(ob,O,_) = pickle.load(f)
            assert digest(ob)==state['public_observation_sha']
            assert local_signature(ob,ctx,O,model)==pair['key']
            state['branches']=[]
            for replica in c['state_pairs']['CRN']:
                outcomes=tape(root,replica);mm=[]
                for slot in pair['actions_slots']:
                    sim=copy.deepcopy(root);sim.outcomes._outcomes=outcomes.copy();sim.targets=set();sim.scheduler.last=None
                    a=O.action_ids[slot];decision=choose(ctx,next(p for p in ctx.candidates if p.packet_id==a),'offline two-action CRN')
                    sim.apply_UL(event,ctx,rejected,decision);sim.run();mm.append(metrics(sim));runs+=1
                state['branches'].append(dict(replica=replica,metrics=mm,outcome_sha=digest(outcomes),prefix_preserved=True))
            state['winner']=stable_winner(state['branches'],c)
        w=[s['winner'] for s in pair['states']];pair['stable_switch']=None not in w and w[0]!=w[1]
        pair['teacher_captures_switch']=pair['stable_switch'] and all(s['teacher_slot']==pair['actions_slots'][s['winner']] for s in pair['states'])
        pair['BC_captures_switch']=pair['stable_switch'] and all(s['predicted_slots'][f'B5/seed{seed}']==pair['actions_slots'][s['winner']] for s in pair['states'] for seed in c['seeds'])
        pair['uncovered_switch']=pair['stable_switch'] and not pair['teacher_captures_switch'] and not pair['BC_captures_switch']
        pair['RL_captures_switch']=pair['stable_switch'] and all(s['predicted_slots'][f'B4/seed{seed}']==pair['actions_slots'][s['winner']] for s in pair['states'] for seed in c['seeds'])
        completed.append(pair);write('N3_progress.json',dict(pairs=completed,suffix_runs=runs))
        print('State pair',pair['config'],pair['ticks'],'winners',w,'teacher covered',pair['teacher_captures_switch'],flush=True)
    counts=Counter(p['config'] for p in completed if p['uncovered_switch'] and p['RL_captures_switch']);qualified=[k for k,v in counts.items() if v>=c['state_pairs']['repeated_pairs_per_config']]
    pred=predictability(completed)
    benefit=len(qualified)>=c['state_pairs']['repeated_configs'] and pred['accuracy'] is not None and pred['accuracy']>=c['state_pairs']['predictability_min']
    result=dict(pairs=completed,suffix_runs=runs,stable_switches=sum(p['stable_switch'] for p in completed),
        teacher_captured_switches=sum(p['teacher_captures_switch'] for p in completed),uncovered_switches=sum(p['uncovered_switch'] for p in completed),
        repetition_configs=qualified,predictability=pred,Dynamic_Coordination_Benefit=benefit,
        not_global_optimality=True,not_debt_only_causality=True,two_fixed_legal_actions_only=True,continuation='frozen structured teacher',policy_updates=0)
    write('N3_coordination.json',result);return result

def main():
    if integrity():raise ValueError('frozen entry changed')
    c=read(CONFIG);torch.set_num_threads(1);model=load_model_config(require_verified_gates=False)
    learners={(v,s):Learner.load(PRE/v/f'seed{s}'/'checkpoint6.pt') for v in c['variants'] for s in c['seeds']}
    g=generalization(c);sc=scale(c,model,learners);pairs,targets=census(c,model,learners);co=coordination(c,model,pairs,targets)
    assert not integrity()
    routes=dict(N1=sc['Scalability_Benefit'],N2=g['Generalization_Benefit'],N3=co['Dynamic_Coordination_Benefit'])
    write('decision.json',dict(routes=routes,Conditional_RL_Necessity=any(routes.values()),Level1='supported as candidate',
        Level2='research rationale supported; deployment usefulness unproved',Level3=any(routes.values()),Level4=False,
        G8=False,Stage8C5_allowed=False,V3_created=False,held_out_semantic_access=False,policy_updates=0,
        scale_closedloop_runs=sc['runs'],new_teacher_census_runs=6,N3_suffix_runs=co['suffix_runs'],stop_new_RL_necessity_routes=True))
    print('Final route decisions',routes,flush=True)

if __name__=='__main__':main()
