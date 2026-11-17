"""Shared frozen event wrapper; O-free student select, post-trajectory audit."""
from collections import Counter
from time import perf_counter_ns
from fractions import Fraction as F
from rl_training.stage8c4n_learning import torch
from .structure import safety, features, label, vq_target, signature
from .common import public_scenario
from ..stage8c4h.runtime import LeanReportedSimulator, guidance, rule_action
from ..stage8c4j.runtime import metrics
from ...baselines.base_scheduler import choose
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ...model.config import load_model_config
from rl_training.stage8c4n_learning import pack

def teacher_label(model,obs,ctx,view,calculator=None):
    O=(calculator or OptimizedJointOpportunity(model)).calculate(obs,ctx)
    assert O.H==view.H and O.legal_mask==view.h_mask
    action=rule_action('B4',obs,O,ctx)
    assert view.mask[view.actions.index(action)], 'analytical dominance contradicted exact teacher'
    target,w,region,gap=label(view,ctx,guidance(obs,O))
    assert view.actions[target]==action
    return target,w,region,gap,O

class Scheduler:
    name='Stage8C4N bounded public policy';complexity='public H + tiny network'
    def __init__(self,observer,model,variant,learner=None,*,greedy=True):
        self.observer=observer;self.model=model;self.variant=variant;self.learner=learner;self.greedy=greedy
        self.records=[];self.audit=[];self.last=None
        self.calculator=OptimizedJointOpportunity(model) if variant=='B0' else None
        self.online_exact_calls=0

    def select(self,ctx):
        begin=perf_counter_ns();obs=self.observer.refresh(ctx);refresh=perf_counter_ns()-begin
        if self.variant=='B0':
            O=self.calculator.calculate(obs,ctx);self.online_exact_calls+=1
            action=rule_action('B4',obs,O,ctx)
            elapsed=perf_counter_ns()-begin
            view=safety(self.model,obs,ctx);target,w,region,gap=label(view,ctx,guidance(obs,O))
            assert view.actions[target]==action and O.H==view.H and O.legal_mask==view.h_mask
            ff,mask=features(self.model,obs,ctx,view,'B4');idx=target;logp=0.
        else:
            view=safety(self.model,obs,ctx,use_dominance=self.variant not in ('B1','B2'))
            ff,mask=features(self.model,obs,ctx,view,self.variant)
            numerical=dict(features=ff,mask=mask);x,p,m=pack([numerical])
            with torch.no_grad():
                logits=self.learner.policy(x,p,m)[0,:len(mask)]
                probs=logits.softmax(-1)
                if self.greedy:
                    winners=[j for j,v in enumerate(logits) if v==logits.max()]
                    cp={p.packet_id:p for p in ctx.candidates}
                    idx=min(winners,key=lambda j:(cp[view.actions[j]].deadline_tick if view.actions[j]!='idle' else 10**30,view.actions[j]))
                else:idx=int(torch.multinomial(probs,1,generator=self.learner.action_rng))
                logp=float(probs[idx].log())
            action=view.actions[idx];elapsed=perf_counter_ns()-begin
            target=w=region=gap=None
        row=dict(obs=obs,ctx=ctx,view=view,features=ff,mask=mask,action=action,action_index=idx,logp=logp,
            target=target,weight=w,region=region,gap=gap,inference_ns=elapsed,refresh_ns=refresh)
        self.records.append(row);self.last=(obs,None,ctx)
        self.audit.append(dict(action=action))
        return choose(ctx,next((p for p in ctx.candidates if p.packet_id==action),None),self.name)

def run(s,variant,learner=None,*,greedy=True):
    model=load_model_config(require_verified_gates=False);cc,pp=public_scenario(s)
    sim=LeanReportedSimulator(model,cc,s['private_TB_outcomes'],horizon=s['horizon_ticks'])
    sim.scheduler=Scheduler(sim.observer,model,variant,learner,greedy=greedy)
    sim.add_trace(pp);start=perf_counter_ns();sim.run();elapsed=perf_counter_ns()-start
    assert len(sim.scheduler.records)==len(sim.transitions.transitions)
    assert sim.tail_accounting_tick>=s['horizon_ticks'] and sim.now>sim.tail_accounting_tick
    return sim,sim.scheduler.records,elapsed

def annotate(records,model,variant,*,full=True):
    calc=OptimizedJointOpportunity(model) if full else None
    for r in records:
        if full:
            t,w,region,gap,O=teacher_label(model,r['obs'],r['ctx'],r['view'],calc)
            r['joint']=any(any(i!=p.flow_id and (dx!=0 or du!=0) for i,dx,du in zip(O.flow_ids,O.delta_X[j],O.delta_U[j]))
                for j,a in enumerate(O.action_ids) if a!='idle' for p in r['ctx'].candidates if p.packet_id==a)
            g=guidance(r['obs'],O);r['regret']=float(g[t]-g[r['action_index']])
        else:t,w,region,gap=vq_target(r['obs'],r['ctx'],r['view'])
        r.update(target=t,weight=w,region=region,gap=gap)

def summary(sim,records,collection_ns,*,audit=True):
    if audit: annotate(records,sim.config,sim.scheduler.variant)
    met=metrics(sim);counts=Counter();thirdcounts=[Counter() for _ in range(3)];frames=[];cumulative=[];Zsum=Ysum=0.;maxZ=maxY=0.
    for j,r in enumerate(records):
        view=r['view'];obs=r['obs'];idx=r['action_index'];nonempty=bool(r['ctx'].candidates)
        counts['decisions']+=1;counts['nonempty']+=int(nonempty)
        counts['H_errors']+=int(not view.h_mask[idx]);counts['dominance_errors']+=int(view.dominance is not None and idx!=view.dominance)
        last=any(n>0 and sk==0 for n,sk in view.H[:-1])
        retry=not last and any(n==2 and sk<2 for n,sk in view.H[:-1])
        counts['last_states']+=int(last);counts['last_errors']+=int(last and not view.h_mask[idx])
        counts['retry_states']+=int(retry);counts['retry_errors']+=int(retry and not view.h_mask[idx])
        counts['critical_states']+=int(view.critical);counts['critical_errors']+=int(view.critical and not view.mask[idx])
        if r['target'] is not None:
            disag=int(idx!=r['target']);counts['disagreement']+=disag
            counts['high_regret_states']+=int(r['gap']>F(1,20))
            counts['high_regret_disagreement']+=int(disag and r.get('regret',0)>.05)
            counts['joint_states']+=int(r.get('joint',False));counts['joint_disagreement']+=int(disag and r.get('joint',False))
            third=min(2,3*j//len(records));thirdcounts[third]['nonempty']+=int(nonempty)
            thirdcounts[third]['disagreements']+=disag
            thirdcounts[third]['high_regret_disagreement']+=int(disag and r.get('regret',0)>.05)
        zs=sum(float(v.Z) for v in obs.flows);ys=sum(float(v.Y) for v in obs.flows if v.Y is not None)
        Zsum+=zs;Ysum+=ys;maxZ=max(maxZ,zs);maxY=max(maxY,ys)
        if nonempty: frames.append(dict(signature=signature(obs,r['ctx'],view),third=min(2,3*j//len(records))))
        if j%(max(1,len(records)//24))==0:
            cumulative.append(dict(tick=r['ctx'].tick,Z_sum=zs,Y_ticks_sum=ys,N=sum(v.N for v in obs.flows),M=sum(v.M for v in obs.flows)))
    cost=sim.observer.cost_ledger
    posz=sum(max(0,float(q['average_channel'])) for q in cost)
    posy=sum(max(0,float(q['time_channel'])) for q in cost if q['time_channel_mask'])
    return dict(metrics=met,structure=dict(counts),structure_thirds=[dict(q) for q in thirdcounts],
        debt=dict(sum_t_Z=Zsum,sum_t_Y_ticks=Ysum,max_total_Z=maxZ,max_total_Y_ticks=maxY,
                  final_Z=sum(float(q['Z']) for q in sim.observer._flows.values()),
                  final_Y_ticks=sum(float(q['Y']) for q in sim.observer._flows.values() if q['Y'] is not None)),
        exploration=dict(positive_average_cost=posz,positive_time_cost_ticks=posy,
                         misses=met['misses'],unavailable_ticks=sum(q['U'] for q in sim.observer._flows.values()),
                         SLA_excess=met['average_excess'],availability_excess=met['time_excess']),
        cumulative=cumulative,state_distribution=dict(Counter(q['signature'] for q in frames)),
        state_distribution_thirds=[dict(Counter(q['signature'] for q in frames if q['third']==j)) for j in range(3)],
        student_online_exact_calls=sim.scheduler.online_exact_calls if sim.scheduler.variant!='B0' else 0,
        teacher_online_exact_calls=sim.scheduler.online_exact_calls if sim.scheduler.variant=='B0' else 0,
        inference_ns=[r['inference_ns'] for r in records],collection_ns=collection_ns,
        post_trajectory_O_audit=bool(audit),full_FLUSH=True,
        action_hash=__import__('hashlib').sha256(str([(r['ctx'].tick,r['action']) for r in records]).encode()).hexdigest())
