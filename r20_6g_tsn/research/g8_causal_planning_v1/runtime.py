from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from time import perf_counter_ns
from unittest.mock import patch
from ..g8_load_drift_v1 import runtime as old
from ..g8_planning_value_v1.model import Window
from ..g8_planning_value_v1.solver import Graph,Limit,joint
from ..g8_relation_table_v1_2.run import restore
from ..g8_three_arm_mvp_v1.core import write,sha,ROOT
from ..g8_public_contract_rule_v1.run import rational
from ..stage8c4g.exact import calendar_after
from ...baselines.base_scheduler import choose

BASE_SCHEDULER=old.Scheduler
METHODS=('causal_EDF12','causal_joint12')


def coin(index,decision):return int.from_bytes(sha256(f'G8-causal-plan-v1|{index}|{decision}'.encode()).digest()[:8],'big')


class Controller:
    name='causal bounded planning diagnosis';complexity='three refreshes, original recent fallback'
    def __init__(self,observer,model,horizon,method,index,folder):
        self.inner=BASE_SCHEDULER(observer,model,'recent',horizon)
        self.model,self.horizon,self.method,self.index,self.folder=model,horizon,method,index,folder
        self.rows=[];self.plans=[];self.start=None;self.plan=None

    def refresh(self,row,baseline,decision):
        obs,ctx=restore(row['observation'],row['context']);record=dict(plan_id=len(self.plans),decision=decision,tick=ctx.tick,
            observation=row['observation'],context=row['context'],history=row['history'],baseline_action=baseline,
            public_session_end=self.horizon,status='unstarted')
        start=perf_counter_ns();self.plan=None
        try:
            bare=Window(self.model,obs,ctx,[],12,self.horizon)
            ff,sources=old.forecast(row['history'],obs.flows,ctx.tick,bare.ops[11].start_tick,self.horizon,'recent')
            record.update(forecasts=ff,forecast_sources=sources)
            p=Window(self.model,obs,ctx,ff,12,self.horizon)
            if self.method=='causal_EDF12':
                vv=p.calculate();a=old.am.choose_action(p,vv,ctx)
                record.update(status='EDF_ready',action=a,vectors=rational(vv),end=p.end,nodes=p.calls)
                self.plans.append(record);record['planning_ns']=perf_counter_ns()-start;return a
            g=Graph(p)
            first=None if baseline=='idle' else p.ids.index(baseline)
            reference=g.evaluate(lambda n,node:first if node['k']==0 else p.edf_action(node['k'],node['state']))
            result=joint(g,reference)
            record.update(status='joint_ready' if result.get('candidate_exact_joint') else 'joint_not_verified',
                reference=rational(reference),joint=rational(result),end=p.end,states=len(g.nodes),state_actions=g.actions_count)
            record['planning_ns']=perf_counter_ns()-start
            path=self.folder/'plan_graphs'/f"tape{self.index}_plan{record['plan_id']}.json.gz";g.dump(path)
            record.update(graph_path=path.relative_to(ROOT).as_posix(),graph_sha256=sha(path))
            if result.get('candidate_exact_joint'):
                self.plan=dict(p=p,g=g,probabilities=result['candidate_policy'],plan_id=record['plan_id'],decision=decision)
        except (Limit,AssertionError) as exc:
            record.update(status='fallback_limit_or_model',reason=repr(exc),planning_ns=perf_counter_ns()-start)
        self.plans.append(record);return None

    def planned(self,row,decision,u):
        if self.plan is None:return None,'no_verified_plan'
        plan=self.plan;p=plan['p'];g=plan['g'];k=decision-plan['decision']
        if k>=p.depth:return None,'plan_expired'
        obs,ctx=restore(row['observation'],row['context'])
        assert ctx.tick==p.ops[k].start_tick
        ids={(q['flow_id'],q['generation']):q['packet_id'] for q in row['history']}
        tx={};fb={}
        for pid,t,op in ctx.service_history:tx.setdefault(pid,[]).append(t)
        for f in ctx.feedback_history:fb[f.packet_id]=f
        state=[]
        for q in p.pp:
            pid=ids.get((q.flow_id,q.generation));served=tx.get(pid,[]);a=len(served);f=fb.get(pid)
            if a and (f is None or f.attempt<a):return None,'ACK_not_released'
            ok=bool(f and f.success);ready=q.ready
            if f and not f.success:ready=f.tick+self.model.preparation_ticks
            d=-1
            if ok:
                op=next(calendar_after(self.model,served[-1],served[-1]));d=self.model.optimistic_delivery(op.end_tick)
            state.append((a,ready,ok,d))
        canonical=p.canonical(k,tuple(state));n=g.index.get((k,canonical))
        if n is None:return None,'observed_state_outside_plan'
        aa=plan['probabilities'].get(n,[(g.policy[n],F(1))]);threshold=F(u,1<<64);s=F(0);action=aa[-1][0]
        for a,w in aa:
            s+=w
            if threshold<s:action=a;break
        if action is None:return 'idle','planned'
        q=p.pp[action];pid=ids.get((q.flow_id,q.generation))
        if pid is None:return None,'forecast_packet_unavailable'
        return pid,'planned'

    def select(self,ctx):
        begin=perf_counter_ns();self.inner.select(ctx);base=self.inner.rows[-1];j=len(self.rows);baseline=base['action']
        if self.method!='disabled' and self.start is None and ctx.tick>=32*self.model.ticks_per_ms and sum(base['legal'])>=2:self.start=j
        inside=self.start is not None and 0<=j-self.start<12
        action=baseline;reason='outside_window';refresh_id=None;u=coin(self.index,j)
        if inside:
            local=j-self.start
            if local%4==0:
                proposed=self.refresh(base,baseline,j);refresh_id=self.plans[-1]['plan_id']
                if self.method=='causal_EDF12':
                    if proposed is not None:action=proposed;reason='EDF_refresh'
                    else:reason='EDF_refresh_fallback'
            if self.method=='causal_EDF12' and local%4:
                cp={q.packet_id:q.deadline_tick for q in ctx.candidates}
                aa=[a for a,b in zip(base['actions'],base['legal']) if b]
                action=min(aa,key=lambda a:(cp.get(a,10**30),a));reason='EDF_tail'
            elif self.method=='causal_joint12':
                proposed,reason=self.planned(base,j,u)
                if proposed is not None:action=proposed
            legal={a for a,b in zip(base['actions'],base['legal']) if b}
            if action not in legal:action=baseline;reason='actual_H_fallback'
        row=dict(base,action=action,baseline_action=baseline,intervention=inside,selection_reason=reason,
            refresh_id=refresh_id,active_plan_id=self.plan['plan_id'] if self.plan else None,
            internal_policy_coin64=u,online_ns=perf_counter_ns()-begin)
        self.rows.append(row)
        return choose(ctx,next((q for q in ctx.candidates if q.packet_id==action),None),self.method)


def trial(tape,method,index,folder):
    controller=[]
    def factory(observer,model,_method,horizon,future=None,assignment=None,shadow=False):
        assert future is None and assignment is None
        c=Controller(observer,model,horizon,method,index,folder);controller.append(c);return c
    assert 'tape' not in factory.__code__.co_freevars
    with patch.object(old,'Scheduler',factory):tr=old.trial(tape,'recent')
    c=controller[0];tr.update(method=method,planning_records=c.plans,intervention_start=c.start,
        planner_has_future_arrival_capability=False,policy_internal_coin_independent_of_decode_coordinates=True)
    return tr
