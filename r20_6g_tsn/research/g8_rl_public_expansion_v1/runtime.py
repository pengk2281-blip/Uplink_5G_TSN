from fractions import Fraction as F
from hashlib import sha256
import json
from time import perf_counter_ns
from unittest.mock import patch
from scipy.optimize import linprog as scipy_linprog

from .model import PublicExpansion,RemainingWindow,BoundedGraph,Limit
from ..g8_rl_real_interface_v1.runtime import PublicRequest,validate,accepted
from ..g8_load_drift_v1 import runtime as old
from ..g8_rl_frontier_v1 import exact
from ..g8_three_arm_mvp_v1.core import ROOT,sha
from ..g8_public_contract_rule_v1.run import rational
from ..stage8c4g.exact import calendar_after
from ...baselines.base_scheduler import choose

BASE_SCHEDULER=old.Scheduler


def limited_linprog(*args,**kwargs):
    kwargs['options']=dict(kwargs.get('options',{}),time_limit=.5)
    return scipy_linprog(*args,**kwargs)


class RollingActor:
    def __init__(self,model,horizon,folder):
        self.model=model;self.horizon=horizon;self.folder=folder
        self.expansion=PublicExpansion(model);self.records=[];self.end=None;self.last=None
        self.original_signatures=None

    def __call__(self,request):
        row=request.data();validate(row);remaining=12-row['window_slot']
        if self.last is None:
            self.last=tuple(calendar_after(self.model,row['tick'],self.horizon-1))[11].start_tick
        obs,ctx,view,forecasts,event=self.expansion.update(row,self.last)
        if self.end is None:self.end=min(view.end+4*self.model.calendar_period_ticks,self.horizon)
        rec=dict(decision=row['decision'],tick=ctx.tick,remaining=remaining,fixed_end=self.end,
            last_control_tick=self.last,event=event,observation=row['observation'],context=row['context'],
            history=row['history'],forecasts=forecasts,baseline_action=row['baseline_action'],
            status='unstarted',selected=row['baseline_action'])
        try:
            p=RemainingWindow(self.model,obs,ctx,forecasts,remaining,self.end)
            if self.original_signatures is None:self.original_signatures={(q.flow_id,q.generation) for q in p.pp}
            rec['new_candidates_outside_initial_model']=[q.packet_id for q in ctx.candidates
                if (q.flow_id,q.generation_tick) not in self.original_signatures]
            assert all(a=='idle' or a in p.ids for a in view.actions)
            g=BoundedGraph(p)
            graph=dict(nodes=g.nodes,root=g.root,depth=p.depth,order=g.order,
                default_policy={n:[(a,F(1))] for n,a in g.policy.items()})
            first=None if row['baseline_action']=='idle' else p.ids.index(row['baseline_action'])
            reference=g.evaluate(lambda n,node:first if node['k']==0 else p.edf_action(node['k'],node['state']))
            settled=sum(v.N+p.q[j] for j,v in enumerate(obs.flows)) or 1
            with patch.object(exact,'linprog',limited_linprog):
                result=exact.solve(graph,reference,(F(1),F(1),F(1),F(1,settled),F(1)))
            candidate=result['candidate'];feasible=candidate is not None and all(candidate[k]<=reference[k] for k in exact.SIDE)
            if feasible and candidate[1]<reference[1]:
                aa=result['candidate_policy'].get(g.root,graph['default_policy'][g.root])
                u=F(int.from_bytes(sha256(f'G8-public-expansion-coin|42|{row["decision"]}'.encode()).digest()[:8],'big'),1<<64)
                total=F(0);action=aa[-1][0]
                for a,w in aa:
                    total+=w
                    if u<total:action=a;break
                selected='idle' if action is None else p.ids[action]
                rec.update(status='replanned_exact_local_improvement',selected=selected)
            else:
                rec['status']='no_strict_local_improvement' if feasible else 'numerical_candidate_unverified'
            path=self.folder/f'decision{row["decision"]}.json.gz';g.dump(path)
            rec.update(graph_path=path.relative_to(ROOT).as_posix(),graph_sha256=sha(path),
                reference=reference,result=result,states=len(g.nodes),actions=g.actions_count,
                root_ids=p.ids,root_H=rational(p.view.H),root_mask=list(p.view.h_mask),
                known_ids_in_model=[q.packet_id for q in obs.packets if not q.feedback_pending])
        except Limit as exc:
            rec.update(status='resource_limit',reason=str(exc))
        accepted(row,rec['selected'])
        self.records.append(rational(rec))
        return rec['selected'],rec['status']


class Controller:
    name='public expansion and H recheck';complexity='fresh public root; bounded remaining-horizon replanning'

    def __init__(self,observer,model,horizon,folder,disabled=False,start=None):
        self.inner=BASE_SCHEDULER(observer,model,'recent',horizon)
        self.model=model;self.horizon=horizon;self.disabled=disabled;self.start=start;self.rows=[]
        self.actor=RollingActor(model,horizon,folder)

    def select(self,ctx):
        begin=perf_counter_ns();self.inner.select(ctx);row=self.inner.rows[-1];j=len(self.rows)
        if self.start is None and ctx.tick>=32*self.model.ticks_per_ms and sum(row['legal'])>=2:self.start=j
        inside=not self.disabled and self.start is not None and 0<=j-self.start<12
        action=row['action'];reason='actual_recent_tail';digest=None
        if inside:
            data={k:row[k] for k in ('tick','observation','context','history','actions','legal')}
            data.update(decision=j,baseline_action=row['action'],window_slot=j-self.start,public_session_end=self.horizon)
            payload=json.dumps(data,sort_keys=True,separators=(',',':'));digest=sha256(payload.encode()).hexdigest()
            action,reason=self.actor(PublicRequest(payload));accepted(data,action)
        self.rows.append(dict(row,action=action,baseline_action=row['action'],decision=j,intervention=inside,
            selection_reason=reason,public_request_sha256=digest,online_ns=perf_counter_ns()-begin))
        return choose(ctx,next((q for q in ctx.candidates if q.packet_id==action),None),self.name)


def trial(tape,folder,disabled=False,start=None):
    controllers=[]
    def factory(observer,model,_method,horizon,future=None,assignment=None,shadow=False):
        assert future is assignment is None and _method=='recent'
        c=Controller(observer,model,horizon,folder,disabled,start);controllers.append(c);return c
    assert 'tape' not in factory.__code__.co_freevars
    with patch.object(old,'Scheduler',factory):tr=old.trial(tape,'recent')
    c=controllers[0];tr.update(method='expanded_rolling' if not disabled else 'expanded_disabled',
        planning_records=c.actor.records,intervention_start=c.start,controller_has_future_capability=False,
        new_training=False)
    return tr
