import json
import math
from dataclasses import asdict
from hashlib import sha256
from time import monotonic
from unittest.mock import patch
import torch
from ..g8_rl_exploratory_learning_v2.common import features,parameter_hash
from ..g8_rl_public_expansion_v1.model import PublicExpansion
from ..g8_rl_real_interface_v1.runtime import PublicRequest,validate,accepted
from ..g8_load_drift_v1.runtime import Scheduler as RecentScheduler,LoggedOutcomes
from ..g8_within_run_drift_v1.runtime import ec_choice
from ..g8_public_contract_rule_v1 import run as ec
from ..stage8c4g.exact import calendar_after
from ..stage8c4j.runtime import metrics
from ...model.config import load_model_config
from ...baselines.base_scheduler import choose
from ..g8_three_arm_mvp_v1.core import plain as metric_plain
from .wire import WireObserver
from .common import plain,store

class Controller:
    name='terminal fair public controller'
    complexity='unchanged recent plus registered 12-opportunity policy'
    def __init__(self,observer,model,horizon,kind,nets=None,arm='VQ',greedy=True,eval_seed=None):
        self.inner=RecentScheduler(observer,model,'recent',horizon)
        self.model=model;self.horizon=horizon;self.kind=kind;self.nets=nets;self.arm=arm
        self.greedy=greedy;self.eval_seed=eval_seed
        self.rows=[];self.learning=[];self.start=None;self.last=None;self.expansion=PublicExpansion(model)
    def select(self,ctx):
        self.inner.select(ctx);row=self.inner.rows[-1];j=len(self.rows)
        if self.start is None and ctx.tick>=32*self.model.ticks_per_ms and sum(row['legal'])>=2:
            self.start=j;self.last=tuple(calendar_after(self.model,ctx.tick,self.horizon-1))[11].start_tick
        inside=self.start is not None and 0<=j-self.start<12 and self.kind!='recent'
        action=row['action'];digest=None
        if inside:
            data={k:row[k] for k in ('tick','observation','context','history','actions','legal')}
            data.update(decision=j,baseline_action=action,window_slot=j-self.start,public_session_end=self.horizon)
            data=PublicRequest(json.dumps(data,sort_keys=True,separators=(',',':'))).data();validate(data)
            obs,restored,view,ff,event=self.expansion.update(data,self.last)
            x,s=features(obs,restored,view,row['history'],action,j-self.start,self.arm)
            teacher_action=None
            if self.kind in ('EC4','BC'):teacher_action,_=ec_choice(self.model,obs,restored)
            if self.kind=='EC4':
                chosen=view.actions.index(teacher_action)
                prob=torch.zeros(len(view.actions),dtype=torch.float64);prob[chosen]=1
                value=torch.zeros(5,dtype=torch.float64);greedy_chosen=chosen
            else:
                assert self.kind in ('RL','BC') and self.nets is not None
                with torch.no_grad():
                    prob=self.nets.probabilities(torch.tensor(x,dtype=torch.float64),torch.tensor(view.h_mask,dtype=torch.bool))
                    value=self.nets.critic(torch.tensor(s,dtype=torch.float64))
                    deadlines={q.packet_id:q.deadline_tick for q in ctx.candidates}
                    ties=[k for k,v in enumerate(prob) if v==prob.max()]
                    greedy_chosen=min(ties,key=lambda k:(deadlines.get(view.actions[k],10**30),view.actions[k]))
                    if self.greedy:chosen=greedy_chosen
                    elif self.eval_seed is None:chosen=int(torch.multinomial(prob,1,generator=self.nets.generator))
                    else:
                        bits=int.from_bytes(sha256(f'{self.eval_seed}|{j}'.encode()).digest()[:8],'big')
                        u=min(math.nextafter(1.,0.),(bits+.5)/(1<<64));cumulative=0.
                        chosen=max(k for k,p in enumerate(prob) if float(p)>0)
                        for k,p in enumerate(prob):
                            cumulative+=float(p)
                            if u<cumulative:chosen=k;break
            action=view.actions[chosen];accepted(data,action)
            self.learning.append(dict(x=x.tolist(),state=s.tolist(),mask=list(view.h_mask),chosen=chosen,
                behavior_probabilities=prob.tolist(),behavior_logp=float(prob[chosen].log()),
                critic_before_batch_update=value.tolist(),decision=j,event=event,greedy_index=greedy_chosen,
                teacher_action=teacher_action,teacher_index=None if teacher_action is None else view.actions.index(teacher_action)))
            digest=sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.rows.append(dict(row,action=action,baseline_action=row['action'],decision=j,intervention=inside,
            public_request_sha256=digest,selection_reason='registered_'+self.kind if inside else 'actual_recent_tail'))
        return choose(ctx,next((q for q in ctx.candidates if q.packet_id==action),None),self.name)

def trial(tape,kind,nets=None,arm='VQ',greedy=True,eval_seed=None,partial_path=None):
    model=load_model_config(require_verified_gates=False);cc,pp=ec.public_scenario(tape)
    sim=ec.LeanReportedSimulator(model,cc,tape['private_TB_outcomes'],horizon=tape['horizon_ticks'])
    sim.observer=WireObserver(cc,model,sim.settings)
    sim.outcomes=LoggedOutcomes(tape['private_TB_outcomes'])
    sim.scheduler=Controller(sim.observer,model,tape['horizon_ticks'],kind,nets,arm,greedy,eval_seed)
    before=None if nets is None else parameter_hash(nets.actor)
    sim.add_trace(pp);start=monotonic()
    try:
        with (patch.object(ec.JointOpportunity,'calculate',side_effect=AssertionError('unregistered online teacher')),
              patch.object(ec.OptimizedJointOpportunity,'calculate',side_effect=AssertionError('unregistered online teacher')),
              patch.object(ec.ExactOpportunity,'calculate',side_effect=AssertionError('unregistered online teacher'))):sim.run()
        dto,values,evidence=sim.observer.terminal(tape['horizon_ticks'])
    except BaseException as error:
        if partial_path is not None:store(partial_path,dict(error=repr(error),business_tick=sim.now,
            partial=True,public_wire=sim.observer.wire,actions=sim.scheduler.rows,full_FLUSH=False))
        raise
    assert evidence['final_release_tick']==sim.now
    if nets is not None:assert before==parameter_hash(nets.actor)
    tr=dict(method=kind,actions=sim.scheduler.rows,decisions=len(sim.scheduler.rows),full_FLUSH=True,
        packet_outcomes=[dict(packet_id=q.packet_id,flow=q.flow_id,generation=q.generation_tick,deadline=q.deadline_tick,
            delivery=q.delivery_tick,on_time=q.on_time,delivered=q.delivered,failure_reason=q.failure_reason) for q in sim.packets.values()],
        metrics=metric_plain(metrics(sim)),actual_decodes=sim.outcomes.events,
        radio_attempts=[dict(packet_id=p.packet_id,**asdict(a)) for p in sim.packets.values() for a in p.attempts],
        seconds=monotonic()-start,nominal_probability='1/10',offline_future_metadata=False,
        greedy=greedy,learning=sim.scheduler.learning,intervention_start=sim.scheduler.start,
        controller_has_future_capability=False,public_wire=sim.observer.wire,public_terminal_dto=dto,
        public_terminal_values=values,public_ingress=evidence,actor_hash=before,eval_seed=eval_seed)
    assert tr['decisions']==128 and sim.transitions.transitions[-1]['terminal']
    assert len(tr['learning'])==(0 if kind=='recent' else 12)
    return tr,values,evidence
