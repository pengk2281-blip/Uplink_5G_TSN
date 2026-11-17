import json
from hashlib import sha256
from unittest.mock import patch
import torch
from .common import features
from ..g8_rl_public_expansion_v1.model import PublicExpansion
from ..g8_rl_real_interface_v1.runtime import PublicRequest,validate,accepted
from ..g8_load_drift_v1 import runtime as old
from ..stage8c4g.exact import calendar_after
from ...baselines.base_scheduler import choose

BASE_SCHEDULER=old.Scheduler


class Controller:
    name='S2 sampled terminal policy';complexity='public expansion, H recheck, shared candidate MLP'
    def __init__(self,observer,model,horizon,nets,arm,greedy):
        self.inner=BASE_SCHEDULER(observer,model,'recent',horizon)
        self.model=model;self.horizon=horizon;self.nets=nets;self.arm=arm;self.greedy=greedy
        self.rows=[];self.learning=[];self.start=None;self.last=None;self.expansion=PublicExpansion(model)
    def select(self,ctx):
        self.inner.select(ctx);row=self.inner.rows[-1];j=len(self.rows)
        if self.start is None and ctx.tick>=32*self.model.ticks_per_ms and sum(row['legal'])>=2:
            self.start=j;self.last=tuple(calendar_after(self.model,ctx.tick,self.horizon-1))[11].start_tick
        inside=self.start is not None and 0<=j-self.start<12;action=row['action'];digest=None
        if inside:
            data={k:row[k] for k in ('tick','observation','context','history','actions','legal')}
            data.update(decision=j,baseline_action=row['action'],window_slot=j-self.start,public_session_end=self.horizon)
            data=PublicRequest(json.dumps(data,sort_keys=True,separators=(',',':'))).data()
            validate(data);obs,restored,view,ff,event=self.expansion.update(data,self.last)
            x,s=features(obs,restored,view,row['history'],row['action'],j-self.start,self.arm)
            xt=torch.tensor(x,dtype=torch.float64);mask=torch.tensor(view.h_mask,dtype=torch.bool)
            with torch.no_grad():
                prob=self.nets.probabilities(xt,mask);value=self.nets.critic(torch.tensor(s,dtype=torch.float64))
                if self.greedy:
                    ties=[k for k,v in enumerate(prob) if v==prob.max()]
                    deadlines={q.packet_id:q.deadline_tick for q in ctx.candidates}
                    chosen=min(ties,key=lambda k:(deadlines.get(view.actions[k],10**30),view.actions[k]))
                else:chosen=int(torch.multinomial(prob,1,generator=self.nets.generator))
            action=view.actions[chosen];accepted(data,action)
            self.learning.append(dict(x=x.tolist(),state=s.tolist(),mask=list(view.h_mask),chosen=chosen,
                behavior_probabilities=prob.tolist(),behavior_logp=float(prob[chosen].log()),
                critic_before_batch_update=value.tolist(),decision=j,event=event))
            payload=json.dumps(data,sort_keys=True,separators=(',',':'));digest=sha256(payload.encode()).hexdigest()
        self.rows.append(dict(row,action=action,baseline_action=row['action'],decision=j,intervention=inside,
            public_request_sha256=digest,selection_reason='greedy_policy' if inside and self.greedy else 'sampled_policy' if inside else 'actual_recent_tail'))
        return choose(ctx,next((q for q in ctx.candidates if q.packet_id==action),None),self.name)


def trial(tape,nets,arm,greedy=False):
    controllers=[]
    def factory(observer,model,method,horizon,future=None,assignment=None,shadow=False):
        assert future is assignment is None and method=='recent'
        c=Controller(observer,model,horizon,nets,arm,greedy);controllers.append(c);return c
    assert 'tape' not in factory.__code__.co_freevars
    with patch.object(old,'Scheduler',factory):tr=old.trial(tape,'recent')
    c=controllers[0];assert len(c.learning)==12
    tr.update(method=f'S2/{arm}',greedy=greedy,learning=c.learning,intervention_start=c.start,
        controller_has_future_capability=False,new_training=not greedy)
    return tr
