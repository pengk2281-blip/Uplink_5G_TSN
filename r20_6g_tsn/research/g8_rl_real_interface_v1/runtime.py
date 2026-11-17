"""Live episodic actor boundary; all subsequent states come from the real engine."""
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
import json
from time import perf_counter_ns
from unittest.mock import patch

from ..g8_load_drift_v1 import runtime as old
from ..g8_causal_planning_v1.runtime import Controller as Planner
from ..g8_planning_value_v1.model import Window
from ..g8_planning_value_v1.review import SavedGraph
from ..g8_relation_table_v1_2.run import restore
from ..g8_three_arm_mvp_v1.core import ROOT
from ...baselines.base_scheduler import choose

BASE_SCHEDULER=old.Scheduler


@dataclass(frozen=True)
class PublicRequest:
    serialized: str

    def data(self):
        return json.loads(self.serialized)


def validate(data):
    assert set(data)=={'decision','tick','observation','context','history','actions','legal',
                       'baseline_action','window_slot','public_session_end'}
    now=data['tick'];assert data['context']['tick']==data['observation']['tick']==now
    assert all(q['generation']<=now for q in data['history']),'future history'
    assert all(q['tick']<=now for q in data['context']['feedback_history']),'future feedback'
    assert all(q[1]<now for q in data['context']['service_history']),'future TX'
    assert all(q['watermark']<=now for q in data['observation']['flows'])


def accepted(data,action):
    legal=[a for a,ok in zip(data['actions'],data['legal']) if ok]
    assert action in legal,'actor returned illegal H action'
    return action


class Probe:
    def __init__(self,method):self.method=method

    def __call__(self,request):
        r=request.data();validate(r)
        if self.method in ('recent','disabled'):return r['baseline_action'],'public_recent'
        legal=[a for a,ok in zip(r['actions'],r['legal']) if ok]
        if self.method=='EDF':
            deadlines={q['packet_id']:q['deadline_tick'] for q in r['context']['candidates']}
            return min(legal,key=lambda a:(deadlines.get(a,10**30),a)),'public_EDF'
        assert self.method=='coin'
        u=int.from_bytes(sha256(f'G8-RL-S1-probe|42|{r["decision"]}'.encode()).digest()[:8],'big')
        return legal[(u*len(legal))//(1<<64)],'public_coin'


class PlanActor:
    planned=Planner.planned

    def __init__(self,model,horizon,source,case,mode):
        self.model=model;self.source=source;self.case=case;self.mode=mode;self.plan=None
        self.horizon=horizon;self.root=source['decision']

    def __call__(self,request):
        row=request.data();validate(row);j=row['decision'];k=j-self.root
        if k==0:
            assert all(row[key]==self.source[key] for key in ('observation','context','history'))
            obs,ctx=restore(row['observation'],row['context'])
            p=Window(self.model,obs,ctx,self.source['forecasts'],12,self.horizon)
            g=SavedGraph(ROOT/self.source['graph_path'],p)
            policy={int(n):[(a,F(w)) for a,w in aa] for n,aa in self.case['selected_policy'].items()}
            self.plan=dict(p=p,g=g,probabilities=policy,decision=self.root)
        if self.mode=='reference':
            if k==0:return row['baseline_action'],'reference_recent_first'
            return Probe('EDF')(request)[0],'reference_EDF_tail'
        u=int.from_bytes(sha256(f'G8-RL-S1-plan-coin|42|{j}'.encode()).digest()[:8],'big')
        proposed,reason=self.planned(row,j,u)
        if proposed is None:return row['baseline_action'],reason
        if proposed not in [a for a,ok in zip(row['actions'],row['legal']) if ok]:
            return row['baseline_action'],'actual_H_fallback'
        return proposed,reason


class Controller:
    name='live multi-action public callback';complexity='baseline recent plus independent public actor'

    def __init__(self,observer,model,horizon,method,source=None,case=None):
        self.inner=BASE_SCHEDULER(observer,model,'recent',horizon)
        self.model=model;self.horizon=horizon;self.method=method;self.rows=[]
        self.start=source['decision'] if source is not None else None
        self.actor=PlanActor(model,horizon,source,case,method) if source is not None else Probe(method)

    def select(self,ctx):
        begin=perf_counter_ns();self.inner.select(ctx);row=self.inner.rows[-1];j=len(self.rows)
        if self.start is None and ctx.tick>=32*self.model.ticks_per_ms and sum(row['legal'])>=2:self.start=j
        inside=self.start is not None and 0<=j-self.start<12 and self.method!='disabled'
        action=row['action'];reason='actual_recent_tail';digest=None
        if inside:
            data={k:row[k] for k in ('tick','observation','context','history','actions','legal')}
            data.update(decision=j,baseline_action=row['action'],window_slot=j-self.start,public_session_end=self.horizon)
            validate(data);payload=json.dumps(data,sort_keys=True,separators=(',',':'))
            request=PublicRequest(payload);digest=sha256(payload.encode()).hexdigest()
            action,reason=self.actor(request);accepted(data,action)
            assert sha256(request.serialized.encode()).hexdigest()==digest
        self.rows.append(dict(row,action=action,baseline_action=row['action'],decision=j,
            intervention=inside,selection_reason=reason,public_request_sha256=digest,
            live_callback=inside,online_ns=perf_counter_ns()-begin))
        return choose(ctx,next((q for q in ctx.candidates if q.packet_id==action),None),self.name)


def trial(tape,method,source=None,case=None):
    controllers=[]
    def factory(observer,model,_method,horizon,future=None,assignment=None,shadow=False):
        assert future is assignment is None and _method=='recent'
        c=Controller(observer,model,horizon,method,source,case);controllers.append(c);return c
    assert 'tape' not in factory.__code__.co_freevars
    with patch.object(old,'Scheduler',factory):tr=old.trial(tape,'recent')
    assert len(controllers)==1
    tr.update(method=method,intervention_start=controllers[0].start,
              controller_has_future_capability=False,private_index_in_actor_request=False,
              new_training=False,live_multi_action_interface=True)
    return tr
