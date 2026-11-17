from time import perf_counter_ns
from unittest.mock import patch

from .common import features,probability_units,coins
from ..g8_load_drift_v1 import runtime as old
from ...baselines.base_scheduler import choose

BASE_SCHEDULER=old.Scheduler


class Controller:
    name='three public stopping decisions with actual recent continuation'
    complexity='original recent plus a small causal stopping network'

    def __init__(self,observer,model,horizon,model_bundle,index):
        self.inner=BASE_SCHEDULER(observer,model,'recent',horizon)
        self.bundle=model_bundle;self.index=index;self.start=None;self.selected=3;self.rows=[];self.calls=[]

    def select(self,ctx):
        self.inner.select(ctx)
        row=self.inner.rows[-1]
        j=len(self.rows)
        action=row['action']
        if self.start is None and ctx.tick>=32*30720 and sum(row['legal'])>=2:self.start=j
        if self.selected==3 and self.start is not None and j-self.start in (0,4,8):
            slot=(j-self.start)//4
            begin=perf_counter_ns()
            x,alternative=features(row)
            unit=probability_units(self.bundle['policy'],x,self.bundle['mean'],self.bundle['std'])
            elapsed=perf_counter_ns()-begin
            coin=coins(self.bundle['seed'],self.index,slot)
            stop=coin<unit
            self.calls.append(dict(slot=slot,units=unit,coin20=coin,stop=stop,features=x.tolist(),inference_ns=elapsed))
            if stop:action=alternative;self.selected=slot
        assert action in {a for a,ok in zip(row['actions'],row['legal']) if ok}
        self.rows.append(dict(row,action=action,baseline_action=row['action']))
        return choose(ctx,next((q for q in ctx.candidates if q.packet_id==action),None),self.name)


def trial(tape,model_bundle,index):
    controllers=[]
    def factory(observer,model,method,horizon,future=None,assignment=None,shadow=False):
        assert future is assignment is None and method=='recent'
        c=Controller(observer,model,horizon,model_bundle,index);controllers.append(c);return c
    assert 'tape' not in factory.__code__.co_freevars
    with patch.object(old,'Scheduler',factory):tr=old.trial(tape,'recent')
    c=controllers[0]
    tr.update(method=model_bundle['arm'],seed=model_bundle['seed'],fold=model_bundle['fold'],
              selected_option=c.selected,policy_calls=c.calls,controller_has_future_capability=False)
    return tr
