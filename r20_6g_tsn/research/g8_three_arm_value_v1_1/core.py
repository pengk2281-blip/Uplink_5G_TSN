from fractions import Fraction as F
from pathlib import Path
import numpy as np
import torch
from unittest.mock import patch
from ..g8_three_arm_mvp_v1.core import BASE
from ..g8_three_arm_value_v1.core import Learner as OriginalLearner
from ..g8_bc_reward_contrast_v1 import core as reward_engine

OUT=BASE/'artifacts/g8_three_arm_value_v1_1'
PRE=BASE/'artifacts/g8_three_arm_value_preflight_v1_1'
OLD=BASE/'artifacts/g8_three_arm_value_v1'
CONFIG=BASE/'configs/g8_three_arm_value_v1.json'
PROTO=BASE/'docs/G8_THREE_ARM_VALUE_V1_1_PROTOCOL.md'
ORIGINAL_SIGNAL=reward_engine.aligned_signal


def aligned_signal(sim,gamma,horizon):
    if sim.tail_accounting_tick==horizon:return ORIGINAL_SIGNAL(sim,gamma,horizon)
    assert sim.tail_accounting_tick>horizon and sim.transitions.transitions[-1]['terminal']
    contracts=sim.observer.contracts
    state={fid:dict(N=0,M=F(0),U=F(0)) for fid in contracts}
    def consume(cost):
        fid=cost['flow_id'];c=contracts[fid];v=state[fid];dn=len(cost['packet_ids'])
        dm=F(cost['average_channel'])+c.epsilon*dn
        assert dm.denominator==1 and 0<=dm<=dn
        v['N']+=dn;v['M']+=dm
        if c.has_time:
            start,end=cost['measurement_interval'];du=F(cost['time_channel'])+c.eta*(end-start)
            assert du.denominator==1 and 0<=du<=end-start;v['U']+=du
    def potential(denominator):
        avg=sum((max(F(0),v['M']/v['N']-contracts[fid].epsilon) if v['N'] else F(0)
            for fid,v in state.items()),F(0))/len(state)
        time=[max(F(0),v['U']/denominator-contracts[fid].eta) for fid,v in state.items() if contracts[fid].has_time]
        return -float(avg+sum(time,F(0))/len(time))
    for cost in sim.transitions.prelude:consume(cost)
    initial=previous=potential(horizon);pots=[previous];signals=[]
    for step in sim.transitions.transitions:
        assert all(step['action_tick']<=c['release_tick']<=step['end_tick'] for c in step['vector_costs'])
        for cost in step['vector_costs']:consume(cost)
        denominator=sim.tail_accounting_tick if step['terminal'] else horizon
        current=potential(denominator);signals.append(gamma*current-previous);pots.append(current);previous=current
    for fid,v in state.items():
        actual=sim.observer._flows[fid]
        assert v['N']==actual['N'] and v['M']==actual['M'] and v['U']==actual['U']
    signal=np.asarray(signals);actual=float((gamma**np.arange(len(signal)))@signal)
    expected=gamma**len(signal)*previous-initial;assert abs(actual-expected)<=1e-12
    return torch.tensor(signal,dtype=torch.float64),dict(potentials=pots,initial_potential=initial,
        terminal_business_J=-previous,discounted_return=actual,exact_telescoping_target=expected,
        telescoping_error=abs(actual-expected),nominal_prefix_horizon=horizon,
        actual_terminal_horizon=sim.tail_accounting_tick,terminal_tail_correction=True)


class Learner(OriginalLearner):
    def update(self,*args,**kwargs):
        with patch.object(reward_engine,'aligned_signal',aligned_signal):return super().update(*args,**kwargs)


def restore(learner,path):
    s=torch.load(path,map_location='cpu',weights_only=True)
    learner.policy.load_state_dict(s['policy']);learner.opt.load_state_dict(s['optimizer'])
    if learner.value is not None:
        learner.value.load_state_dict(s['value']);learner.vopt.load_state_dict(s['value_optimizer'])
    learner.rng.set_state(s['rng']);learner.action_rng.set_state(s['action_rng'])
    learner.policy_steps=s['policy_steps'];learner.value_steps=s['value_steps'];learner.teacher_exposures=s['teacher_exposures']
    return learner
