from dataclasses import replace
from fractions import Fraction as F
from math import log1p
from pathlib import Path
import torch
from ..g8_three_arm_mvp_v1 import core as engine
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,Learner as BaseLearner
from ..g8_bc_reward_contrast_v1.core import Learner as AlignedLearner

OUT=BASE/'artifacts/g8_three_arm_value_v1'
PRE=BASE/'artifacts/g8_three_arm_value_preflight_v1'
CONFIG=BASE/'configs/g8_three_arm_value_v1.json'
PROTO=BASE/'docs/G8_THREE_ARM_VALUE_V1_PROTOCOL.md'
ORIGINAL_NUMERICAL=engine.numerical


def canonical_flows(obs):
    pp=sorted(obs.packets,key=lambda p:(p.deadline,p.packet_id))
    first={v.contract.flow_id:min((i for i,p in enumerate(pp) if p.flow_id==v.contract.flow_id),default=16) for v in obs.flows}
    def key(v):
        c=v.contract
        return (first[c.flow_id],c.traffic_class,c.period,c.deadline,c.payload,c.epsilon,c.survival or 0,c.eta or 0,
            v.Z,v.Y or 0,v.watermark,v.first_missed_deadline or -1,v.last_timely_delivery or -1,
            v.N,v.M,v.U,v.ewma,v.pending_intervals)
    return sorted(obs.flows,key=key)


def numerical(model,obs,ctx,arm):
    clean=replace(obs,flows=tuple(replace(v,Z=F(0),Y=F(0) if v.Y is not None else None) for v in obs.flows))
    data,view=ORIGINAL_NUMERICAL(model,clean,ctx,'B')
    original={v.contract.flow_id:v for v in obs.flows}
    ordered=canonical_flows(clean)
    positions={v.contract.flow_id:i for i,v in enumerate(ordered)}
    for j,p in enumerate(ctx.candidates):
        assert data['candidate_flow'][j]==positions[p.flow_id]
    if arm!='A':
        for i,v in enumerate(ordered):
            actual=original[v.contract.flow_id]
            data['flow_base'][i,7]=float(actual.Z)
            data['flow_base'][i,8]=float(actual.Y/actual.contract.period) if actual.Y is not None else 0.
        for j,action in enumerate(view.actions):
            p=next((p for p in ctx.candidates if p.packet_id==action),None)
            v=original[p.flow_id] if p else None
            z=float(v.Z) if v else 0.
            y=float(v.Y/v.contract.period) if v and v.Y is not None else 0.
            data['x'][j,18:22]=[z/(1+z),log1p(z)/8,y/(1+y),log1p(y)/8]
    return data,view


class Learner(BaseLearner):
    def __init__(self,arm,config):
        super().__init__('C' if arm=='C' else 'B',config)
        self.arm=arm
        self.reward_mode='aligned'

    def update(self,records=None,sim=None,demos=None,selected=None):
        if self.arm=='C':return super().update(demos=demos,selected=selected)
        return AlignedLearner.update(self,records,sim)

    def save(self,path,episode):
        path=Path(path);assert not path.exists();path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(schema='G8-three-arm-explicit-VQ-value-v1',arm=self.arm,episode=episode,
            config=self.config,policy=self.policy.state_dict(),value=self.value.state_dict() if self.value else None,
            optimizer=self.opt.state_dict(),value_optimizer=self.vopt.state_dict() if self.vopt else None,
            rng=self.rng.get_state(),action_rng=self.action_rng.get_state(),policy_steps=self.policy_steps,
            value_steps=self.value_steps,teacher_exposures=self.teacher_exposures,
            representation='canonical shared public table; explicit VQ masked for A only'),path)
