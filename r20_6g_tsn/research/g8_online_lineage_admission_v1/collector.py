"""Online select sees only public observation. Private noise stays in executor."""
from time import perf_counter_ns
import torch
from .model import pack,fingerprint
from ..g8_public_relation_stress_v2.encoder import encode
from ..stage8c4n.structure import safety
from ..stage8c4.common import public_scenario
from ..stage8c4h.runtime import LeanReportedSimulator
from ...baselines.base_scheduler import choose
from ...model.config import load_model_config


class Collector:
    name='Original G8 new-input online admission';complexity='public H, relations and shared MLP'
    def __init__(self,observer,model,policy,mode,action_seed,generation):
        self.observer=observer;self.model=model;self.policy=policy;self.mode=mode;self.generation=generation
        self.rng=torch.Generator().manual_seed(action_seed);self.records=[]
        self.anchor=fingerprint(policy)
    def select(self,context):
        begin=perf_counter_ns();observation=self.observer.refresh(context);view=safety(self.model,observation,context)
        features,mask=encode(self.model,observation,context,view,mode=self.mode)
        numerical=dict(features=features,mask=list(mask));x,p,m=pack([numerical])
        with torch.no_grad():
            logits=self.policy(x,p,m)[0,:len(mask)];probability=logits.softmax(-1)
            action_index=int(torch.multinomial(probability,1,generator=self.rng))
            logp=float(probability[action_index].log())
        action=view.actions[action_index]
        self.records.append(dict(obs=observation,ctx=context,view=view,**numerical,action=action,
            action_index=action_index,logp=logp,policy_hash=self.anchor,generation=self.generation,
            inference_ns=perf_counter_ns()-begin))
        return choose(context,next((p for p in context.candidates if p.packet_id==action),None),self.name)


def collect(scenario,policy,mode,index):
    model=load_model_config(require_verified_gates=False);contracts,packets=public_scenario(scenario)
    sim=LeanReportedSimulator(model,contracts,scenario['private_TB_outcomes'],horizon=scenario['horizon_ticks'])
    sim.scheduler=Collector(sim.observer,model,policy,mode,42+840401+100*index,
                            'G8-ONLINE-ADMISSION-v1/'+mode+'/'+scenario['id'])
    sim.add_trace(packets);sim.run()
    records=sim.scheduler.records
    assert len(records)==len(sim.transitions.transitions) and sim.transitions.transitions[-1]['terminal']
    assert sim.tail_accounting_tick>=scenario['horizon_ticks'] and sim.now>sim.tail_accounting_tick
    assert fingerprint(policy)==sim.scheduler.anchor
    return sim,records
