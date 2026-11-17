"""New O feature policy, unchanged G4 and exhaustive offline outcomes, no RL."""
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/stage8c_guidance'
sys.path.insert(0,str(ROOT.parent));sys.path.insert(0,str(Path(__file__).parent))
from opportunity_review import ExactWindow,Packet,frozen_inputs,Opportunity,raw
from r20_6g_tsn.baselines.base_scheduler import choose
from r20_6g_tsn.adapters.scheduler_adapter import ScheduledSimulator
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec

class CausalProbe:
    name='untrained_joint_opportunity_probe';complexity='bounded four-opportunity fixed EDF rollout'
    def __init__(self,w,z,rule):self.w,self.z,self.rule=w,z,rule;self.O=Opportunity(w)
    def select(self,ctx):
        matching=[k for k,(s,d) in enumerate(self.w.ops) if s==ctx.tick]
        if not matching:return choose(ctx,None,'outside bounded probe')
        k=matching[0];state=list(self.w.initial)
        for fb in ctx.feedback_history:
            assert fb.tick<=ctx.tick
            j=next(j for j,p in enumerate(self.w.packets) if p.packet_id==fb.packet_id)
            start=fb.tick-self.w.ops[0][1]-self.w.timing.decode-self.w.timing.feedback
            assert any(pid==fb.packet_id and tick==start for pid,tick,op in ctx.service_history)
            ready=start+self.w.ops[0][1]+self.w.timing.decode+self.w.timing.feedback+self.w.timing.preparation
            state[j]=(fb.attempt,ready,fb.success)
        state=tuple(state)
        a=self.O.select(k,state,self.z) if self.rule=='Z_plus_H_plus_O' else raw(self.w,k,state,self.z,self.rule=='Z_plus_H')
        pid=None if a is None else self.w.packets[a].packet_id
        candidate=next((p for p in ctx.candidates if p.packet_id==pid),None)
        assert pid is None or candidate is not None
        return choose(ctx,candidate,self.rule+'; causal current context only')

def main():
    evidence=json.loads((OUT/'opportunity_evidence.json').read_text(encoding='utf-8'))
    t=frozen_inputs();w=ExactWindow(t,[Packet('A',0,deadline=61440),Packet('B',1,deadline=56400),Packet('C',2,deadline=56400)],t.opportunities(60000))
    z=(F(11,10),F(1),F(1));cfg=load_model_config();checks=[];means={};replays=0
    for rule in ('raw_Z','Z_plus_H','Z_plus_H_plus_O'):
        value=F(0)
        for bits in product((True,False),repeat=6):
            prob=F(1)
            for b in bits:prob*=1-t.failure if b else t.failure
            sim=ScheduledSimulator(cfg,CausalProbe(w,z,rule),{p.packet_id:bits[2*j:2*j+2] for j,p in enumerate(w.packets)})
            sim.add_trace([PacketSpec(p.packet_id,0,p.deadline,flow_id=str(p.flow),ue_id=str(p.flow)) for p in w.packets]);sim.run()
            value+=prob*sum(zz*sim.packets[p.packet_id].on_time for zz,p in zip(z,w.packets))
            m=sim.report()['metrics'];ok=m['generated']==3 and m['cqf_overflow']==0
            assert ok;checks.append(dict(name=rule+' denominator/capacity '+str(bits),passed=ok));replays+=1
        expected=F(evidence['strict']['rules'][rule]['full_policy_value'])
        assert value==expected;checks.append(dict(name=rule+' exact-G4 agreement',passed=True));means[rule]=str(value)
    rec=dict(id='STAGE8C3-G4-O-PROBE-v1',passed=True,checks=checks,check_count=len(checks),
        deterministic_replays=replays,weighted_service=means,training=False,controller_has_future_outcome_access=False,
        old_model_edited=False,scope='all 64 iid outcome assignments for each fixed untrained rule')
    (OUT/'kernel_evidence.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(checks=len(checks),replays=replays,values=means)))

if __name__=='__main__':main()
