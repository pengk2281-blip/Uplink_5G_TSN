"""Offline exact outcome integration in unchanged G4, with a causal scheduler.

The test-only Bellman policy sees current eligible packets, known static packet
metadata and already-reported feedback. Only the evaluator receives the full
outcome product space. No RL policy, production scheduler, or trace is edited.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/stage8c2'))
sys.path.insert(0,str(ROOT.parent))
from exact_control import ExactWindow,Packet,frozen_inputs
from r20_6g_tsn.baselines.base_scheduler import choose
from r20_6g_tsn.adapters.scheduler_adapter import ScheduledSimulator
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec


class CausalExactProbe:
    name='test_only_causal_Bellman_probe'
    complexity='bounded finite-state Bellman enumeration'
    def __init__(self,w,weights,forced):
        self.w,self.forced=w,forced;self.weights=weights
        @lru_cache(None)
        def opt(k,state):
            if k==len(w.ops):return sum(x*v for x,v in zip(weights,w.service(state))),None
            vals=[]
            for a in (*w.legal(k,state),None):
                if a is None:val=opt(k+1,state)[0]
                else:val=(1-w.timing.failure)*opt(k+1,w.branch(k,state,a,True))[0]+w.timing.failure*opt(k+1,w.branch(k,state,a,False))[0]
                vals.append((val,a))
            best=max(v for v,a in vals)
            return next(row for row in vals if row[0]==best)
        self.opt=opt

    def select(self,context):
        lookup={s:k for k,(s,d) in enumerate(self.w.ops)}
        if context.tick not in lookup:return choose(context,None,'outside finite probe')
        k=lookup[context.tick];state=list(self.w.initial)
        tx={(pid,start_id):tick for pid,tick,start_id in context.service_history}
        for observation in context.feedback_history:
            assert observation.tick<=context.tick
            j=next(j for j,p in enumerate(self.w.packets) if p.packet_id==observation.packet_id)
            # Feedback tick -> past transmission start, using frozen durations.
            start=observation.tick-self.w.ops[0][1]-self.w.timing.decode-self.w.timing.feedback
            assert start in [tick for (pid,op),tick in tx.items() if pid==observation.packet_id]
            ready=start+self.w.ops[0][1]+self.w.timing.decode+self.w.timing.feedback+self.w.timing.preparation
            state[j]=(observation.attempt,ready,observation.success)
        state=tuple(state)
        a=self.forced if k==0 else self.opt(k,state)[1]
        pid=None if a is None else self.w.packets[a].packet_id
        candidate=next((p for p in context.candidates if p.packet_id==pid),None)
        assert pid is None or candidate is not None,'solver legal action must be G4 current eligible'
        return choose(context,candidate,'causal exact probe; known metadata + reported feedback only')


def main():
    t=frozen_inputs();ops=t.opportunities(60000)
    pp=[Packet('A',0,deadline=61440),Packet('B',1,deadline=56400),Packet('C',2,deadline=56400)]
    window=ExactWindow(t,pp,ops);weights=(F(11,10),F(1),F(1))
    analytic=window.best_first_action_values(lambda st:sum(x*v for x,v in zip(weights,window.service(st))))
    config=load_model_config()  # verify once, reuse immutable frozen config
    result={};checks=[];sample=[];n=0
    for forced in (None,0,1,2):
        expectation=F(0);name='idle' if forced is None else pp[forced].packet_id
        for bits in product((True,False),repeat=6):
            probability=F(1)
            for b in bits:probability*=1-t.failure if b else t.failure
            scheduler=CausalExactProbe(window,weights,forced)
            sim=ScheduledSimulator(config,scheduler,{p.packet_id:bits[2*j:2*j+2] for j,p in enumerate(pp)})
            sim.add_trace([PacketSpec(p.packet_id,0,p.deadline,flow_id='flow'+str(p.flow),ue_id='ue'+str(p.flow)) for p in pp]);sim.run()
            expectation+=probability*sum(weights[j]*sim.packets[p.packet_id].on_time for j,p in enumerate(pp))
            met=sim.report()['metrics']
            ok=met['generated']==3 and met['cqf_overflow']==0
            checks.append(dict(name=f'{name} denominator/overflow {bits}',passed=ok));assert ok
            if bits==(True,)*6 or bits==(False,)*6:
                sample.append(dict(first=name,outcomes=list(bits),decisions=[{'tick':x['tick'],'packets':x['decision']['packet_ids']} for x in sim.decisions],
                                   delivery_ticks={p.packet_id:sim.packets[p.packet_id].delivery_tick for p in pp}))
            n+=1
        ok=expectation==F(analytic[name]);assert ok
        checks.append(dict(name=f'{name} G4 exactly matches independent weighted expectation',passed=ok));result[name]=str(expectation)
    record=dict(id='STAGE8C-CONTRACT-KERNEL-v1',passed=True,checks=checks,check_count=len(checks),
                deterministic_replays=n,weighted_service=result,sample_events=sample,training=False,
                controller_future_outcome_access=False,scope='Offline full iid sample-space integration, test-only causal DP scheduler')
    (ROOT/'artifacts/stage8c_contract/kernel_crosscheck.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=True,checks=len(checks),replays=n,values=result)))

if __name__=='__main__':main()
