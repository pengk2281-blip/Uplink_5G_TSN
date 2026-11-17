"""Read-only deterministic G4 crosscheck AFTER independent mathematics.

Enumerates complete iid sample spaces offline; the FIFO policy never receives
them. No training, random sampling, scheduler/model edits or official trace edits.
"""
from fractions import Fraction as F
import itertools
import json
from pathlib import Path
import sys
from exact_control import ROOT, frozen_inputs
sys.path.insert(0,str(ROOT.parent))
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.adapters.scheduler_adapter import ScheduledSimulator
from r20_6g_tsn.baselines.fifo import FIFO


def main():
    config=load_model_config();t=frozen_inputs();rows=[];checks=[]
    def check(name,ok):
        checks.append(dict(name=name,passed=bool(ok)))
        if not ok:raise AssertionError(name)
    check('independent ticks match G4 adapter',config.preparation_ticks==t.preparation and config.decode_ticks==t.decode)
    check('independent CQF formula matches both frozen UL starts',all(config.optimistic_delivery(s+d)==t.delivery(s,d) for s,d in t.windows))
    for bits in itertools.product((True,False),repeat=2):
        sim=ScheduledSimulator(config,FIFO(),{'A':bits})
        sim.add_trace([PacketSpec('A',0,30720)]);sim.run()
        got=sim.packets['A'].delivery_tick
        expected=19200 if bits[0] else 30720 if bits[1] else None
        check('single complete path '+str(bits),got==expected and sim.packets['A'].on_time==(expected is not None))
        rows.append(dict(case='single',outcomes=list(bits),delivery_tick=got,on_time=sim.packets['A'].on_time))
    expectations=[F(0),F(0)]
    for bits in itertools.product((True,False),repeat=4):
        weight=F(1)
        for x in bits:weight*=1-t.failure if x else t.failure
        sim=ScheduledSimulator(config,FIFO(),{'A':bits[:2],'B':bits[2:]})
        sim.add_trace([PacketSpec('A',0,30720,flow_id='flowA',ue_id='ueA'),PacketSpec('B',0,30720,flow_id='flowB',ue_id='ueB')]);sim.run()
        for i,pid in enumerate(('A','B')):expectations[i]+=weight*sim.packets[pid].on_time
        m=sim.report()['metrics']
        check('generated denominator and no CQF overflow '+str(bits),m['generated']==2 and m['cqf_overflow']==0)
        rows.append(dict(case='joint_FIFO',outcomes=list(bits),probability=str(weight),
                         decisions=[dict(tick=d['tick'],selected=list(d['decision']['packet_ids'])) for d in sim.decisions],
                         deliveries={p:sim.packets[p].delivery_tick for p in ('A','B')}))
    check('G4 weighted outcomes equal independent causal endpoint',expectations==[F(99,100),F(81,100)])
    result=dict(id='STAGE8C2-KERNEL-CROSSCHECK-v1',passed=True,checks=checks,check_count=len(checks),
                deterministic_replays=len(rows),expected_service=[str(x) for x in expectations],rows=rows,
                training=False,scope='Offline exact expectation crosscheck; policy uses only current G5 context. Not performance experiments.')
    (ROOT/'artifacts/stage8c2/kernel_crosscheck.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('passed','check_count','deterministic_replays','expected_service')}))


if __name__=='__main__':main()
