"""Independent adapter boundary cases and unchanged frozen-trace core replay.

No fixture here is called an author FDRS policy. Learned A/B controls are
separately replayed; conditional fidelity is never inferred from API tests.
"""
import json
from pathlib import Path
from ..baselines.fifo import FIFO
from ..baselines.fdrs_contract import GatewayDecision, LocalAllocatedWindow
from ..adapters.gateway_offset_adapter import GatewayScheduledSimulator
from ..model.config import load_model_config
from ..model.traffic import PacketSpec
from ..experiments.run_core_baseline import replay_all, trained_policy


class FixedOffset(FIFO):
    gateway_horizon=8
    def __init__(self, offsets):self.offsets=offsets
    def select_gateway(self, context):
        return GatewayDecision(context.packet_id,self.offsets[context.packet_id])


def run_cases():
    c=load_model_config();checks=[];reports={}
    def check(name,actual,expected):
        checks.append(dict(name=name,actual=actual,expected=expected,passed=actual==expected))
    def run(name, packets, offsets, *, entries=None, outcomes=None):
        sim=GatewayScheduledSimulator(c,FixedOffset(offsets),outcomes)
        if entries is None:sim.add_trace(packets)
        else:sim.add_gateway_trace(packets,entries)
        sim.run();reports[name]=sim.report()
        check(name+'.full_denominator',sim.metrics()['generated'],len(packets))
        check(name+'.integer_times',all(type(e['tick']) is int for e in sim.log),True)
        check(name+'.no_missing_tail',sim.metrics()['pending'],0)
        return sim
    a=PacketSpec('a',0,30720);b=PacketSpec('b',0,30720,flow_id='flow1',ue_id='ue1')
    empty=run('empty',(),{});check('empty.decisions',empty.gateway_decisions,[])
    single=run('single',(a,),{'a':0},outcomes={'a':(True,True)})
    check('single.delivery',single.packets['a'].delivery_tick,19200)
    multi=run('multiflow',(a,b),{'a':0,'b':0},outcomes={'a':(True,True),'b':(True,True)})
    check('multiflow.distinct_opportunities',len({p.attempts[0].opportunity_id for p in multi.packets.values()}),2)
    conflict=run('offset_conflict',(a,b),{'a':0,'b':0},entries={'a':26879,'b':26879})
    check('offset_conflict.buffer',conflict.report()['metrics']['cqf_overflow'],1)
    risk=run('deadline_risk',(a,),{'a':4},outcomes={'a':(True,True)})
    check('deadline_risk.raw_action',risk.gateway_decisions[0]['raw_decision']['injection_offset'],4)
    check('deadline_risk.delivery',risk.packets['a'].delivery_tick,34560)
    boundary=run('cqf_boundary',(a,),{'a':0},entries={'a':26880})
    check('cqf_boundary.delivery',boundary.packets['a'].delivery_tick,34560)
    retry=run('retry',(a,),{'a':0},outcomes={'a':(False,True)})
    check('retry.delivery',retry.packets['a'].delivery_tick,30720)
    noinject=run('no_injection',(a,),{'a':-1},outcomes={'a':(True,True)})
    check('no_injection.failure',noinject.packets['a'].failure_reason,'literature_policy_no_injection')
    invalid=run('invalid_action',(a,),{'a':7},outcomes={'a':(True,True)})
    check('invalid_action.not_repaired',invalid.report()['metrics']['invalid_gateway_actions'],1)
    windows={i:LocalAllocatedWindow(horizon=8,interpretation=i) for i in ('interpretation_A','interpretation_B')}
    for window in windows.values():window.reserve(1);window.move_to(1)
    check('window.interpretation_A',windows['interpretation_A'].matrix.rows,((0,0,0,1,0,0,0,0),))
    check('window.interpretation_B',windows['interpretation_B'].matrix.rows,((0,1,0,0,0,0,0,0),))
    # Counterfactual FUTURE arrivals/outcomes cannot affect current injector input.
    first=[]
    for generation,outcome in [(122880,(True,True)),(245760,(False,False))]:
        policy=trained_policy('interpretation_B')
        sim=GatewayScheduledSimulator(c,policy,{'a':(True,True),'future':outcome})
        sim.add_trace((a,PacketSpec('future',generation,30720)));sim.run()
        first.append(policy.samples[0])
    check('information.future_counterfactual_input',first[0]['input'],first[1]['input'])
    check('information.future_counterfactual_action',first[0]['offset'],first[1]['offset'])
    shared=replay_all()
    check('learned_control.frozen_11_cases',shared['passed'],True)
    return dict(passed=all(x['passed'] for x in checks),checks=checks,check_count=len(checks),
        scenarios=reports,shared_replay_count=shared['replay_count'],fidelity_certified=False,
        scope='9 fixed-control adapter cases + A/B matrix and causal counterexamples + 44 learned/sanity shared replays')


def main():
    result=run_cases();out=Path(__file__).resolve().parents[1]/'artifacts/stage5/core_fidelity/core_cases.json'
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('scenarios','checks')},ensure_ascii=False,indent=2))
    return 0 if result['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
