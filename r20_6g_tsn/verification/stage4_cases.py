"""Finite G4 replay suite; compare AFTER execution to the immutable G3 oracle."""
from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
from ..model.config import load_model_config
from ..model.event_engine import Simulator, EventType as E
from ..model.resources import ResourceBook
from ..model.traffic import PacketSpec, periodic_trace
from ..evaluation.metrics import meets_deadline

WORKSPACE = Path(__file__).resolve().parents[1]


def run_cases():
    config = load_model_config()
    simulations = {}
    for name, outcome in [('first_success',(True,)),('one_retry',(False,True)),('two_failures',(False,False))]:
        sim = Simulator(config, {'p':outcome})
        sim.add_trace([PacketSpec('p',0,config.deadline_ticks,config.payload_bytes)])
        sim.run(); simulations[name] = sim
    for name, tick in [('before',26879),('equal',26880),('after',26881)]:
        sim=Simulator(config)
        sim.add_gateway_trace([PacketSpec('p',0,30720)],{'p':tick})
        sim.run(); simulations['CQF_'+name]=sim
    for name, ue in [('two_same_UE','ue0'),('two_distinct_UE','ue1')]:
        sim=Simulator(config, {'a':(True,), 'b':(True,)})
        sim.add_trace([PacketSpec('a',0,30720),PacketSpec('b',0,30720,ue_id=ue)])
        sim.run(); simulations[name]=sim
    for name, phase, entry in [('one_tick_before',3839,26878),('equal',0,26879),('one_tick_after',1,26880)]:
        sim=Simulator(replace(config,cqf_phase_ticks=phase))
        sim.add_gateway_trace([PacketSpec('p',0,30720)],{'p':entry})
        sim.run(); simulations['deadline_'+name]=sim
    trace=periodic_trace(config,2)
    sim=Simulator(config,{s.packet_id:(False,True) for s in trace})
    sim.add_trace(trace);sim.run();simulations['periodic_two_retry']=sim
    # All simulator work is complete before any expected time is read.
    oracle=json.loads((WORKSPACE/'artifacts/stage3/independent_calculations.json').read_text(encoding='utf-8'))
    checks=[]
    def check(group,name,actual,expected):
        checks.append({'group':group,'name':name,'actual':actual,'expected':expected,'passed':actual==expected,
                       'tick_difference':actual-expected if type(actual) is int and type(expected) is int else None})
    def ticks(record):
        value=Fraction(record['fraction']) * config.ticks_per_ms
        if value.denominator!=1:
            raise ValueError('G3 oracle time is not an integer tick')
        return value.numerator
    for name,group in [('first_success','G3-1'),('one_retry','G3-2')]:
        sim=simulations[name];p=sim.packets['p'];expected=oracle[name]
        check(group,name+'.attempt_count',p.attempt_count,len(expected['attempts']))
        for a,ex in zip(p.attempts,expected['attempts']):
            for field,old in [('tx_start_tick','tx_start_ms'),('tx_end_tick','tx_end_ms'),
                              ('decode_tick','decode_ready_ms'),('feedback_tick','feedback_ready_ms')]:
                check(group,name+f'.attempt{a.number}.'+field,getattr(a,field),ticks(ex[old]))
        for field,old in [('cqf_enqueue_tick','gateway_entry_ms'),('cqf_service_tick','cqf_boundary_ms'),
                          ('delivery_tick','completion_ms')]:
            check(group,name+'.'+field,getattr(p,field),ticks(expected[old]))
        check(group,name+'.on_time',p.on_time,expected['on_time'])
        prep_events=[e['tick'] for e in sim.log if e['event']==E.PREP_COMPLETE.value and e['packet_id']=='p']
        expected_prep=[ticks(expected['segments_ms']['initial_UE_preparation'])]
        if name=='one_retry':
            expected_prep.append(ticks(expected['attempts'][0]['feedback_ready_ms'])+ticks(expected['segments_ms']['retry_UE_preparation']))
        check(group,name+'.preparation_events',prep_events,expected_prep)
    failed=simulations['two_failures'];p=failed.packets['p']
    check('G3-2','double_failure_attempts',p.attempt_count,2)
    check('G3-2','double_failure_delivery',p.delivery_tick,None)
    check('G3-2','double_failure_denominator',failed.metrics()['on_time_fraction'],[0,1])
    for case in oracle['CQF_boundary_cases']:
        p=simulations['CQF_'+case['case']].packets['p']
        for field,old in [('cqf_enqueue_tick','entry_ms'),('cqf_service_tick','service_start_ms'),('delivery_tick','completion_ms')]:
            check('G3-3',case['case']+'.'+field,getattr(p,field),ticks(case[old]))
        check('G3-3',case['case']+'.on_time',p.on_time,case['on_time'])
    for name,reason in [('two_same_UE','same_UE_overlap'),('two_distinct_UE','shared_RB_overlap')]:
        sim=simulations[name]
        rejected=[e for e in sim.log if e['event']==E.RESOURCE_REJECTED.value and e['tick']==7688]
        check('G3-4',name+'.rejected',[(e['packet_id'],e['detail']['reason']) for e in rejected],[('b',reason)])
        check('G3-4',name+'.transmissions',[sim.packets[k].first_tx_tick for k in ['a','b']],[7688,20856])
        check('G3-4',name+'.deliveries',[sim.packets[k].delivery_tick for k in ['a','b']],[19200,30720])
    op=config.windows[0];book=ResourceBook();book.admit(op,'a','ue0',256)
    disjoint=replace(op,opportunity_id='other',rb_indices=tuple(range(12,24)))
    check('G3-4','same_UE_disjoint_RBs',book.admit(disjoint,'b','ue0',256),'same_UE_overlap')
    adjacent=replace(op,opportunity_id='adjacent',start_tick=op.end_tick,end_tick=op.end_tick+(op.end_tick-op.start_tick))
    check('G3-4','half_open_adjacent',book.admit(adjacent,'b','ue0',256),None)
    check('G3-4','two_PDU_bits',config.pdu_bits(20)*2,oracle['resource_cases']['two_packet_PDU_bits'])
    check('G3-4','capacity_bits',op.budget_bits,oracle['resource_cases']['grant_budget_bits'])
    for case in oracle['deadline_cases']:
        if case['case']=='undelivered':
            delivery=simulations['two_failures'].packets['p'].delivery_tick
        else:
            delivery=simulations['deadline_'+case['case']].packets['p'].delivery_tick
            check('G3-5',case['case']+'.delivery_tick',delivery,ticks(case['completion_ms']))
        check('G3-5',case['case']+'.on_time',meets_deadline(delivery,30720),case['on_time'])
    statuses=[simulations[n].packets['p'].on_time for n in ['deadline_one_tick_before','deadline_equal','deadline_one_tick_after','two_failures']]
    check('G3-5','all_generated_denominator',[sum(statuses),len(statuses)],[2,4])
    for name,sim in simulations.items():
        times=[(e['tick'],e['priority']) for e in sim.log]
        check('kernel',name+'.integer_event_times',all(type(e['tick']) is int for e in sim.log),True)
        check('kernel',name+'.monotonic_phases',times==sorted(times),True)
        check('kernel',name+'.no_pending_after_drain',sim.metrics()['pending'],0)
        check('kernel',name+'.finalized',sim.metrics()['finalized'],True)
    check('kernel','two_periodic_retry_completions',
          [p.delivery_tick for p in simulations['periodic_two_retry'].packets.values()],[30720,153600])
    groups=[{'id':group,'passed':all(c['passed'] for c in checks if c['group']==group),
             'check_count':sum(c['group']==group for c in checks)} for group in ['G3-1','G3-2','G3-3','G3-4','G3-5']]
    return {'passed':all(c['passed'] for c in checks),'groups':groups,'checks':checks,
            'comparison_scope':'Frozen full-radio paths; separately labelled CQF/deadline layer counterexamples',
            'cases':{name:sim.export() for name,sim in simulations.items()}}
