"""Independent expectations for finite shared-kernel baseline replays."""
from ..experiments.run_baselines import run_all
from ..baselines.fdrs import QueueMatrix
from ..baselines.joint_flow.r20_adapter import audit_gateway
from .stage4_cases import run_cases as stage4_cases


def run_cases():
    data = run_all()
    reports = data['reports']
    checks = []
    def check(name, actual, expected):
        checks.append({'name': name, 'actual': actual, 'expected': expected, 'passed': actual == expected})
    for name, policies in reports.items():
        check(name+'.same_profile',policies['FIFO']['profile_sha256'],policies['EDF']['profile_sha256'])
        check(name+'.same_trace',policies['FIFO']['scenario_trace_sha256'],policies['EDF']['scenario_trace_sha256'])
        for policy, report in policies.items():
            key=name+'.'+policy
            m=report['metrics']
            check(key+'.full_denominator',m['on_time_fraction'],[m['on_time'],m['generated']])
            check(key+'.all_finalized',m['pending'],0)
            check(key+'.integer_events',all(type(e['tick']) is int for e in report['events']),True)
            check(key+'.single_whole_TB',all(len(d['decision']['packet_ids']) <= 1 for d in report['decisions']),True)
            check(key+'.causal_feedback',all(f['tick'] <= d['tick'] for d in report['decisions']
                                            for f in d['context']['feedback_history']),True)
    for policy in data['policy_names']:
        check(policy+'.single',reports['single'][policy]['packets']['a']['delivery_tick'],19200)
        p=reports['retry_competition'][policy]['packets']['a']
        check(policy+'.retry.start',p['retransmission_tick'],20856)
        check(policy+'.retry.enqueue',p['cqf_enqueue_tick'],25680)
        check(policy+'.retry.service',p['cqf_service_tick'],26880)
        check(policy+'.retry.delivery',p['delivery_tick'],30720)
        check(policy+'.retry.feedback_ready',p['attempts'][0]['feedback_tick'],13168)
        check(policy+'.retry.preparation_ready',any(h['tick']==20292 and h['after']=='ready'
                                                   for h in p['state_history']),True)
        check(policy+'.two_failures',reports['two_failures'][policy]['metrics']['on_time_fraction'],[0,1])
        check(policy+'.capacity',reports['capacity_insufficient'][policy]['metrics']['on_time_fraction'],[1,2])
        check(policy+'.CQF_overflow',reports['cqf_overflow'][policy]['metrics']['cqf_overflow'],1)
        for name, delivery in [('cqf_before',30720),('cqf_equal',34560),('cqf_after',34560)]:
            check(policy+'.'+name,reports[name][policy]['packets']['a']['delivery_tick'],delivery)
        expected='a' if policy=='FIFO' else 'b'
        check(policy+'.EDF_vs_FIFO_priority',reports['different_deadlines'][policy]['decisions'][0]['decision']['packet_ids'],(expected,))
    matrix=QueueMatrix(('e0',),3,((1,2,3),))
    component={'FDRS_literal':matrix.advance(((0,0,0),),convention='literal_equation_3').rows,
               'FDRS_semantic':matrix.advance(((0,0,0),),convention='semantic_tau_plus_m_adapter').rows,
               'Joint_AoS_boundary':audit_gateway(generation_tick=0,enqueue_tick=26880,
                   deadline_tick=30720,cycle_ticks=3840,delivery_tick=34560)}
    check('paper.literal_vs_window_counterexample',component['FDRS_literal']!=component['FDRS_semantic'],True)
    check('paper.AoS_not_deadline_guarantee',component['Joint_AoS_boundary']['paper_predicate_allows']
           and not component['Joint_AoS_boundary']['actual_on_time'],True)
    original=stage4_cases()
    check('G4.original_106_checks_still_pass',original['passed'],True)
    return {'passed':all(c['passed'] for c in checks), 'checks':checks,
            'check_count':len(checks), 'scenario_count':data['scenario_count'],
            'profile_sha256':data['profile_sha256'],'scenario_trace_sha256':data['scenario_trace_sha256'],
            'original_G4_check_count':len(original['checks']), 'component_evidence':component,
            'full_core_literature_baseline_migrated':False,
            'scope':'11 finite traces, 2 sanity schedulers; primary literature components only'}
