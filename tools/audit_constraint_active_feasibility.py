"""Constructive no-retry reservation certificate, not a learned competitor.

Only public periodic reservations and currently generated candidates are used.
This certifies physical expected-SLA feasibility, not feasibility under every
extra H restriction, sample-path satisfaction, or the learned controller.
"""
import json
from r20_6g_tsn.env import R20Environment
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.scenarios.scenario_trace import Scenario
from r20_6g_tsn.experiments.stage8_constraint_active import OUT,make_case,protocol,templates
from r20_6g_tsn.verification.stage7_integrity import write


def reservation(name,tick):
    ms=30720;slot=tick//ms;window=0 if tick%ms==7688 else 1
    if name=='light_attempt_overload':return f'f{2*(slot%2)+window}'
    if name=='mixed_period_deadline':
        if slot%2==0 and window==0:return 'f0'
        if slot%4==0 and window==1:return 'f1'
        if slot%4==1 and window==0:return 'f2'
        if slot%8==1 and window==1:return 'f3'
        return None
    if slot%2==0:return 'f0' if window==0 else 'f1'
    if slot%4==1:return 'f2' if window==0 else 'f3'
    return None


def run():
    c=load_model_config();rows=[]
    for name in protocol()['primary_templates']:
        original,targets=make_case(name,128,700)
        outcomes=tuple((p.packet_id,(False,False)) for p in original.packets)
        scenario=Scenario('certificate_'+name,'all-failure adversarial branch; reservations independent of outcomes',original.packets,outcomes)
        env=R20Environment(c);o,i=env.reset(scenario);planned={}
        while not i['terminated']:
            flow=reservation(name,o.tick)
            candidates=env._context.candidates
            choices=[(j+1,p) for j,p in enumerate(candidates) if p.flow_id==flow and p.attempt_count==0 and o.action_mask[j+1]]
            action=choices[0][0] if choices else 0
            if choices:
                p=choices[0][1];delivery=c.optimistic_delivery(env._context.end_tick)
                assert delivery<=p.deadline_tick
                planned[p.packet_id]=dict(flow=flow,first_tx=o.tick,success_branch_delivery=delivery,deadline=p.deadline_tick)
            o,_,done,truncated,_=env.step(action);assert not truncated;i={'terminated':done}
        report=env.report()
        assert len(planned)==len(original.packets)
        assert all(len(p['attempts'])==1 for p in report['packets'].values())
        rows.append(dict(template=name,all_packets_scheduled_once=len(planned),generated=len(original.packets),
            minimum_success_branch_margin_ticks=min(p['deadline']-p['success_branch_delivery'] for p in planned.values()),
            iid_expected_miss_rate_per_flow='.1',targets=targets,
            all_targets_at_least_p=all(float(e)>=.1 for e in targets.values()),
            planned=planned,scope='physical original mask; no-future reservation, no recovery; extra H feasibility not certified'))
    value=dict(passed=all(r['all_targets_at_least_p'] for r in rows),rows=rows,
        argument='Each generated packet gets one legal transmission independently of outcomes; success=.9 iid; all epsilon>=.1. Strong law gives each infinite periodic-flow miss limit=.1. Finite burst flow gets only finite expected bound.',
        limitation='Not a sample-path SLA guarantee, not evidence that learned H-masked policies satisfy targets, no oracle used')
    write(OUT/'physical_SLA_certificate.json',value)
    print(json.dumps({k:v for k,v in value.items() if k!='rows'},ensure_ascii=False))


if __name__=='__main__':run()
