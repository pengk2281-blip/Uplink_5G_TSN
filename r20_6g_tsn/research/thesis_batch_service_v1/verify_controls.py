"""Second finite integration phase; shares the original cumulative budget."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import time
import traceback

from .runtime import (ROOT, SPEC_PATH, ServiceVQ, Observation, PublicPacket,
                      make_config, periodic_fixture, legal_actions)
from .controls import TwoWindowPlanner, packet_features
from .verify import Budget, OUT, sha, save
from ...model.traffic import PacketSpec


def run():
    budget=Budget()
    freeze=ROOT/'docs/THESIS_BATCH_SERVICE_V1_CONTROL_FREEZE.md'
    prior=json.loads((OUT/'attempt_1_result.json').read_text(encoding='utf-8'))
    manifest={'protocol_sha256':sha(freeze),'config_sha256':sha(SPEC_PATH),
              'code_sha256':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
              'budget_before':dict(budget.state)}
    save(OUT/'controls_freeze.json',manifest)
    checks,records={},[]
    def check(name,condition,detail=None):
        checks[name]={'pass':bool(condition),'detail':detail}
        if not condition:
            raise AssertionError(name)
        budget.check()
    try:
        c=make_config(1)
        pair=(PacketSpec('a',0,30720,flow_id='A0',ue_id='ueA0'),
              PacketSpec('b',0,30720,flow_id='B0',ue_id='ueB0'))
        mean=F(0)
        root_score=None
        root_action=None
        for bits in product((False,True),repeat=4):
            planner=TwoWindowPlanner(c)
            outcomes={'a':bits[:2],'b':bits[2:]}
            sim=budget.create(c,outcomes,planner)
            sim.add_trace(pair)
            obs,reward=sim.finish_reports()
            budget.complete()
            dec=sim.decisions[0]
            scores=planner.scores(dec['observation'],dec['actions'])
            root_score=max(scores)
            root_action=dec['chosen']
            weight=F(1)
            for yes in bits:
                weight *= F(9,10) if yes else F(1,10)
            mean += weight*sum(r.on_time for r in obs.reports)
            check(f'branch_{bits}:reports',reward==F(sum(p.on_time for p in sim.packets.values()),2))
            records.append({'bits':bits,'weight':weight,'D':sum(r.on_time for r in obs.reports),
                            'first_action':root_action})
        check('two_window_root_equals_physical_full_expectation',root_score==mean==F(1809,1000),
              {'planner_root':root_score,'physical_sum':mean,'first_action':root_action})
        check('same_information_rule_covers_pair_deferral',sum(x is not None for x in root_action)==1)
        timing=[]
        mixed=periodic_fixture(event_ticks=(307200,921600,1536000))
        for quota in (1,2):
            cfg=make_config(quota)
            planner=TwoWindowPlanner(cfg)
            def timed(obs,actions):
                t=time.perf_counter()
                action=planner(obs,actions)
                timing.append(time.perf_counter()-t)
                return action
            sim=budget.create(cfg,{p.packet_id:(True,True) for p in mixed},timed)
            sim.add_trace(mixed)
            final,reward=sim.finish_reports()
            budget.complete()
            check(f'K{quota}:full_report_reconstruction',reward==F(sum(p.on_time for p in sim.packets.values()),99)
                  and len(final.reports)==99)
            for mode in ('base','history','occupancy','VQ'):
                encodings=[packet_features(d['observation'],cfg,mode) for d in sim.decisions]
                check(f'K{quota}:{mode}:equal_dimensions',all(len(vector)==8 for rows in encodings for pid,vector in rows))
                check(f'K{quota}:{mode}:identical_packet_masks',all(tuple(pid for pid,v in rows)==tuple(p.packet_id for p in d['observation'].packets)
                      for rows,d in zip(encodings,sim.decisions)))
            check(f'K{quota}:VQ_windows_connected',any(any(v!=0 for v in vector[4:])
                   for d in sim.decisions for pid,vector in packet_features(d['observation'],cfg,'VQ')))
            records.append({'quota':quota,'fixed_all_success_mixed_P_s':reward,
                            'attempts':len(sim.resources.reservations),'reports':len(final.reports),
                            'scope':'single fixed technical fixture, not performance estimate'})
            save(OUT/f'controls_K{quota}_decisions.json',sim.decisions)
        check('freeze_unchanged',sha(freeze)==manifest['protocol_sha256'] and sha(SPEC_PATH)==manifest['config_sha256'])
        old=json.loads((OUT/'attempt_1_freeze.json').read_text(encoding='utf-8'))['old_files_sha256']
        check('old_files_still_unchanged',all(sha(ROOT.parent/rel)==digest for rel,digest in old.items()))
        budget.check()
        timing.sort()
        result={'status':'technical_checks_passed','checks':checks,'records':records,
                'budget':dict(budget.state),'planner_decision_seconds':{'count':len(timing),
                'mean':sum(timing)/len(timing),'p95':timing[min(len(timing)-1,int(len(timing)*0.95))],
                'max':max(timing)},'training_updates':0,'random_trajectories':0,
                'technical_learning_interface_ready':True,
                'finite_learning_research_admission':'conditional_yes: public controllable space and valid interface; no prior RL positive result required',
                'learning_execution_authorized':False,
                'remaining_protocol_items':['freeze exact optimizer/encoder/seed lists and paired CI implementation before a separately authorized pilot',
                                            'planner only forecasts currently generated workload; include public periodic predictions fairly in pilot'],
                'stop_reason':'planned technical/control integration completed; training not started'}
        save(OUT/'controls_result.json',result)
        combined={'status':'technical_checks_passed','phase1':prior,'phase2':result,
                  'budget':dict(budget.state),'old_stops_preserved':True,'RL_advantage':'unknown',
                  'VQ_independent_increment':'unknown','learning_execution_authorized':False}
        save(OUT/'result.json',combined)
        print(json.dumps({'status':result['status'],'checks':len(checks),'budget':budget.state,
                          'planner_timing':result['planner_decision_seconds']},ensure_ascii=False))
    except Exception:
        budget.state['failed_cases']+=1
        budget.persist()
        save(OUT/'controls_failure.json',{'traceback':traceback.format_exc(),'checks':checks,
                                         'records':records,'budget':budget.state})
        raise
    finally:
        budget.persist()


if __name__=='__main__':
    run()
