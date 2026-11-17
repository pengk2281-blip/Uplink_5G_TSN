"""One authorized frozen K-J1 attempt, supervised outside immutable policies.

Sequential one-shot R-E/R-H, durable atomic records and independent wall guards.
This module does not change any rule, model, source tape or scientific threshold.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
PREFLIGHT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_common_runner_preflight_v1_20261028'
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_rule_analytic_structural_attempt_v1_20261028'
PROTOCOL=PREFLIGHT/'structural_attempt_protocol.json'
MODULE='r20_6g_tsn.research.standard_nr_kj1_structural_attempt_v1'
CLASSES=('A0','A1','B0','B1','E2')
N=dict(zip(CLASSES,(500,500,250,250,10000)))
ACTIVE_CHILD=None


def rd(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)


def verify():
    launch=rd(OUT/'launch.json');protocol=rd(PROTOCOL)
    assert sha(PROTOCOL)==launch['protocol_sha256']
    assert sha(__file__)==launch['execution_driver_sha256']
    for path,digest in launch['input_sha256'].items():
        if sha(ROOT/path)!=digest:raise RuntimeError(('frozen input mismatch',path))
    assert protocol['comparison']['order']==['R-E','R-H']
    assert protocol['finite_management_budget']['per_policy_end_to_end_wall_seconds']==900
    assert protocol['finite_management_budget']['two_policy_total_wall_seconds']==1800
    assert protocol['finite_management_budget']['per_policy_extra_traced_peak_bytes']==268435456
    assert protocol['bindings']['tape_sha256']==launch['tape_sha256']
    return launch,protocol


def policy(name,deadline):
    if name not in ('R-E','R-H'):raise ValueError('unregistered policy')
    started=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    marker=OUT/f'{name}.started.json'
    with marker.open('x',encoding='utf-8') as stream:
        json.dump({'policy':name,'pid':os.getpid(),'attempt':1,'started_perf':started},stream)
    raw=None
    try:
        launch,protocol=verify()
        from r20_6g_tsn.research.standard_nr_kj1_common_runner_v1 import (
            run_materialized_episode,RunLimits)
        limit=protocol['finite_management_budget']
        remaining=min(900.0,deadline-time.perf_counter())-0.25
        if remaining<=0:
            raw={'status':'INCOMPLETE_ENGINEERING_BUDGET','complete':False,
                 'reason':'launch_and_validation_consumed_policy_wall_budget'}
        else:
            raw=run_materialized_episode(PREFLIGHT/'development_data',
                RunLimits(remaining,limit['per_policy_model_fresh_computation_attempts'],
                          limit['per_policy_actor_transitions'],limit['per_policy_extra_traced_peak_bytes']),
                rule_name=name,execution_authorized=True)
        result={'policy':name,'attempt':1,'outcome':raw,
                'child_total_wall_seconds':time.perf_counter()-started,
                'planned_class_denominators':N,'planned_total_denominator':11500,
                'protocol_sha256':launch['protocol_sha256'],'tape_sha256':launch['tape_sha256'],
                'private_source_or_CQF_never_passed_to_actor':True,
                'thresholds_filled':False,'deployable_baseline_claim':False,
                'training_updates':0,'P2_runs':0,'NOMA':False}
    except BaseException:
        result={'policy':name,'attempt':1,'outcome':{
            'status':'ENGINEERING_EXECUTION_FAILURE','complete':False,
            'traceback':traceback.format_exc()},'raw_outcome_before_error':raw,
            'child_total_wall_seconds':time.perf_counter()-started,
            'planned_class_denominators':N,'planned_total_denominator':11500,
            'deployable_baseline_claim':False,'NOMA':False}
    atomic(OUT/f'{name}.result.json',result)
    print(json.dumps({'policy':name,'status':result['outcome']['status'],
                      'complete':result['outcome']['complete']},ensure_ascii=False),flush=True)


def qualify(policy_record):
    outcome=policy_record['outcome']
    if not outcome.get('complete') or outcome.get('status')!='COMPLETE_STRUCTURAL_EPISODE':
        return {'status':outcome['status'],'complete':False,'class_counts':None,
                'class_rates':None,'total_rate':None,'protection':None,'U_minus_L':None,
                'reason':outcome.get('reason'),'traceback':outcome.get('traceback'),
                'planned_class_denominators':N,'planned_total_denominator':11500,
                'no_incomplete_messages_counted_as_business_failure':True}
    evaluation=outcome['evaluation'];classes=evaluation['classes']
    assert set(classes)==set(CLASSES)
    for name,count in N.items():
        row=classes[name]
        assert row['generated']==count
        assert row['timely']+row['late']+row['undelivered']==count
    delivered=sum(row['timely'] for row in classes.values())
    assert evaluation['generated']==11500 and evaluation['timely']==delivered
    certificate=rd(PREFLIGHT/'development_data/private_manifest.json')['validation']
    upper=certificate['same_tape_static_capacity_upper_counts']['all_classes']
    if delivered>upper:
        return {'status':'EVALUATION_OR_CAPACITY_CERTIFICATE_INCONSISTENCY','complete':False,
                'raw_complete_evaluation_preserved':True,'class_counts':None,
                'class_rates':None,'total_rate':None,'protection':None,'U_minus_L':None,
                'planned_class_denominators':N,'planned_total_denominator':11500}
    rates={c:classes[c]['timely']/N[c] for c in CLASSES}
    q=sum(max(0,classes[c]['timely']-outside) for c,outside in zip(CLASSES[:4],(250,250,125,125)))
    event_upper=min(10000,10000-certificate['private_window_event_count_n_I']+min(7028,7032-q))
    return {'status':outcome['status'],'complete':True,'class_counts':classes,
            'class_rates':rates,'total_delivered':delivered,'total_rate':delivered/11500,
            'rho_sample_feasibility_domain_upper':rates,'rho_or_delta_adopted':False,
            'U_minus_L':{'upper_count':upper,'lower_count':delivered,'count_gap':upper-delivered,
                         'rate_gap':(upper-delivered)/11500,'same_tape_only':True,
                         'not_observed_method_gain':True},
            'conditional_event_upper':{'required_window_periodic_q_lower':q,'upper_count':event_upper,
                                       'event_gap':event_upper-classes['E2']['timely'],
                                       'scope':'same trace and preserve at least these whole periodic counts'},
            'protection':'five-class sample domain only; independent thresholds remain null'}


def coordinate():
    global ACTIVE_CHILD
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'coordinator.started.json').open('x',encoding='utf-8') as stream:
        json.dump({'pid':os.getpid(),'attempt':1,'time':time.time()},stream)
    global_started=time.perf_counter();launch,protocol=verify()
    atomic(OUT/'progress.json',{'state':'STARTING','pid':os.getpid(),'heartbeat':0})
    records=[];heartbeat=0
    for name in protocol['comparison']['order']:
        verify()
        remaining=1800-(time.perf_counter()-global_started)
        if remaining<=0:
            record={'policy':name,'attempt':0,'outcome':{
                'status':'NOT_STARTED_TOTAL_BUDGET_EXHAUSTED','complete':False}}
            atomic(OUT/f'{name}.result.json',record);records.append(record);continue
        policy_started=time.perf_counter();deadline=policy_started+min(900.0,remaining)
        command=[sys.executable,'-B','-X','utf8','-m',MODULE,'policy',name,repr(deadline)]
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
        with (OUT/f'{name}.stdout.log').open('w',encoding='utf-8') as stdout,\
             (OUT/f'{name}.stderr.log').open('w',encoding='utf-8') as stderr:
            child=subprocess.Popen(command,cwd=str(ROOT),env=env,stdout=stdout,stderr=stderr)
            ACTIVE_CHILD=child
            killed=False
            while child.poll() is None:
                now=time.perf_counter()
                if now>=deadline or now-global_started>=1800:
                    child.kill();child.wait();killed=True;break
                heartbeat+=1
                atomic(OUT/'progress.json',{
                    'state':'POLICY_RUNNING','policy':name,'pid':os.getpid(),'policy_pid':child.pid,
                    'heartbeat':heartbeat,'policy_wall_seconds':now-policy_started,
                    'total_wall_seconds':now-global_started,'policy_deadline_perf':deadline,
                    'completed_policies':[x['policy'] for x in records]})
                time.sleep(min(1.0,max(0.01,deadline-now)))
            ACTIVE_CHILD=None
        path=OUT/f'{name}.result.json'
        if killed or not path.exists():
            prior_record=rd(path) if path.exists() else None
            record={'policy':name,'attempt':1,'outcome':{
                'status':'INCOMPLETE_EXTERNAL_HARD_WALL' if killed else 'ENGINEERING_PROCESS_FAILURE',
                'complete':False,'reason':'external watchdog terminated child' if killed else 'child exited without atomic result',
                'returncode':child.returncode},'planned_class_denominators':N,
                'planned_total_denominator':11500}
            if prior_record is not None:record['raw_record_before_external_stop']=prior_record
            atomic(path,record)
        else:record=rd(path)
        record['supervised_policy_wall_seconds']=time.perf_counter()-policy_started
        record['external_hard_wall_terminated']=killed
        record['child_returncode']=child.returncode
        atomic(path,record);records.append(record)
        atomic(OUT/'progress.json',{'state':'POLICY_FINISHED','policy':name,'heartbeat':heartbeat,
            'total_wall_seconds':time.perf_counter()-global_started,
            'status':record['outcome']['status'],'completed_policies':[x['policy'] for x in records]})
    verify()
    qualified={record['policy']:qualify(record) for record in records}
    comparison=None
    if all(qualified[n]['complete'] for n in ('R-E','R-H')):
        delta={c:qualified['R-H']['class_rates'][c]-qualified['R-E']['class_rates'][c] for c in CLASSES}
        comparison={'R_H_minus_R_E_class_rates':delta,
            'R_H_minus_R_E_total_count':qualified['R-H']['total_delivered']-qualified['R-E']['total_delivered'],
            'minimum_required_class_loss_allowance':{c:max(0,-delta[c]) for c in CLASSES},
            'independent_rho_delta_epsilon':None,'no_policy_class_best_splicing':True}
    result={'id':'KJ1_RULE_ANALYTIC_STRUCTURAL_ATTEMPT_V1_20261028',
        'status':'COMPLETE_PAIRED_STRUCTURAL_EPISODES' if comparison is not None else 'BOUNDED_ATTEMPT_INCOMPLETE',
        'protocol_sha256':launch['protocol_sha256'],'tape_sha256':launch['tape_sha256'],
        'total_supervisor_wall_seconds':time.perf_counter()-global_started,
        'records':records,'qualified_policy_results':qualified,'protection_comparison':comparison,
        'same_tape_total_upper_count':9798,'planned_class_denominators':N,'planned_total_denominator':11500,
        'denominators_truncated':False,'thresholds_filled':False,'formal_E1_PASS':False,
        'deployable_rule_claim':False,'P2_runs':0,'old_experiment_replays':0,
        'parameter_sweeps':0,'training_updates':0,'NOMA':False}
    atomic(OUT/'results.json',result)
    atomic(OUT/'progress.json',{'state':'ATTEMPT_FINISHED','heartbeat':heartbeat,
        'total_wall_seconds':result['total_supervisor_wall_seconds'],'result_status':result['status'],
        'policy_status':{p:r['status'] for p,r in qualified.items()}})
    print(json.dumps({'status':result['status'],'policies':{p:r['status'] for p,r in qualified.items()}},ensure_ascii=False),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='coordinate':
        try:coordinate()
        except BaseException:
            if ACTIVE_CHILD is not None and ACTIVE_CHILD.poll() is None:
                ACTIVE_CHILD.kill();ACTIVE_CHILD.wait()
            OUT.mkdir(parents=True,exist_ok=True)
            atomic(OUT/'failure.json',{'status':'COORDINATOR_ENGINEERING_FAILURE',
                   'traceback':traceback.format_exc(),'no_automatic_retry':True})
            raise
    elif sys.argv[1]=='policy':policy(sys.argv[2],float(sys.argv[3]))
    else:raise ValueError('coordinate or policy only')
