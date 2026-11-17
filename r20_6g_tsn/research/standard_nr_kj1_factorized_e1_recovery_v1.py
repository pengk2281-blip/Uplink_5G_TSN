"""Single authorized IO recovery; the prior E1 scientific worker is unchanged."""
import time
ENTER=time.perf_counter()
import copy
import json
from pathlib import Path
import sys
import traceback
import types
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic,read,sha

ROOT=Path(__file__).resolve().parents[2]
PREV=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_e1_v1_20261030'
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_e1_recovery_v1_20261030'
MODULE='r20_6g_tsn.research.standard_nr_kj1_factorized_e1_recovery_v1'


def freeze():
    if (OUT/'protocol.json').exists():raise FileExistsError('one recovery only')
    old=read(PREV/'protocol.json');review=read(PREV/'review.json');result=read(PREV/'results.json')
    assert not result['complete'] and result['optimizer_updates']==870
    assert 'WinError 5' in result['reason'] and review['all_model_optimizer_tensors_finite']
    inputs=dict(old['inputs'])
    # A later policy-file revision was already documented; accept it prospectively,
    # while binding the old protocol and failure verbatim. No endpoint change.
    prior_goals=inputs['goals.md'];inputs['goals.md']=sha(ROOT/'goals.md')
    for f,h in inputs.items():assert sha(ROOT/f)==h,f
    for f in [Path(__file__),OUT/'PLAN.md',ROOT/'r20_6g_tsn/research/kj1_durable_meter_v4.py',
              ROOT/'r20_6g_tsn/research/kj1_shared_reader_probe_v1.py',
              *[PREV/n for n in ('protocol.json','results.json','review.json','settlement.json','task_cleanup.json',
                                'stopped_forensic_state.pt','progress.json','progress.json.tmp')]]:
        inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    old_cost=review['cost']['new_recorded_seconds'];old_update=result['phase_seconds']['UPDATE_0']
    overhead='integration_data_import_save_closeout'
    charged_phases=dict(result['phase_seconds']);charged_phases[overhead]=old_cost-old_update
    cumulative_caps=dict(old['budget']['phase_caps_seconds']);cumulative_caps['UPDATE_0']=360
    remaining_caps={k:v-charged_phases.get(k,0) for k,v in cumulative_caps.items()}
    budget=copy.deepcopy(old['budget']);budget['phase_caps_seconds']=remaining_caps
    budget['new_future_wall_cap_seconds']=5100-old_cost
    budget['authorization']='current user continues explicitly proposed engineering repair and same E1 recovery'
    p=dict(id='KJ1_FACTORIZED_E1_SINGLE_IO_RECOVERY_20261030',
        authorization='user: according to goals analyze next step and continue execution after IO failure/recovery recommendation',
        inputs=inputs,design=old['design'],learning=old['learning'],seed=old['seed'],budget=budget,
        inherited=review['cost'],scientific_training_authorized=True,attempts=1,output_bytes=old['output_bytes'],
        old_TRAIN0_recollection=False,meter='v4 share-delete live JSON reader; same atomic writer/ledger/stop',
        recovery=dict(original_total_cap_seconds=5100,already_spent_seconds=old_cost,
            already_incurred_optimizer_updates=870,charged_old_phase_seconds=charged_phases,
            cumulative_phase_caps_seconds=cumulative_caps,effective_remaining_phase_caps_seconds=remaining_caps,
            UPDATE0_cap_reason='old870 steps53.29s -> full3296 about201.9s; with failed prefix255.2s, finite360s cumulative cap;not guarantee',
            total_cap_unchanged=True,sum_of_phase_caps_may_exceed_total=True,all_caps_apply_simultaneously=True,
            IO_probe_wall_cap_seconds=60,IO_probe_charged_to=overhead,
            restart='restore original complete TRAIN0 initial model/emptyAdam/postcollectionRNG;never load870-step forensic state',
            scientific_worker='exact previous worker code object;only OUT and verify globals rebound',
            old_goals_sha256=prior_goals,new_goals_sha256=inputs['goals.md'],
            no_further_automatic_repair_or_retry=True))
    atomic(OUT/'protocol.json',p)
    atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),registration_seconds=time.perf_counter()-ENTER))


def verify():
    p=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256']
    for f,h in p['inputs'].items():assert sha(ROOT/f)==h,f
    return p


def prepare():
    p=verify();reg=read(OUT/'launch.json')['registration_seconds'];start=time.perf_counter()
    if (OUT/'spec.json').exists():raise FileExistsError('one recovery attempt')
    remaining=p['budget']['new_future_wall_cap_seconds']
    atomic(OUT/'spec.json',dict(module=MODULE,args=['worker',str(start+remaining-10-reg)],
        workload='ONE_AUTHORIZED_IO_RECOVERY_SAME_E1_NO_PARTIAL_RESUME',wall_cap_seconds=remaining-reg,
        cooperative_grace_seconds=2,journal_interval_seconds=1,aggregate_RSS_bytes=2*1024**3,
        inherited_lower=p['inherited']['cumulative_charge_lower_seconds']+reg,
        inherited_occupancy=p['inherited']['cumulative_conservative_occupancy_seconds']+reg,
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v4.py'),
        billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),business_endpoint_accesses=None,
        inherited_optimizer_updates=870,optimizer_count_scope='current target updates; add inherited870 for all incurred steps'))
    atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    p=verify();spec=read(OUT/'spec.json');reg=read(OUT/'launch.json')['registration_seconds']
    started=time.perf_counter();probe_result=None;entered_science=False
    def probe_guard():
        now=time.perf_counter()
        if now>=deadline or now-started>=60:raise TimeoutError('IO_PROBE_WALL')
        if (OUT/'STOP_REQUEST.json').exists():raise RuntimeError('COOPERATIVE_STOP')
    try:
        from r20_6g_tsn.research.kj1_shared_reader_probe_v1 import run_probe
        atomic(OUT/'progress.json',dict(phase='NO_BUSINESS_IO_PROBE',optimizer_updates=0,inherited_optimizer_updates=870))
        probe_result=run_probe(OUT/'io_probe',probe_guard)
        atomic(OUT/'io_precheck.json',probe_result)
        if not probe_result['passed']:raise RuntimeError('IO_PRECHECK_FAILED')
        probe_guard()
        from r20_6g_tsn.research import standard_nr_kj1_factorized_e1_v1 as original
        bound=types.FunctionType(original.worker.__code__,dict(original.worker.__globals__,OUT=OUT,verify=verify),
                                 argdefs=original.worker.__defaults__)
        assert bound.__code__ is original.worker.__code__
        atomic(OUT/'recovery_binding.json',dict(scientific_worker_code_unchanged=True,
            source_sha256=sha(ROOT/'r20_6g_tsn/research/standard_nr_kj1_factorized_e1_v1.py'),
            original_worker_failure_preserved=True,forensic_partial_not_loaded=True,
            old_optimizer_steps_incurred=870,io_precheck_sha256=sha(OUT/'io_precheck.json')))
        entered_science=True;code=bound(deadline)
        result=read(OUT/'results.json')
    except BaseException as error:
        code=1
        result=dict(status='INCOMPLETE_IO_RECOVERY_PRECHECK_STOP',complete=False,phase='IO_PRECHECK_OR_BINDING',
            reason=str(error),traceback=traceback.format_exc(),optimizer_updates=None if entered_science else 0,
            completed_episode_updates=None if entered_science else 0,
            new_trajectories=0,data_roles_accessed=[],phase_seconds={
                'integration_data_import_save_closeout':time.perf_counter()-spec['billing_entry_perf']+reg})
    result.update(engineering_recovery=True,inherited_optimizer_updates=870,
        all_incurred_optimizer_updates=870+result['optimizer_updates'] if result['optimizer_updates'] is not None else None,
        original_failure_evidence=str(PREV/'results.json'),IO_precheck_pass=bool(probe_result and probe_result['passed']),
        prior_partial_not_resumed=True,original_total_cap_seconds=5100)
    result['cumulative_phase_seconds']={k:result.get('phase_seconds',{}).get(k,0)+v
        for k,v in p['recovery']['charged_old_phase_seconds'].items()}
    for k,v in result.get('phase_seconds',{}).items():result['cumulative_phase_seconds'].setdefault(k,v)
    atomic(OUT/'results.json',result)
    return code


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker(float(sys.argv[2])))
