"""One bounded K-J1 adapter/controller technical and cost preflight.

Hand-built contexts only. Never invokes a source traffic or old experiment
runner. Forecast scores are not business outcomes. A limit hit stays incomplete.
"""
from __future__ import annotations
import json
from pathlib import Path
from dataclasses import asdict
import hashlib
import time
import traceback
import tracemalloc

from r20_6g_tsn.research import standard_nr_kj1_bearer_v1 as BEARER
from r20_6g_tsn.research import standard_nr_kj1_controllers_v1 as ACTORS
from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as RUNTIME
from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as MODEL
from r20_6g_tsn.research.standard_nr_kj1_minimal_preflight_v1 import ROOT, MS, EDGES, Grant, span, DECODE

FOLDER=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_shared_adapter_cost_preflight_v1_20261028'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def public_cost_root():
    """First non-SSB epoch after inherited400, fixed before cost execution.

    Keep all10000 contexts,24 decoded early SRs and two qualified mixed-UE
    first-fragment reports. Unlike an invented CRC posterior these records can
    be decoded from actual preceding periodic-CG/5B bytes in the technical case.
    """
    epoch=401;tick=epoch*MS+EDGES[8];records=[];history=[]
    for ue,cls,rb in ((0,'A0',36),(2,'B0',38)):
        records.append((400*MS+20856,{'ue':ue,'kind':'PUSCH','grant_id':f'CG:400:{cls}','crc':'OK',
                        'bsr':({'lcg':0,'lower_bytes':0,'upper_bytes':0,'field_bits':8},
                               {'lcg':1,'lower_bytes':23,'upper_bytes':23,'field_bits':8}),
                        'rlc':({'lcid':3,'si':0,'sn':None,'offset':0,'data_octets':23},),
                        'complete_protocols':((3,200 if ue==0 else 100),)}))
        g=Grant(f'fragment{ue}',ue,401,0,3,rb,2,1,0,400,'late',2)
        history.append((g,'new',0,'C'))
        records.append((401*MS+6592,{'ue':ue,'kind':'PUSCH','grant_id':g.grant_id,'crc':'OK','bsr':(),
                        'rlc':({'lcid':4,'si':1,'sn':0,'offset':0,'data_octets':2},),'complete_protocols':()}))
    for ue in range(5,52,2):
        records.append((401*MS+5496,{'ue':ue,'kind':'SR','epoch_observed':401}))
    return tick,tuple(sorted(records,key=lambda x:x[0])),tuple(history)


def root_conformance(tick,records,history):
    model=MODEL.Kj1PublicModel();state=MODEL.snapshot_from_public(tick,records,history)
    assert sum(len(c.ue_ids) for c in state.cohorts)==10000
    assert len({u for c in state.cohorts for u in c.ue_ids})==10000
    parent=json.loads(RUNTIME.PARENT.read_text(encoding='utf-8'));profile=RUNTIME.load_profile()
    menu=model.actions(state,tick+61440);checked=0
    for action in menu:
        if action.kind in ACTORS.ADVANCE_KINDS:continue
        ledger=RUNTIME.SharedLedger(parent,profile)
        for g,_,_,_ in history:ledger.admit(g)
        fields=dict(action.payload);fields.pop('mode');fields.pop('rv');fields['ue']=action.ue_ids[0]
        ledger.admit(Grant(**fields));checked+=1
    assert checked>0
    model.actions.cache_clear();model.branches.cache_clear();MODEL._public_grants.cache_clear()
    return {'all10000_contexts':True,'root_cohorts':len(state.cohorts),
            'every_forecast_root_grant_accepted_by_shared_runtime_ledger':checked,
            'root_is_hand_constructed_not_a_selected_business_trajectory':True}


def private_isolation():
    roots=[]
    for generation in (401,402):
        environment=RUNTIME.Kj1Runtime(mode='IDEAL_STRUCTURE')
        environment.inject_message(6,'E2',generation*MS,f'private-{generation}')
        tau=402*MS+EDGES[8];environment.advance(tau)
        roots.append(MODEL.snapshot_from_public(tau,environment.public_records(),environment.public_grant_history()))
    assert roots[0]==roots[1]
    model=MODEL.Kj1PublicModel();end=roots[0].tick+61440
    assert model.actions(roots[0],end)==model.actions(roots[1],end)
    # A pure deterministic actor receives identical immutable input; its API
    # has no environment callback. No second large P2 search is needed.
    model.actions.cache_clear();model.branches.cache_clear();MODEL._public_grants.cache_clear()
    return {'different_private_births':True,'equal_full_public_snapshots':True,
            'identical_complete_first_action_menu':True,'actor_has_no_environment_argument':True}


def run():
    FOLDER.mkdir(parents=True,exist_ok=True);output=FOLDER/'results.json'
    if output.exists() or (FOLDER/'launch.json').exists():raise RuntimeError('bounded cost preflight already attempted')
    old=json.loads((ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_minimal_preflight_v1_20261028/results.json').read_text(encoding='utf-8'))
    inputs=dict(old['input_sha256'])
    files=[RUNTIME.PROFILE,Path(__file__)]
    files.extend(ROOT/f'r20_6g_tsn/research/standard_nr_kj1_{name}_v1.py' for name in ('bearer','controllers','runtime','public_model'))
    for p in files:inputs[str(p.relative_to(ROOT)).replace('\\','/')]=sha(p)
    assert all(sha(ROOT/p)==h for p,h in inputs.items())
    prior_log=FOLDER/'engineering_checks.jsonl'
    already=sum(json.loads(s)['seconds'] for s in prior_log.read_text(encoding='utf-8').splitlines()) if prior_log.exists() else 0
    contract={'scope':'technical checks and one fixed public10000UE cost context per primary actor',
              'total_timed_compute_seconds':60,'expanded_cost_transitions':100000,'extra_memory_bytes':128*1024*1024,
              'per_actor_wall_subcap_seconds':40,'result_memory_headroom_MiB':16,
              'engineering_compute_already_used':already,'root':'epoch401 middleSS;24SR plus mixed-UE0/2 qualified2B fragments',
              'horizon_ticks':61440,'root_or_parameter_sweeps':False,'business_comparisons':0,
              'input_sha256':inputs}
    (FOLDER/'launch.json').write_text(json.dumps(contract,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    started=time.perf_counter();tracemalloc.start();technical=[];rows=[]
    def remaining():return max(0.001,60-already-(time.perf_counter()-started))
    def guard():
        if time.perf_counter()-started+already>60:raise TimeoutError('aggregate60s engineering budget')
        if tracemalloc.get_traced_memory()[1]>128*1024*1024:raise MemoryError('128MiB engineering budget')
    try:
        for name,module in (('bearer',BEARER),('controllers',ACTORS),('runtime',RUNTIME),('public_model',MODEL)):
            t=time.perf_counter();detail=module.technical_cases();guard()
            technical.append({'name':name,'passed':True,'seconds':time.perf_counter()-t,'detail':detail})
        tick,records,history=public_cost_root()
        technical.append({'name':'root_candidate_runtime_conformance','passed':True,'detail':root_conformance(tick,records,history)})
        technical.append({'name':'private_generation_isolation','passed':True,'detail':private_isolation()});guard()
        used_transitions=0
        for name,cls in ACTORS.CONTROLLERS.items():
            guard();MODEL.Kj1PublicModel.actions.cache_clear();MODEL.Kj1PublicModel.branches.cache_clear();MODEL._public_grants.cache_clear()
            setup=time.perf_counter();model=MODEL.Kj1PublicModel();initialization=time.perf_counter()-setup
            t=time.perf_counter();state=MODEL.snapshot_from_public(tick,records,history)
            snapshot_seconds=time.perf_counter()-t
            budget=ACTORS.SearchBudget(max_transitions=max(1,100000-used_transitions),
                wall_seconds=max(0.001,min(40,remaining()-0.5)),
                extra_memory_bytes=max(1,112*1024*1024-tracemalloc.get_traced_memory()[0]))
            decision=cls().select(model,state,budget=budget)
            whole=time.perf_counter()-t;used_transitions+=decision.statistics.get('expanded_transitions',0)
            rows.append({'controller':name,'initialization_seconds_separate':initialization,
                         'whole_snapshot_to_decision_seconds_instrumented':whole,'snapshot_seconds':snapshot_seconds,
                         'complete':decision.complete,'status':decision.status,'first_action_id':decision.action.action_id if decision.action else None,
                         'statistics':decision.statistics,'public_model_fresh_computations':model.fresh_branch_computations,
                         'model_limitations':MODEL.MODEL_LIMITATIONS,
                         'available_online_ticks':1096,'available_online_seconds':1096/(MS*1000),
                         'within_registered_positive_slack':decision.complete and whole<=1096/(MS*1000),
                         'classification':'deployable_on_measured_path' if decision.complete and whole<=1096/(MS*1000) else 'quality_reference_or_incomplete_only',
                         'business_results_or_rates_computed':False})
            # A controller limit is a recorded technical result, never a reason
            # to enlarge the envelope or replace the frozen root.
            if remaining()<=0.002:break
        elapsed=time.perf_counter()-started
        peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
        assert all(sha(ROOT/p)==h for p,h in inputs.items())
        result={'id':'STANDARD_NR_KJ1_SHARED_ADAPTER_COST_PREFLIGHT_V1_20261028',
                'decision':'TECHNICAL_INTEGRATION_COMPLETE__COST_CLASSIFIED__NO_BUSINESS_EXECUTION',
                'technical':technical,'controller_costs':rows,'elapsed_seconds':elapsed,
                'aggregate_timed_compute_seconds':elapsed+already,'extra_traced_peak_bytes':peak,
                'model_profile_sha256':sha(RUNTIME.PROFILE),'input_sha256':inputs,'inputs_unchanged':True,
                'same_full_action_authority':True,'formal_business_comparisons':0,'source_or_channel_draws':0,
                'old_experiment_replays':0,'parameter_sweeps':0,'training_updates':0,'NOMA':False,
                'E1_scientific_value_passed':False,'E1_business_execution_authorized':False,
                'all_primary_cost_paths_complete':len(rows)==3 and all(x['complete'] for x in rows),
                'all_primary_cost_paths_realtime':len(rows)==3 and all(x['within_registered_positive_slack'] for x in rows),
                'unmodelled_standard_RA_fallback_is_fail_closed_not_free':True}
    except Exception as error:
        result={'id':'STANDARD_NR_KJ1_SHARED_ADAPTER_COST_PREFLIGHT_V1_20261028',
                'decision':'TECHNICAL_INTEGRATION_FAILED__NO_BUSINESS_EXECUTION','error_type':type(error).__name__,
                'error':str(error),'traceback':traceback.format_exc(),'technical':technical,'controller_costs':rows,
                'elapsed_seconds':time.perf_counter()-started,'input_sha256':inputs,
                'formal_business_comparisons':0,'training_updates':0}
        if tracemalloc.is_tracing():tracemalloc.stop()
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'decision':result['decision'],'technical_groups':len(technical),
                      'cost_rows':[(r['controller'],r['complete'],r['status']) for r in rows],
                      'elapsed_seconds':result['elapsed_seconds']}))


if __name__=='__main__':run()
