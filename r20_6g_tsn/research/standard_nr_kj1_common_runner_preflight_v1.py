"""One bounded data/common-runner qualification, never a full business comparison."""
from __future__ import annotations
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
import tracemalloc

ROOT=Path(__file__).resolve().parents[2]
FOLDER=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_common_runner_preflight_v1_20261028'
DATA=FOLDER/'development_data'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    temporary=Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)


def bindings():
    old=read(ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_incremental_kernel_successor_v1_20261028/cost_result.json')
    result=dict(old['input_sha256'])
    for path in [Path(__file__),FOLDER/'engineering_protocol.json',
                 ROOT/'r20_6g_tsn/research/standard_nr_kj1_common_runner_v1.py',
                 ROOT/'r20_6g_tsn/research/standard_nr_kj1_development_tape_v1.py',
                 ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_rule_analytic_structural_probe_design_v1_20261028/design.json']:
        result[path.relative_to(ROOT).as_posix()]=sha(path)
    return result


def verify(values):
    bad=[path for path,digest in values.items() if sha(ROOT/path)!=digest]
    if bad:raise RuntimeError(('input hash mismatch',bad))


def modules():
    from r20_6g_tsn.research import standard_nr_kj1_common_runner_v1 as C
    from r20_6g_tsn.research import standard_nr_kj1_development_tape_v1 as D
    from r20_6g_tsn.research.standard_nr_kj1_shared_preflight_v1 import public_cost_root
    return C,D,public_cost_root


def five_class_fixture(C,guard):
    """Five explicit messages over a few ms, no source episode or rule comparison."""
    rows=[]
    for ue,cls,epoch in [(0,'A0',2),(1,'A1',3),(2,'B0',4),(3,'B1',2),(5,'E2',2)]:
        rows.append({'token':'technical-'+cls,'ue':ue,'class_id':cls,
                     'generation_tick':epoch*C.MS,
                     'deadline_tick':(epoch+(2 if cls=='E2' else 1))*C.MS,
                     'application_hex':bytes(range(20)).hex()})
    runner=C.CommonRunner();runner.model.kernel_guard=guard;runner.inject_sources(rows,guard)
    late=2*C.MS+C.M.EDGES[12];runner.advance_to(late);guard()
    action=next(a for a in runner.model.actions(runner.public.state,late+61440)
                if a.kind=='full' and a.ue_ids==(5,) and dict(a.payload)['epoch']==3
                and dict(a.payload)['slot']==0)
    runner.commit(action);runner.advance_to(3*C.MS);guard()
    runner.advance_to(3*C.MS+C.M.EDGES[8]);guard()
    runner.advance_to(5*C.MS);guard()
    result=runner.evaluate(guard)
    assert result['generated']==5 and set(result['classes'])==set(C.CLASSES)
    assert all(v['generated']==1 and v['timely']==1 for v in result['classes'].values())
    assert sum(len(c.ue_ids) for c in runner.public.state.cohorts)==10000
    return {'all_five_classes_complete_in_explicit_small_fixture':True,
            'periodic_CG_not_shadow_double_counted':runner.public.statistics['periodic_completions_not_double_booked']>=4,
            'full_public_population':10000,'runner_costs':dict(runner.costs),
            'public_statistics':dict(runner.public.statistics)}


def technical():
    plan=read(FOLDER/'engineering_protocol.json');log=FOLDER/'technical_attempts.jsonl'
    attempts=[json.loads(s) for s in log.read_text(encoding='utf-8').splitlines()] if log.exists() else []
    used=sum(x['elapsed_seconds'] for x in attempts);cap=plan['data_technical_envelope']
    if len(attempts)>=cap['max_attempts_including_repairs'] or used>=cap['aggregate_wall_seconds']:
        raise RuntimeError('registered technical envelope exhausted')
    frozen=bindings();verify(frozen)
    save(FOLDER/f'technical_launch_{len(attempts)+1}.json',
         {'input_sha256':frozen,'remaining_seconds':cap['aggregate_wall_seconds']-used,
          'attempt':len(attempts)+1,'formal_business_comparisons':0})
    started=time.perf_counter();tracemalloc.start();checks=[];data_info={}
    def guard():
        if time.perf_counter()-started+used>cap['aggregate_wall_seconds']:raise TimeoutError('aggregate_data_technical_wall')
        if tracemalloc.get_traced_memory()[1]>cap['extra_traced_memory_bytes']:raise MemoryError('data_technical128MiB')
    try:
        C,D,root=modules();guard()
        before=time.perf_counter()
        created=not(DATA/D.MANIFEST_NAME).exists()
        if created:D.materialize(DATA,guard=guard)
        rows,manifest=D.load_validated(DATA,guard=guard)
        data_info={'newly_materialized_this_attempt':created,'total_private_messages':len(rows),
                   'tape_sha256':manifest['tape_sha256'],'manifest_sha256':sha(DATA/D.MANIFEST_NAME),
                   'seconds':time.perf_counter()-before}
        checks.append({'name':'full_private_development_data','passed':True,
                       'detail':D.technical_cases(rows,guard=guard)})
        checks.append({'name':'common_public_carry_contract','passed':True,'detail':C.technical_cases()});guard()
        checks.append({'name':'actual_five_class_byte_CQF_fixture','passed':True,
                       'detail':five_class_fixture(C,guard)})
        # Same public inputs despite distinct evaluator-private future arrivals.
        states=[]
        for generation in (100,101):
            r=C.CommonRunner();r.runtime.inject_message(9,'E2',generation*C.MS,'private-case')
            states.append(r.advance_to(0))
        assert states[0]==states[1]
        bad=C.PublicCarryAdapter()
        try:bad.observe(1,((0,{'ue':5,'kind':'SR','epoch_observed':0,'generation_tick':0}),))
        except C.PublicCarryScopeExit:pass
        else:raise AssertionError('private field accepted')
        checks.append({'name':'private_information_boundary','passed':True,
                       'different_private_future_same_public_state':True,'private_field_rejected':True})
        # This is an unserved explicit protocol counterexample, not a business rate.
        r=C.CommonRunner();r.runtime.inject_message(5,'E2',2*C.MS,'SR-exhaustion-case')
        try:r.advance_to(12*C.MS)
        except C.R.RuntimeScopeExit as error:assert 'unmodelled_RA' in str(error)
        else:raise AssertionError('n4 RA silently recovered')
        checks.append({'name':'RA_scope_abort','passed':True,'free_RA_or_fake_business_failure':False})
        tick,records,history=root();state=C.PublicCarryAdapter().observe(tick,records,history)
        assert sum(len(c.ue_ids) for c in state.cohorts)==10000
        common=C.CommonPublicModel();menu=common.actions(state,tick+61440)
        assert len(menu)==817
        for cls in (C.O.OptimizedRE,C.O.OptimizedRH):
            guard();m=C.CommonPublicModel();m.kernel_guard=guard
            answer=cls().select(m,state,budget=C.A.SearchBudget(wall_seconds=2.0,extra_memory_bytes=112*1024*1024))
            assert answer.complete and answer.action in menu
        checks.append({'name':'same_full_menu_complete_rule_decisions','passed':True,
                       'root_menu_count':817,'no_previous_episode_oracle_equivalence_claim':True})
        guard();status='DATA_AND_TECHNICAL_PASS';error=None
    except BaseException:
        status='DATA_OR_TECHNICAL_NOT_PASSED';error=traceback.format_exc()
    elapsed=time.perf_counter()-started;peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop();verify(frozen)
    result={'id':'KJ1_COMMON_RUNNER_TECHNICAL_V1','status':status,'elapsed_seconds':elapsed,
            'aggregate_technical_seconds':used+elapsed,'extra_traced_peak_bytes':peak,
            'data':data_info,'checks':checks,'error':error,'input_sha256':frozen,
            'complete_source_policy_episodes_run':0,'formal_business_comparisons':0,'training_updates':0,'NOMA':False}
    with log.open('a',encoding='utf-8') as stream:stream.write(json.dumps(result,ensure_ascii=False)+'\n')
    save(FOLDER/'technical_result.json',result)
    print(json.dumps({k:result[k] for k in ('status','elapsed_seconds','aggregate_technical_seconds','error')},ensure_ascii=False))


def freeze_cost():
    technical=read(FOLDER/'technical_result.json')
    if technical['status']!='DATA_AND_TECHNICAL_PASS':raise RuntimeError('technical gate not passed')
    if(FOLDER/'cost_launch.json').exists():raise RuntimeError('cost budget already registered')
    verify(technical['input_sha256']);plan=read(FOLDER/'engineering_protocol.json')
    save(FOLDER/'cost_launch.json',dict(plan['cost_envelope_to_freeze_after_technical'],
        id='KJ1_COMMON_RUNNER_COST_ONLY_V1',input_sha256=technical['input_sha256'],
        technical_sha256=sha(FOLDER/'technical_result.json'),
        tape_sha256=technical['data']['tape_sha256'],manifest_sha256=sha(DATA/'private_manifest.json'),
        fixed_schedule=['loadandvalidateonefulltape','construct/inject11500sourceswithoutadvancingorpolicy','onecompleteR-EandR-Hdecisiononfixed10000publicroot','measurepubliccommit/sametimecarry','onefinitefiveclasswiredfixture'],
        no_full_development_tape_policy_run=True,no_P2_or_retry=True,
        cost_is_not_deployment_or_wholeepisode_completion_bound=True))
    print('independent common-runner cost budget frozen')


def cost():
    launch=read(FOLDER/'cost_launch.json');verify(launch['input_sha256'])
    if(FOLDER/'cost_started.json').exists():raise RuntimeError('one cost attempt already spent')
    save(FOLDER/'cost_started.json',{'cost_launch_sha256':sha(FOLDER/'cost_launch.json'),'attempt':1})
    started=time.perf_counter();tracemalloc.start();phases={};decisions=[];fresh=0;transitions=0;C=None
    def guard():
        if time.perf_counter()-started>launch['wall_seconds']-0.2:raise TimeoutError('common_cost_wall_seconds')
        if tracemalloc.get_traced_memory()[1]>launch['extra_traced_memory_bytes']:raise MemoryError('common_cost128MiB')
    try:
        before=time.perf_counter();C,D,root=modules();phases['module_import_seconds']=time.perf_counter()-before
        before=time.perf_counter();rows,manifest=D.load_validated(DATA,guard=guard)
        assert manifest['tape_sha256']==launch['tape_sha256']
        phases['load_and_validate_full_tape_seconds']=time.perf_counter()-before
        before=time.perf_counter();initial=C.CommonRunner();initial.model.kernel_guard=guard
        phases['full_runner_initialization_seconds']=time.perf_counter()-before
        before=time.perf_counter();initial.inject_sources(rows,guard)
        phases['inject11500_private_sources_seconds']=time.perf_counter()-before
        assert initial.runtime.tick==0 and not initial.runtime.public_records()
        phases['full_source_initialization_only_no_policy_or_trajectory']=True
        del initial;gc.collect();guard()
        tick,records,history=root()
        for name,cls in [('R-E',C.O.OptimizedRE),('R-H',C.O.OptimizedRH)]:
            before=time.perf_counter();model=C.CommonPublicModel();model.kernel_guard=guard
            model.max_branch_computations=max(1,launch['max_model_fresh_computations']-fresh)
            carry=C.PublicCarryAdapter(model);setup=time.perf_counter()-before
            before=time.perf_counter();state=carry.observe(tick,records,history);update=time.perf_counter()-before
            assert sum(len(c.ue_ids) for c in state.cohorts)==10000
            before=time.perf_counter()
            answer=cls().select(model,state,budget=C.A.SearchBudget(
                max_transitions=max(1,launch['max_actor_transitions']-transitions),
                wall_seconds=max(0.000001,launch['wall_seconds']-(time.perf_counter()-started)-0.3),
                extra_memory_bytes=max(1,112*1024*1024-tracemalloc.get_traced_memory()[0])))
            decide=time.perf_counter()-before;fresh+=model.fresh_branch_computations
            transitions+=answer.statistics.get('expanded_transitions',0)
            commit=None
            if answer.complete and answer.action.kind not in C.A.ADVANCE_KINDS:
                before=time.perf_counter();carry.commit(answer.action);carry.observe(tick);commit=time.perf_counter()-before
                assert carry.state.token[0].used==1
            decisions.append({'controller':name,'initialization_seconds':setup,'public_update_seconds':update,
                'decision_seconds':decide,'public_commit_same_tick_sync_seconds':commit,
                'complete':answer.complete,'status':answer.status,'action_id':answer.action.action_id if answer.action else None,
                'statistics':answer.statistics,'public_carry_statistics':dict(carry.statistics),
                'terminal_statistics':model.terminal_kernel_statistics(),'model_fresh_computations':model.fresh_branch_computations,
                'deployable_baseline_claim':False,'business_rate_computed':False})
            guard()
        before=time.perf_counter();detail=five_class_fixture(C,guard)
        phases['finite_real_byte_publiccarry_fixture_seconds']=time.perf_counter()-before
        phases['finite_fixture_public_statistics']=detail['public_statistics']
        guard();status='BOUNDED_COMMON_COST_PREFLIGHT_COMPLETE';error=None
    except BaseException:
        status='BOUNDED_COMMON_COST_PREFLIGHT_INCOMPLETE';error=traceback.format_exc()
    elapsed=time.perf_counter()-started;peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop();verify(launch['input_sha256'])
    result={'id':'KJ1_COMMON_RUNNER_COST_ONLY_V1','status':status,'elapsed_seconds':elapsed,
        'within_wall_limit':elapsed<=launch['wall_seconds'],'extra_traced_peak_bytes':peak,
        'phases':phases,'rule_decisions':decisions,'model_fresh_computations':fresh,
        'actor_transitions':transitions,'error':error,'input_sha256':launch['input_sha256'],
        'tape_sha256':launch['tape_sha256'],'complete_source_policy_episodes_run':0,
        'formal_business_comparisons':0,'channel_draws':0,'training_updates':0,'NOMA':False,
        'whole_episode_completion_cost_bound_established':False,'deployable_baseline_claim':False}
    save(FOLDER/'cost_result.json',result)
    print(json.dumps({k:result[k] for k in ('status','elapsed_seconds','error')},ensure_ascii=False))


if __name__=='__main__':
    {'technical':technical,'freeze-cost':freeze_cost,'cost':cost}[sys.argv[1]]()
