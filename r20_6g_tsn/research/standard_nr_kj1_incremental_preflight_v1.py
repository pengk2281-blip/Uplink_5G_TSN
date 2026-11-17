"""Registered equivalence, then one independent cost probe. No business runner."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
import tracemalloc

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / 'r20_6g_tsn/artifacts/standard_nr_kj1_incremental_kernel_successor_v1_20261028'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    temporary = Path(str(path) + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def bindings():
    prior = read(ROOT / 'r20_6g_tsn/artifacts/standard_nr_kj1_shared_adapter_cost_preflight_v1_20261028/results.json')
    values = dict(prior['input_sha256'])
    extra = [Path(__file__), FOLDER / 'technical_protocol.json',
             ROOT / 'r20_6g_tsn/research/standard_nr_kj1_terminal_kernel_v1.py',
             ROOT / 'r20_6g_tsn/research/standard_nr_kj1_incremental_model_v1.py',
             ROOT / 'r20_6g_tsn/research/standard_nr_kj1_optimized_v1.py',
             ROOT / 'r20_6g_tsn/configs/standard_nr_kj1_e1_protocol_v2.json']
    for path in extra:
        values[path.relative_to(ROOT).as_posix()] = sha(path)
    return values


def verify(values):
    mismatches = [p for p, digest in values.items() if sha(ROOT / p) != digest]
    if mismatches:
        raise RuntimeError(('frozen input mismatch', mismatches))


def load_modules():
    from dataclasses import replace
    from r20_6g_tsn.research import standard_nr_kj1_controllers_v1 as A
    from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
    from r20_6g_tsn.research import standard_nr_kj1_optimized_v1 as O
    from r20_6g_tsn.research import standard_nr_kj1_terminal_kernel_v1 as T
    from r20_6g_tsn.research import standard_nr_kj1_incremental_model_v1 as I
    from r20_6g_tsn.research.standard_nr_kj1_shared_preflight_v1 import public_cost_root

    class Kernel(T.TerminalKernelMixin, I.IndexedPublicModel):
        pass
    return A, M, O, T, I, Kernel, public_cost_root, replace


def equivalence():
    protocol = read(FOLDER / 'technical_protocol.json')
    log = FOLDER / 'equivalence_attempts.jsonl'
    attempts = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()] if log.exists() else []
    used = sum(row['elapsed_seconds'] for row in attempts)
    limit = protocol['technical_envelope']['aggregate_timed_compute_seconds']
    if len(attempts) >= protocol['technical_envelope']['max_attempts_including_repairs'] or used >= limit:
        raise RuntimeError('technical envelope already exhausted')
    frozen = bindings(); verify(frozen)
    save(FOLDER / f'equivalence_launch_{len(attempts)+1}.json',
         {'input_sha256': frozen, 'remaining_compute_seconds': limit-used,
          'attempt': len(attempts)+1, 'business_comparisons': 0})
    started = time.perf_counter(); tracemalloc.start(); rows = []

    def guard():
        if time.perf_counter()-started+used > limit:
            raise TimeoutError('aggregate technical equivalence15s')
        if tracemalloc.get_traced_memory()[1] > 128*1024*1024:
            raise MemoryError('technical128MiB')

    try:
        A, M, O, T, I, Kernel, root, replace = load_modules()
        for name, function in [('terminal_exact_hex', T.technical_cases),
                               ('public_observer_and_index', I.technical_cases)]:
            before = time.perf_counter(); result = function(); guard()
            rows.append({'name': name, 'passed': True, 'seconds': time.perf_counter()-before, 'detail': result})
        tick, records, history = root(); end = tick + A.HORIZON_TICKS
        state = M.snapshot_from_public(tick, records, history)
        assert sum(len(c.ue_ids) for c in state.cohorts) == 10000
        old, new = O.OptimizedPublicModel(), Kernel(); new.kernel_guard = guard
        menu = old.actions(state, end)
        assert len(menu) == 817 and menu == new.actions(state, end)
        checked = 0
        for action in menu:
            guard()
            assert old.describe(state, action, end) == new.describe(state, action, end)
            if action.kind in A.ADVANCE_KINDS:
                continue
            left, right = old.branches(state, action, end), new.branches(state, action, end)
            assert left == right and len(right) == 1
            assert right[0].reward == 0.0 and right[0].next_state.tick == tick
            checked += 1
        rows.append({'name': 'registered_full_root_menu_and_commits', 'passed': True,
                     'menu_actions': len(menu), 'grant_commitments': checked,
                     'payload_order_probabilities_rewards_public_states_equal': True})

        # Full observation branches, with all other UE identities retained.
        templates = M.initial_cohorts()
        cohorts = []
        for c in templates:
            ids = tuple(u for u in c.ue_ids if u != 5)
            if ids:
                cohorts.append(replace(c, ue_ids=ids, status='complete'))
        one = M.BeliefCohort((5,), status='sr', birth_support=(399,400,401,404),
                            sr_phase=1, sr_symbol=3, last_sr_epoch=401)
        finite = M.build_snapshot(tick, tuple(sorted(cohorts+[one], key=lambda c:c.ue_ids[0])))
        full = next(a for a in old.actions(finite,end) if a.kind=='full')
        committed = old.branches(finite,full,end)[0].next_state
        advance = next(a for a in old.actions(committed,end) if a.kind=='advance')
        assert old.branches(committed,advance,end) == new.branches(committed,advance,end)
        rows.append({'name':'causal_feedback_kernel','passed':True,
                     'full_population_retained':True,'grant_reveals_no_outcome':True,
                     'complete_conditional_feedback_branches_equal':True})

        # Legal ordering, CG and NDI remain observable menu constraints.
        full5 = next(a for a in menu if a.kind=='full' and a.ue_ids==(5,))
        occupied = old.branches(state,full5,end)[0].next_state
        assert old.actions(occupied,end) == new.actions(occupied,end)
        past = M.Grant('ended_pid',5,400,1,3,36,12,0,1,400,'middle',1)
        ended = replace(state,commitments=state.commitments+(tuple(past.__dict__.items()),))
        assert old.actions(ended,end) == new.actions(ended,end)
        assert all(dict(a.payload)['ndi']==0 for a in old.actions(ended,end)
                   if a.ue_ids==(5,) and dict(a.payload)['pid']==0)
        cg_tick=402*M.MS+M.EDGES[8]
        cg_state=M.snapshot_from_public(cg_tick,records,history)
        cg_end=cg_tick+A.HORIZON_TICKS
        cg_action=next(a for a in old.actions(cg_state,cg_end)
                       if a.ue_ids==(0,) and dict(a.payload)['slot']==1)
        cg_occupied=old.branches(cg_state,cg_action,cg_end)[0].next_state
        assert old.actions(cg_occupied,cg_end)==new.actions(cg_occupied,cg_end)
        assert not any(a.ue_ids==(0,) and dict(a.payload).get('slot')==1
                       and dict(a.payload).get('epoch')==402 for a in new.actions(cg_occupied,cg_end))
        ssb_tick=400*M.MS+M.EDGES[8]
        ssb=M.build_snapshot(ssb_tick,templates)
        assert old.actions(ssb,ssb_tick+61440)==new.actions(ssb,ssb_tick+61440)
        assert all(a.kind=='advance' for a in new.actions(ssb,ssb_tick+61440))
        rows.append({'name':'commitment_guard_boundaries','passed':True,
                     'occupied_sameUE_nonoverlap':True,'ended_PID_NDI_retained':True,
                     'CG_plus_DG_slot_cap':True,'SSB_middle_absent':True})

        rule_rows=[]
        for name, cls in [('R-H',O.OptimizedRH),('R-E',O.OptimizedRE)]:
            guard(); reference=O.OptimizedPublicModel(); candidate=Kernel(); candidate.kernel_guard=guard
            budget=A.SearchBudget(wall_seconds=min(2.0,limit-used-(time.perf_counter()-started)),extra_memory_bytes=112*1024*1024)
            a=cls().select(reference,state,budget=budget); b=cls().select(candidate,state,budget=budget)
            assert a.complete and b.complete and a.action==b.action
            assert a.expected_value.hex()==b.expected_value.hex()
            rule_rows.append({'controller':name,'first_action_id':b.action.action_id,'value_hex_equal':True})
        rows.append({'name':'complete_registered_root_rule_first_actions','passed':True,'detail':rule_rows})

        # Conditional finite corner, not the unresolved registered cost root.
        known=replace(one,status='bsr',birth_support=(400,))
        finite=M.build_snapshot(tick,tuple(sorted(cohorts+[known],key=lambda c:c.ue_ids[0])))
        ref=O.OptimizedPublicModel(); candidate=Kernel();candidate.kernel_guard=guard
        budget=A.SearchBudget(wall_seconds=min(2.0,limit-used-(time.perf_counter()-started)),extra_memory_bytes=112*1024*1024)
        a=O.OptimizedP2().select(ref,finite,budget=budget)
        b=O.OptimizedP2().select(candidate,finite,budget=budget)
        assert a.complete and b.complete and a.action==b.action and a.expected_value.hex()==b.expected_value.hex()
        rows.append({'name':'finite_P2_first_action','passed':True,'population':10000,
                     'root_menu_actions':b.statistics['root_action_count'],
                     'first_action_id':b.action.action_id,'value_hex_equal':True,
                     'empirical_registered_large_root_first_action_equivalence':False,
                     'large_root_equivalence_argument':'same frozen selector, same ordered menus/forward kernel and exact terminal recurrence imply the same completed choice; old large root has no completed empirical oracle'})
        guard(); decision='TECHNICAL_EQUIVALENCE_PASS'; error=None
    except BaseException:
        decision='TECHNICAL_EQUIVALENCE_NOT_PASSED';error=traceback.format_exc()
    elapsed=time.perf_counter()-started;peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
    verify(frozen)
    result={'decision':decision,'elapsed_seconds':elapsed,'aggregate_technical_seconds':used+elapsed,
            'extra_traced_peak_bytes':peak,'checks':rows,'error':error,'input_sha256':frozen,
            'formal_business_comparisons':0,'training_updates':0,'NOMA':False}
    with log.open('a',encoding='utf-8') as stream:stream.write(json.dumps(result,ensure_ascii=False)+'\n')
    save(FOLDER/'equivalence.json',result)
    print(json.dumps({k:result[k] for k in ('decision','elapsed_seconds','aggregate_technical_seconds','error')},ensure_ascii=False))


def freeze_cost():
    eq=read(FOLDER/'equivalence.json')
    if eq['decision']!='TECHNICAL_EQUIVALENCE_PASS':raise RuntimeError('equivalence must pass first')
    path=FOLDER/'cost_launch.json'
    if path.exists():raise RuntimeError('independent cost budget already frozen')
    verify(eq['input_sha256'])
    save(path,{'id':'KJ1_INCREMENTAL_KERNEL_ONE_ROOT_COST_V1','input_sha256':eq['input_sha256'],
        'equivalence_sha256':sha(FOLDER/'equivalence.json'),'total_wall_seconds':30,
        'max_model_fresh_computations':100000,'max_actor_transitions':100000,
        'extra_memory_bytes':128*1024*1024,'attempts':1,'root':'unchanged epoch401 middleSS10000UE817actions',
        'horizon_ticks':61440,'success':'complete and completed_root_actions==root_action_count==817',
        'rationale':'single independent bounded falsification after equivalent terminal compression;30s is not a completion prediction or an extension of old60s',
        'charge':'initialization, public history catchup, public delta updates, final SR-time refresh, rule and P2 full decisions; traced memory',
        'no_automatic_budget_extension':True,'formal_business_comparisons':0,'training':0,'NOMA':False})
    print('independent cost budget frozen after equivalence pass')


def cost():
    launch=read(FOLDER/'cost_launch.json');verify(launch['input_sha256'])
    if (FOLDER/'cost_result.json').exists() or (FOLDER/'cost_started.json').exists():raise RuntimeError('one cost attempt already used')
    save(FOLDER/'cost_started.json',{'cost_launch_sha256':sha(FOLDER/'cost_launch.json'),'attempt':1})
    started=time.perf_counter();tracemalloc.start();rows=[];setup={};used_transitions=0;used_fresh=0
    A=None
    def guard():
        if time.perf_counter()-started > launch['total_wall_seconds']-0.2:
            raise A.BudgetExhausted('successor_global_wall_seconds')
        if tracemalloc.get_traced_memory()[1] > launch['extra_memory_bytes']:
            raise A.BudgetExhausted('successor_global_memory_bytes')
    try:
        before=time.perf_counter(); A,M,O,T,I,Kernel,root,replace=load_modules()
        setup['module_import_seconds']=time.perf_counter()-before
        tick,records,history=root();end=tick+61440
        before=time.perf_counter();observer=I.PublicEventObserver()
        setup['observer_population_initialization_seconds']=time.perf_counter()-before
        cutoff=401*M.MS+5496
        earlier=tuple(x for x in records if x[0]<cutoff);delta=tuple(x for x in records if x[0]>=cutoff)
        before=time.perf_counter();observer.advance(cutoff,earlier,history)
        setup['public_history_catchup_seconds']=time.perf_counter()-before
        before=time.perf_counter();observer.advance(max(x[0] for x in delta)+1,delta)
        setup['public_delta_update_seconds']=time.perf_counter()-before
        before=time.perf_counter();state=observer.advance(tick)
        setup['last_causal_SR_refresh_seconds']=time.perf_counter()-before
        setup['delta_records']=len(delta);setup['all_records']=len(records)
        setup['observer_statistics']=dict(observer.statistics)
        assert sum(len(c.ue_ids) for c in state.cohorts)==10000
        setup['all_population_retained']=True
        for name,cls in [('R-H',O.OptimizedRH),('R-E',O.OptimizedRE),('P2',O.OptimizedP2)]:
            guard();before=time.perf_counter();model=Kernel();model.kernel_guard=guard
            model.max_branch_computations=max(1,launch['max_model_fresh_computations']-used_fresh)
            initialization=time.perf_counter()-before
            left=launch['total_wall_seconds']-(time.perf_counter()-started)-0.3
            if left<=0:break
            before=time.perf_counter()
            answer=cls().select(model,state,budget=A.SearchBudget(
                max_transitions=max(1,launch['max_actor_transitions']-used_transitions),
                wall_seconds=left,extra_memory_bytes=max(1,112*1024*1024-tracemalloc.get_traced_memory()[0])))
            actor_seconds=time.perf_counter()-before
            used_transitions+=answer.statistics.get('expanded_transitions',0)
            used_fresh+=model.fresh_branch_computations
            online=setup['last_causal_SR_refresh_seconds']+actor_seconds
            rows.append({'controller':name,'model_initialization_seconds_separate_but_charged':initialization,
                'decision_seconds_instrumented':actor_seconds,'last_refresh_plus_decision_seconds':online,
                'complete':answer.complete,'status':answer.status,
                'first_action_id':answer.action.action_id if answer.action else None,
                'expected_value':answer.expected_value,'statistics':answer.statistics,
                'terminal_kernel_statistics':model.terminal_kernel_statistics(),
                'index_statistics':dict(model.index_statistics),
                'public_model_fresh_computations':model.fresh_branch_computations,
                'available_online_seconds':1096/30720000,
                'within_registered_positive_slack':answer.complete and online<=1096/30720000,
                'initialization_and_earlier_public_updates_not_free':True,
                'business_results_or_rates_computed':False})
        decision='COST_PROBE_COMPLETED_OR_BOUNDED';error=None
    except BaseException:
        decision='COST_PROBE_STOPPED';error=traceback.format_exc()
    elapsed=time.perf_counter()-started;peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
    verify(launch['input_sha256'])
    complete=any(r['controller']=='P2' and r['complete'] and
                 r['statistics'].get('completed_root_actions')==r['statistics'].get('root_action_count')==817 for r in rows)
    result={'id':'KJ1_INCREMENTAL_KERNEL_ONE_ROOT_COST_V1','decision':decision,'elapsed_seconds':elapsed,
        'within_frozen_wall_budget':elapsed<=launch['total_wall_seconds'],'extra_traced_peak_bytes':peak,
        'setup_and_maintenance':setup,'controller_costs':rows,'aggregate_actor_transitions':used_transitions,
        'aggregate_model_fresh_computations':used_fresh,'complete_registered_P2_root':complete,
        'all_primary_realtime':len(rows)==3 and all(r['within_registered_positive_slack'] for r in rows),
        'error':error,'input_sha256':launch['input_sha256'],'formal_business_comparisons':0,
        'source_or_channel_draws':0,'old_experiment_replays':0,'parameter_sweeps':0,'training_updates':0,
        'NOMA':False,'E1_execution_ready':False,'E1_scientific_value_passed':False,
        'claim_scope':'one registered structural context; implementation cost only, no business or RL evidence'}
    save(FOLDER/'cost_result.json',result)
    print(json.dumps({'decision':decision,'elapsed_seconds':elapsed,'P2_complete_root':complete,
                      'rows':[(r['controller'],r['complete'],r['statistics'].get('completed_root_actions')) for r in rows],
                      'error':error},ensure_ascii=False))


if __name__=='__main__':
    {'equivalence':equivalence,'freeze-cost':freeze_cost,'cost':cost}[sys.argv[1]]()
