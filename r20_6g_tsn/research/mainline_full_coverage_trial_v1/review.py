"""Reuse frozen independent full certificates; separately aggregate guard traces."""
from time import monotonic
from unittest.mock import patch
import json
from .common import *
from ..mainline_baseline_cache_trial_v1 import review as inherited

COUNTERS=('qr_calls','eligible','reject_shape','reject_environment','reject_matrix',
    'fast_columns','scalar_fallbacks','skipped_sum_terms','skipped_update_terms','invalidations')

def guard_review(end):
    ex=read(RUN/'execution.json');complete=set(ex['completed']);rows=[]
    for p in sorted((RUN/'telemetry').glob('*.jsonl')):
        deadline(end);cell=p.stem;assert cell in cells();events=[]
        # Discard only an incomplete final line, already checked by audit_cell.
        raw=p.read_bytes().split(b'\n')[:-1]
        for line in raw:
            events.append(json.loads(line))
        starts={v['id']:v for v in events if v['kind']=='enter' and v['stage']=='slsqp_backend'}
        returns=[v for v in events if v['kind']=='exit' and v['stage']=='slsqp_backend']
        aggregate=dict.fromkeys(COUNTERS,0);last=dict.fromkeys(COUNTERS,0);returned_ids=set()
        for event in returns:
            start=starts[event['id']];before=start['details']['guard_counters_before'];after=event['after']
            assert start['details']['guard_read_only'] and event['error'] is None and after['guard_read_only']
            now=after['guard_counters_after'];delta=after['guard_counter_delta']
            assert set(before)==set(now)==set(delta)==set(COUNTERS) and before==last
            assert all(isinstance(now[k],int) and now[k]>=before[k] and delta[k]==now[k]-before[k] for k in COUNTERS)
            assert delta['qr_calls']==sum(delta[k] for k in ('eligible','reject_shape','reject_environment','reject_matrix'))
            for k in COUNTERS:aggregate[k]+=delta[k]
            last=now;returned_ids.add(event['id'])
        pending=[v for k,v in starts.items() if k not in returned_ids]
        assert len(pending)<=1
        if pending:assert pending[0]['details']['guard_counters_before']==last
        if not (RUN/'representation'/f'{cell}.json').exists():
            assert cell not in complete and not starts
            rows.append(dict(cell=cell,completed=False,preparation_only=True,guard_plan_verified=False));continue
        plan=read(RUN/'representation'/f'{cell}.json')['guarded_backend']
        assert plan['compute_variant']=='guarded_zero_tail' and plan['legacy_API_slot']=='batched'
        assert plan['legacy_slot_not_library_identity'] and plan['pointer_arity']==36
        assert plan['all_parent_callbacks_and_final_gates_retained'] and not plan['floating_trajectory_bitwise_equivalent']
        if cell in complete:
            archive=read(RUN/'guard_runtime'/f'{cell}.json');native=read(RUN/'native'/f'{cell}.json')
            assert not pending and archive['counter_delta']==aggregate and not any(archive['counters_before'].values())
            assert archive['native_calls']==native['compiled_calls']==len(returns)>0
            assert archive['normal_return'] and archive['plan']==plan and archive['existing_counters_only']
            assert archive['environment_changes']==archive['counter_resets']==0 and archive['no_extra_policy_or_risk_calculation']
        else:inactive_archive(cell,RUN/'guard_runtime'/f'{cell}.json')
        rows.append(dict(cell=cell,completed=cell in complete,returned_native_calls=len(returns),pending_native_calls=len(pending),
            returned_counter_delta=aggregate,eligible_fraction=(aggregate['eligible']/aggregate['qr_calls'] if aggregate['qr_calls'] else None),
            missing_pending_delta='UNKNOWN' if pending else None,guarded_identity_and_aggregation_verified=True))
    assert complete=={r['cell'] for r in rows if r['completed']}
    return rows

def marshal_review(end):
    from ..mainline_marshal_abi_guard_preflight_v1_1.abi import KEYS,expected
    from ..mainline_binding_guard_repair_v1_1.constructor import ALGORITHM
    expected_ABI=dict(zip(KEYS,expected()));ex=read(RUN/'execution.json');complete=set(ex['completed']);rows=[]
    adapter=read(ADAPTER/'implementation_checks.json')['cases'][0]['marshal_binding']
    for file in sorted((RUN/'representation').glob('*.json')):
        deadline(end);cell=file.stem;plan=read(file);r=plan['marshal_binding']
        assert r==adapter and r['ABI']==expected_ABI and r['capacity_bytes']==134217728
        assert r['binding_algorithm']==ALGORITHM and r['complete_root'] and r['version']==2
        assert sha(Path(r['library_path']))==r['library_sha256'] and sha(Path(r['source_path']))==r['source_sha256']
        events=[json.loads(v) for v in (RUN/'telemetry'/f'{cell}.jsonl').read_bytes().split(b'\n')[:-1]]
        exits=[v for v in events if v['kind']=='exit' and v['stage']=='marshal_initial_builtin_control']
        assert len(exits)==1 and exits[0]['error'] is None
        solver=[v for v in events if v['kind']=='enter' and v['stage']=='solver']
        if not solver:
            assert cell not in complete
            rows.append(dict(cell=cell,completed=False,preparation_only=True,actual_marshal_plan_verified=True));continue
        assert exits[0]['sequence']<solver[0]['sequence']
        row=dict(cell=cell,completed=cell in complete,actual_marshal_plan_verified=True,
            actual_initial_builtin_control_event=True,control_before_solver=True,returned_serializations=None)
        if cell in complete:
            archive=read(RUN/'marshal_runtime'/f'{cell}.json');binding=read(RUN/'binding'/f'{cell}.json');control=archive['initial_builtin_control']
            assert archive['normal_return'] and archive['plan']==r and archive['new_archive_calculations']==0
            assert archive['complete_root_each_call'] and archive['no_fingerprint_result_cache'] and not archive['global_marshal_changed']
            assert archive['serializations']==archive['binary_binding_checks']==binding['checks']['binary']>0
            assert control['passed'] and control['controls']==1 and control['complete_fields']==22 and control['states']==7680
            assert control['candidate_digest']==control['builtin_digest']==binding['source_basis']==plan['binding']['source_basis']
            assert control['preparation_only'] and control['new_forward_or_J_or_parameter_points']==0
            row.update(returned_serializations=archive['serializations'],actual_initial_original_digest_verified=True)
        else:
            inactive_archive(cell,RUN/'marshal_runtime'/f'{cell}.json')
            row['initial_digest_record_after_stop']='UNKNOWN; successful initial event only'
        rows.append(row)
    assert complete=={r['cell'] for r in rows if r['completed']}
    return rows

def exp_review(end):
    ex=read(RUN/'execution.json');complete=set(ex['completed']);rows=[]
    parent=read(ADAPTER/'implementation_checks.json')['cases'][0]['exp_reuse']
    for file in sorted((RUN/'representation').glob('*.json')):
        deadline(end);cell=file.stem;plan=read(file)['exp_reuse'];assert plan==parent
        assert plan['private_per_state_per_evaluation'] and not plan['persistent_memos']
        assert plan['flags_restored'] and not plan['exceptions_cached'] and plan['all_original_arithmetic_and_final_gates_retained']
        for path,value in plan['sources'].items():assert sha(Path(path))==value
        row=dict(cell=cell,completed=cell in complete,actual_exp_plan_verified=True,returned_counts=None)
        if cell in complete:
            a=read(RUN/'exp_runtime'/f'{cell}.json');s=read(RUN/'signed_runtime'/f'{cell}.json');c=a['counts']
            assert a['normal_return'] and a['plan']==plan and not a['memo_retained'] and a['new_archive_calculations']==0
            assert c['evaluations']==a['signed_value_calls']==s['counts']['signed_value_calls']
            assert c['requests']==c['calls']+c['hits'] and c['hits']>0
            assert c['states']==s['counts']['coefficient_states']
            row['returned_counts']=c
        else:
            inactive_archive(cell,RUN/'exp_runtime'/f'{cell}.json');row['after_stop_counts']='UNKNOWN'
        rows.append(row)
    assert complete=={v['cell'] for v in rows if v['completed']}
    return rows

def cache_review(end):
    ex=read(RUN/'execution.json');complete=set(ex['completed']);rows=[]
    parent=read(ADAPTER/'implementation_checks.json')['cases'][0]['cache_marshal']
    from ..mainline_behavior_repair_trial_v1.transaction import digest
    for file in sorted((RUN/'representation').glob('*.json')):
        deadline(end);cell=file.stem;full=read(file);plan=full['cache_marshal'];assert plan==parent
        assert plan['complete_cache_each_check'] and not plan['fingerprint_cached'] and not plan['global_marshal_changed']
        for path,value in plan['sources'].items():assert sha(Path(path))==value
        events=[json.loads(v) for v in (RUN/'telemetry'/f'{cell}.jsonl').read_bytes().split(b'\n')[:-1]]
        enters={v['id']:v for v in events if v['kind']=='enter' and v['stage']=='signed_cache_binding'}
        exits=[v for v in events if v['kind']=='exit' and v['stage']=='signed_cache_binding']
        assert all(v['id'] in enters and v['error'] is None for v in exits)
        returned={v['id'] for v in exits};pending=[v for k,v in enters.items() if k not in returned];assert len(pending)<=1
        solver=[v for v in events if v['kind']=='enter' and v['stage']=='solver']
        if not solver:
            assert cell not in complete
            rows.append(dict(cell=cell,completed=False,preparation_only=True,all_cache_plan_and_source_verified=True));continue
        assert len(solver)==1
        solver_exits=[v for v in events if v['kind']=='exit' and v['stage']=='solver']
        supervisor=read(RUN/'supervision'/f'{cell}.json')
        stop=solver[0]['since']+solver_exits[0]['seconds'] if solver_exits else supervisor['stop_observed_at']
        during=[v for v in exits if enters[v['id']]['sequence']>solver[0]['sequence']
            and enters[v['id']]['since']+v['seconds']<=stop]
        row=dict(cell=cell,completed=cell in complete,full_plan_digest=digest(full),returned_serializations=len(exits),
            pending_serializations=len(pending),solver_cache_returned_calls=len(during),
            solver_cache_returned_seconds=sum(v['seconds'] for v in during),
            pending_cache_observed_seconds=sum(max(0,stop-v['since']) for v in pending),
            all_cache_plan_and_source_verified=True)
        if cell in complete:
            a=read(RUN/'cache_runtime'/f'{cell}.json');screen=read(RUN/'screen'/f'{cell}.json')
            assert a['normal_return'] and a['plan']==plan and a['serializations']==len(exits) and not pending
            assert a['existing_counters_only'] and a['new_archive_calculations']==0 and a['full_cache_each_check']
            assert not a['fingerprint_cached'] and not a['global_marshal_changed']
            assert screen['row_map_hash']==digest(full)
        else:inactive_archive(cell,RUN/'cache_runtime'/f'{cell}.json')
        rows.append(row)
    assert complete=={v['cell'] for v in rows if v['completed']}
    return rows

def inactive_archive(cell,path):
    if path.exists():
        s=read(RUN/'supervision'/f'{cell}.json')
        assert s['stop_reason']=='HARD_PHASE_TIME_LIMIT' and s['journal']['last_state']['phase']=='complete'
        # Archive production can finish before a post-worker phase watchdog fires.
        # It remains excluded from candidate admission unless the owned worker returned normally.
        assert read(path)['normal_return']

def main():
    start=monotonic();end=start+settings()['review_seconds'];e=entry()
    # Frozen parent oracle and original actual-storage certificate are unchanged.
    with patch.object(inherited,'RUN',RUN),patch.object(inherited,'entry',entry),patch.object(inherited,'settings',settings),patch.object(inherited.original,'CONFIG',SCIENTIFIC):inherited.main()
    rows=guard_review(end);verify(e['bindings'],e['external']);deadline(end)
    write_at(RUN,'guard_review.json',dict(passed=True,cells=rows,seconds=monotonic()-start,
        new_solver_calls=0,independent_event_counter_aggregation=True,native_counter_read_implementation_inherited=True,
        pending_internal_increments_not_observed=True,stable_speedup_not_established=True))
    mrows=marshal_review(end);verify(e['bindings'],e['external']);deadline(end)
    write_at(RUN,'marshal_review.json',dict(passed=True,cells=mrows,new_solver_calls=0,
        no_additional_policy_J_or_parameter_points=True,initial_builtin_control_before_solver=True,
        source_and_17_ABI_reviewed=True,stable_speedup_not_established=True))
    erows=exp_review(end);verify(e['bindings'],e['external']);deadline(end)
    write_at(RUN,'exp_review.json',dict(passed=True,cells=erows,new_solver_calls=0,
        no_additional_policy_J_or_parameter_points=True,ephemeral_only=True,
        all_original_scalar_risk_review_retained=True,stable_speedup_not_established=True))
    crows=cache_review(end);verify(e['bindings'],e['external']);deadline(end)
    write_at(RUN,'cache_review.json',dict(passed=True,cells=crows,new_solver_calls=0,
        new_parameter_points=0,independent_event_aggregation=True,full_JSON_plan_digest_verified=True))
    from .budget_review import review_budget
    review_budget(end)
    from .diagnostic_review import review_diagnostics
    review_diagnostics(end)
    print(dict(guard_review_passed=True,completed=sum(r['completed'] for r in rows)),flush=True)

if __name__=='__main__':main()
