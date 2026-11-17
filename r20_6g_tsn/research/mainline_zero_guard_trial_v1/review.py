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
        else:assert not (RUN/'guard_runtime'/f'{cell}.json').exists()
        rows.append(dict(cell=cell,completed=cell in complete,returned_native_calls=len(returns),pending_native_calls=len(pending),
            returned_counter_delta=aggregate,eligible_fraction=(aggregate['eligible']/aggregate['qr_calls'] if aggregate['qr_calls'] else None),
            missing_pending_delta='UNKNOWN' if pending else None,guarded_identity_and_aggregation_verified=True))
    assert complete=={r['cell'] for r in rows if r['completed']}
    return rows

def main():
    start=monotonic();end=start+settings()['review_seconds'];e=entry()
    # Frozen parent oracle and original actual-storage certificate are unchanged.
    with patch.object(inherited,'RUN',RUN),patch.object(inherited,'entry',entry):inherited.main()
    rows=guard_review(end);verify(e['bindings'],e['external']);deadline(end)
    write_at(RUN,'guard_review.json',dict(passed=True,cells=rows,seconds=monotonic()-start,
        new_solver_calls=0,independent_event_counter_aggregation=True,native_counter_read_implementation_inherited=True,
        pending_internal_increments_not_observed=True,stable_speedup_not_established=True))
    print(dict(guard_review_passed=True,completed=sum(r['completed'] for r in rows)),flush=True)

if __name__=='__main__':main()
