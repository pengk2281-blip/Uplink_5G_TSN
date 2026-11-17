"""Independent clock/coverage reconstruction from archived phase and event records."""
import json
from .common import *

def review_budget(end):
    ex=read(RUN/'execution.json');cfg=settings();rows=[]
    assert ex['attempted']==cells()[:len(ex['attempted'])] and len(set(ex['attempted']))==len(ex['attempted'])
    assert ex['attempts']==1 and ex['retries']==0
    assert set(ex['completed']).isdisjoint(ex['timed_out'])
    for cell in ex['attempted']:
        deadline(end);s=read(RUN/'supervision'/f'{cell}.json')
        assert s['solver_seconds']==180 and s['owned_process_exited'] and s['owned_pid']>0
        assert s['budget_seconds']<=300 and s['cleanup_checked_at']>=s['stop_observed_at']
        events=[json.loads(v) for v in (RUN/'telemetry'/f'{cell}.jsonl').read_bytes().split(b'\n')[:-1]]
        start=[v for v in events if v['kind']=='enter' and v['stage']=='solver']
        finish=[v for v in events if v['kind']=='exit' and v['stage']=='solver']
        assert len(start)<=1 and len(finish)<=1
        j=s['journal'];origin=j['solver_since'] if j else None;elapsed=None
        if cell in ex['completed']:
            assert len(start)==len(finish)==1 and finish[0]['error'] is None and origin is not None
            assert start[0]['id']==finish[0]['id']
            elapsed=start[0]['since']+finish[0]['seconds']-origin
            assert elapsed>=0 and s['exit_code']==0 and s['stop_reason'] is None
            kind='RETURNED_WITHIN120' if elapsed<=120 else 'RETURNED_120_TO180' if elapsed<=180 else 'RETURNED_OVER180'
            status=read(RUN/'cells'/f'{cell}.json')['status']
        elif cell in ex['timed_out']:
            assert s['stop_reason'] in ('HARD_SOLVER_TIME_LIMIT','HARD_PHASE_TIME_LIMIT') and j is not None
            c=read(RUN/'continuation'/f'{cell}.json')
            assert c['owned_pid']==s['owned_pid'] and c['process_exited'] and c['sources_verified'] and c['resource_caps_intact']
            assert c['next_cell_uses_fresh_process'] and c['timeout_not_a_candidate_pass'] and c['post_stop_live_memory']=='UNKNOWN'
            assert s['sampled_peak_working_set_bytes']<=cfg['worker_memory_bytes'] and s['output_size_after_cleanup']<=cfg['output_bytes']
            kind=s['stop_reason'];status='NOT_CERTIFIED_TIMEOUT'
            elapsed=s['stop_observed_at']-origin if origin is not None else None
            if kind=='HARD_SOLVER_TIME_LIMIT' and not s.get('worker_deadline_marker_verified'):
                assert elapsed>=180
                assert s['previous_solver_check_at'] is None or s['previous_solver_check_at']<=s['stop_observed_at']
        else:kind=s['stop_reason'] or 'WORKER_ERROR';status='NOT_CERTIFIED_ABORT'
        rows.append(dict(cell=cell,classification=kind,solver_return_seconds=elapsed if cell in ex['completed'] else None,
            censored_solver_observed_seconds=elapsed if cell not in ex['completed'] else None,
            normal_return=cell in ex['completed'],certificate_status=status,
            correction_certified=status=='SAFE_CORRECTION',process_cleanup_verified=True))
    assert ex['all_cells_attempted']==(len(rows)==18) and ex['complete']==(len(ex['completed'])==18)
    counts={k:sum(v['classification']==k for v in rows) for k in sorted({v['classification'] for v in rows})}
    write_at(RUN,'budget_review.json',dict(passed=True,cells=rows,classifications=counts,
        attempted=len(rows),normal_returned=len(ex['completed']),timed_out=len(ex['timed_out']),
        new_solver_calls=0,diagnostic_cutoff_seconds=120,hard_solver_seconds=180,
        early_cutoff_is_return_observation_not_old_budget_counterfactual=True,
        old_completed_cells_not_merged=True,all_caps_except_elapsed_solver_and_timeout_policy_unchanged=True))
