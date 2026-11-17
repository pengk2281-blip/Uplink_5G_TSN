"""Reconstruct coverage, clocks and typed stops without solving again."""
import json
from .common import *
from .supervision import validate_limit

def review_budget(end):
    ex=read(RUN/'execution.json');cfg=settings();rows=[]
    assert ex['attempted']==cells()[:len(ex['attempted'])] and len(set(ex['attempted']))==len(ex['attempted'])
    assert ex['attempts']==1 and ex['retries']==0
    groups=[set(ex[k]) for k in ('completed','timed_out','limit_exhausted')]
    assert all(not groups[i]&groups[j] for i in range(3) for j in range(i))
    for cell in ex['attempted']:
        deadline(end);s=read(RUN/'supervision'/f'{cell}.json')
        assert s['solver_seconds']==cfg['solver_seconds'] and s['owned_process_exited'] and s['owned_pid']>0
        assert s['budget_seconds']<=cfg['cell_seconds'] and s['cleanup_checked_at']>=s['stop_observed_at']
        events=[json.loads(v) for v in (RUN/'telemetry'/f'{cell}.jsonl').read_bytes().split(b'\n')[:-1]]
        start=[v for v in events if v['kind']=='enter' and v['stage']=='solver']
        finish=[v for v in events if v['kind']=='exit' and v['stage']=='solver']
        assert len(start)<=1 and len(finish)<=1
        j=s['journal'];origin=j['solver_since'] if j else None;elapsed=None
        if cell in ex['completed']:
            assert len(start)==len(finish)==1 and finish[0]['error'] is None and origin is not None
            assert start[0]['id']==finish[0]['id'] and s['exit_code']==0 and s['stop_reason'] is None
            elapsed=start[0]['since']+finish[0]['seconds']-origin
            assert elapsed>=0
            kind='RETURNED_WITHIN120' if elapsed<=120 else 'RETURNED_120_TO180' if elapsed<=180 else 'RETURNED_OVER180'
            status=read(RUN/'cells'/f'{cell}.json')['status']
        elif cell in ex['timed_out'] or cell in ex['limit_exhausted']:
            kind=s['stop_reason'];assert j is not None
            c=read(RUN/'continuation'/f'{cell}.json')
            assert c['owned_pid']==s['owned_pid'] and c['process_exited'] and c['sources_verified'] and c['resource_caps_intact']
            assert c['local_stop_reason']==kind and c['next_cell_uses_fresh_process'] and c['timeout_not_a_candidate_pass']
            assert c['post_stop_live_memory']=='UNKNOWN'
            assert s['sampled_peak_working_set_bytes']<=cfg['worker_memory_bytes'] and s['output_size_after_cleanup']<=cfg['output_bytes']
            elapsed=s['stop_observed_at']-origin if origin is not None else None
            if cell in ex['limit_exhausted']:
                assert kind in ('PARAMETER_EVALUATION_CAP','JACOBIAN_EVALUATION_CAP') and s['worker_limit_marker_verified']
                m=read(RUN/'worker_limits'/f'{cell}.json')
                terminal=(ROOT/s['stderr']).read_text(encoding='utf-8').strip().splitlines()[-1]
                assert validate_limit(m,j,terminal,cfg)==kind
                assert finish and finish[0]['error']=='TimeoutError'
                status='NOT_CERTIFIED_EVALUATION_CAP'
            else:
                assert kind in ('HARD_SOLVER_TIME_LIMIT','HARD_PHASE_TIME_LIMIT')
                status='NOT_CERTIFIED_TIMEOUT'
                if kind=='HARD_SOLVER_TIME_LIMIT' and not s.get('worker_deadline_marker_verified'):assert elapsed>=cfg['solver_seconds']
        else:kind=s['stop_reason'] or 'WORKER_ERROR';status='NOT_CERTIFIED_ABORT'
        counts=j['last_state']['counts'] if j else None
        rows.append(dict(cell=cell,classification=kind,solver_return_seconds=elapsed if cell in ex['completed'] else None,
            censored_solver_observed_seconds=elapsed if cell not in ex['completed'] else None,
            normal_return=cell in ex['completed'],certificate_status=status,counts=counts,
            correction_certified=status=='SAFE_CORRECTION',process_cleanup_verified=True))
    assert ex['all_cells_attempted']==(len(rows)==18) and ex['complete']==(len(ex['completed'])==18)
    classifications={k:sum(v['classification']==k for v in rows) for k in sorted({v['classification'] for v in rows})}
    write_at(RUN,'budget_review.json',dict(passed=True,cells=rows,classifications=classifications,
        attempted=len(rows),normal_returned=len(ex['completed']),timed_out=len(ex['timed_out']),limit_exhausted=len(ex['limit_exhausted']),
        new_solver_calls=0,diagnostic_cutoff_seconds=120,hard_solver_seconds=cfg['solver_seconds'],
        early_cutoff_is_return_observation_not_old_budget_counterfactual=True,old_completed_cells_not_merged=True,
        per_cell_search_budgets_unchanged=False,batch_seconds=cfg['execution_seconds_including_preparation'],batch_output_bytes=cfg['output_bytes']))
