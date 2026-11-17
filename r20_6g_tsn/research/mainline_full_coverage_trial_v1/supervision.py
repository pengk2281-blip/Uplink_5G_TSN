"""Frozen append-only watchdog with the new budget and explicit owned-PID cleanup."""
from pathlib import Path
from unittest.mock import patch
from time import monotonic
from .common import settings,read,ROOT
from ..mainline_behavior_repair_append_log_v1 import supervision as original

def reason(now,begin,seconds,memory,size,reader,cfg):
    # Resource failures take precedence if they coincide with a deadline.
    if memory>cfg['worker_memory_bytes']:return 'WORKING_SET_LIMIT'
    if size>cfg['output_bytes']:return 'OUTPUT_LIMIT'
    if reader and reader.expired(now,cfg['solver_seconds']):return 'HARD_SOLVER_TIME_LIMIT'
    if now-begin>=seconds:return 'HARD_PHASE_TIME_LIMIT'
    return None

def validate_limit(m,j,terminal,cfg):
    assert j is not None and m['reason'] in ('PARAMETER_EVALUATION_CAP','JACOBIAN_EVALUATION_CAP')
    field='parameter_evaluations' if m['reason']=='PARAMETER_EVALUATION_CAP' else 'jacobian_evaluations'
    maximum='max_parameter_evaluations' if field=='parameter_evaluations' else 'max_jacobian_evaluations'
    text='parameter evaluation cap' if field=='parameter_evaluations' else 'Jacobian evaluation cap'
    assert m['exception']==text and m['count_key']==field and m['count']==m['maximum']==cfg[maximum]
    assert m['counts']==j['last_state']['counts'] and m['counts'][field]==m['count']
    assert m['counts']['solver_calls']==1 and m['counts']['final_parameter_proposals']==0
    assert m['no_candidate_certification'] and m['solver_since']==j['solver_since']
    assert m['solver_since'] is not None and m['observed_at']>=m['solver_since']
    assert terminal=='TimeoutError: '+text
    return m['reason']

def bounded(argv,out,name,seconds,cell=None):
    owned=[];popen=original.subprocess.Popen
    def launch(*args,**kw):
        process=popen(*args,**kw);owned.append(process);return process
    with patch.object(original,'scientific',settings),patch.object(original,'reason',reason),patch.object(original.subprocess,'Popen',launch):
        result=original.bounded(argv,out,name,seconds,cell)
    assert len(owned)==1 and owned[0].poll() is not None
    result.update(owned_pid=owned[0].pid,owned_process_exited=True,cleanup_checked_at=monotonic(),
        output_size_after_cleanup=original.output_size(out))
    marker=Path(out)/'worker_deadlines'/f'{cell}.json'
    if result['exit_code'] and result['stop_reason'] is None and cell and marker.exists():
        m=read(marker);j=result['journal'];assert j is not None
        assert m['exception']=='registered phase deadline' and m['no_candidate_certification']
        if m['reason']=='HARD_SOLVER_TIME_LIMIT':
            assert m['solver_since']==j['solver_since'] and m['observed_at']-m['solver_since']>=settings()['solver_seconds']
        else:
            assert m['reason']=='HARD_PHASE_TIME_LIMIT' and result['seconds']>=seconds
        # An exact worker deadline is distinct from parameter/J caps or arbitrary exceptions.
        result.update(stop_reason=m['reason'],worker_deadline_marker_verified=True)
    limit=Path(out)/'worker_limits'/f'{cell}.json'
    if cell and result['exit_code'] and result['stop_reason'] is None and limit.exists():
        terminal=(Path(ROOT)/result['stderr']).read_text(encoding='utf-8').strip().splitlines()[-1]
        kind=validate_limit(read(limit),result['journal'],terminal,settings())
        result.update(stop_reason=kind,worker_limit_marker_verified=True)
    if result['sampled_peak_working_set_bytes']>settings()['worker_memory_bytes']:result['stop_reason']='WORKING_SET_LIMIT'
    if result['output_size_after_cleanup']>settings()['output_bytes']:result['stop_reason']='OUTPUT_LIMIT'
    return result
