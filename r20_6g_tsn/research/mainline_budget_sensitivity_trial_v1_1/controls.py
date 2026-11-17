"""Synthetic transmission and failure counterexamples; no research loads or solves."""
from types import SimpleNamespace
import sys
from unittest.mock import patch
from .common import *
from . import bridge,run,supervision
from ..mainline_behavior_repair_trial_v1 import worker,constructor

def check_budget(names):
    cfg=settings();configuration();e=read(PREP/'entry.json');old=worker.CONFIG
    with bridge.worker_context(PREP,cells()[0],e,synthetic_only=True):
        assert worker.CONFIG==SCIENTIFIC and worker.read(worker.CONFIG)==cfg
    assert worker.CONFIG==old
    names.extend(('actual_worker_CONFIG_receives180','scoped_CONFIG_restored','all_other_scientific_values_unchanged'))
    fake=SimpleNamespace(end=1000.,started=0.,cfg=cfg)
    for now,expired in ((119.999,False),(120.,False),(179.999,False),(180.,True),(180.001,True)):
        def deadline_at(end):
            if now>=end:raise TimeoutError('registered phase deadline')
        with patch.object(constructor,'deadline',deadline_at):
            try:constructor.Constructor.guard(fake)
            except TimeoutError:assert expired
            else:assert not expired
        names.append('unchanged_internal_guard_at_'+str(now))
    reader=SimpleNamespace(expired=lambda now,limit:now>=limit)
    assert supervision.reason(120,0,300,0,0,reader,cfg) is None
    assert supervision.reason(180,0,300,0,0,reader,cfg)=='HARD_SOLVER_TIME_LIMIT'
    assert supervision.reason(180,0,300,cfg['worker_memory_bytes']+1,0,reader,cfg)=='WORKING_SET_LIMIT'
    assert supervision.reason(180,0,300,0,cfg['output_bytes']+1,reader,cfg)=='OUTPUT_LIMIT'
    names.extend(('external_watchdog120_not_stop','external_watchdog180_stops','memory_error_precedes_timeout','output_error_precedes_timeout'))
    def result(reason=None,**kw):
        value=dict(exit_code=-1 if reason else 0,stop_reason=reason,owned_process_exited=True,owned_pid=123,
            journal={},sampled_peak_working_set_bytes=0,output_size_after_cleanup=0)
        return dict(value,**kw)
    def trial(res):
        calls=[];writes={}
        def supervise(*args):calls.append(args[-1]);return res if len(calls)==3 else result()
        with patch('builtins.print'):
            ex=run.registered_loop(PREP,cfg,0,supervise=supervise,clock=lambda:0,
                writer=lambda out,n,v:writes.update({n:v}))
        return ex,calls,writes
    for reason in run.TIMEOUTS:
        ex,calls,writes=trial(result(reason))
        assert calls==cells() and len(ex['completed'])==17 and ex['timed_out']==[cells()[2]]
        assert not ex['complete'] and ex['all_cells_attempted'] and ex['stop_reason'] is None
        assert len(set(calls))==18 and 'continuation/'+cells()[2]+'.json' in writes
        names.append(reason+'_cleanup_then_all18_once_without_retry')
    for reason in ('WORKING_SET_LIMIT','OUTPUT_LIMIT','STATUS_INTEGRITY_ERROR','RESOURCE_MONITOR_ERROR'):
        ex,calls,writes=trial(result(reason));assert len(calls)==3 and ex['stop_reason']==reason
        assert not ex['timed_out'] and not any(n.startswith('continuation/') for n in writes)
        names.append(reason+'_aborts_batch')
    for change in (dict(owned_process_exited=False),dict(journal=None),
        dict(sampled_peak_working_set_bytes=cfg['worker_memory_bytes']+1),dict(output_size_after_cleanup=cfg['output_bytes']+1)):
        ex,calls,writes=trial(result(run.TIMEOUTS[0],**change));assert len(calls)==3 and not ex['timed_out']
        names.append('timeout_rejected_without_'+next(iter(change)))
    ex,calls,writes=trial(result(None,exit_code=1));assert len(calls)==3 and ex['stop_reason']=='WORKER_ERROR'
    names.append('arbitrary_worker_error_not_timeout')
    with patch('builtins.print'):
        ex=run.registered_loop(PREP,cfg,0,clock=lambda:5400,writer=lambda *a:None,supervise=lambda *a:(_ for _ in ()).throw(AssertionError()))
    assert not ex['attempted'] and ex['stop_reason']=='TOTAL_EXECUTION_TIME_LIMIT'
    names.append('global_limit_cannot_be_reset_by_continuation')
    # Exercise the real owned-child wait/kill path with no research imports.
    out=PREP/'synthetic_process_controls'
    ok=supervision.bounded([sys.executable,'-c','print("synthetic normal child")'],out,'normal',10)
    assert ok['exit_code']==0 and ok['stop_reason'] is None and ok['owned_process_exited']
    killed=supervision.bounded([sys.executable,'-c','import time; time.sleep(10)'],out,'expired',.25)
    assert killed['exit_code']!=0 and killed['stop_reason']=='HARD_PHASE_TIME_LIMIT' and killed['owned_process_exited']
    assert killed['cleanup_checked_at']>=killed['stop_observed_at'] and killed['solver_seconds']==180
    names.extend(('real_owned_child_normal_wait','real_owned_child_timeout_kill_wait'))
