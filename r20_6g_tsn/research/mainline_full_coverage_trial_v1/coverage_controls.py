"""Reuse frozen watchdog controls, add typed count stops and complete coverage."""
from unittest.mock import patch
from copy import deepcopy
from .common import *
from . import run,bridge,supervision
from ..mainline_budget_sensitivity_trial_v1_1 import controls as previous

def check_budget(names):
    # Only adapt the global control clock to the prospectively changed batch cap.
    original_loop=run.registered_loop
    def baseline_loop(out,c,begin,**kw):
        clock=kw.get('clock')
        if clock and clock()==5400:kw['clock']=lambda:7200
        return original_loop(out,c,begin,**kw)
    with patch.object(previous,'PREP',PREP),patch.object(previous,'settings',settings),patch.object(previous,'configuration',configuration),\
        patch.object(previous,'SCIENTIFIC',SCIENTIFIC),patch.object(previous,'bridge',bridge),patch.object(previous,'run',run),\
        patch.object(previous,'supervision',supervision),patch.object(run,'registered_loop',baseline_loop):
        previous.check_budget(names)
    for kind in run.LIMITS:
        calls=[];writes={}
        def supervise(*args):
            calls.append(args[-1]);reason=kind if len(calls) in (3,6,9,12,15,18) else None
            return dict(exit_code=1 if reason else 0,stop_reason=reason,owned_process_exited=True,owned_pid=len(calls),journal={},
                sampled_peak_working_set_bytes=0,output_size_after_cleanup=0,worker_limit_marker_verified=bool(reason))
        with patch('builtins.print'):
            ex=run.registered_loop(PREP,settings(),0,supervise=supervise,clock=lambda:0,
                writer=lambda out,n,v:writes.update({n:v}))
        assert calls==cells() and ex['all_cells_attempted'] and not ex['complete'] and ex['stop_reason'] is None
        assert len(ex['completed'])==12 and len(ex['limit_exhausted'])==6 and not ex['timed_out']
        assert len(set(calls))==18 and len([n for n in writes if n.startswith('continuation/')])==6
        names.append(kind+'_six_stops_all18_distinct_once')
        field='parameter_evaluations' if kind==run.LIMITS[0] else 'jacobian_evaluations'
        maximum='max_parameter_evaluations' if field=='parameter_evaluations' else 'max_jacobian_evaluations'
        text='parameter evaluation cap' if field=='parameter_evaluations' else 'Jacobian evaluation cap'
        counts=dict(parameter_evaluations=64,jacobian_evaluations=24,solver_calls=1,final_parameter_proposals=0)
        marker=dict(reason=kind,exception=text,count_key=field,count=settings()[maximum],maximum=settings()[maximum],
            counts=counts,solver_since=10.,observed_at=20.,no_candidate_certification=True)
        journal=dict(last_state=dict(counts=counts),solver_since=10.)
        terminal='TimeoutError: '+text
        assert supervision.validate_limit(marker,journal,terminal,settings())==kind
        names.append(kind+'_exact_marker_accepted')
        for key,value in (('reason','UNKNOWN'),('exception','registered phase deadline'),('count',63 if field=='parameter_evaluations' else 23),
            ('solver_since',11.),('no_candidate_certification',False),('observed_at',9.)):
            bad=deepcopy(marker);bad[key]=value
            try:supervision.validate_limit(bad,journal,terminal,settings())
            except AssertionError:pass
            else:raise AssertionError('forged limit accepted: '+key)
            names.append(kind+'_reject_'+key)
        for journal_bad,term in ((dict(last_state=dict(counts=dict(counts,solver_calls=2)),solver_since=10.),terminal),
            (journal,'RuntimeError: '+text)):
            try:supervision.validate_limit(marker,journal_bad,term,settings())
            except AssertionError:pass
            else:raise AssertionError('mismatched limit evidence accepted')
        names.append(kind+'_reject_counter_or_terminal_mismatch')
        result=dict(exit_code=1,stop_reason=kind,owned_process_exited=True,owned_pid=1,journal={},
            sampled_peak_working_set_bytes=0,output_size_after_cleanup=0)
        assert not run.continuation_check(result,settings())
        names.append(kind+'_unverified_marker_not_continuable')
