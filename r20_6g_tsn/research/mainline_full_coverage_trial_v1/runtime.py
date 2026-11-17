import sys
from time import monotonic
from .common import *
from . import bridge
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_baseline_cache_trial_v1 import runtime as archives

def archive_guard(out,cell,obj):
    write_at(out,'guard_runtime/'+cell+'.json',dict(plan=obj.plan['guarded_backend'],normal_return=True,
        counters_before=obj.guarded_counters_before,counter_delta=obj.counter_delta(),
        native_calls=obj.native.calls-obj.native_calls_before,existing_counters_only=True,
        environment_changes=0,counter_resets=0,no_extra_policy_or_risk_calculation=True))

def archive_marshal(out,cell,obj):
    write_at(out,'marshal_runtime/'+cell+'.json',dict(plan=obj.plan['marshal_binding'],normal_return=True,
        initial_builtin_control=obj.initial_builtin_control,serializations=obj.marshal_serializations,
        binary_binding_checks=obj.binding_checks['binary'],complete_root_each_call=True,
        no_fingerprint_result_cache=True,new_archive_calculations=0,global_marshal_changed=False))

def archive_exp(out,cell,obj):
    write_at(out,'exp_runtime/'+cell+'.json',dict(plan=obj.plan['exp_reuse'],normal_return=True,
        counts=obj.exp_counts,signed_value_calls=obj.signed_counts['signed_value_calls'],
        memo_retained=False,new_archive_calculations=0))

def archive_cache(out,cell,obj):
    write_at(out,'cache_runtime/'+cell+'.json',dict(plan=obj.plan['cache_marshal'],normal_return=True,
        serializations=obj.cache_serializations,existing_counters_only=True,new_archive_calculations=0,
        full_cache_each_check=True,fingerprint_cached=False,global_marshal_changed=False))

def cell_main(cell):
    if cell not in cells():raise ValueError('unregistered cell')
    e=entry()
    holder={}
    try:
        with bridge.worker_context(RUN,cell,e) as holder:worker.main(cell)
    except TimeoutError as error:
        obj=holder.get('constructor');now=monotonic()
        if obj is not None and str(error) in ('parameter evaluation cap','Jacobian evaluation cap'):
            key='parameter_evaluations' if str(error)=='parameter evaluation cap' else 'jacobian_evaluations'
            maximum='max_parameter_evaluations' if key=='parameter_evaluations' else 'max_jacobian_evaluations'
            if obj.counts[key]==settings()[maximum] and obj.counts['solver_calls']==1 and obj.counts['final_parameter_proposals']==0:
                write_at(RUN,'worker_limits/'+cell+'.json',dict(reason='PARAMETER_EVALUATION_CAP' if key=='parameter_evaluations' else 'JACOBIAN_EVALUATION_CAP',
                    exception=str(error),count_key=key,count=obj.counts[key],maximum=settings()[maximum],
                    counts=dict(obj.counts),solver_since=obj.observer.solver_since,observed_at=now,no_candidate_certification=True))
        # Time exhaustion and count exhaustion remain distinct.
        if str(error)=='registered phase deadline':
            since=obj.observer.solver_since if obj is not None else None
            kind=('HARD_SOLVER_TIME_LIMIT' if since is not None and now-since>=settings()['solver_seconds']
                else 'HARD_PHASE_TIME_LIMIT' if obj is not None and now>=obj.end else None)
            if kind:
                write_at(RUN,'worker_deadlines/'+cell+'.json',dict(reason=kind,observed_at=now,
                    solver_since=since,exception=str(error),counts=dict(obj.counts),no_candidate_certification=True))
        raise
    obj=holder['constructor']
    archives.archive_runtime(RUN,cell,obj);archives.archive_interior(RUN,cell,obj);archives.archive_baseline(RUN,cell,obj)
    archive_guard(RUN,cell,obj);archive_marshal(RUN,cell,obj);archive_exp(RUN,cell,obj);archive_cache(RUN,cell,obj);verify(e['bindings'],e['external'])

if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='review':
        from .review import main
        main()
    else:cell_main(sys.argv[1])
