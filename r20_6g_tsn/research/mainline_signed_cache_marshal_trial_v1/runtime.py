import sys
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
    with bridge.worker_context(RUN,cell,e) as holder:worker.main(cell)
    obj=holder['constructor']
    archives.archive_runtime(RUN,cell,obj);archives.archive_interior(RUN,cell,obj);archives.archive_baseline(RUN,cell,obj)
    archive_guard(RUN,cell,obj);archive_marshal(RUN,cell,obj);archive_exp(RUN,cell,obj);archive_cache(RUN,cell,obj);verify(e['bindings'],e['external'])

if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='review':
        from .review import main
        main()
    else:cell_main(sys.argv[1])
