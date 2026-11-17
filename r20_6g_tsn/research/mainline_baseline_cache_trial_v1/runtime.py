# Adapted from frozen signed trial; original file remains sealed.
import sys
import numpy as np
from .common import *
from . import bridge
from ..mainline_behavior_repair_trial_v1 import worker

def cell_main(cell):
    if cell not in cells():raise ValueError('unregistered cell')
    e=entry()
    with bridge.worker_context(RUN,cell,e) as holder:worker.main(cell)
    # Parent context already performed its final binding check and closed its journal.
    # Archive only existing records; calling the observer now would write to a closed sink.
    archive_runtime(RUN,cell,holder['constructor'])
    archive_interior(RUN,cell,holder['constructor'])
    archive_baseline(RUN,cell,holder['constructor'])
    verify(e['bindings'],e['external'])

def archive_runtime(out,cell,obj):
    write_at(out,'binding/'+cell+'.json',dict(checks=obj.binding_checks,algorithm=obj.plan['binding']['binding_algorithm'],
        legacy_source_basis=obj.legacy_source_binding,source_basis=obj.source_binding,normal_return=True,no_fingerprint_result_cache=True))
    write_at(out,'native/'+cell+'.json',dict(**obj.native_record,compiled_calls=obj.native.calls-obj.native_calls_before,normal_return=True,
        signed_risk_callbacks_changed=True,inherited_unchanged_flag_scope='native backend replacement only, not signed-risk numerical callbacks'))
    if obj.signed_cache is not None:
        cached=np.frombuffer(obj.signed_cache['key'],dtype=np.float64).copy()
        if cached.shape!=(2305,):raise ValueError('cached parameter point shape')
        save_at(out,'signed_runtime/'+cell+'.npz',dict(cached_u=cached))
        write_at(out,'signed_runtime/'+cell+'.json',dict(normal_return=True,existing_cache_only_no_new_calculation=True,
            cache_is_final_x=obj.final_x is not None and np.array_equal(cached,obj.final_x),
            signed_gate_ran=obj.signed_gate is not None,counts=obj.signed_counts,
            full_input_states=obj.total_states,parameters=len(obj.theta),signed_layout_hash=obj.signed_layout_hash,
            risk_J_cache_archived=False,actual_research_J_columns_revalidated=False))

def archive_interior(out,cell,obj):
    # Existing final callback only; never recalculate a point after journal close.
    record=dict(plan=obj.plan['interior_guard'],normal_return=True,new_calculations=0,
        cache_present=obj.interior_cache is not None,original_final_gates_unchanged=True)
    if obj.interior_cache is not None:
        key,base,guarded,base_hash,out_hash=obj.interior_cache
        u=np.frombuffer(key,dtype=np.float64).copy()
        record.update(cache_is_final_x=obj.final_x is not None and np.array_equal(u,obj.final_x),
            cache_matches_signed_cache=obj.signed_cache is not None and key==obj.signed_cache['key'],
            base_hash=base_hash,guarded_hash=out_hash,total_negative=float(-np.minimum(guarded,0).sum()))
        save_at(out,'interior_runtime/'+cell+'.npz',dict(cached_u=u,unshifted=base,guarded=guarded,indices=obj.interior_ids))
    write_at(out,'interior_runtime/'+cell+'.json',record)

def archive_baseline(out,cell,obj):
    write_at(out,'baseline_runtime/'+cell+'.json',dict(plan=obj.plan['baseline_risk_cache'],
        table_hash=obj.baseline_table.hash,preparation_seconds=obj.baseline_preparation_seconds,
        normal_return=True,new_calculations=0,original_full_gates_unchanged=True))

if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='review':
        from .review import main
        main()
    else:cell_main(sys.argv[1])
