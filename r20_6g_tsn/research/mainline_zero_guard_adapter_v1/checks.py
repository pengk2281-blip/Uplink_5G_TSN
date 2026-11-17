"""Frozen full callbacks and controlled worker branches; no compiled solve."""
from copy import deepcopy
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
import scipy.optimize._slsqp_py as py
from .common import *
from .backend import kernel,check,counters
from .constructor import GuardedConstructor
from . import bridge
from ..mainline_baseline_risk_cache_v1.constructor import CachedInteriorConstructor
from ..mainline_constraint_representation_adapter_v1.fixtures import make
from ..mainline_behavior_repair_trial_v1 import worker,constructor as original
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,digest
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_native_guidance_adapter_v1 import constructor as native_module
from ..mainline_signed_risk_adapter_v1 import checks as inherited_checks

def denied(*a,**kw):raise AssertionError('compiled execution, saved checkpoint, training or publication forbidden')

def models(cfg,e,end,names):
    answer=[]
    for variant in cfg['variants']:
        for head in cfg['head_modes']:
            l,b,m,t,d,z,loss=make(variant,head,read(ROOT/cfg['learning_config']),cfg['fixture_states'])
            before=snapshot(l).fingerprint();saved_factory=native_module.kernel;old_singleton=native_module._kernel
            kw=dict(cell=variant+'_seed42_cp0',proxy_source_hash=e['bindings'][PROXY_PATH],synthetic_only=True)
            ref=CachedInteriorConstructor(l,b,m,t,d,z,loss,settings(),worker.initial_counts(),end,observer=Recorder(MemorySink()),**kw)
            old_singleton=native_module._kernel
            obj=GuardedConstructor(l,b,m,t,d,z,loss,settings(),worker.initial_counts(),end,observer=Recorder(MemorySink()),**kw)
            assert native_module.kernel is saved_factory and native_module._kernel is old_singleton
            assert obj.native is kernel() and ref.native is old_singleton and obj.native is not ref.native
            assert ref.baseline_table.hash==obj.baseline_table.hash and ref.interior_guard==obj.interior_guard
            records=[];points=[obj.start.copy(),obj.start.copy()*.5];points[1][1]=.01
            label=variant+'_'+head
            for i,u in enumerate(points):
                limits(end);a=ref.values(u)['constraints'];bval=obj.values(u)['constraints']
                aj=ref.jacobian(u);bj=obj.jacobian(u)
                sa=ref.signed_values(u);sb=obj.signed_values(u);sj=ref.signed_J(u,ref.jacobian);tj=obj.signed_J(u,obj.jacobian)
                av=ref.represented_values(u,lambda x:ref.values(x)['constraints']);bv=obj.represented_values(u,lambda x:obj.values(x)['constraints'])
                aJ=ref.represented_J(u,ref.jacobian);bJ=obj.represented_J(u,obj.jacobian)
                arrays=dict(original_values=a,guarded_original_values=bval,original_J=aj,guarded_original_J=bj,
                    original_signed=sa['vector'],guarded_signed=sb['vector'],original_signed_J=sj,guarded_signed_J=tj,
                    original_represented=av,guarded_represented=bv,original_represented_J=aJ,guarded_represented_J=bJ,
                    indices=obj.ids,interior_ids=obj.interior_ids,u=u)
                for key in ('theta','logits','weights','coefficients'):
                    x=sa[key].numpy() if isinstance(sa[key],torch.Tensor) else sa[key]
                    y=sb[key].numpy() if isinstance(sb[key],torch.Tensor) else sb[key]
                    arrays['original_'+key]=x;arrays['guarded_'+key]=y
                for key in ('values','J','signed','signed_J','represented','represented_J','theta','logits','weights','coefficients'):
                    ak='original_values' if key=='values' else 'original_'+key
                    bk='guarded_original_values' if key=='values' else 'guarded_original_J' if key=='J' else 'guarded_'+key
                    assert arrays[ak].tobytes()==arrays[bk].tobytes(),(label,i,key)
                count=deepcopy(obj.counts);signed=deepcopy(obj.signed_counts)
                assert obj.represented_values(u,lambda x:obj.values(x)['constraints']) is bv
                assert obj.represented_J(u,obj.jacobian) is bJ
                assert count==obj.counts and signed==obj.signed_counts and ref.counts==obj.counts and ref.signed_counts==obj.signed_counts
                assert not bv.flags.writeable and not bJ.flags.writeable
                assert not np.shares_memory(bv,sb['vector']) and not np.shares_memory(bJ,tj)
                file='arrays/'+label+'_'+str(i)+'.npz';save_at(OUT,file,arrays)
                records.append(dict(point=i,file=file,full_rows=obj.m,represented_rows=len(obj.ids),parameter_columns=2305,
                    hashes={k:digest(v) for k,v in arrays.items()},guard=obj.interior_guard,counters=dict(obj.counts)))
                names.extend(label+'_point'+str(i)+'_'+k for k in ('all_original_values_J_bitwise','all_signed_values_J_bitwise',
                    'full_state_logits_weights_coefficients_bitwise','all2305_projected_columns_bitwise','cache_no_new_work_private_readonly','all_work_counters_equal'))
            # Fixed adversarial controls. Every mutation is restored in finally.
            def changed(target,key,value):
                saved=getattr(target,key);setattr(target,key,value)
                try:
                    try:obj.bound()
                    except ValueError:pass
                    else:raise AssertionError('unnoticed mutation '+key)
                finally:setattr(target,key,saved)
                obj.bound();names.append(label+'_mutation_'+key+'_rejected')
            changed(obj.native,'variant','original')
            changed(obj.native,'function',lambda *a:None)
            changed(obj.native.function,'argtypes',[__import__('ctypes').c_void_p]*40)
            changed(obj.baseline_table,'hash','0'*64)
            saved=m[-1]['guidance'][0];m[-1]['guidance'][0]='999'
            try:
                try:obj.bound()
                except ValueError:pass
                else:raise AssertionError('changed metadata admitted')
            finally:m[-1]['guidance'][0]=saved
            obj.bound();names.append(label+'_metadata_mutation_rejected')
            for field in ('vector','weights'):
                saved=obj.signed_cache[field];mutated=saved.copy();at=tuple(np.argwhere(np.isfinite(mutated))[0]);mutated[at]+=.125
                obj.signed_cache[field]=mutated
                try:
                    try:obj.bound()
                    except ValueError:pass
                    else:raise AssertionError('changed signed cache admitted')
                finally:obj.signed_cache[field]=saved
                obj.bound();names.append(label+'_signed_'+field+'_mutation_rejected')
            saved=obj.native._record['compute_variant'];obj.native._record['compute_variant']='unregistered'
            try:
                try:obj.bound()
                except ValueError:pass
                else:raise AssertionError('changed loader record admitted')
            finally:obj.native._record['compute_variant']=saved
            obj.bound();names.append(label+'_loader_record_mutation_rejected')
            assert snapshot(l).fingerprint()==before and obj.native.calls==obj.native_calls_before and ref.native.calls==ref.native_calls_before
            assert all(v==0 for v in obj.counter_delta().values())
            names.extend(label+'_'+k for k in ('old_singleton_and_factory_unchanged','distinct_strict_candidate_loader',
                'baseline_table_guard_equal','whole_live_snapshot_preserved','zero_compiled_calls_counter_reset_and_environment_change'))
            answer.append(dict(variant=variant,head=head,states=len(m),points=records,baseline_table_hash=obj.baseline_table.hash,
                plan=obj.plan,native_record=obj.native_record,guarded_backend=obj.guard_record,counter_delta=obj.counter_delta()))
    return answer

def contexts(cfg,e,end,names):
    source_driver=inherited_checks.simulated_driver
    def reached(mode,record):
        source=source_driver(mode,record)
        def driver(*a,**kw):
            assert any(x.cell_contents is kernel() for x in py.slsqp.__closure__)
            record['strict_candidate_reached_in_driver']=True
            return source(*a,**kw)
        return driver
    with patch.object(inherited_checks,'OUT',OUT),patch.object(inherited_checks,'PLAN',PLAN),\
         patch.object(inherited_checks,'bridge',bridge),patch.object(inherited_checks,'simulated_driver',reached):
        return [inherited_checks.context_case(mode,e,end,names) for mode in cfg['context_modes']]

def main():
    cfg,e=freeze();begin=monotonic();end=begin+cfg['preflight_seconds'];torch.set_num_threads(1)
    names=[];rng=torch.random.get_rng_state().clone()
    # Fixture initialization establishes the initialized learner baseline. No Adam.step occurs.
    with patch('torch.load',side_effect=denied) as load,patch('torch.save',side_effect=denied),\
         patch.object(torch.optim.Adam,'step',side_effect=denied),patch.object(worker.Learner,'update',side_effect=denied),\
         patch.object(original,'minimize',side_effect=denied):
        data=models(cfg,e,end,names);ctx=contexts(cfg,e,end,names)
        for out,cell,entry,synthetic in ((OUT,cells()[0],e,False),(OUT,'B4_seed1_cp0',e,True),
            (OUT,cells()[0],{**e,'stage':'RESEARCH'},True),(OUT.parent/'unregistered_guard',cells()[0],e,True)):
            try:bridge.admission(out,cell,entry,synthetic)
            except (PermissionError,ValueError):pass
            else:raise AssertionError('unregistered scope admitted')
        names.extend(('all_real_execution_denied','unregistered_cell_denied','forged_stage_denied','outside_output_denied'))
        assert load.call_count==0 and torch.equal(rng,torch.random.get_rng_state())
    check(kernel(),full_files=True);assert kernel().calls==0 and all(v==0 for v in counters(kernel()).values())
    names.append('global_Torch_RNG_and_zero_native_execution')
    verify(e['bindings'],e['external']);limits(end)
    result=dict(passed=True,checks=len(names),names=names,cases=data,contexts=ctx,seconds=monotonic()-begin,
        real_research_registered=False,research_checkpoint_reads=0,research_solver_calls=0,research_parameter_points=0,
        compiled_numeric_calls=0,training_updates=0,live_publications=0,checkpoint_saves=0,
        environment_replays=0,new_O_queries=0,held_out_semantic_development_reads=0,
        controlled_context_tests_inherited=True,old_trials_resumed=False)
    write_at(OUT,'implementation_checks.json',result);manifest(OUT,e,'primary_manifest.json')
    print(dict(primary_passed=True,checks=len(names),seconds=result['seconds']),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        if OUT.exists():write_at(OUT,'implementation_failure.json',dict(error=repr(exc),no_retry=True))
        raise
