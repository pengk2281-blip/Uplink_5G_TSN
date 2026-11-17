"""Reuse sealed callback controls; add serialization provenance/factory controls."""
from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch
import marshal
from .common import *
from .constructor import CacheMarshalConstructor as ExpReuseConstructor
from .controls import controls as extra_cache_controls
from . import bridge
from ..mainline_zero_guard_adapter_v1 import checks as inherited
from ..mainline_binding_guard_repair_v1_1.constructor import full_fields,tree_digest


def models(cfg,e,end,names):
    instances=[]
    class Probe(ExpReuseConstructor):
        def __init__(self,*a,**k):
            super().__init__(*a,**k);instances.append(self)
    with patch.object(inherited,'GuardedConstructor',Probe):result=original_models(cfg,e,end,names)
    for obj,row in zip(instances,result):
        label=row['variant']+'_'+row['head'];fields=full_fields(obj)
        assert len(fields)==22 and obj.marshal_writer(fields)==marshal.dumps(fields,2)
        assert obj.source_binding==obj.basis_hash()==tree_digest(fields)
        names.extend(label+'_'+s for s in ('complete22fields_builtin_bytes_equal','original_SHA_prefix_digest_equal'))
        controls=[]
        def reject(target,key,value):
            saved=getattr(target,key);before=obj.marshal_serializations;setattr(target,key,value)
            try:
                try:obj.bound()
                except ValueError:pass
                else:raise AssertionError('marshal mutation admitted: '+key)
                assert obj.marshal_serializations==before
            finally:setattr(target,key,saved)
            obj.bound();controls.append(key);names.append(label+'_marshal_'+key+'_rejected_before_writer')
        reject(obj.marshal_module,'candidate',obj.marshal_module.reference)
        reject(obj.marshal_module,'reference',obj.marshal_module.candidate)
        reject(obj.marshal_module,'abi',lambda:tuple(obj.marshal_record['ABI'].values()))
        reject(obj,'marshal_writer',obj.marshal_module.reference)
        reject(obj.marshal_module,'__file__',str(OUT/'unregistered.pyd'))
        reject(obj.marshal_module.__spec__,'origin',str(OUT/'unregistered.pyd'))
        saved=deepcopy(obj.marshal_record);before=obj.marshal_serializations
        obj.marshal_record['capacity_bytes']+=1
        try:
            try:obj.bound()
            except ValueError:pass
            else:raise AssertionError('capacity record mutation admitted')
            assert obj.marshal_serializations==before
        finally:obj.marshal_record=saved
        obj.bound();controls.append('capacity_record');names.append(label+'_capacity_record_rejected_before_writer')
        saved=deepcopy(obj.plan['marshal_binding']);obj.plan['marshal_binding']['library_sha256']='0'*64
        try:
            try:obj.bound()
            except ValueError:pass
            else:raise AssertionError('marshal plan mutation admitted')
        finally:obj.plan['marshal_binding']=saved
        obj.bound();controls.append('plan_record');names.append(label+'_marshal_plan_mutation_rejected')
        counts=obj.exp_counts
        assert counts['evaluations']==obj.signed_counts['signed_value_calls'] and counts['requests']==counts['calls']+counts['hits']
        assert counts['hits']>0 and not obj.exp_record['persistent_memos']
        before=obj.marshal_serializations;saved=deepcopy(obj.exp_record);obj.exp_record['flags_restored']=False
        try:
            try:obj.bound()
            except ValueError:pass
            else:raise AssertionError('changed exp record admitted')
            assert before==obj.marshal_serializations
        finally:obj.exp_record=saved
        obj.bound()
        before=obj.marshal_serializations
        from ..mainline_exp_reuse_preflight_v1_1 import numeric
        with patch.object(numeric,'coefficients',lambda *a:None):
            try:obj.bound()
            except ValueError:pass
            else:raise AssertionError('changed exp function admitted')
            assert before==obj.marshal_serializations
        obj.bound()
        import json
        from ..mainline_behavior_repair_trial_v1.transaction import digest
        decoded=json.loads(json.dumps(obj.plan,allow_nan=False))
        assert decoded==obj.plan and digest(decoded)==obj.plan_hash==digest(obj.plan)
        assert decoded['exp_reuse']['precision']==[80,160]
        row['full_plan_JSON_digest_roundtrip']=True
        names.append(label+'_complete_plan_JSON_type_and_digest_roundtrip')
        extra_cache_controls(obj,names,label)
        row['cache_marshal']=deepcopy(obj.cache_record)
        row['cache_serializations']=obj.cache_serializations
        row.update(exp_reuse=deepcopy(obj.exp_record),exp_counts=deepcopy(counts),ephemeral_only=True)
        names.extend(label+'_'+s for s in ('exp_accounting_and_no_persistent_memo','exp_record_and_function_rejected_before_writer'))
        row.update(marshal_binding=deepcopy(obj.marshal_record),marshal_provenance_controls=controls,
                   marshal_serializations=obj.marshal_serializations,full_basis_builtin_equivalent=True)
    assert len(instances)==6
    return result


original_models=inherited.models
original_contexts=inherited.contexts


def contexts(cfg,e,end,names):
    reached=[]
    class Reach(ExpReuseConstructor):
        def __init__(self,*a,**k):
            super().__init__(*a,**k);reached.append(self)
    with patch.object(bridge,'ExpReuseConstructor',Reach):result=original_contexts(cfg,e,end,names)
    assert len(reached)==len(result)==5
    for obj,row in zip(reached,result):
        obj.marshal_check(full_files=True)
        assert obj.marshal_serializations>0 and obj.source_binding==tree_digest(full_fields(obj))
        row['driver'].update(marshal_constructor_reached=True,marshal_serializations=obj.marshal_serializations,
            exact_original_basis_digest=True,marshal_library_sha256=obj.marshal_record['library_sha256'])
        names.append(row['mode']+'_actual_marshal_factory_and_original_digest')
    return result


def main():
    with ExitStack() as stack:
        for name,value in [('OUT',OUT),('PLAN',PLAN),('freeze',freeze),('limits',limits),
                           ('bridge',bridge),('models',models),('contexts',contexts)]:
            stack.enter_context(patch.object(inherited,name,value))
        inherited.main()


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        if OUT.exists():write_at(OUT,'implementation_failure.json',dict(error=repr(exc),no_retry=True))
        raise
