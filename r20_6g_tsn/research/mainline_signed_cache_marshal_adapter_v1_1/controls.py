import ast
import inspect
import json
import textwrap
from copy import deepcopy
from unittest.mock import patch
import numpy as np
from .constructor import CacheMarshalConstructor,CacheSignedConstructor
from ..mainline_exp_reuse_adapter_v1_1.constructor import ExpReuseConstructor
from ..mainline_signed_risk_adapter_v1.constructor import SignedConstructor,cache_hash
from ..mainline_signed_cache_marshal_preflight_v1 import numeric
from ..mainline_behavior_repair_trial_v1.transaction import digest

def source_control(names):
    old=ast.parse(textwrap.dedent(inspect.getsource(SignedConstructor.bound))).body[0]
    new=ast.parse(textwrap.dedent(inspect.getsource(CacheSignedConstructor.bound))).body[0]
    class Normalize(ast.NodeTransformer):
        def visit_Call(self,node):
            self.generic_visit(node)
            if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name):
                if node.func.value.id=='NativeConstructor' and node.func.attr=='bound':
                    assert isinstance(node.args[0],ast.Name) and node.args[0].id=='self'
                    node.args.pop(0);node.func.value=ast.Call(func=ast.Name(id='super',ctx=ast.Load()),args=[],keywords=[])
                elif node.func.value.id=='self' and node.func.attr=='full_cache_hash':
                    node.func=ast.Name(id='cache_hash',ctx=ast.Load())
            return node
    new=Normalize().visit(new)
    assert ast.dump(old,include_attributes=False)==ast.dump(new,include_attributes=False)
    assert tuple(c for c in CacheMarshalConstructor.__mro__ if c not in (CacheMarshalConstructor,CacheSignedConstructor))==ExpReuseConstructor.__mro__
    mro=CacheMarshalConstructor.__mro__;at=mro.index(CacheSignedConstructor)
    assert mro[at+1] is SignedConstructor
    assert CacheMarshalConstructor.signed_J is SignedConstructor.signed_J
    assert CacheMarshalConstructor.signed_values is ExpReuseConstructor.signed_values
    names.extend(('signed_bound_AST_only_hash_and_explicit_parent_dispatch_changed',
                  'all_parent_MRO_layers_retained_in_order','cache_creation_numeric_methods_unchanged'))

def reject_cache(obj,payload,key,value,names,label):
    saved=payload[key];payload[key]=value
    try:
        try:obj.bound()
        except ValueError:pass
        else:raise AssertionError('cache mutation admitted: '+key)
        assert cache_hash(payload)!=payload['hash']
    finally:payload[key]=saved
    obj.bound();names.append(label+'_cache_'+key+'_rejected')

def controls(obj,names,label):
    assert obj.cache_serializations>0
    for v in (obj.signed_cache,obj.signed_J_cache):assert obj.full_cache_hash(v)==cache_hash(v)==v['hash']
    saved=deepcopy(obj.plan['cache_marshal']);before=obj.cache_serializations
    obj.plan['cache_marshal']['fingerprint_cached']=True
    try:
        try:obj.bound()
        except ValueError:pass
        else:raise AssertionError('cache record admitted')
        assert obj.cache_serializations==before
    finally:obj.plan['cache_marshal']=saved
    obj.bound();names.append(label+'_cache_plan_rejected_before_writer')
    before=obj.cache_serializations
    with patch.object(numeric,'cache_hash',lambda *a:'forged'):
        try:obj.bound()
        except ValueError:pass
        else:raise AssertionError('cache function admitted')
        assert before==obj.cache_serializations
    obj.bound();names.append(label+'_cache_function_rejected_before_writer')
    J=obj.signed_J_cache['J'];changed=J.copy();changed[-1,-1]+=.125
    reject_cache(obj,obj.signed_J_cache,'J',changed,names,label+'_last_row_last_column')
    reject_cache(obj,obj.signed_J_cache,'key',b'other',names,label)
    reject_cache(obj,obj.signed_cache,'detail',{'changed':True},names,label)
    decoded=json.loads(json.dumps(obj.plan,allow_nan=False))
    assert digest(decoded)==obj.plan_hash==digest(obj.plan)
    names.append(label+'_new_complete_plan_JSON_digest_roundtrip')
    total=obj.observer.totals['signed_cache_binding']
    assert total['calls']==obj.cache_serializations and total['failed']==0
    names.append(label+'_actual_cache_stage_counts_complete')

def independent_controls(obj,names,label):
    assert obj.full_cache_hash(obj.signed_J_cache)==cache_hash(obj.signed_J_cache)
    J=obj.signed_J_cache['J']
    reject_cache(obj,obj.signed_J_cache,'J',J.reshape(1,-1),names,label+'_shape')
    reject_cache(obj,obj.signed_J_cache,'J',J.view(np.int64),names,label+'_same_bytes_dtype')
    payload=obj.signed_cache;payload['added_field']='last'
    try:
        try:obj.bound()
        except ValueError:pass
        else:raise AssertionError('added cache field admitted')
    finally:del payload['added_field']
    obj.bound();names.append(label+'_additional_field_rejected')
    before=obj.cache_serializations
    with patch.object(CacheSignedConstructor,'bound',lambda *a,**k:None):
        try:obj.bound()
        except ValueError:pass
        else:raise AssertionError('changed cooperative routing admitted')
        assert obj.cache_serializations==before
    obj.bound();names.append(label+'_cooperative_bound_identity_rejected_before_writer')
    decoded=json.loads(json.dumps(obj.plan,allow_nan=False));assert digest(decoded)==obj.plan_hash
    assert obj.cache_record['complete_cache_each_check'] and not obj.cache_record['fingerprint_cached']
    names.append(label+'_independent_JSON_and_full_cache_contract')
