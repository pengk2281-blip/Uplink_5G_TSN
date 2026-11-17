"""Connect the existing exact feature reuse to factorized ListMenu.

The original ordered actions, two-stage law, 24 binary32 features, counted
probabilities and RNG draws remain unchanged. No environment resume is added.
"""
from array import array
from collections import Counter
import struct
import time
import types
import torch
from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research import standard_nr_kj1_factorized_policy_v1 as original
from r20_6g_tsn.research import standard_nr_kj1_empty_menu_shortcut_v1 as applied
from r20_6g_tsn.research.standard_nr_kj1_incremental_shared_menu_v1 import _bits,_dependencies

FactorizedAdapter=original.FactorizedAdapter

class ListMenu(original.ListMenu):
    def __init__(self,owner,actions):
        self.owner=owner;self.view=owner.menu();self.options=tuple(actions)
        self.feature_bytes=[];self.counts=array('Q');self.inverse=array('I');self.members=[]
        self.work=Counter();ids={};local={};started=time.perf_counter()
        for i,action in enumerate(self.options):
            owner._check();self.work['logical_actions_visited']+=1
            if action.kind=='advance':
                bits=struct.pack('<24f',*A.CausalAdapter.features(owner,(action,))[0])
                self.work['advance_feature_evaluations']+=1
            else:
                values=dict(action.payload);ue=action.ue_ids[0];cohort=owner._cohort(ue)
                start,finish=A.span(values['epoch'],values['slot'],values['symbol'])
                row=(values['epoch'],values['slot'],values['symbol'],values['rb'],values['width'],values['k2'],start,finish)
                old=owner._by_pid[ue,values['pid']] if values['mode']=='retx' else None
                desc=(ue,row,values['pid'],values['ndi'],values['mode'],old)
                bits=_bits(owner,cohort,desc,_dependencies(owner,cohort,self.work),local,self.work)
            if bits not in ids:
                ids[bits]=len(ids);self.feature_bytes.append(bits);self.counts.append(0);self.members.append(array('I'))
            group=ids[bits];self.counts[group]+=1;self.inverse.append(group);self.members[group].append(i)
        self.size=len(self.options)
        if not self.size:raise ValueError('empty factorized menu')
        self.features=torch.frombuffer(bytearray(b''.join(self.feature_bytes)),dtype=torch.float32).reshape(-1,24)
        self.multiplicities=torch.tensor(list(self.counts),dtype=torch.int64)
        self.build_seconds=time.perf_counter()-started
        self.work.update(logical_rows=self.size,unique_rows=len(self.feature_bytes))

def _bind(function,**replacements):
    function_copy=types.FunctionType(function.__code__,dict(function.__globals__,**replacements),
        function.__name__,function.__defaults__,function.__closure__)
    function_copy.__kwdefaults__=function.__kwdefaults__
    return function_copy

class FreeRoot(original.FreeRoot):
    __init__=_bind(original.FreeRoot.__init__,ListMenu=ListMenu)
    conditional=_bind(original.FreeRoot.conditional,ListMenu=ListMenu)

select_free=_bind(original.select_free,FreeRoot=FreeRoot)
select=_bind(original.select,ListMenu=ListMenu,select_free=select_free,
    maintenance_options=applied.maintenance_options)
