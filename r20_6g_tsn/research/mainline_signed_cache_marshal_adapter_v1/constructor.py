"""Insert one cooperative bound node; frozen ancestor methods remain intact."""
from copy import deepcopy
from pathlib import Path
from .common import sha
from ..mainline_exp_reuse_adapter_v1_1.constructor import ExpReuseConstructor
from ..mainline_signed_risk_adapter_v1.constructor import SignedConstructor,tree_digest
from ..mainline_native_guidance_adapter_v1.constructor import NativeConstructor
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_signed_cache_marshal_preflight_v1 import numeric

class CacheSignedConstructor(SignedConstructor):
    def bound(self,post_solver=False):
        NativeConstructor.bound(self,post_solver=post_solver)
        if hasattr(self,'signed_layout') and (tree_digest(self.signed_layout)!=self.signed_layout_hash or self.signed_layout_hash!=self.plan['signed_risk']['layout_hash']):raise ValueError('signed layout changed')
        for v in (self.signed_cache,self.signed_J_cache):
            if v is not None and self.full_cache_hash(v)!=v['hash']:raise ValueError('signed cache changed')

class CacheMarshalConstructor(ExpReuseConstructor,CacheSignedConstructor):
    def __init__(self,*a,**k):
        self.cache_ready=False;self.cache_serializations=0
        self.cache_functions=(numeric.root,numeric.cache_hash,CacheSignedConstructor.bound,CacheMarshalConstructor.full_cache_hash)
        files=[Path(__file__),Path(numeric.__file__)]
        self.cache_record=dict(algorithm='complete-signed-cache-marshal2-native128-v1',
            sources={str(p.resolve()):sha(p) for p in files},complete_cache_each_check=True,
            prefix_and_token_unchanged=True,fingerprint_cached=False,layout_hash_unchanged=True,
            creation_digest_unchanged=True,all_parent_layers_retained=True,global_marshal_changed=False,
            observer_stage='signed_cache_binding')
        self.cache_check(full_files=True)
        super().__init__(*a,**k)
        self.plan['cache_marshal']=deepcopy(self.cache_record);self.plan_hash=digest(self.plan)
        self.cache_ready=True;self.bound()

    def cache_check(self,full_files=False):
        if (numeric.root,numeric.cache_hash,CacheSignedConstructor.bound,CacheMarshalConstructor.full_cache_hash)!=self.cache_functions:
            raise ValueError('full cache function identity changed')
        if self.cache_ready and self.plan.get('cache_marshal')!=self.cache_record:raise ValueError('cache marshal plan changed')
        if full_files:
            for p,h in self.cache_record['sources'].items():
                if sha(Path(p))!=h:raise ValueError('cache source changed')

    def full_cache_hash(self,value):
        def calculate():
            answer=numeric.cache_hash(value,self.marshal_writer)
            self.cache_serializations+=1
            return answer
        return self.observer.call('signed_cache_binding',calculate)

    def bound(self,post_solver=False):
        self.cache_check()
        return super().bound(post_solver=post_solver)

    def solve(self):
        self.cache_check(full_files=True)
        try:return super().solve()
        finally:self.cache_check(full_files=True)

    def describe(self):
        return dict(super().describe(),cache_marshal=deepcopy(self.cache_record),cache_serializations=self.cache_serializations)
