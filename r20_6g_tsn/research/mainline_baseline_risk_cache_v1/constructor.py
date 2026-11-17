"""Same full-state forward and signed J; only the baseline interval is reused."""
from time import monotonic
import numpy as np
import torch
from .numeric import BaselineTable
from ..mainline_interior_guard_v1.constructor import InteriorConstructor
from ..mainline_signed_risk_adapter_v1.constructor import coefficients, cache_hash
from ..mainline_behavior_repair_trial_v1.math_core import forward
from ..mainline_behavior_repair_trial_v1.transaction import digest

class CachedInteriorConstructor(InteriorConstructor):
    def __init__(self,*args,**kw):
        self.baseline_table=None
        super().__init__(*args,**kw)
        begin=monotonic()
        self.baseline_table=self.observer.call('fixed_baseline_risk_preparation',lambda:BaselineTable(self.signed_layout,self.meta,self.old))
        self.baseline_preparation_seconds=monotonic()-begin
        self.plan['baseline_risk_cache']=dict(algorithm='frozen-baseline-interval-reuse-v1',
            precisions=[80,160],states=len(self.baseline_table.entries),table_hash=self.baseline_table.hash,
            all_parent_integrity_checks_retained=True,full_forward_and_J_unchanged=True,
            guard_and_all_final_gates_unchanged=True)
        self.plan_hash=digest(self.plan)
        self.bound()

    def bound(self,post_solver=False):
        super().bound(post_solver=post_solver)
        if self.baseline_table is not None:
            self.baseline_table.verify()
            if self.baseline_table.hash!=self.plan['baseline_risk_cache']['table_hash']:
                raise ValueError('baseline table binding changed')

    def signed_values(self,u):
        # Copied from the sealed parent, with precisely one changed computation:
        # table.replace replaces replace_risk_rows. No parent binding is skipped.
        self.bound();key=self.key(u)
        if self.signed_cache is not None and self.signed_cache['key']==key:return self.signed_cache
        original=self.values(u)
        def calculate():
            theta=self.theta+self.radius*torch.tensor(u,dtype=torch.float64)
            with torch.no_grad():
                z=forward(self.l.policy,theta,self.b['dx'],self.b['dp'],self.b['dm'],self.counts).numpy()
                weights=torch.tensor(z).softmax(-1).numpy()
            self.signed_counts['full_state_forwards']+=1;self.signed_counts['full_forward_states']+=self.total_states
            vector,detail=self.baseline_table.replace(original['constraints'],z)
            cc=np.zeros((len(self.active),2,9),dtype=np.float64)
            for k in self.expected:
                i=int(self.active[k]);cc[k]=coefficients(z[i],self.meta[i]);self.signed_counts['coefficient_states']+=1
            payload=dict(key=key,theta=theta.detach(),logits=z,weights=weights,vector=vector,detail=detail,coefficients=cc)
            for x in (z,weights,vector,cc):x.setflags(write=False)
            payload['hash']=cache_hash(payload);return payload
        payload=self.observer.call('signed_risk_values',calculate);self.signed_counts['signed_value_calls']+=1
        self.signed_cache=payload;self.signed_J_cache=None;self.bound();return payload

    def describe(self):
        return dict(super().describe(),baseline_risk_cache=self.plan['baseline_risk_cache'],
            baseline_preparation_seconds=self.baseline_preparation_seconds)
