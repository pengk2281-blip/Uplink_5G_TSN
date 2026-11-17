"""Parent full guards plus a private, one-evaluation exponential memo."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from .common import sha
from . import table
from ..mainline_exp_reuse_preflight_v1_1 import numeric,difference
from ..mainline_marshal_guard_adapter_v1.constructor import MarshalConstructor
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_signed_risk_adapter_v1.constructor import cache_hash
from ..mainline_behavior_repair_trial_v1.math_core import forward


class ExpReuseConstructor(MarshalConstructor):
    def __init__(self,*a,**k):
        self.exp_ready=False
        self.exp_counts=dict(evaluations=0,states=0,requests=0,calls=0,hits=0)
        self.exp_functions=(numeric.ExpMemo.exp,numeric.risks,numeric.coefficients,difference.difference,table.replace)
        files=[Path(__file__),Path(numeric.__file__),Path(difference.__file__),Path(table.__file__)]
        self.exp_record=dict(algorithm='same-state-current-evaluation-exp-reuse-v1',
            sources={str(p.resolve()):sha(p) for p in files},
            private_per_state_per_evaluation=True,persistent_memos=False,precision=[80,160],
            operand_full_decimal_tuple=True,context_exponent_limits_clamp_capitals_traps=True,
            only_exp_rounding_omitted=True,flags_restored=True,exceptions_cached=False,
            all_original_arithmetic_and_final_gates_retained=True)
        self.exp_check(full_files=True)
        super().__init__(*a,**k)
        self.plan['exp_reuse']=deepcopy(self.exp_record);self.plan_hash=digest(self.plan)
        self.exp_ready=True;self.bound()

    def exp_check(self,full_files=False):
        actual=(numeric.ExpMemo.exp,numeric.risks,numeric.coefficients,difference.difference,table.replace)
        if actual!=self.exp_functions:raise ValueError('exp functions changed')
        if self.exp_ready and self.plan.get('exp_reuse')!=self.exp_record:raise ValueError('exp record changed')
        if full_files:
            for path,value in self.exp_record['sources'].items():
                if sha(Path(path))!=value:raise ValueError('exp source changed')

    def bound(self,post_solver=False):
        self.exp_check()
        return super().bound(post_solver=post_solver)

    def signed_values(self,u):
        self.bound();cache_key=self.key(u)
        if self.signed_cache is not None and self.signed_cache['key']==cache_key:return self.signed_cache
        original=self.values(u)
        def calculate():
            theta=self.theta+self.radius*torch.tensor(u,dtype=torch.float64)
            with torch.no_grad():
                z=forward(self.l.policy,theta,self.b['dx'],self.b['dp'],self.b['dm'],self.counts).numpy()
                weights=torch.tensor(z).softmax(-1).numpy()
            self.signed_counts['full_state_forwards']+=1
            self.signed_counts['full_forward_states']+=self.total_states
            vector,detail,memos=table.replace(self.baseline_table,original['constraints'],z)
            cc=np.zeros((len(self.active),2,9),dtype=np.float64)
            for k in self.expected:
                i=int(self.active[k])
                if i not in memos:memos[i]=numeric.ExpMemo()
                cc[k]=numeric.coefficients(z[i],self.meta[i],memos[i])
                self.signed_counts['coefficient_states']+=1
            # Only counts survive the evaluation; no exponential memo is retained.
            self.exp_counts['evaluations']+=1;self.exp_counts['states']+=len(memos)
            for field in ('requests','calls','hits'):
                self.exp_counts[field]+=sum(getattr(v,field) for v in memos.values())
            payload=dict(key=cache_key,theta=theta.detach(),logits=z,weights=weights,vector=vector,detail=detail,coefficients=cc)
            for value in (z,weights,vector,cc):value.setflags(write=False)
            payload['hash']=cache_hash(payload)
            return payload
        payload=self.observer.call('signed_risk_values',calculate)
        self.signed_counts['signed_value_calls']+=1;self.signed_cache=payload;self.signed_J_cache=None;self.bound()
        return payload

    def solve(self):
        self.exp_check(full_files=True)
        try:return super().solve()
        finally:self.exp_check(full_files=True)
