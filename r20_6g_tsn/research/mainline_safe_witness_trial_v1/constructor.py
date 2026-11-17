"""Replace only the conservative fixed action witness; all final gates stay."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from .restoration import RestorationBaseConstructor
from . import witness
from ..mainline_behavior_repair_trial_v1.math_core import legal_action_jacobian
from ..mainline_behavior_repair_trial_v1.transaction import digest
from .common import sha


class RestorationConstructor(RestorationBaseConstructor):
    def __init__(self,*a,**k):
        self.safe_ready=False;self.safe_J_keys=set()
        super().__init__(*a,**k)
        self.safe_domains=witness.domains(self.meta,self.old,self.active)
        self.safe_domains_hash=digest(self.safe_domains)
        self.safe_sources={str(p.resolve()):sha(p) for p in [Path(__file__),Path(witness.__file__)]}
        self.plan['safe_witness_envelope']=dict(algorithm='current-best-legal-nonworsening-regret-v1',
            original_fixed_witness_replaced=True,actual_greedy_safety_unchanged=True,
            original_action_rows=self.original_witness_count,explicit_target_unchanged=True,
            all_nonaction_values_and_J_unchanged=True,domain_hash=self.safe_domains_hash,
            nonsmooth_tie_subgradient='original deadline and action-ID tie rule',
            extra_analytic_action_derivatives_counted=True,all_original_stored_gates_retained=True)
        self.native_record['mathematical_callbacks_unchanged']=False
        self.plan['native_backend']['mathematical_callbacks_unchanged']=False
        self.guard_record['all_parent_callbacks_and_final_gates_retained']=False
        self.guard_record['all_final_stored_gates_retained']=True
        self.plan['guarded_backend']=deepcopy(self.guard_record)
        self.plan_hash=digest(self.plan);self.safe_ready=True;self.bound()

    def bound(self,post_solver=False):
        super().bound(post_solver=post_solver)
        if self.safe_ready:
            if digest(self.safe_domains)!=self.safe_domains_hash:raise ValueError('safe action domain changed')
            if self.plan['safe_witness_envelope']['domain_hash']!=self.safe_domains_hash:raise ValueError('safe domain binding changed')
            for path,h in self.safe_sources.items():
                if sha(Path(path))!=h:raise ValueError('safe witness source changed')

    def values(self,u):
        data=super().values(u)
        if not self.safe_ready or data.get('safe_witness_adjusted'):return data
        chosen=witness.current(data['logits'],self.safe_domains,self.meta,self.active)
        out=dict(data);v=witness.vector(data['constraints'],data['logits'],self.witness,chosen,self.original_witness_count)
        out.update(constraints=v,minimum_constraint=float(v.min()),safe_witness_adjusted=True,safe_chosen=chosen)
        self.cache={self.key(u):out};return out

    def jacobian(self,u):
        base=super().jacobian(u);key=self.key(u)
        if not self.safe_ready or key in self.safe_J_keys:return base
        data=self.values(u);chosen=data['safe_chosen'];needed=set()
        for k,q,j in self.witness[:self.original_witness_count]:
            if chosen[k]!=q:needed.update([(k,chosen[k]),(k,j)])
        derivatives={};indices=sorted(needed)
        def calculate():
            self.counts['safe_witness_derivative_passes']+=1
            for start in range(0,len(indices),128):
                self.guard();part=indices[start:start+128]
                with torch.no_grad():J=legal_action_jacobian(data['theta'],torch.stack([self.inputs[k,j] for k,j in part])).numpy()
                for pair,v in zip(part,J):derivatives[pair]=v.copy()
                self.counts['analytic_jacobian_legal_actions']+=len(part)
                self.counts['safe_witness_analytic_actions']+=len(part)
        if indices:self.observer.call('safe_witness_derivatives',calculate,details=dict(actions=len(indices)))
        out=witness.jacobian(base,derivatives,self.witness,chosen,self.original_witness_count,self.radius)
        self.jac_cache={key:out};self.safe_J_keys={key};return out

    def describe(self):
        return dict(super().describe(),safe_witness_envelope=self.plan['safe_witness_envelope'])
