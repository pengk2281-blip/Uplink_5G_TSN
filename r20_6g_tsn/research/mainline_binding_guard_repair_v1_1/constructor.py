"""Change only binding serialization; retain all native numerical callbacks."""
import hashlib
import marshal
import numpy as np
import torch
from ..mainline_constraint_representation_adapter_v1.constructor import RepresentationConstructor as Parent

ALGORITHM='full-binary-tree-sha256-v1.1/marshal2'


def token(value):
    if isinstance(value,torch.Tensor):
        a=value.detach().cpu().contiguous()
        return ('TorchTensor',type(value).__name__,str(a.dtype),tuple(a.shape),str(value.device),a.numpy().tobytes())
    if isinstance(value,np.ndarray):
        return ('NumpyArray',type(value).__name__,str(value.dtype),value.shape,value.tobytes())
    return ('PlainValue',value)


def tree_digest(value):
    # Version 2 deliberately has no reference-table/refcount-dependent encoding.
    return hashlib.sha256(b'full-binary-tree-sha256-v1\0'+marshal.dumps(value,2)).hexdigest()


def full_fields(c):
    return dict(cell=c.cell,batch={k:token(v) for k,v in c.b.items()},metadata=c.meta,theta=token(c.theta),
        delta=token(c.original_delta),old_logits=token(c.old),old_loss=c.old_loss,active=token(c.active),
        reg=token(c.reg),bad=token(c.bad),witness=c.witness,expected=c.expected,high=c.high,source=c.proxy_source_hash,
        scientific_settings=c.cfg,learning_settings=c.l.config,variant=c.l.variant,radius=c.radius,
        normalized_start=token(c.start),full_rows=c.m,full_states=c.total_states,
        derived=dict(x=token(c.x),present=token(c.present),mask=token(c.mask),inputs=token(c.inputs),
            e0=token(c.e0),p0=token(c.p0),legal=token(c.legal),entry_errors=c.entry_errors))


class BindingConstructor(Parent):
    def __init__(self,*a,**k):
        self.binding_checks=dict(binary=0,legacy=0)
        super().__init__(*a,**k)
        self.legacy_source_binding=self.observer.call('legacy_binding',Parent.basis_hash,self)
        self.binding_checks['legacy']+=1
        self.plan['binding'].update(binding_algorithm=ALGORITHM,legacy_source_basis=self.legacy_source_binding,
                                   derived_static_buffers_bound=True)
        from ..mainline_behavior_repair_trial_v1.transaction import digest
        self.plan_hash=digest(self.plan)

    def basis_hash(self):
        self.binding_checks['binary']+=1
        return self.observer.call('binary_binding',lambda:tree_digest(full_fields(self)))

    def legacy_check(self):
        self.binding_checks['legacy']+=1
        value=self.observer.call('legacy_binding',Parent.basis_hash,self)
        if value!=self.legacy_source_binding:raise ValueError('original full legacy binding changed')

    def bound(self,post_solver=False):
        self.observer.call('binding_guard',Parent.bound,self,post_solver=post_solver)
        if post_solver:self.legacy_check()

    def solve(self):
        self.legacy_check()
        result=super().solve()
        self.bound(post_solver=True)
        return result

    def describe(self):
        return dict(super().describe(),binding_algorithm=ALGORITHM,original_legacy_lifecycle_checks=True,
                    full_binding_checked_each_callback=True,derived_static_buffers_bound=True)
