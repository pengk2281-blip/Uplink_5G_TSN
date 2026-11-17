"""Shift only represented witness/risk inequalities into the solver interior."""
from fractions import Fraction as F
import math
import numpy as np
from ..mainline_signed_risk_adapter_v1.constructor import SignedConstructor
from ..mainline_behavior_repair_trial_v1.transaction import digest

ALGORITHM = 'fixed-interior-20-times-original-ftol/directed-subtraction-v1'

def allowance(ftol):
    # The frozen Fortran has tol=10*acc and a relaxed mode=0 exit at h3<tol.
    # Twice that largest feasibility allowance; no research-result tuning.
    if not math.isfinite(ftol) or ftol <= 0: raise ValueError('invalid original ftol')
    q=20*F(float(ftol)); v=float(q)
    if F(v)<q: v=math.nextafter(v,math.inf)
    if not math.isfinite(v): raise ValueError('guard overflow')
    return v

def inward(vector, indices, guard):
    a=np.asarray(vector)
    ids=np.asarray(indices)
    if a.dtype!=np.float64 or a.ndim!=1 or not np.isfinite(a).all(): raise ValueError('invalid vector')
    if ids.dtype!=np.int64 or ids.ndim!=1 or len(set(ids.tolist()))!=len(ids): raise ValueError('invalid guarded row IDs')
    if np.any(ids<0) or np.any(ids>=len(a)) or not math.isfinite(guard) or guard<=0: raise ValueError('invalid guard domain')
    out=a.copy()
    # A downward endpoint, rather than an unchecked rounded subtraction.
    out[ids]=np.nextafter(a[ids]-guard,-np.inf)
    if not np.isfinite(out).all():raise ValueError('nonfinite inward endpoint')
    out.setflags(write=False)
    return out

class InteriorConstructor(SignedConstructor):
    def __init__(self,*args,**kw):
        self.interior_cache=None
        super().__init__(*args,**kw)
        last=len(self.witness)+len(self.expected)+len(self.high)
        self.interior_ids=np.flatnonzero(self.ids<last).astype(np.int64)
        self.interior_ids.setflags(write=False)
        self.interior_guard=allowance(self.cfg['ftol'])
        self.plan['interior_guard']=dict(algorithm=ALGORITHM,
            original_ftol=self.cfg['ftol'],largest_native_feasibility_allowance=10*self.cfg['ftol'],
            guard=self.interior_guard,represented_ids=self.interior_ids.tolist(),
            original_full_ids=self.ids[self.interior_ids].tolist(),
            final_old_and_signed_and_stored_gates_unchanged=True,
            objective_and_norm_callbacks_unchanged=True,Jacobian_unchanged=True,
            conservative_subset_not_equivalent_feasible_set=True)
        self.plan_hash=digest(self.plan)

    def bound(self,post_solver=False):
        super().bound(post_solver=post_solver)
        if hasattr(self,'interior_ids'):
            r=self.plan['interior_guard']
            if self.interior_guard!=allowance(self.cfg['ftol']) or self.interior_ids.tolist()!=r['represented_ids']:
                raise ValueError('interior guard changed')
            if self.ids[self.interior_ids].tolist()!=r['original_full_ids']:
                raise ValueError('interior mapping changed')
        if self.interior_cache is not None:
            key,base,out,base_hash,out_hash=self.interior_cache
            if digest(base)!=base_hash or digest(out)!=out_hash:raise ValueError('interior cache changed')

    def represented_values(self,u,original_fun):
        base=super().represented_values(u,original_fun)
        key=self.key(u)
        if self.interior_cache is not None and self.interior_cache[0]==key and self.interior_cache[1] is base:
            self.bound();return self.interior_cache[2]
        out=inward(base,self.interior_ids,self.interior_guard)
        self.interior_cache=(key,base,out,digest(base),digest(out))
        self.bound();return out

    def describe(self):
        return dict(super().describe(),interior_guard=self.plan['interior_guard'])
