"""Keep the exact final radius; reserve space in the solver's upper norm row."""
import math
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from .common import sha
from ..mainline_joint_correction_adapter_v1.constructor import JointConstructor
from ..mainline_behavior_repair_trial_v1.transaction import digest


def roundoff_proof(theta, delta, radius, ftol):
    """Conservative binary64 bound, conditional on ||u|| < 2.

    Full ulps bound each product and addition. Their sum bounds the error
    vector's Euclidean norm. gamma_(2n) bounds dot product rounding. No
    observed overshoot is used to choose the reserve.
    """
    t=np.asarray(theta);d=np.asarray(delta)
    if t.dtype!=np.float64 or d.dtype!=np.float64 or t.shape!=d.shape or t.ndim!=1:
        raise ValueError('invalid norm proof input')
    if not np.isfinite(t).all() or not np.isfinite(d).all() or not math.isfinite(radius) or radius<=0:
        raise ValueError('nonfinite norm proof input')
    r=F(radius);q=sum((F(float(v))**2 for v in d),F(0))
    magnitude=4*radius
    if not math.isfinite(magnitude):raise ValueError('norm proof magnitude overflow')
    product=F(math.ulp(magnitude))
    errors=[]
    for x in t:
        endpoint=math.nextafter(abs(float(x))+magnitude,math.inf)
        if not math.isfinite(endpoint):raise ValueError('norm proof addition overflow')
        errors.append(product+F(math.ulp(endpoint)))
    error=sum(errors,F(0));n=len(t);eps=F(1,2**52)
    gamma=2*n*eps/(1-2*n*eps);dot_error=2*gamma
    # For ||u||<2: ||R u+e||² <= R² ||u||² +4R E+E².
    radius_excess=max(F(0),1-q/r**2)
    cost=dot_error+radius_excess+4*error/r+(error/r)**2
    native=10*F(float(ftol))
    if cost>=native:raise ValueError('20*ftol norm reserve insufficient for these stored inputs')
    return dict(algorithm='exact-input-binary64-product-add-dot-bound-v1',
        theta_hash=digest(t),delta_hash=digest(d),parameters=n,radius=radius,
        exact_delta_squared=str(q),storage_error_l1_upper=str(error),
        dot_error_upper=str(dot_error),radius_squared_excess=str(radius_excess),
        normalized_roundoff_cost=str(cost),native_residual_upper=str(native),
        normalized_roundoff_cost_float=float(cost),proof_slack=str(native-cost),
        conditional_domain='exact sum(u_i squared)<4; certified solver point must satisfy original upper proxy',
        solver_residual_condition='total negative guarded residual < 10*ftol',
        final_exact_norm_gate_unchanged=True,observed_overshoot_used_for_margin=False)


class NormReserveConstructor(JointConstructor):
    def __init__(self,*a,**k):
        self.norm_ready=False
        self.norm_functions=(roundoff_proof,NormReserveConstructor.bound,NormReserveConstructor.__init__)
        self.norm_source_hash=sha(Path(__file__))
        self.norm_delta=a[4].detach().numpy().copy();self.norm_delta.setflags(write=False)
        super().__init__(*a,**k)
        proof=roundoff_proof(self.theta.numpy(),self.norm_delta,self.radius,self.cfg['ftol'])
        indices=np.flatnonzero(self.ids==self.m-2)
        if len(indices)!=1 or int(indices[0]) in self.interior_ids:raise ValueError('upper norm row mapping')
        self.interior_ids=np.sort(np.append(self.interior_ids,indices)).astype(np.int64)
        self.interior_ids.setflags(write=False)
        p=self.plan['interior_guard'];p['represented_ids']=self.interior_ids.tolist()
        p['original_full_ids']=self.ids[self.interior_ids].tolist()
        p['raw_objective_and_norm_callbacks_unchanged']=True
        p['represented_upper_norm_shifted']=True
        proof.update(full_row=self.m-2,represented_row=int(indices[0]),guard=self.interior_guard,
                     raw_norm_and_J_unchanged=True,all_lower_norm_and_loss_rows_unchanged=True)
        self.plan['norm_reserve']=proof;self.norm_binding=digest(proof)
        self.plan_hash=digest(self.plan);self.norm_ready=True;self.bound()

    def bound(self,post_solver=False):
        if self.norm_functions!=(roundoff_proof,NormReserveConstructor.bound,NormReserveConstructor.__init__):
            raise ValueError('norm reserve function changed')
        if self.norm_ready:
            p=self.plan['norm_reserve']
            if digest(p)!=self.norm_binding or digest(self.norm_delta)!=p['delta_hash']:
                raise ValueError('norm proof record/input changed')
            if p['full_row']!=self.m-2 or int(self.ids[p['represented_row']])!=self.m-2:
                raise ValueError('norm proof mapping changed')
            if p['guard']!=self.interior_guard or p['represented_row'] not in self.interior_ids:
                raise ValueError('norm reserve removed')
        return super().bound(post_solver=post_solver)

    def solve(self):
        if sha(Path(__file__))!=self.norm_source_hash:raise ValueError('norm reserve source changed')
        try:return super().solve()
        finally:
            if sha(Path(__file__))!=self.norm_source_hash:raise ValueError('norm reserve source changed')

    def describe(self):
        return dict(super().describe(),norm_reserve=self.plan['norm_reserve'])
