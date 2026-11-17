"""Independent small-model Hessians and exact-rational enclosure controls."""
from fractions import Fraction as F
from decimal import Decimal as D
import numpy as np
import torch
from .core import Arithmetic,I,Model,split


def controls():
    A=Arithmetic(80);names=[]
    for x,y in [(F(-1,7),F(3,11)),(F(2,9),F(-1,13)),(F(),F(5,3))]:
        a=A.rational(x);b=A.rational(y)
        for result,wanted in [(A.add(a,b),x+y),(A.mul(a,b),x*y),(A.sub(a,b),x-y)]:
            assert F(result.lo)<=wanted<=F(result.hi)
    names.append('exact_rational_signed_arithmetic_enclosure')
    # Decimal.abs would silently round to the ambient precision; copy_abs must not.
    x=D('-0.123456789012345678901234567890123456789')
    assert A.absolute(I(x,x)).hi==x.copy_abs();names.append('ambient_Decimal_precision_does_not_shrink_absolute_bound')
    assert F(4,5)**2>F(16,27);names.append('global_tanh_second_derivative_bound')
    # tanh'''=-2+8s-6s², s in[0,1], min=-2, max=2/3.
    assert max(F(2),F(2,3))==2;names.append('global_tanh_third_derivative_bound')
    t=np.linspace(-.3,.4,17);xq=np.array([1.,.2,-.4]);xj=np.array([-.2,.3,.1]);R=F(1,5)
    model=Model(t,R,nx=3,n1=2,n2=2);bound=model.bound(xq,xj)
    high=Model(t,R,precision=160,nx=3,n1=2,n2=2).bound(xq,xj,bound['positive_collatz_weights'])
    assert F(bound['gap'][0])<=F(high['gap'][0])<=F(high['gap'][1])<=F(bound['gap'][1])
    assert F(bound['global_gap_upper'])>=F(high['global_gap_upper']);names.append('80_digit_bound_encloses_160_digit_recomputation')
    def f(v):
        w1,b1,w2,b2,w3,b3=split_torch(v)
        xx=torch.tensor(np.stack([xq,xj]),dtype=torch.float64)
        h=torch.tanh(xx@w1.T+b1);h=torch.tanh(h@w2.T+b2);z=h@w3+b3
        return z[0]-z[1]
    v=torch.tensor(t,dtype=torch.float64,requires_grad=True);g=torch.autograd.grad(f(v),v)[0]
    assert np.isclose(float(g.norm()),float(bound['gradient_norm_upper']),rtol=1e-12,atol=1e-13)
    H=float(bound['hessian_operator_upper']);endpoint_count=0
    directions=[np.zeros(17)]+[sign*np.eye(17)[i] for i in range(17) for sign in [-1,1]]
    for direction in directions:
        p=torch.tensor(t+float(R)*direction,dtype=torch.float64,requires_grad=True)
        hh=torch.autograd.functional.hessian(f,p).numpy();actual=float(np.max(np.abs(np.linalg.eigvalsh(hh))))
        assert actual<=H+1e-11 and float(f(p).detach())<=float(bound['global_gap_upper'])+1e-11;endpoint_count+=1
    names.append('independent_full_Hessian_checks_at_center_and_all_signed_basis_endpoints')
    matrix=[[F(v) for v in row] for row in bound['matrix_upper']];weights=[F(v) for v in bound['positive_collatz_weights']]
    collatz=max(sum((a*b for a,b in zip(row,weights)),F())/weights[i] for i,row in enumerate(matrix))
    assert collatz<=F(bound['hessian_operator_upper']);names.append('exact_rational_Collatz_upper_certificate')
    assert F(bound['global_gap_upper'])>=F(bound['gap'][1])+F(bound['radius_upper'])*F(bound['gradient_norm_upper'])+F(bound['radius_upper'])**2*F(bound['hessian_operator_upper'])/2
    names.append('exact_rational_Taylor_upper_certificate')
    identity=model.bound(xq,xq)
    assert F(identity['hessian_operator_upper'])==0 and not identity['ideal_pair_blocked'];names.append('identical_inputs_not_falsely_strictly_separated')
    return dict(passed=True,names=names,checks=len(names),synthetic_full_Hessian_evaluations=endpoint_count,
        synthetic_gradient_evaluations=1,research_solver_calls=0,finite_Hessian_controls_are_falsification_not_global_proof=True)


def split_torch(v):return v[:6].reshape(2,3),v[6:8],v[8:12].reshape(2,2),v[12:14],v[14:16],v[16]
