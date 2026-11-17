"""Analytic norm-minimum controls plus the sealed coordinate/state tests."""
from types import SimpleNamespace
from unittest.mock import patch
import math,numpy as np
from scipy.optimize import minimize
import scipy.optimize._slsqp_py as driver
from .common import *
from .domain import Domain
from ..mainline_radius_compatibility_trial_v1_1 import controls as inherited
from ..mainline_radius_compatibility_trial_v1_1.domain import norm_rows,norm_J
from ..mainline_zero_guard_adapter_v1.backend import kernel,check

def controls():
    with patch.object(inherited,'PREP',PREP):result=inherited.controls()
    names=result['names'];obj=Domain.__new__(Domain);obj.o=SimpleNamespace(guard=lambda:None,counts=dict(minimum_norm_objective_calls=0));obj.objective_calls=0
    x=np.array([.2,-.3])
    for col in range(2):
        d=np.zeros(2);d[col]=1e-6
        assert np.isclose((obj.objective(x+d)-obj.objective(x-d))/(2e-6),obj.gradient(x)[col],atol=1e-9)
    assert obj.objective(np.zeros(2))==0 and obj.objective(x)>0
    names.append('norm_objective_all_columns_and_zero_center')
    obj.objective_calls=999;obj.o.counts['minimum_norm_objective_calls']=999;obj.objective(x)
    try:obj.objective(x)
    except TimeoutError as exc:assert str(exc)=='minimum norm objective evaluation cap'
    else:raise AssertionError('minimum-norm scalar cap')
    names.append('single_stage_shared_scalar_cap')
    native=kernel();check(native,full_files=True);g=2.0000000000000004e-8;trials=[]
    for physical_target in [.3,.6]:
        k=2;vtarget=physical_target/k
        def c(v):return np.r_[k*v[0]-physical_target,norm_rows(v,k,g)]
        def j(v):return np.r_[np.array([[k,0.]]),norm_J(v,k)]
        with patch.object(driver,'slsqp',native):
            raw=minimize(lambda v:.5*float(np.dot(v,v)),np.array([.8,.2]),jac=lambda v:v,
                method='SLSQP',bounds=[(-math.sqrt(1-g),math.sqrt(1-g))]*2,
                constraints=[dict(type='ineq',fun=c,jac=j)],options=dict(maxiter=200,ftol=1e-9))
        r=dict(target=physical_target,x=raw.x.tolist(),success=bool(raw.success),status=int(raw.status),iterations=int(raw.nit))
        write_at(PREP,f'minimum_norm_case_{physical_target}.json',r);trials.append(r)
        assert raw.success and np.allclose(raw.x,[vtarget,0.],atol=1e-7,rtol=0)
        assert .5*float(np.dot(raw.x,raw.x))<.5*float(np.dot([.8,.2],[.8,.2]))
    names.append('native_minimum_norm_differs_from_Adam_distance')
    result.update(checks=len(names),minimum_norm_native_trials=trials)
    return result

def main():
    if PREP.exists() or OUT.exists():raise FileExistsError('one prospective minimum-norm preflight')
    e=registration();write_at(PREP,'entry.json',e)
    try:
        result=controls();write_at(PREP,'checks.json',result);verify(e['bindings'],e['external'])
        write_at(PREP,'decision.json',dict(passed=True,status='MINIMUM_DISPLACEMENT_PREFLIGHT_PASSED',checks=result['checks']))
    except BaseException as exc:
        write_at(PREP,'failure.json',dict(error=repr(exc),research_executed=False));raise
    finally:seal(PREP,e)
    print(read(PREP/'decision.json'),flush=True)

if __name__=='__main__':main()
