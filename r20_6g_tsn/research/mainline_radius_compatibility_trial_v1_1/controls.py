"""Independent small analytic cases, before any real diagnostic constructor."""
from types import SimpleNamespace
from fractions import Fraction as F
import math,numpy as np
from unittest.mock import patch
from scipy.optimize import minimize
import scipy.optimize._slsqp_py as driver
from .common import *
from .domain import norm_rows,norm_J,exact_domain,Domain
from ..mainline_safe_witness_trial_v1.method import lift_values,lift_J
from ..mainline_behavior_repair_design_v1.gate_spec import displacement_safe
from ..mainline_zero_guard_adapter_v1.backend import kernel,check

def controls():
    names=[];g=2.0000000000000004e-8
    rng=np.random.default_rng(20261013);physical=rng.normal(size=2305)*.01
    for k in [2,4,8]:
        v=physical/k;assert (k*v).tobytes()==physical.tobytes();names.append(f'same_physical_initializer_{k}')
        x=np.array([.23,-.1]);a=norm_rows(x,k,g);j=norm_J(x,k)
        for col in range(2):
            d=np.zeros(2);d[col]=1e-6
            assert np.allclose((norm_rows(x+d,k,g)-norm_rows(x-d,k,g))/(2e-6),j[:,col],atol=1e-8)
        # Physical lower radius is unchanged even when upper radius grows.
        assert abs(norm_rows(np.array([.05/k,0.]),k)[1])<1e-17
        assert norm_rows(np.array([.01/k,0.]),k)[1]<0
        assert norm_rows(np.array([1.1,0.]),k)[0]<0
        names.extend([f'physical_lower_and_shadow_upper_{k}',f'norm_derivatives_{k}'])
        before=np.array([0.]);delta=np.array([1.]);after=np.array([1.5])
        q=exact_domain(before,after,delta,k)
        assert q['pass_diagnostic'] and not q['pass_original'] and not displacement_safe(before.tolist(),after.tolist(),delta.tolist())
        names.append(f'original_certificate_rejects_expanded_point_{k}')
        obj=Domain.__new__(Domain);obj.k=k;obj.original_start=np.array([.8,-.2]);obj.phase='distance'
        # The minimizer remains original Adam, not k times Adam.
        assert obj.distance(obj.original_start/k)==0 and obj.distance(obj.original_start)>0
        for col in range(2):
            d=np.zeros(2);d[col]=1e-6
            assert np.isclose((obj.distance(x+d)-obj.distance(x-d))/(2e-6),obj.gradient(x)[col],atol=1e-8)
        names.append(f'original_Adam_distance_and_gradient_{k}')
        c=np.r_[np.array([-.1,.2]),a];sigma=np.ones(4)
        assert np.array_equal(lift_values(c,999.,sigma)[-2:],c[-2:])
        assert not lift_J(np.r_[np.eye(2),j],sigma)[-2:,-1].any()
        names.append(f'norm_not_relaxed_by_auxiliary_{k}')
    obj=Domain.__new__(Domain);obj.o=SimpleNamespace(guard=lambda:None,counts=dict(restoration_objective_calls=999,distance_objective_calls=0))
    obj.objective_calls=999;obj.phase='restoration';assert obj.objective(np.array([0.,1.]))==1.
    obj.phase='distance'
    try:obj.objective(np.zeros(2))
    except TimeoutError as exc:assert str(exc)=='composite objective evaluation cap'
    else:raise AssertionError('shared objective cap')
    names.append('shared_scalar_cap_across_two_stages')
    # Independent analytic non-norm function is f(k*v); chain rule must multiply by k.
    for k in [2,4,8]:
        x=np.array([.2,-.1]);A=np.array([[1.,3.],[-4.,2.]])
        def f(v):return A@(k*v)+np.array([.4,-.2])
        for col in range(2):
            d=np.zeros(2);d[col]=1e-6
            assert np.allclose((f(x+d)-f(x-d))/(2e-6),(k*A)[:,col],atol=1e-8)
    names.append('all_non_norm_rows_preserved_by_coordinate_chain')
    native=kernel();check(native,full_files=True);trials=[]
    for target in [.3,3.]:
        k=2;seed=np.array([.2,.1]);sig=np.ones(3)
        def c(x):return np.r_[k*x[0]-target,norm_rows(x,k,g)]
        def j(x):return np.r_[np.array([[k,0.]]),norm_J(x,k)]
        def fun(z):return lift_values(c(z[:-1]),z[-1],sig)
        def jac(z):return lift_J(j(z[:-1]),sig)
        with patch.object(driver,'slsqp',native):
            raw=minimize(lambda z:z[-1],np.r_[seed,max(0.,-c(seed)[0])],jac=lambda z:np.array([0.,0.,1.]),
                bounds=[(-math.sqrt(1-g),math.sqrt(1-g))]*2+[(0.,None)],method='SLSQP',
                constraints=[dict(type='ineq',fun=fun,jac=jac)],options=dict(maxiter=200,ftol=1e-9))
        r=dict(target=target,status=int(raw.status),success=bool(raw.success),x=raw.x.tolist(),iterations=int(raw.nit))
        write_at(PREP,f'native_case_{target}.json',r);trials.append(r)
        assert raw.success and ((raw.x[-1]<1e-8) if target<2 else (raw.x[-1]>.9))
    names.append('native_augmented_feasible_and_infeasible_controls')
    # Feed every intermediate status, rather than assuming supervisor polling
    # coalesces the inactive-frame transition that stopped the first launch.
    from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
    from ..mainline_behavior_repair_append_log_v1.transport import StatusReader
    sink=MemorySink();rec=Recorder(sink);rec.attach(dict(n=0))
    rec.external_phase('preparation',rec.counts);rec.external_phase('solver',rec.counts)
    frame=rec.begin('solver');rec.end(frame);rec.external_phase('complete',rec.counts)
    reader=StatusReader(PREP/'unused-synthetic-status')
    for sequence,s in enumerate(sink.states,1):reader.accept(dict(state_sequence=sequence,state=s))
    assert reader.closed_solver and not reader.active and reader.last['phase']=='complete'
    bad=MemorySink();rec=Recorder(bad);rec.attach(dict(n=0));rec.external_phase('preparation',rec.counts);rec.begin('solver')
    reader=StatusReader(PREP/'unused-negative-status')
    try:
        for sequence,s in enumerate(bad.states,1):reader.accept(dict(state_sequence=sequence,state=s))
    except ValueError as exc:assert str(exc)=='pending solver cannot cancel the watchdog'
    else:raise AssertionError('inactive solver-frame counterexample must be rejected')
    names.extend(['every_solver_status_transition_accepted','inactive_solver_frame_rejected'])
    return dict(passed=True,checks=len(names),names=names,native_trials=trials,research_executed=False)

def main():
    if PREP.exists() or OUT.exists():raise FileExistsError('one prospective preflight')
    e=registration();write_at(PREP,'entry.json',e)
    try:
        result=controls();write_at(PREP,'checks.json',result);verify(e['bindings'],e['external'])
        write_at(PREP,'decision.json',dict(passed=True,status='RADIUS_DIAGNOSTIC_PREFLIGHT_PASSED',checks=result['checks']))
    except BaseException as exc:
        write_at(PREP,'failure.json',dict(error=repr(exc),research_executed=False));raise
    finally:seal(PREP,e)
    print(read(PREP/'decision.json'),flush=True)

if __name__=='__main__':main()
