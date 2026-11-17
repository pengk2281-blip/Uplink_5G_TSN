"""Synthetic epigraph/J/native/shared-budget controls before research entry."""
from types import SimpleNamespace
from unittest.mock import patch
from time import monotonic
import numpy as np
from scipy.optimize import minimize
import scipy.optimize._slsqp_py as driver
from .common import *
from .method import *
from .counters import initial_counts
from ..mainline_zero_guard_adapter_v1.backend import kernel,check


def main():
    begin=monotonic();e=freeze_preflight();names=[]
    try:
        guard=2.0000000000000004e-8
        def values(u,target=.2):return np.array([u[0]-target,.8-u[0],1-np.dot(u,u)-guard,np.dot(u,u)-.0025])
        def J(u):return np.array([[1.,0.],[-1.,0.],-2*u,2*u])
        start=np.array([-1.,0.]);seed=interior_start(start,guard);c=values(seed);sigma=scales(c,J(seed),guard)
        assert not sigma.flags.writeable and np.isfinite(sigma).all();names.append('fixed_positive_scales_readonly')
        z=np.array([.4,.1,.3]);actual=lift_J(J(z[:-1]),sigma)
        for k in range(3):
            d=np.zeros(3);d[k]=1e-6
            fd=(lift_values(values((z+d)[:-1]),(z+d)[-1],sigma)-lift_values(values((z-d)[:-1]),(z-d)[-1],sigma))/(2e-6)
            assert np.allclose(fd,actual[:,k],rtol=1e-7,atol=1e-9)
            names.append(f'augmented_derivative_column_{k}')
        for s in [0.,1.,1000.]:
            assert np.array_equal(lift_values(c,s,sigma)[-2:],c[-2:]);names.append(f'norm_unrelaxed_slack_{s}')
        assert np.array_equal(lift_J(J(seed),sigma)[-2:,-1],np.zeros(2));names.append('norm_auxiliary_derivative_zero')
        assert .0025<np.dot(seed,seed)<1-guard;names.append('new_interior_seed_not_final_projection')
        raw=SimpleNamespace(success=True)
        for kwargs in [dict(slack=.1,old_full=np.ones(4),signed_full=np.ones(4),upper_guarded=1.),
                       dict(slack=0.,old_full=np.array([-1.,1.]),signed_full=np.ones(4),upper_guarded=1.),
                       dict(slack=0.,old_full=np.ones(4),signed_full=np.array([-1.,1.]),upper_guarded=1.),
                       dict(slack=0.,old_full=np.ones(4),signed_full=np.ones(4),upper_guarded=-1.)]:
            assert not restoration_permission(raw,ftol=1e-9,**kwargs);names.append('reject_'+str(len(names)))
        assert restoration_permission(raw,0.,1e-9,np.ones(4),np.ones(4),1.);names.append('permission_requires_original_gates')
        from .constructor import RestorationConstructor
        obj=RestorationConstructor.__new__(RestorationConstructor);obj.counts=initial_counts();obj.recovery_stage='restoration'
        obj.counts['restoration_objective_calls']=999
        assert obj.objective(np.array([.1,0.]))==0. and obj.counts['restoration_objective_calls']==1000
        obj.recovery_stage='distance';obj.cell='synthetic';obj.start=np.zeros(1)
        with patch('r20_6g_tsn.research.mainline_feasibility_restoration_trial_v1_1.constructor.write_at',lambda *a:None):
            try:obj.objective(np.ones(1))
            except TimeoutError as exc:assert str(exc)=='composite objective evaluation cap'
            else:raise AssertionError('shared objective cap not enforced')
        names.append('both_stage_objectives_share_1000_cap')
        # The same native adapter handles one auxiliary variable without changing ABI.
        native=kernel();check(native,full_files=True);before=native.calls;trials=[]
        for target,negative_seed in [(.2,False),(2.,False),(.2,True)]:
            seed=interior_start(np.array([-1. if negative_seed else 1.,0.]),guard)
            cc=values(seed,target);sig=scales(cc,J(seed),guard);s0=max(0.,float(np.max(-cc[:-2]/sig[:-2])))
            def fun(z):return lift_values(values(z[:-1],target),z[-1],sig)
            def jac(z):return lift_J(J(z[:-1]),sig)
            with patch.object(driver,'slsqp',native):
                result=minimize(lambda z:float(z[-1]),np.r_[seed,s0],jac=lambda z:np.array([0.,0.,1.]),method='SLSQP',
                    bounds=[(-1.,1.),(-1.,1.),(0.,None)],constraints=[dict(type='ineq',fun=fun,jac=jac)],
                    options=dict(maxiter=100,ftol=1e-9,disp=False))
            trials.append(dict(target=target,negative_seed=negative_seed,**stage_record(result),slack=float(result.x[-1]),u=result.x[:-1].tolist()))
            write_at(PREP,f'native_case_{len(trials)}.json',trials[-1])
            assert result.success and float(np.dot(result.x[:-1],result.x[:-1]))<=1+1e-8
            if target==.2 and not negative_seed:assert result.x[-1]<=1e-9 and result.x[0]>=.2-1e-8
            else:assert result.x[-1]>0. and not restoration_permission(result,float(result.x[-1]),1e-9,values(result.x[:-1],target),values(result.x[:-1],target),values(result.x[:-1],target)[-2])
            names.append('native_epigraph_'+('feasible' if target==.2 and not negative_seed else 'local_positive_slack_not_certificate' if negative_seed else 'positive_slack_not_certificate'))
        assert native.calls>before;names.append('36_pointer_native_augmented_calls')
        write_at(PREP,'checks.json',dict(passed=True,checks=len(names),names=names,native_synthetic_trials=trials,
            new_research_solver_calls=0,original_policy_and_J_inherited=True,seconds=monotonic()-begin))
        verify(e['bindings'],e['external'])
        write_at(PREP,'decision.json',dict(status='RESTORATION_PREFLIGHT_PASSED',checks=len(names),research_executed=False))
    except BaseException as exc:
        write_at(PREP,'failure.json',dict(error=repr(exc),research_executed=False));raise
    finally:seal(PREP,e)
    m=read(PREP/'delivery_manifest.json');verify(m['bindings'],m['external']);print(read(PREP/'decision.json'),flush=True)


if __name__=='__main__':main()
