"""One local norm minimization from a previously certified shadow witness."""
import math
from time import monotonic
from unittest.mock import patch
import numpy as np
from scipy.optimize import minimize
import scipy.optimize._slsqp_py as driver
from .common import OUT,save_at
from ..mainline_radius_compatibility_trial_v1_1 import domain as previous
from ..mainline_radius_compatibility_trial_v1_1.domain import exact_domain,norm_rows
from ..mainline_safe_witness_trial_v1.method import stage_record
from ..mainline_zero_guard_adapter_v1.backend import check


class Domain(previous.Domain):
    def objective(self,v):
        self.o.guard()
        if self.objective_calls>=1000:raise TimeoutError('minimum norm objective evaluation cap')
        self.objective_calls+=1;self.o.counts['minimum_norm_objective_calls']+=1
        return .5*float(np.dot(v,v))

    def gradient(self,v):return np.asarray(v,dtype=np.float64).copy()

    def solve(self,seed):
        if self.used:raise AssertionError('one local minimum-norm call, no retry')
        self.used=True;self.phase='minimum_norm';self.o.solve_attempted=True
        self.o.started=monotonic();self.o.counts['solver_calls']+=1;self.o.counts['minimum_norm_solver_calls']+=1
        self.o.bound();self.o.legacy_check();check(self.o.native,full_files=True)
        self.o.observer.external_phase('solver',self.o.counts);frame=self.o.observer.begin('solver')
        try:
            # Redirect only this shadow diagnostic's output. The inherited c/J,
            # source bindings, physical oracle and original norm certificate remain.
            with patch.object(previous,'OUT',OUT):
                c=self.c(seed);j=self.J(seed);full,signed=self.full(seed)
                assert np.all(full>=0) and np.all(signed>=0)
                assert exact_domain(self.o.theta.numpy(),self.o.values(self.physical_u(seed))['theta'].numpy(),self.o.norm_delta,self.k)['pass_diagnostic']
                save_at(OUT,f'basis/{self.o.cell}.npz',dict(seed=seed,c=c,J=j,full=full,signed=signed))
                rho=math.sqrt(1-self.o.interior_guard)
                with patch.object(driver,'slsqp',self.native):
                    raw=minimize(self.objective,seed,jac=self.gradient,method='SLSQP',bounds=[(-rho,rho)]*len(seed),
                        constraints=[dict(type='ineq',fun=self.c,jac=self.J)],
                        options=dict(maxiter=200,ftol=self.o.cfg['ftol'],disp=False))
                final=np.asarray(raw.x,dtype=np.float64).copy();self.c(final)
                self.o.bound(post_solver=True);check(self.o.native,full_files=True)
                assert self.o.radius==self.original_radius and np.array_equal(self.o.start,self.original_start)
                assert self.o.source_binding==self.source_basis
                assert int(raw.nit)<=200
                return final,dict(stages=[dict(stage='minimum_norm',**stage_record(raw))],iterations=int(raw.nit),
                    raw_success=bool(raw.success),raw_status=int(raw.status),objective_calls=self.objective_calls,
                    native_calls=self.native_calls,accepted_records=self.accepted,normalized_initial_objective=.5*float(np.dot(seed,seed)),
                    normalized_final_objective=.5*float(np.dot(final,final)),original_radius_unchanged=True,
                    original_Adam_unchanged=True,global_minimum_certified=False)
        finally:self.o.observer.end(frame)
