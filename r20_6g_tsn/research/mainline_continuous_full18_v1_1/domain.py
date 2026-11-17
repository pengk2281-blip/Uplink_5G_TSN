"""Restore current safety then maximize the fixed minimum target gap."""
import math
from fractions import Fraction as F
from time import monotonic
from unittest.mock import patch
import numpy as np
from scipy.optimize import minimize
import scipy.optimize._slsqp_py as driver
from .common import save_at,write_at
from ..mainline_continuous_correction_trial_v1.domain import ProgressDomain
from ..mainline_radius_compatibility_trial_v1_1 import domain as previous
from ..mainline_radius_compatibility_trial_v1_1.domain import exact_domain
from ..mainline_safe_witness_trial_v1.method import interior_start,scales,lift_values,lift_J,stage_record
from ..mainline_zero_guard_adapter_v1.backend import check

def progress_values(c,zeta,sigma,rows,scale):
    out=np.asarray(c).copy();out[:-2]/=sigma[:-2]
    out[rows]-=scale*zeta/sigma[rows]
    return out

def progress_J(J,sigma,rows,scale):
    out=np.zeros((len(sigma),J.shape[1]+1));out[:,:-1]=J
    out[:-2,:-1]/=sigma[:-2,None];out[rows,-1]=-scale/sigma[rows]
    return out

class EarlyDomain(ProgressDomain):
    def __init__(self,obj,out,remaining):
        self.o=obj;self.k=1;self.out=out;self.remaining=remaining;self.phase='restoration';self.offset=0;self.sigma=None
        self.c_cache={};self.points={};self.objective_calls=0;self.native_calls=0;self.used=False;self.accepted=0
        self.original_radius=obj.radius;self.original_start=obj.start.copy();self.source_basis=obj.source_binding
        self.rows=np.array([int(np.flatnonzero(obj.ids==j)[0]) for j in obj.target_record['target_rows']],dtype=np.int64)
        self.gap_scale=max(abs(float(obj.current_gap)),obj.terminal_margin)
        self.zeta_upper=max(0.,float(F(obj.terminal_margin)-obj.current_gap)/self.gap_scale)

    def objective(self,z):
        self.o.guard()
        total=self.o.counts['restoration_objective_calls']+self.o.counts['continuous_target_objective_calls']
        if total>=1000:raise TimeoutError('shared continuous scalar evaluation cap')
        self.objective_calls+=1
        key='restoration_objective_calls' if self.phase=='restoration' else 'continuous_target_objective_calls'
        self.o.counts[key]+=1
        return float(z[-1]) if self.phase=='restoration' else -float(z[-1])

    def gradient(self,z):
        out=np.zeros(len(z));out[-1]=1. if self.phase=='restoration' else -1.
        return out

    def stage(self,phase,start,remaining):
        self.phase=phase
        self.o.counts['restoration_solver_calls' if phase=='restoration' else 'continuous_target_solver_calls']+=1
        rho=math.sqrt(1-self.o.interior_guard);bounds=[(-rho,rho)]*len(self.original_start)
        if phase=='restoration':
            bounds+=[(0.,None)];fun=lambda z:lift_values(self.c(z[:-1]),z[-1],self.sigma)
            jac=lambda z:lift_J(self.J(z[:-1]),self.sigma)
        else:
            bounds+=[(0.,self.zeta_upper)]
            fun=lambda z:progress_values(self.c(z[:-1]),z[-1],self.sigma,self.rows,self.gap_scale)
            jac=lambda z:progress_J(self.J(z[:-1]),self.sigma,self.rows,self.gap_scale)
        with patch.object(driver,'slsqp',self.native):
            return minimize(self.objective,start,jac=self.gradient,method='SLSQP',bounds=bounds,
                constraints=[dict(type='ineq',fun=fun,jac=jac)],options=dict(maxiter=remaining,ftol=self.o.cfg['ftol'],disp=False))

    def eligible(self,raw,u):
        full,signed=self.full(u);theta=self.o.values(u)['theta'].numpy()
        norm=exact_domain(self.o.theta.numpy(),theta,self.o.norm_delta,1)
        return bool(np.isfinite(full).all() and np.isfinite(signed).all() and np.all(full>=0) and np.all(signed>=0) and norm['pass_original'])

    def solve(self):
        if self.used:raise AssertionError('no repeated current-origin solve')
        self.used=True;self.o.solve_attempted=True;self.o.started=monotonic()
        self.o.counts['solver_calls']+=1;self.o.counts['continuous_solver_steps']+=1
        self.o.bound();self.o.legacy_check();check(self.o.native,full_files=True)
        # One outer chain solver clock stays active, including inter-step checks.
        frame=self.o.observer.begin('continuous_step');records=[];chosen=None;failed=None
        try:
            with patch.object(previous,'OUT',self.out):
                seed=interior_start(self.original_start,self.o.interior_guard)
                c=self.c(seed);j=self.J(seed);self.sigma=scales(c,j,self.o.interior_guard)
                save_at(self.out,'basis.npz',dict(seed=seed,c=c,sigma=self.sigma,target_J=j[self.rows],target_rows=self.rows))
                slack=max(0.,float(np.max(-c[:-2]/self.sigma[:-2])))
                raw=self.stage('restoration',np.r_[seed,slack],self.remaining);u=raw.x[:-1].copy()
                ok=self.eligible(raw,u);records.append(dict(stage='restoration',**stage_record(raw),slack=float(raw.x[-1]),full_gate_pass=ok))
                if ok:
                    chosen=u.copy();remaining=self.remaining-int(raw.nit)
                    target=self.o.selected_target;z=self.o.values(u)['logits'];i=target['active_index'];q=target['q']
                    reached=all(F(float(z[i,q]))-F(float(z[i,j]))>=F(self.o.terminal_margin) for j in target['bad'])
                    if reached:self.o.counts['early_terminal_returns']+=1
                    if remaining>0 and not reached:
                        self.offset=int(raw.nit);second=self.stage('target_progress',np.r_[u,0.],remaining)
                        final=second.x[:-1].copy();second_ok=self.eligible(second,final)
                        records.append(dict(stage='target_progress',**stage_record(second),zeta=float(second.x[-1]),full_gate_pass=second_ok))
                        if second_ok:chosen=final
                final=u if chosen is None else chosen
                self.c(final);full,signed=self.full(final)
                save_at(self.out,'final.npz',dict(u=final,full=full,signed=signed,sigma=self.sigma))
                self.o.bound(post_solver=True);check(self.o.native,full_files=True)
                nit=sum(x['iterations'] for x in records);assert nit<=self.remaining
                self.o.counts['continuous_iterations']+=nit
                result=dict(stages=records,iterations=nit,structural_gate_pass=chosen is not None,
                    objective_calls=self.objective_calls,native_calls=self.native_calls,accepted_records=self.accepted,
                    current_origin_token=self.o.origin.token,original_radius_unchanged=True,original_Adam_unchanged=True,
                    terminal_after_restoration=bool(chosen is not None and reached),early_terminal_margin_unchanged=True)
                write_at(self.out,'solver.json',result)
                return final,result
        except BaseException as exc:failed=type(exc).__name__;raise
        finally:self.o.observer.end(frame,failed)
