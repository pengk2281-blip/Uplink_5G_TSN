"""External coordinate conversion: the inherited physical oracle is immutable."""
from fractions import Fraction as F
from time import monotonic
import math
import numpy as np
from scipy.optimize import minimize
import scipy.optimize._slsqp_py as driver
from unittest.mock import patch
from .common import OUT,write_at,save_at
from ..mainline_safe_witness_trial_v1.method import scales,lift_values,lift_J,stage_record
from ..mainline_norm_reserve_trial_v1.constructor import roundoff_proof
from ..mainline_zero_guard_adapter_v1.backend import check


def norm_rows(v,k,guard=0.):
    s=float(np.dot(v,v))
    upper=1-s if not guard else np.nextafter(1-s-guard,-np.inf)
    return np.array([upper,k*k*s-.0025])


def norm_J(v,k):return np.array([-2*np.asarray(v),2*k*k*np.asarray(v)])


def exact_domain(before,after,delta,k):
    s=sum(((F(float(a))-F(float(b)))**2 for a,b in zip(after,before)),F())
    q=sum((F(float(d))**2 for d in delta),F())
    return dict(pass_original=bool(q/400<=s<=q),pass_diagnostic=bool(q/400<=s<=k*k*q),
        actual_squared=str(s),original_upper_squared=str(q),diagnostic_upper_squared=str(k*k*q),
        norm_ratio=float((s/q)**F(1,2)))


class Domain:
    def __init__(self,obj,k):
        if k not in (2,4,8):raise ValueError('registered power-of-two factor required')
        self.o=obj;self.k=k;self.phase='restoration';self.offset=0;self.sigma=None;self.c_cache={};self.points={}
        self.objective_calls=0;self.native_calls=0;self.used=False;self.accepted=0
        # This proves the enlarged upper row's storage reserve separately.
        self.roundoff=roundoff_proof(obj.theta.numpy(),k*obj.norm_delta,k*obj.radius,obj.cfg['ftol'])
        self.original_radius=obj.radius;self.original_start=obj.start.copy();self.source_basis=obj.source_binding
        assert obj.ids[-2:].tolist()==[obj.m-2,obj.m-1]

    def physical_u(self,v):return self.k*np.asarray(v,dtype=np.float64)

    def full(self,v):
        u=self.physical_u(v);f=self.o.values(u)['constraints'].copy();s=self.o.signed_values(u)['vector'].copy()
        f[-2:]=s[-2:]=norm_rows(v,self.k)
        return f,s

    def c(self,v):
        v=np.asarray(v,dtype=np.float64);key=v.tobytes()
        # Inherited risk, target, policy and inward subtraction remain bitwise unchanged.
        u=self.physical_u(v);c=self.o.c(u).copy();c[-2:]=norm_rows(v,self.k,self.o.interior_guard)
        if key in self.c_cache:assert np.array_equal(c,self.c_cache[key])
        self.c_cache={key:c}
        if key not in self.points:
            index=len(self.points)+1;self.points[key]=index
            save_at(OUT,f'diagnostic_arrays/{self.o.cell}/point{index:03d}.npz',dict(v=v,u=u,represented=c))
        return c

    def J(self,v):
        out=self.k*self.o.J(self.physical_u(v));out[-2:]=norm_J(v,self.k)
        return out

    def distance(self,v):
        d=self.physical_u(v)-self.original_start
        return .5*float(np.dot(d,d))

    def objective(self,z):
        self.o.guard()
        if self.objective_calls>=1000:raise TimeoutError('composite objective evaluation cap')
        self.objective_calls+=1
        field='restoration_objective_calls' if self.phase=='restoration' else 'distance_objective_calls'
        self.o.counts[field]+=1
        return float(z[-1]) if self.phase=='restoration' else self.distance(z)

    def gradient(self,z):
        if self.phase=='restoration':
            d=np.zeros(len(z));d[-1]=1.;return d
        return self.k*(self.physical_u(z)-self.original_start)

    def native(self,*a,**kw):
        self.o.guard();self.native_calls+=1
        r=self.o.observer.call('slsqp_backend',self.o.native,*a,
            details=dict(restoration_stage=self.phase,major_iteration_before=int(a[10])+self.offset,mode_before=int(a[11])),
            after=lambda:dict(restoration_stage=self.phase,major_iteration_after=int(a[10])+self.offset,mode_after=int(a[11])),**kw)
        if int(a[11]) in (-1,0):
            v=np.asarray(a[2][:len(self.original_start)]).copy();key=v.tobytes()
            if key not in self.c_cache:raise ValueError('native accepted position lacks paired existing values')
            self.accepted+=1;self.o.counts['accepted_position_records']+=1
            save_at(OUT,f'accepted_arrays/{self.o.cell}/position{self.accepted:03d}.npz',dict(v=v,c=self.c_cache[key]))
            write_at(OUT,f'accepted_positions/{self.o.cell}/position{self.accepted:03d}.json',dict(mode=int(a[11]),
                stage=self.phase,iteration=int(a[10])+self.offset,event_sequence=self.o.observer.sequence,
                point_index=self.points[key],new_evaluations=0))
        return r

    def stage(self,phase,start,remaining):
        self.phase=phase;self.o.counts['restoration_solver_calls' if phase=='restoration' else 'distance_solver_calls']+=1
        rho=math.sqrt(1-self.o.interior_guard)
        bounds=[(-rho,rho)]*len(self.original_start)+ ([(0.,None)] if phase=='restoration' else [])
        if phase=='restoration':
            fun=lambda z:lift_values(self.c(z[:-1]),z[-1],self.sigma)
            jac=lambda z:lift_J(self.J(z[:-1]),self.sigma)
        else:fun=self.c;jac=self.J
        with patch.object(driver,'slsqp',self.native):
            return minimize(self.objective,start,jac=self.gradient,method='SLSQP',bounds=bounds,
                constraints=[dict(type='ineq',fun=fun,jac=jac)],options=dict(maxiter=remaining,ftol=self.o.cfg['ftol'],disp=False))

    def eligible(self,raw,v):
        f,s=self.full(v);t=self.o.values(self.physical_u(v))['theta'].numpy()
        norm=exact_domain(self.o.theta.numpy(),t,self.o.norm_delta,self.k)
        return bool(raw.success and np.isfinite(f).all() and np.isfinite(s).all() and np.all(f>=0) and np.all(s>=0) and norm['pass_diagnostic'])

    def solve(self,seed):
        if self.used:raise AssertionError('one two-stage call, no retry')
        self.used=True;self.o.solve_attempted=True;self.o.started=monotonic();self.o.counts['solver_calls']+=1
        self.o.bound();self.o.legacy_check();check(self.o.native,full_files=True)
        # Publish an active, immutable solver clock before publishing a solver frame.
        self.o.observer.external_phase('solver',self.o.counts)
        frame=self.o.observer.begin('solver')
        try:
            initial=self.c(seed);jj=self.J(seed);self.sigma=scales(initial,jj,self.o.interior_guard)
            save_at(OUT,f'basis/{self.o.cell}.npz',dict(seed=seed,c=initial,J=jj,sigma=self.sigma))
            slack=max(0.,float(np.max(-initial[:-2]/self.sigma[:-2])))
            raw=self.stage('restoration',np.r_[seed,slack],200);v=raw.x[:-1].copy()
            records=[dict(stage='restoration',**stage_record(raw),slack=float(raw.x[-1]))]
            allowed=self.eligible(raw,v);records[-1]['diagnostic_eligible']=allowed;chosen=None
            if allowed:
                chosen=v.copy();remaining=200-int(raw.nit)
                if remaining>0:
                    self.offset=int(raw.nit);second=self.stage('distance',v,remaining)
                    ok=self.eligible(second,second.x)
                    records.append(dict(stage='distance',**stage_record(second),diagnostic_eligible=ok))
                    if ok:chosen=second.x.copy()
            final=v if chosen is None else chosen
            iterations=sum(r['iterations'] for r in records);assert iterations<=200
            self.c(final);self.o.bound(post_solver=True);check(self.o.native,full_files=True)
            assert self.o.radius==self.original_radius and np.array_equal(self.o.start,self.original_start)
            assert self.o.source_binding==self.source_basis
            return final,dict(stages=records,iterations=iterations,diagnostic_eligible=chosen is not None,
                objective_calls=self.objective_calls,native_calls=self.native_calls,accepted_records=self.accepted,
                original_radius_unchanged=True,original_Adam_unchanged=True)
        finally:self.o.observer.end(frame)
