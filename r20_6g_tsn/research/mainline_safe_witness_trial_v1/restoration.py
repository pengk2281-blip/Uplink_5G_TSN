"""Two prospective stages, shared resources, inherited full and stored gates."""
from copy import copy
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import numpy as np
from scipy.optimize import minimize,OptimizeResult
import scipy.optimize._slsqp_py as driver
from ..mainline_norm_reserve_trial_v1.constructor import NormReserveConstructor
from ..mainline_full_coverage_trial_v1 import constructor as parent_constructor
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_zero_guard_adapter_v1.backend import check
from .common import write_at,save_at,RUN,settings,configuration
from .method import interior_start,scales,lift_values,lift_J,stage_record,restoration_permission


class RestorationBaseConstructor(NormReserveConstructor):
    def __init__(self,*a,**k):
        self.restoration_ready=False
        configuration()
        with patch.object(parent_constructor,'configuration',configuration),patch.object(parent_constructor,'settings',settings):
            super().__init__(*a,**k)
        if self.cfg!=settings():raise ValueError('registered restoration budget not forwarded')
        self.recovery=None;self.recovery_sigma=None;self.recovery_stage='initialization';self.recovery_offset=0
        self.restoration_functions=(interior_start,scales,lift_values,lift_J,restoration_permission)
        self.restoration_sources={str(p.resolve()):digest(p.read_bytes()) for p in [Path(__file__),Path(__file__).with_name('method.py')]}
        self.plan['feasibility_restoration']=dict(stages=['epigraph_slack','original_Adam_distance'],
            original_parameters=2305,restoration_parameters=2306,shared_iterations=200,shared_policy_points=1000,shared_J=1000,
            sigma='max(initial row J Euclidean norm, abs(initial value), original guard)',
            norm_slack=False,post_candidate_projection=False,initialization='sqrt(1-2*guard)*normalized Adam direction',
            accepted_position_definition='native post-linesearch mode=-1 or convergence mode=0',
            stage1_safe_candidate_retained_if_stage2_not_safe=True)
        self.plan_hash=digest(self.plan);self.restoration_ready=True;self.bound()

    def bound(self,post_solver=False):
        super().bound(post_solver=post_solver)
        if self.restoration_ready:
            if self.restoration_functions!=(interior_start,scales,lift_values,lift_J,restoration_permission):raise ValueError('restoration function changed')
            for p,h in self.restoration_sources.items():
                if digest(Path(p).read_bytes())!=h:raise ValueError('restoration source changed')
            if self.recovery_sigma is not None and digest(self.recovery_sigma)!=self.recovery['sigma_hash']:raise ValueError('restoration scale changed')

    def c(self,u):
        return self.represented_values(np.asarray(u,dtype=np.float64),lambda x:self.values(x)['constraints'])

    def J(self,u):
        return self.represented_J(np.asarray(u,dtype=np.float64),self.jacobian)

    def objective(self,z):
        field='restoration_objective_calls' if self.recovery_stage=='restoration' else 'distance_objective_calls'
        if self.counts['restoration_objective_calls']+self.counts['distance_objective_calls']>=1000:
            write_at(RUN,'composite_limits/'+self.cell+'.json',dict(reason='COMPOSITE_OBJECTIVE_EVALUATION_CAP',counts=dict(self.counts),maximum=1000))
            raise TimeoutError('composite objective evaluation cap')
        self.counts[field]+=1
        if self.recovery_stage=='restoration':return float(z[-1])
        d=np.asarray(z)-self.start;return .5*float(np.dot(d,d))

    def gradient(self,z):
        if self.recovery_stage=='restoration':
            out=np.zeros(len(z));out[-1]=1.;return out
        return np.asarray(z)-self.start

    def native_call(self,*args,**kwargs):
        recorder=self.observer;n=len(self.theta);phase=self.recovery_stage;offset=self.recovery_offset
        details=dict(constraints=int(args[0]),parameters=len(args[2]),Jacobian_shape=list(args[8].shape),
            mode_before=int(args[11]),major_iteration_before=int(args[10])+offset,
            local_major_iteration_before=int(args[10]),restoration_stage=phase)
        result=recorder.call('slsqp_backend',self.native,*args,details=details,
            after=lambda:dict(mode_after=int(args[11]),major_iteration_after=int(args[10])+offset,
                              local_major_iteration_after=int(args[10]),restoration_stage=phase),**kwargs)
        u=np.asarray(args[2][:n],dtype=np.float64)
        from ..mainline_full_coverage_trial_v1.observations import point_hash
        context=dict(event_sequence=recorder.sequence,id=recorder.frames,major_iteration=int(args[10])+offset,
            mode=int(args[11]),native_alpha=float(args[14]) if np.isfinite(args[14]) else None,
            native_alpha_finite=bool(np.isfinite(args[14])),point_hash=point_hash(u),
            local_major_iteration=int(args[10]),restoration_stage=phase)
        recorder.backend_context=context
        if int(args[11]) in (-1,0):
            key=self.key(u)
            # Native post-linesearch requests use the already evaluated position.
            if key not in self.cache or self.interior_cache is None or self.interior_cache[0]!=key:
                raise ValueError('accepted native position lacks paired existing constraints')
            values=self.interior_cache[2]
            index=self.counts['accepted_position_records']+1
            save_at(RUN,f'accepted_arrays/{self.cell}/position{index:03d}.npz',dict(u=u.copy(),represented=values.copy()))
            write_at(RUN,f'accepted_positions/{self.cell}/position{index:03d}.json',dict(index=index,**context,
                counts=dict(self.counts),represented_hash=digest(values),
                minimum=float(values.min()),negative=int((values<0).sum()),norm2=float(np.dot(u,u)),
                slack=float(args[2][-1]) if phase=='restoration' else None,new_forward_or_J_evaluations=0))
            self.counts['accepted_position_records']+=1
        return result

    def run_stage(self,phase,x0,remaining):
        self.recovery_stage=phase;self.observer.backend_context=None
        field='restoration_solver_calls' if phase=='restoration' else 'distance_solver_calls'
        self.counts[field]+=1
        rho=np.sqrt(1-self.interior_guard)
        bounds=[(-rho,rho)]*len(self.theta)+ ([(0.,None)] if phase=='restoration' else [])
        if phase=='restoration':
            fun=lambda z:lift_values(self.c(z[:-1]),z[-1],self.recovery_sigma)
            jac=lambda z:lift_J(self.J(z[:-1]),self.recovery_sigma)
        else:fun=self.c;jac=self.J
        with patch.object(driver,'slsqp',self.native_call):
            return minimize(lambda z:self.observer.call('objective_value',self.objective,z),x0,method='SLSQP',
                jac=lambda z:self.observer.call('objective_gradient',self.gradient,z),bounds=bounds,
                constraints=[dict(type='ineq',fun=fun,jac=jac)],options=dict(maxiter=remaining,ftol=self.cfg['ftol'],disp=False))

    def probe(self,u):
        guarded=self.c(u);full=self.values(u)['constraints'];signed=self.signed_values(u)['vector']
        return full,signed,guarded[-2]

    def solve(self):
        self.bound();self.legacy_check();check(self.native,full_files=True)
        if self.solve_attempted:raise AssertionError('no repeated constructor solve')
        self.solve_attempted=True;self.started=monotonic();frame=self.observer.begin('solver')
        self.observer.solver_active=True
        if self.observer.solver_since is None:self.observer.solver_since=frame['since']
        self.observer.state();stages=[];chosen=None
        try:
            seed=interior_start(self.start,self.interior_guard);initial=self.c(seed);J=self.J(seed)
            self.recovery_sigma=scales(initial,J,self.interior_guard)
            self.recovery=dict(sigma_hash=digest(self.recovery_sigma),initial_point_hash=digest(seed),
                initial_values_hash=digest(initial),initial_J_hash=digest(J),stages=stages,chosen_stage=None)
            save_at(RUN,'restoration_basis/'+self.cell+'.npz',dict(u=seed,c=initial,J=J,sigma=self.recovery_sigma))
            slack=max(0.,float(np.max(-initial[:-2]/self.recovery_sigma[:-2])))
            raw=self.run_stage('restoration',np.r_[seed,slack],self.cfg['maxiter'])
            stages.append(dict(stage='restoration',**stage_record(raw),slack=float(raw.x[-1]),u_hash=digest(raw.x[:-1])))
            u=np.asarray(raw.x[:-1],dtype=np.float64).copy();first_raw=raw
            full,signed,upper=self.probe(u)
            permission=restoration_permission(raw,float(raw.x[-1]),self.cfg['ftol'],full,signed,upper)
            stages[-1].update(original_full_pass=bool(np.all(full>=0)),signed_full_pass=bool(np.all(signed>=0)),permission=permission)
            if permission:
                chosen=u;self.recovery['chosen_stage']='restoration'
                remaining=self.cfg['maxiter']-int(raw.nit)
                if remaining>0:
                    self.recovery_offset=int(raw.nit)
                    second=self.run_stage('distance',u,remaining);stages.append(dict(stage='distance',**stage_record(second),u_hash=digest(second.x)))
                    sf,ss,su=self.probe(second.x)
                    second_ok=bool(second.success and np.all(sf>=0) and np.all(ss>=0) and su>-10*self.cfg['ftol'])
                    stages[-1]['permission']=second_ok
                    if second_ok:chosen=np.asarray(second.x).copy();self.recovery['chosen_stage']='distance';raw=second
                # The retained stage1 point is reevaluated if stage2 moved the cache.
                self.c(chosen)
            success=chosen is not None;final=u if chosen is None else chosen
            iterations=sum(r['iterations'] for r in stages);assert iterations<=self.cfg['maxiter']
            result=OptimizeResult(x=final,success=success,status=0 if success else (20 if first_raw.success else int(first_raw.status)),
                message='Two-stage candidate; original final gates required' if success else 'Restoration has no original-safe candidate: '+str(first_raw.message),
                nit=iterations,nfev=sum(r['function_evaluations'] for r in stages),njev=sum(r['jacobian_evaluations'] for r in stages),
                fun=.5*float(np.dot(final-self.start,final-self.start)))
            self.screen=dict(raw_solver=stage_record(result),proposal_branch_permission=False,
                full_proxy_status='NOT_RUN_NORMAL_NONCONVERGENCE',raw_x_hash=digest(final),
                basis_binding=self.source_binding,row_map_hash=self.plan_hash,composite_stages=stages)
            if success:
                self.final_x=final.copy();self.final_x.setflags(write=False)
                self.final_full=self.observer.call('final_full_proxy',lambda:self.values(final)['constraints']).copy()
                self.final_full.setflags(write=False);outcome=self.screen_vector(self.final_full)
                self.screen.update(full_proxy_status=outcome,full_proxy_rows=self.m,minimum_full_constraint=float(self.final_full.min()))
                if outcome=='FULL_PROXY_PASS':
                    passed=self.final_signed_screen(final);self.screen['signed_risk_screen']=self.signed_gate
                    self.screen['proposal_branch_permission']=passed
                    if not passed:result=copy(result);result.success=False
                else:result=copy(result);result.success=False
            self.recovery.update(total_iterations=iterations,counts=dict(self.counts),final_x_hash=digest(final),
                final_gate_permission=bool(result.success),shared_budget=True)
            write_at(RUN,'restoration/'+self.cell+'.json',self.recovery)
            save_at(RUN,'restoration/'+self.cell+'.npz',dict(final_u=final,stage1_u=u,sigma=self.recovery_sigma))
            self.guard();self.bound(post_solver=True);check(self.native,full_files=True)
        except BaseException as exc:
            self.observer.end(frame,type(exc).__name__)
            if self.recovery is not None and not (RUN/'restoration'/f'{self.cell}.json').exists():
                write_at(RUN,'restoration/'+self.cell+'.json',{**self.recovery,'exception':repr(exc),'counts':dict(self.counts),'normal_return':False})
            raise
        self.observer.end(frame);return result
