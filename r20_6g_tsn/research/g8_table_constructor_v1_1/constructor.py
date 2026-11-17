from fractions import Fraction as F
from time import monotonic
import hashlib,math
import numpy as np
import torch
from ..g8_table_constructor_v1.fixture import SOURCE
from ..g8_table_constructor_v1.normals import assemble,call
from ..g8_table_source_admission_v1.interface import forward,policy_loss,value_loss
from ..g8_table_derivative_v1.math_core import jacobian as action_J
from ..g8_table_min_constraint_v1.core import layout,compress
from ..mainline_signed_risk_difference_v1.core import difference
from ..mainline_signed_risk_adapter_v1.constructor import coefficients
from ..mainline_norm_reserve_trial_v1.constructor import roundoff_proof
from ..mainline_interior_guard_v1.constructor import allowance,inward
from ..mainline_behavior_repair_trial_v1.constructor import workspace_bytes
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_explicit_correction_target_audit_v1.spec import state,margins
from ..mainline_safe_witness_trial_v1.method import interior_start,stage_record
from ..mainline_behavior_repair_design_v1.gate_spec import displacement_safe,objective_safe
from ..mainline_zero_guard_adapter_v1.backend import kernel,check
from ..mainline_warm_transfer_v1.common import write_at,save_at

def counts():return dict(parameter_evaluations=0,jacobian_evaluations=0,scalar_objective_calls=0,continuous_iterations=0,solver_calls=0,autograd_calls=0,analytic_action_rows=0,certified_adoptions=0)

class Constructor:
    def __init__(self,origin,own_indices,retained,counters,end,leaf,fixed_target=None):
        self.origin=origin;self.l=origin.l;self.b=origin.b;self.meta=origin.meta;self.theta=origin.packet['theta'];self.delta=origin.packet['delta']
        self.radius=float(self.delta.norm());self.guard_amount=allowance(1e-9);self.target_margin=self.guard_amount;self.counts=counters;self.end=end;self.leaf=leaf
        if len(self.theta)!=4529 or self.radius<=0:raise ValueError('full 4529 parameter proposal required')
        self.norm_proof=roundoff_proof(self.theta.numpy(),self.delta.numpy(),self.radius,1e-9)
        with torch.no_grad():self.old=forward(self.l.policy,self.theta,self.b['guard'],64).numpy();self.old_weights=torch.tensor(self.old).softmax(-1).numpy()
        self.rows,self.groups=layout(self.meta,self.old)
        candidates=[]
        for i in own_indices:
            s=state(self.old[i],self.meta[i])
            if F(s['regret'])>0:candidates.append(dict(global_index=i,**s))
        self.target=fixed_target if fixed_target is not None else min(candidates,key=lambda t:(-F(t['gap']),t['global_index'])) if candidates else None
        self.retained=list(retained);self.explicit=[];self.target_rows=[];self.current_gap=F(0)
        if self.target is not None:
            i=self.target['global_index'];q=self.target['q'];self.current_gap=min(F(float(self.old[i,q]))-F(float(self.old[i,j])) for j in self.target['bad'])
        for t in self.retained+([self.target] if self.target is not None else []):
            threshold=self.current_gap if t is self.target else F(self.target_margin)
            for j in t['bad']:
                at=len(self.groups)+len(self.explicit);self.explicit.append((t['global_index'],t['q'],j,threshold))
                if t is self.target:self.target_rows.append(at)
        self.m=len(self.groups)+len(self.explicit)+3
        if self.m>6467:raise MemoryError('registered represented row domain exceeded; no truncation')
        self.memory=workspace_bytes(4530,self.m)
        self.by_state={}
        for k,g in enumerate(self.groups):self.by_state.setdefault(self.rows[g[0]][1],[]).append(k)
        for k,(i,q,j,t) in enumerate(self.explicit):self.by_state.setdefault(i,[]).append(len(self.groups)+k)
        self.bind=digest(dict(rows=self.rows,groups=self.groups,explicit=self.explicit,target=self.target,retained=self.retained,radius=self.radius,norm=self.norm_proof))
        self.seen=set();self.cache=None;self.solver_since=None;self.native=kernel();check(self.native,full_files=True)
    def bound(self):
        self.origin.verify()
        if digest(dict(rows=self.rows,groups=self.groups,explicit=self.explicit,target=self.target,retained=self.retained,radius=self.radius,norm=self.norm_proof))!=self.bind:raise ValueError('constructor plan changed')
        self.clock()
    def clock(self):
        if monotonic()>=self.end:raise TimeoutError('registered constructor deadline')
        if self.solver_since is not None and monotonic()>=self.solver_since+7200:raise TimeoutError('shared solver deadline')
    def values(self,u):
        self.bound();u=np.asarray(u,dtype=np.float64)
        if u.shape!=(4529,) or not np.isfinite(u).all():raise ValueError('full finite displacement required')
        key=u.tobytes()
        if self.cache is not None and self.cache['key']==key:return self.cache
        if key not in self.seen:
            if self.counts['parameter_evaluations']>=1000:raise TimeoutError('shared parameter evaluation cap')
            self.seen.add(key);self.counts['parameter_evaluations']+=1
        t=self.theta+self.radius*torch.tensor(u,dtype=torch.float64)
        with torch.no_grad():z=forward(self.l.policy,t,self.b['guard'],64).numpy();p=torch.tensor(z).softmax(-1).numpy();loss=float(policy_loss(self.l,self.b,t))
        raw=[];signed=[];risk={};coef={};oldp=self.old_weights
        for kind,i,q,j in self.rows:
            if kind=='gap':v=float(z[i,q]-z[i,j]);raw.append(v);signed.append(v);continue
            m=self.meta[i];n=len(m['mask'])
            if i not in risk:
                risk[i]=difference(self.old[i,:n].tolist(),z[i,:n].tolist(),m['guidance'],m['mask']);coef[i]=coefficients(z[i],m)
            legal=[j for j,ok in enumerate(m['mask']) if ok];g=list(map(F,m['guidance']));best=max(g[j] for j in legal)
            weights=np.zeros(9)
            for j in legal:weights[j]=float(best-g[j]) if kind=='expected' else int(best-g[j]>F(1,20))
            raw.append(float(np.dot(oldp[i],weights)-np.dot(p[i],weights)));signed.append(risk[i][kind]['value'])
        protected=np.array(raw,dtype=np.float64);signed_protected=np.array(signed,dtype=np.float64)
        shifted=inward(signed_protected,np.arange(len(signed_protected),dtype=np.int64),self.guard_amount);compact,selected=compress(shifted,self.groups)
        explicit=np.array([math.nextafter(float(F(float(z[i,q]))-F(float(z[i,j]))-threshold),-math.inf) for i,q,j,threshold in self.explicit],dtype=np.float64)
        explicit_guarded=inward(explicit,np.arange(len(explicit),dtype=np.int64),self.guard_amount) if len(explicit) else explicit
        norm2=float(np.dot(u,u));tail=np.array([self.origin.packet['loss']-loss,1-norm2,norm2-.0025],dtype=np.float64);guarded_tail=inward(tail,np.array([1],dtype=np.int64),self.guard_amount)
        v=dict(key=key,theta=t,logits=z,weights=p,loss=loss,raw=np.r_[protected,explicit,tail],signed=np.r_[signed_protected,explicit,tail],
            guarded=np.r_[compact,explicit_guarded,guarded_tail],selected=selected,coefficients=coef)
        self.cache=v;return v
    def jacobian(self,u):
        self.bound()
        if self.counts['jacobian_evaluations']>=1000:raise TimeoutError('shared complete derivative evaluation cap')
        self.counts['jacobian_evaluations']+=1;v=self.values(u);out=np.zeros((self.m,4531),dtype=np.float64,order='F')
        # Return directly in lifted layout. No retained dense Jacobian cache or second scaled copy.
        for first in range(0,len(self.meta),16):
            self.clock();block={k:x[first:first+16] for k,x in self.b['guard'].items()}
            with torch.no_grad():J=action_J(self.l.policy,v['theta'],block).numpy()
            self.counts['analytic_action_rows']+=int(block['mask'].sum())
            for local,i in enumerate(range(first,min(first+16,len(self.meta)))):
                for k in self.by_state.get(i,()):
                    if k<len(self.groups):
                        kind,_,q,j=self.rows[int(v['selected'][k])]
                        if kind=='gap':d=J[local,q]-J[local,j]
                        else:d=-np.sum(v['coefficients'][i][0 if kind=='expected' else 1,:,None]*J[local],axis=0);d[-1]=0.
                    else:_,q,j,_=self.explicit[k-len(self.groups)];d=J[local,q]-J[local,j]
                    out[k,:4529]=self.radius*d
        t=v['theta'].detach().requires_grad_(True);loss=policy_loss(self.l,self.b,t);g=torch.autograd.grad(loss,t)[0].detach().numpy();self.counts['autograd_calls']+=1
        out[-3,:4529]=-self.radius*g;out[-2,:4529]=-2*u;out[-1,:4529]=2*u
        if not np.isfinite(out).all():raise ValueError('nonfinite full Jacobian')
        self.bound()
        return out[:,:4530]
    def seed(self):return interior_start(self.delta.numpy()/self.radius,self.guard_amount)
    def scaling(self,u):
        v=self.values(u)['guarded'];J=self.jacobian(u);norm=np.empty(self.m)
        for first in range(0,self.m,32):norm[first:first+32]=np.sqrt(np.sum(J[first:first+32,:4529]**2,axis=1))
        sigma=np.maximum(np.maximum(norm,np.abs(v)),self.guard_amount);assert np.isfinite(sigma).all() and (sigma>0).all()
        return sigma
    def callbacks(self,phase,sigma):
        gap_scale=max(abs(float(self.current_gap)),self.target_margin);target=np.array(self.target_rows,dtype=np.int64)
        def objective(z):
            self.bound()
            if self.counts['scalar_objective_calls']>=1000:raise TimeoutError('shared scalar objective cap')
            self.counts['scalar_objective_calls']+=1;return float(z[-1]) if phase=='restoration' else -float(z[-1])
        def fun(z):
            raw=self.values(z[:-1])['guarded'];out=raw/sigma;out[-2:]=raw[-2:]
            if phase=='restoration':out[:-2]+=z[-1]
            else:out[target]-=gap_scale*z[-1]/sigma[target]
            return out
        def jac(z):
            out=self.jacobian(z[:-1]);out[:-2,:4529]/=sigma[:-2,None]
            if phase=='restoration':out[:-2,-1]=1.
            else:out[target,-1]=-gap_scale/sigma[target]
            return out
        return objective,fun,jac
    def final_basic(self,u):
        v=self.values(u)
        with torch.no_grad():vl=float(value_loss(self.l,self.b,self.origin.packet['value']+self.origin.packet['value_delta']))
        return bool(np.all(v['raw']>=0) and np.all(v['signed']>=0) and displacement_safe(self.theta.numpy().tolist(),v['theta'].numpy().tolist(),self.delta.numpy().tolist()) and
            objective_safe(self.origin.packet['loss'],v['loss'],self.origin.packet['value_loss'],vl))
    def solve(self):
        from scipy.optimize import minimize
        import scipy.optimize._slsqp_py as driver
        from unittest.mock import patch
        self.bound();self.solver_since=monotonic();seed=self.seed();sigma=self.scaling(seed);v=self.values(seed)['guarded'];slack=max(0.,float(np.max(-v[:-2]/sigma[:-2])))
        stages=[];chosen=None;u=seed;offset=self.counts['continuous_iterations']
        def native(*args,**kw):
            result=call(self.native,*args,**kw);self.counts['continuous_iterations']=offset+int(args[10]);return result
        def run(phase,x0,remaining):
            self.counts['solver_calls']+=1;objective,fun,jac=self.callbacks(phase,sigma);rho=math.sqrt(1-self.guard_amount)
            upper=max(0.,float(F(self.target_margin)-self.current_gap)/max(abs(float(self.current_gap)),self.target_margin))
            bounds=[(-rho,rho)]*4529+([(0.,None)] if phase=='restoration' else [(0.,upper)])
            gradient=lambda z:np.r_[np.zeros(4529),1. if phase=='restoration' else -1.]
            with patch.object(driver,'slsqp',native),patch.object(driver,'_eval_con_normals',assemble):
                return minimize(objective,x0,method='SLSQP',jac=gradient,bounds=bounds,
                    constraints=[dict(type='ineq',fun=fun,jac=jac)],options=dict(maxiter=remaining,ftol=1e-9,disp=False))
        try:
            remaining=200-offset
            if remaining<=0:raise TimeoutError('shared iteration cap')
            raw=run('restoration',np.r_[seed,slack],remaining);stages.append(dict(stage='restoration',slack=float(raw.x[-1]),**stage_record(raw)))
            offset+=int(raw.nit);self.counts['continuous_iterations']=offset;u=raw.x[:-1].copy()
            if raw.success and 0<=raw.x[-1]<=1e-9 and self.final_basic(u):
                chosen=u;remaining=200-offset
                completed=margins(self.values(u)['logits'][self.target['global_index']],self.target,self.target_margin)['satisfied']
                if remaining>0 and not completed:
                    raw=run('target_progress',np.r_[u,0.],remaining);stages.append(dict(stage='target_progress',**stage_record(raw)))
                    offset+=int(raw.nit);self.counts['continuous_iterations']=offset
                    if raw.success and self.final_basic(raw.x[:-1]):chosen=raw.x[:-1].copy()
            result=u if chosen is None else chosen;write_at(self.leaf,'solver.json',dict(stages=stages,permission=chosen is not None,counts=self.counts,parameters=4529,represented_rows=self.m))
            save_at(self.leaf,'solver.npz',dict(u=result,sigma=sigma));return result,chosen is not None
        finally:check(self.native,full_files=True)
