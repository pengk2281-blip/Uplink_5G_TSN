from fractions import Fraction as F
from time import monotonic
from unittest.mock import patch
import math
import numpy as np
import torch
from scipy.optimize import minimize
import scipy.optimize._slsqp_py as driver
from .common import OUT,write_at,save_at
from ..mainline_behavior_repair_trial_v1.constructor import Constructor as Base
from ..mainline_behavior_repair_trial_v1.math_core import forward,policy_loss
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..g8_safe_29_derivative_admission_v1.math_core import jacobian as action_J
from ..mainline_explicit_correction_target_audit_v1.spec import state
from ..mainline_norm_reserve_trial_v1.constructor import roundoff_proof
from ..mainline_interior_guard_v1.constructor import allowance,inward
from ..mainline_signed_risk_difference_v1.core import difference
from ..mainline_signed_risk_adapter_v1.constructor import coefficients
from ..mainline_safe_witness_trial_v1.method import interior_start,scales,lift_values,lift_J,stage_record
from ..mainline_zero_guard_adapter_v1.backend import kernel,check
from ..mainline_explicit_correction_target_audit_v1.spec import margins
from ..mainline_behavior_repair_design_v1.gate_spec import displacement_safe,objective_safe

class OnlineConstructor(Base):
    def guard(self):
        if monotonic()>=self.end:raise TimeoutError('registered phase deadline')
        since=getattr(self.observer,'solver_since',None)
        if since is not None and monotonic()>=since+7200:raise TimeoutError('shared continuous solver deadline')

    def bound(self):
        if hasattr(self,'origin'):self.origin.verify()
        expected=digest(dict(batch=self.b,meta=self.meta,theta=self.theta,delta=self.original_delta,old=self.old,cfg=self.cfg,
            ids=self.ids,mapping=self.mapping,targets=self.targets,thresholds=self.thresholds))
        if expected!=self.input_binding:raise ValueError('new full constructor source changed')
    def __init__(self,l,b,meta,theta,delta,old,old_loss,cfg,counts,end,observer,own_indices,retained_targets,leaf,fixed_target=None):
        super().__init__(l,b,meta,theta,delta,old,old_loss,cfg,counts,end)
        self.meta=meta;self.old=old;self.observer=observer;self.leaf=leaf;self.guard_amount=allowance(cfg['ftol'])
        self.original_delta=delta.detach().clone()
        assert len(theta)==2433 and b['dx'].shape==(len(meta),9,29)
        self.target_margin=self.guard_amount;self.original_witness=len(self.witness);self.targets=list(retained_targets)
        candidates=[]
        with torch.no_grad():
            for i in own_indices:
                s=state(old[i],meta[i])
                if F(s['regret'])<=0:continue
                ff=self.inputs[list(self.active).index(i)]
                legal=[j for j,v in enumerate(meta[i]['mask']) if v]
                J=action_J(l.policy,theta,ff[legal]).numpy();lookup=dict(zip(legal,J))
                counts['target_selection_analytic_actions']+=len(legal)
                score=max(float(max(F(0),F(self.target_margin)-F(s['gap'])))/(self.radius*np.linalg.norm(lookup[s['q']]-lookup[j]))
                          if np.linalg.norm(lookup[s['q']]-lookup[j]) else math.inf for j in s['bad'])
                candidates.append(dict(global_index=i,score=None if math.isinf(score) else score,**s))
        self.target=fixed_target if fixed_target is not None else min(candidates,key=lambda v:(math.inf if v['score'] is None else v['score'],v['global_index'])) if candidates else None
        if self.target is not None:self.targets.append(self.target)
        self.target_rows=[];self.current_target_rows=[];self.thresholds={};self.current_gap=F(0)
        if self.target is not None:
            i=self.target['global_index'];q=self.target['q'];self.current_gap=min(F(float(old[i,q]))-F(float(old[i,j])) for j in self.target['bad'])
        threshold=float(self.current_gap)
        if F(threshold)<self.current_gap:threshold=math.nextafter(threshold,math.inf)
        for target in self.targets:
            k=list(self.active).index(target['global_index'])
            for bad in target['bad']:
                at=len(self.witness);self.target_rows.append(at);self.witness.append((k,target['q'],bad))
                self.thresholds[at]=threshold if target is self.target else self.target_margin
                if target is self.target:self.current_target_rows.append(at)
        self.m=len(self.witness)+len(self.expected)+len(self.high)+3
        self.expected_at={k:len(self.witness)+a for a,k in enumerate(self.expected)}
        self.high_at={k:len(self.witness)+len(self.expected)+a for a,k in enumerate(self.high)}
        self.native=kernel();check(self.native,full_files=True)
        self.norm_proof=roundoff_proof(theta.numpy(),delta.numpy(),self.radius,cfg['ftol'])
        self.guard_ids=np.array(list(range(self.m-3))+[self.m-2],dtype=np.int64)
        # Equal-row folding uses the complete actual numerical input and regret expression.
        statekeys={}
        for k,i in enumerate(self.active):
            statekeys[k]=(b['dx'][i].numpy().tobytes(),b['dp'][i].numpy().tobytes(),b['dm'][i].numpy().tobytes(),old[i].tobytes())
        keys=[]
        for at,(k,q,j) in enumerate(self.witness):keys.append(('gap',statekeys[k],q,j,self.thresholds.get(at,0.),at in self.current_target_rows))
        for kind,kk in (('expected',self.expected),('high',self.high)):
            for k in kk:
                i=int(self.active[k]);g=list(map(F,meta[i]['guidance']));legal=[j for j,v in enumerate(meta[i]['mask']) if v];top=max(g[j] for j in legal)
                r=tuple(str(top-v) if kind=='expected' else int(top-v>F(1,20)) for v in g)
                keys.append((kind,statekeys[k],r))
        keys.extend([('loss',),('upper_norm',),('lower_norm',)])
        representatives=[];first={};mapping=[]
        for at,key in enumerate(keys):
            if key not in first:first[key]=len(representatives);representatives.append(at)
            mapping.append(first[key])
        self.ids=np.array(representatives,dtype=np.int64);self.mapping=np.array(mapping,dtype=np.int64)
        self.required_states=sorted(set([int(self.active[k]) for at in self.ids if at<len(self.witness) for k,_,_ in [self.witness[at]]]+
            [int(self.active[k]) for k,v in self.expected_at.items() if v in self.ids]+[int(self.active[k]) for k,v in self.high_at.items() if v in self.ids]))
        self.input_binding=digest(dict(batch=b,meta=meta,theta=theta,delta=delta,old=old,cfg=cfg,ids=self.ids,mapping=self.mapping,targets=self.targets,thresholds=self.thresholds))
        self.cache={};self.jac_cache={};self.started=None
        write_at(leaf,'plan.json',dict(parameters=2433,states=len(meta),original_rows=self.m,represented_rows=len(self.ids),
            mapping=self.mapping.tolist(),retained_rows=self.ids.tolist(),target=self.target,retained_targets=retained_targets,
            source_binding=self.input_binding,norm_proof=self.norm_proof,interior_guard=self.guard_amount,
            intermediate_thresholds=self.thresholds,current_gap=str(self.current_gap),terminal_margin=self.target_margin,
            all_original_rows_covered=True,full_parameter_space=True))
        write_at(leaf,'target_selection.json',candidates)

    def values(self,u):
        self.guard();self.bound();key=self.key(u)
        if key in self.cache:return self.cache[key]
        if key not in self.seen:
            if self.counts['parameter_evaluations']>=1000:raise TimeoutError('shared parameter evaluation cap')
            self.seen.add(key);self.counts['parameter_evaluations']+=1
        theta=self.theta+self.radius*torch.tensor(u,dtype=torch.float64)
        with torch.no_grad():
            full=forward(self.l.policy,theta,self.b['dx'],self.b['dp'],self.b['dm']).numpy()
            logits=torch.tensor(full[self.active]);p=logits.softmax(-1)
            e=(p*self.reg).sum(1);high=(p*self.bad).sum(1);loss=float(policy_loss(self.l,self.b,theta))
        v=[float(logits[k,q]-logits[k,j]) for k,q,j in self.witness]
        for at in self.target_rows:
            k,q,j=self.witness[at];v[at]=math.nextafter(float(F(float(logits[k,q]))-F(float(logits[k,j]))-F(self.thresholds[at])),-math.inf)
        v.extend(float(self.e0[k]-e[k]) for k in self.expected);v.extend(float(self.p0[k]-high[k]) for k in self.high)
        norm2=float(np.dot(u,u));v.extend((self.old_loss-loss,1-norm2,norm2-.0025));raw=np.array(v,dtype=np.float64)
        signed=raw.copy();detail_cache={}
        for k in sorted(set(self.expected)|set(self.high)):
            i=int(self.active[k]);m=self.meta[i];n=len(m['mask']);cachekey=(self.old[i,:n].tobytes(),full[i,:n].tobytes(),tuple(m['guidance']),tuple(m['mask']))
            if cachekey not in detail_cache:detail_cache[cachekey]=difference(self.old[i,:n].tolist(),full[i,:n].tolist(),m['guidance'],m['mask'])
            d=detail_cache[cachekey]
            if k in self.expected_at:signed[self.expected_at[k]]=d['expected']['value']
            if k in self.high_at:signed[self.high_at[k]]=d['high']['value']
        guarded=inward(signed,self.guard_ids,self.guard_amount)
        assert np.array_equal(guarded,guarded[self.ids][self.mapping]),'duplicate constraints differ at actual candidate'
        result=dict(constraints=raw,signed=signed,guarded=guarded[self.ids],logits=full,weights=torch.tensor(full).softmax(-1).numpy(),
            loss=loss,theta=theta,active_logits=logits,p=p,e=e,high=high)
        self.cache={key:result};self.jac_cache={};return result

    def jacobian(self,u):
        self.guard();self.bound();key=self.key(u)
        if key in self.jac_cache:return self.jac_cache[key]
        if self.counts['jacobian_evaluations']>=1000:raise TimeoutError('shared Jacobian evaluation cap')
        self.counts['jacobian_evaluations']+=1;v=self.values(u);local={}
        with torch.no_grad():
            for i in self.required_states:
                k=list(self.active).index(i);legal=[j for j,ok in enumerate(self.meta[i]['mask']) if ok]
                J=action_J(self.l.policy,v['theta'],self.inputs[k,legal]).numpy()
                local[k]=dict(zip(legal,J));self.counts['analytic_jacobian_legal_actions']+=len(legal)
        out=np.empty((len(self.ids),2433),dtype=np.float64)
        inv_e={row:k for k,row in self.expected_at.items()};inv_h={row:k for k,row in self.high_at.items()}
        coeff={}
        for at,row in enumerate(self.ids):
            if row<len(self.witness):
                k,q,j=self.witness[row];out[at]=self.radius*(local[k][q]-local[k][j])
            elif row in inv_e or row in inv_h:
                k=inv_e[row] if row in inv_e else inv_h[row];i=int(self.active[k])
                if k not in coeff:coeff[k]=coefficients(v['logits'][i],self.meta[i])
                c=coeff[k][0 if row in inv_e else 1];out[at]=-self.radius*sum((c[j]*jj for j,jj in local[k].items()),np.zeros(2433));out[at,-1]=0.
            elif row==self.m-3:
                theta=v['theta'].detach().requires_grad_(True);loss=policy_loss(self.l,self.b,theta)
                out[at]=-self.radius*torch.autograd.grad(loss,theta)[0].detach().numpy();self.counts['autograd_calls']+=1
            elif row==self.m-2:out[at]=-2*np.asarray(u)
            else:out[at]=2*np.asarray(u)
        assert np.isfinite(out).all();self.jac_cache={key:out};return out

    def solve(self):
        self.started=monotonic();seed=interior_start(self.start,self.guard_amount)
        c=self.values(seed)['guarded'];J=self.jacobian(seed);sigma=scales(c,J,self.guard_amount)
        normrows=np.array([row>=self.m-2 for row in self.ids])
        target_rows=np.array([list(self.ids).index(row) for row in self.current_target_rows],dtype=np.int64)
        gap_scale=max(abs(float(self.current_gap)),self.target_margin)
        zeta_upper=max(0.,float(F(self.target_margin)-self.current_gap)/gap_scale)
        stages=[];chosen=None;remaining=200-self.counts['continuous_iterations'];offset=self.counts['continuous_iterations']
        def native(*args,**kw):
            result=self.observer.call('slsqp_backend',self.native,*args,**kw)
            self.counts['continuous_iterations']=offset+int(args[10]);return result
        def run(phase,x0,cap):
            self.counts['solver_calls']+=1
            def objective(z):
                if self.counts['scalar_objective_calls']>=1000:raise TimeoutError('shared scalar objective cap')
                self.counts['scalar_objective_calls']+=1
                return float(z[-1]) if phase=='restoration' else -float(z[-1])
            def fun(z):
                raw=self.observer.call('constraint_value',lambda:self.values(z[:-1])['guarded'])
                out=raw/sigma;out[normrows]=raw[normrows]
                if phase=='restoration':out[~normrows]+=z[-1]
                else:out[target_rows]-=gap_scale*z[-1]/sigma[target_rows]
                return out
            def jac(z):
                raw=self.observer.call('constraint_J',self.jacobian,z[:-1])
                out=np.zeros((len(raw),2444));out[:,:-1]=raw/sigma[:,None];out[normrows,:-1]=raw[normrows]
                if phase=='restoration':out[~normrows,-1]=1
                else:out[target_rows,-1]=-gap_scale/sigma[target_rows]
                return out
            grad=lambda z:np.r_[np.zeros(2433),1. if phase=='restoration' else -1.]
            rho=math.sqrt(1-self.guard_amount)
            with patch.object(driver,'slsqp',native):
                return minimize(objective,x0,method='SLSQP',jac=grad,bounds=[(-rho,rho)]*2433+([(0.,None)] if phase=='restoration' else [(0.,zeta_upper)]),
                    constraints=[dict(type='ineq',fun=fun,jac=jac)],options=dict(maxiter=cap,ftol=1e-9,disp=False))
        slack=max(0.,float(np.max(-c[~normrows]/sigma[~normrows])))
        frame=self.observer.begin('current_constructor')
        try:
            raw=run('restoration',np.r_[seed,slack],remaining);stages.append(dict(stage='restoration',**stage_record(raw),slack=float(raw.x[-1])))
            offset+=int(raw.nit);self.counts['continuous_iterations']=offset;u=raw.x[:-1].copy();v=self.values(u)
            first_ok=raw.success and 0<=raw.x[-1]<=1e-9 and np.all(v['constraints']>=0) and np.all(v['signed']>=0) and v['guarded'][list(self.ids).index(self.m-2)]>-1e-8
            if first_ok:
                chosen=u;remaining=200-offset
                completed=margins(v['logits'][self.target['global_index']],self.target,self.target_margin)['satisfied']
                complete_norm=displacement_safe(self.theta.numpy(),v['theta'].detach().numpy(),self.original_delta.numpy())
                value_ok=objective_safe(self.old_loss,v['loss'],self.origin.packet['value_loss'],self.origin.packet['predicted_value_loss'])
                if remaining>0 and not (completed and complete_norm and value_ok):
                    second=run('target_progress',np.r_[u,0.],remaining);stages.append(dict(stage='target_progress',**stage_record(second)))
                    offset+=int(second.nit);self.counts['continuous_iterations']=offset;s=self.values(second.x[:-1])
                    if second.success and np.all(s['constraints']>=0) and np.all(s['signed']>=0):chosen=second.x[:-1].copy()
            final=u if chosen is None else chosen;self.values(final)
            write_at(self.leaf,'solver.json',dict(stages=stages,iterations=sum(s['iterations'] for s in stages),candidate_permission=chosen is not None,
                counters=dict(self.counts),represented_rows=len(self.ids),original_rows=self.m,full_parameters=2433))
            save_at(self.leaf,'solver.npz',dict(final_u=final,sigma=sigma))
            self.final_permission=chosen is not None;return final,self.final_permission
        finally:self.observer.end(frame);check(self.native,full_files=True)
