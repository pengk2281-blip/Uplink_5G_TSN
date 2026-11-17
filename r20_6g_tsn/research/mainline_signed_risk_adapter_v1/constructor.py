from copy import copy
from decimal import Context,Decimal
from fractions import Fraction as F
import numpy as np
import torch
from ..mainline_native_guidance_adapter_v1.constructor import NativeConstructor
from ..mainline_binding_guard_repair_v1_1.constructor import tree_digest,token
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_behavior_repair_trial_v1.math_core import forward,legal_action_jacobian
from ..mainline_signed_risk_difference_v1.core import replace_risk_rows

def coefficients(logits,m):
    ctx=Context(prec=80);legal=[j for j,v in enumerate(m['mask']) if v]
    zz=[F(float(logits[j])) for j in legal];mx=max(zz);gg=[F(m['guidance'][j]) for j in legal];top=max(gg)
    def decimal(q):return ctx.divide(Decimal(q.numerator),Decimal(q.denominator))
    w=[ctx.exp(decimal(z-mx)) for z in zz];den=Decimal(0)
    for x in w:den=ctx.add(den,x)
    pp=[ctx.divide(x,den) for x in w];rr=[top-g for g in gg];hh=[int(r>F(1,20)) for r in rr]
    answer=np.zeros((2,9),dtype=np.float64)
    for row,c in enumerate((rr,hh)):
        cc=[decimal(F(v)) for v in c];mean=Decimal(0)
        for p,v in zip(pp,cc):mean=ctx.add(mean,ctx.multiply(p,v))
        for j,p,v in zip(legal,pp,cc):answer[row,j]=float(ctx.multiply(p,ctx.subtract(v,mean)))
    return answer

def cache_hash(v):
    return tree_digest({k:token(x) for k,x in v.items() if k!='hash'})

class SignedConstructor(NativeConstructor):
    def __init__(self,*a,**kw):
        self.signed_cache=None;self.signed_J_cache=None;self.signed_gate=None
        self.signed_counts=dict(full_state_forwards=0,full_forward_states=0,coefficient_states=0,extra_analytic_legal_actions=0,signed_value_calls=0,signed_J_calls=0)
        super().__init__(*a,**kw)
        self.signed_layout=dict(active=self.active.tolist(),witness=[(int(self.active[k]),k,q,j) for k,q,j in self.witness],
            expected=[(int(self.active[k]),k) for k in self.expected],high=[(int(self.active[k]),k) for k in self.high])
        self.signed_layout_hash=tree_digest(self.signed_layout)
        self.plan['signed_risk']=dict(algorithm='outward-risk-difference/directed-binary64-v1',gradient_precision=80,
            full_state_inference=True,all_original_rows_retained=True,original_full_proxy_gate_retained=True,
            binary_risk_final_certificate_retained=True,layout_hash=self.signed_layout_hash)
        self.plan_hash=digest(self.plan)

    def bound(self,post_solver=False):
        super().bound(post_solver=post_solver)
        if hasattr(self,'signed_layout') and (tree_digest(self.signed_layout)!=self.signed_layout_hash or self.signed_layout_hash!=self.plan['signed_risk']['layout_hash']):raise ValueError('signed layout changed')
        for v in (self.signed_cache,self.signed_J_cache):
            if v is not None and cache_hash(v)!=v['hash']:raise ValueError('signed cache changed')

    def signed_values(self,u):
        self.bound();key=self.key(u)
        if self.signed_cache is not None and self.signed_cache['key']==key:return self.signed_cache
        original=self.values(u)
        def calculate():
            theta=self.theta+self.radius*torch.tensor(u,dtype=torch.float64)
            with torch.no_grad():
                z=forward(self.l.policy,theta,self.b['dx'],self.b['dp'],self.b['dm'],self.counts).numpy()
                weights=torch.tensor(z).softmax(-1).numpy()
            self.signed_counts['full_state_forwards']+=1;self.signed_counts['full_forward_states']+=self.total_states
            vector,detail=replace_risk_rows(original['constraints'],self.signed_layout,self.meta,self.old,z)
            cc=np.zeros((len(self.active),2,9),dtype=np.float64)
            for k in self.expected:
                i=int(self.active[k]);cc[k]=coefficients(z[i],self.meta[i]);self.signed_counts['coefficient_states']+=1
            payload=dict(key=key,theta=theta.detach(),logits=z,weights=weights,vector=vector,detail=detail,coefficients=cc)
            for x in (z,weights,vector,cc):x.setflags(write=False)
            payload['hash']=cache_hash(payload);return payload
        payload=self.observer.call('signed_risk_values',calculate);self.signed_counts['signed_value_calls']+=1
        self.signed_cache=payload;self.signed_J_cache=None;self.bound();return payload

    def signed_J(self,u,original_jac):
        self.bound();key=self.key(u)
        if self.signed_J_cache is not None and self.signed_J_cache['key']==key:return self.signed_J_cache['J']
        full=original_jac(u);data=self.signed_values(u)
        def calculate():
            out=full.copy();local=np.zeros((9,len(self.theta)),dtype=np.float64);filled=np.zeros(9,dtype=bool);pending=None;completed=0
            def flush(k):
                nonlocal completed
                if not np.array_equal(filled,self.mask[k].numpy()):raise ValueError('incomplete signed derivative state')
                if k in self.expected_rows:out[self.expected_rows[k]]=-self.radius*np.sum(data['coefficients'][k,0,:,None]*local,axis=0)
                if k in self.high_rows:out[self.high_rows[k]]=-self.radius*np.sum(data['coefficients'][k,1,:,None]*local,axis=0)
                # A shared final output bias translates every legal logit equally.
                # Its derivative is exactly zero for the underlying ideal risk.
                if k in self.expected_rows:out[self.expected_rows[k],-1]=0.
                if k in self.high_rows:out[self.high_rows[k],-1]=0.
                completed+=1
            block=self.cfg['analytic_derivative_block_legal_actions']
            with torch.no_grad():
                for start in range(0,len(self.legal),block):
                    self.guard();ids=self.legal[start:start+block];jj=legal_action_jacobian(data['theta'],self.inputs[ids[:,0],ids[:,1]]).numpy()
                    for row,(k,j) in enumerate(ids.tolist()):
                        if k!=pending:
                            if pending is not None:flush(pending)
                            local.fill(0);filled.fill(False);pending=k
                        if filled[j]:raise ValueError('duplicate signed derivative action')
                        local[j]=jj[row];filled[j]=True
                    self.counts['analytic_jacobian_legal_actions']+=len(ids);self.signed_counts['extra_analytic_legal_actions']+=len(ids)
                if pending is not None:flush(pending)
            if completed!=len(self.active) or not np.isfinite(out).all():raise ValueError('signed full derivative invalid')
            out.setflags(write=False);v=dict(key=key,J=out);v['hash']=cache_hash(v);return v
        v=self.observer.call('signed_risk_Jacobian',calculate);self.signed_counts['signed_J_calls']+=1;self.signed_J_cache=v
        self.bound();return v['J']

    def represented_values(self,u,original_fun):
        self.bound();original_fun(u);data=self.signed_values(u);self.bound()
        return self.projection(u,data['vector'],False)

    def represented_J(self,u,original_jac):
        self.bound();full=self.signed_J(u,original_jac);self.bound();return self.projection(u,full,True)

    def final_signed_screen(self,u):
        data=self.signed_values(u);vector=data['vector'];passed=bool(np.all(vector>=0))
        self.signed_gate=dict(status='SIGNED_FULL_PASS' if passed else 'REJECT_SIGNED_FULL',full_rows=len(vector),minimum=float(vector.min()),
            negative_rows=int((vector<0).sum()),values_hash=tree_digest(token(vector)),all_original_rows_retained=True)
        return passed

    def solve(self):
        result=super().solve()
        if not result.success:return result
        passed=self.final_signed_screen(self.final_x);self.screen['signed_risk_screen']=self.signed_gate
        if passed:return result
        self.screen['proposal_branch_permission']=False;rejected=copy(result);rejected.success=False;return rejected

    def certificate_guard(self,cell,theta_before,theta_after):
        super().certificate_guard(cell,theta_before,theta_after)
        if not self.signed_gate or self.signed_gate['status']!='SIGNED_FULL_PASS':raise AssertionError('signed full gate required')
        if self.signed_gate['values_hash']!=tree_digest(token(self.signed_cache['vector'])):raise ValueError('signed gate stale')

    def describe(self):
        return dict(super().describe(),signed_risk_interface=self.plan['signed_risk'],extra_forward_and_derivative_work_counted=True)
