"""The one frozen SLSQP final-displacement constructor; finite gate is separate."""
from fractions import Fraction as F
from time import monotonic
import numpy as np
import scipy
from scipy.optimize import minimize
import torch
from .math_core import forward,policy_loss,action_inputs,legal_action_jacobian
from .common import deadline


def workspace_bytes(n,m):
    # Installed SciPy 1.15.3's formula, meq=0, not a solver approximation.
    n1=n+1;mineq=m+2*n1
    length=(3*n1+m)*(n1+1)+(n1+1)*(mineq+2)+2*mineq+(n1+mineq)*n1+n1+((n+1)*n)//2+2*m+3*n+3*n1+1
    return dict(workspace=(length+mineq)*8,jacobian=m*(n+1)*8)


class Constructor:
    def __init__(self,learner,b,meta,theta,delta,old_logits,old_loss,config,counts,end):
        assert scipy.__version__==config['scipy_version']
        self.l=learner;self.b=b;self.theta=theta.detach();self.radius=float(delta.norm())
        if self.radius<=0 or not np.isfinite(self.radius):raise ValueError('degenerate original Adam proposal')
        self.start=delta.numpy()/self.radius;self.cfg=config;self.counts=counts;self.end=end;self.old_loss=old_loss
        self.total_states=len(meta);self.witness=[];self.expected=[];self.high=[];active=[];regrets=[];highs=[]
        self.entry_errors=[]
        for i,m in enumerate(meta):
            legal=[j for j,ok in enumerate(m['mask']) if ok];g=list(map(F,m['guidance']));best=max(g[j] for j in legal)
            r={j:best-g[j] for j in legal}
            a=min(legal,key=lambda j:(-old_logits[i,j],m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))
            if r[a]>0:self.entry_errors.append(i)
            if len(set(r.values()))==1:continue
            k=len(active);active.append(i)
            rr=[float(r.get(j,0)) for j in range(9)];hh=[float(r.get(j,0)>F(1,20)) for j in range(9)]
            regrets.append(rr);highs.append(hh)
            safe=[j for j in legal if r[j]<=r[a]]
            q=min(safe,key=lambda j:(-old_logits[i,j],m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))
            for j in legal:
                if j not in safe:self.witness.append((k,q,j))
            if m['critical']:
                self.expected.append(k)
                if len(set(int(r[j]>F(1,20)) for j in legal))>1:self.high.append(k)
        self.active=np.array(active,dtype=np.int64);self.reg=torch.tensor(regrets,dtype=torch.float64)
        self.bad=torch.tensor(highs,dtype=torch.float64);self.x=b['dx'][self.active];self.present=b['dp'][self.active];self.mask=b['dm'][self.active]
        self.inputs=action_inputs(self.x,self.present);self.legal=torch.nonzero(self.mask,as_tuple=False)
        old=torch.tensor(old_logits[self.active],dtype=torch.float64);p=old.softmax(-1)
        self.e0=(p*self.reg).sum(1);self.p0=(p*self.bad).sum(1)
        self.m=len(self.witness)+len(self.expected)+len(self.high)+3
        self.memory=workspace_bytes(len(theta),self.m)
        self.cache={};self.jac_cache={};self.seen=set();self.started=None

    def describe(self):
        return dict(witness=len(self.witness),expected=len(self.expected),high=len(self.high),constraints=self.m,
                    active_structurally_distinct=len(self.active),algebraic_zero_risk_states=self.total_states-len(self.active),
                    entry_errors=len(self.entry_errors),memory_bytes=self.memory)

    def key(self,u):return np.asarray(u,dtype=np.float64).tobytes()

    def guard(self):
        deadline(self.end)
        if self.started is not None:deadline(self.started+self.cfg['solver_seconds'])

    def values(self,u):
        self.guard();key=self.key(u)
        if key in self.cache:return self.cache[key]
        if key not in self.seen:
            if self.counts['parameter_evaluations']>=self.cfg['max_parameter_evaluations']:raise TimeoutError('parameter evaluation cap')
            self.counts['parameter_evaluations']+=1;self.seen.add(key)
        t=torch.tensor(self.theta.numpy()+self.radius*np.asarray(u),dtype=torch.float64)
        with torch.no_grad():
            logits=forward(self.l.policy,t,self.x,self.present,self.mask,self.counts)
            p=logits.softmax(-1);e=(p*self.reg).sum(1);high=(p*self.bad).sum(1)
            loss=float(policy_loss(self.l,self.b,t,self.counts))
        v=[float(logits[k,q]-logits[k,j]) for k,q,j in self.witness]
        v.extend(float(self.e0[k]-e[k]) for k in self.expected)
        v.extend(float(self.p0[k]-high[k]) for k in self.high)
        norm2=float(np.dot(u,u));v.extend((self.old_loss-loss,1-norm2,norm2-.0025))
        result=dict(constraints=np.asarray(v),loss=loss,minimum_constraint=min(v),logits=logits,p=p,e=e,high=high,theta=t)
        self.cache[key]=result
        # Cache values only for the latest point to avoid retaining 64 networks.
        if len(self.cache)>1:
            self.cache={key:result}
        return result

    def jacobian(self,u):
        self.guard();key=self.key(u)
        if key in self.jac_cache:return self.jac_cache[key]
        if self.counts['jacobian_evaluations']>=self.cfg['max_jacobian_evaluations']:raise TimeoutError('Jacobian evaluation cap')
        self.counts['jacobian_evaluations']+=1;values=self.values(u);theta=values['theta']
        jac=np.zeros((len(self.active),9,len(theta)),dtype=np.float64)
        block=self.cfg['analytic_derivative_block_legal_actions']
        with torch.no_grad():
            for begin in range(0,len(self.legal),block):
                self.guard();ids=self.legal[begin:begin+block];inp=self.inputs[ids[:,0],ids[:,1]]
                jj=legal_action_jacobian(theta,inp).numpy()
                jac[ids[:,0].numpy(),ids[:,1].numpy()]=jj
                self.counts['analytic_jacobian_legal_actions']+=len(ids)
        out=np.empty((self.m,len(theta)),dtype=np.float64);at=0
        for k,q,j in self.witness:out[at]=self.radius*(jac[k,q]-jac[k,j]);at+=1
        p=values['p'].numpy();reg=self.reg.numpy();bad=self.bad.numpy();ee=values['e'].numpy();pp=values['high'].numpy()
        for k in self.expected:out[at]=-self.radius*np.sum((p[k]*(reg[k]-ee[k]))[:,None]*jac[k],axis=0);at+=1
        for k in self.high:out[at]=-self.radius*np.sum((p[k]*(bad[k]-pp[k]))[:,None]*jac[k],axis=0);at+=1
        self.guard();t=theta.detach().requires_grad_(True);loss=policy_loss(self.l,self.b,t,self.counts)
        gradient=torch.autograd.grad(loss,t)[0];self.counts['autograd_calls']+=1
        out[at]=-self.radius*gradient.detach().numpy();out[at+1]=-2*np.asarray(u);out[at+2]=2*np.asarray(u)
        assert at+3==self.m and np.isfinite(out).all()
        self.jac_cache={key:out};return out

    def solve(self):
        self.started=monotonic()
        objective=lambda u:.5*float(np.dot(u-self.start,u-self.start))
        gradient=lambda u:np.asarray(u)-self.start
        result=minimize(objective,self.start,method='SLSQP',jac=gradient,
                        constraints=[dict(type='ineq',fun=lambda u:self.values(u)['constraints'],jac=self.jacobian)],
                        options=dict(maxiter=self.cfg['maxiter'],ftol=self.cfg['ftol'],disp=False))
        self.guard()
        return result
