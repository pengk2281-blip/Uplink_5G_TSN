"""Data-free checks on original tensor architecture; zero optimizer.step calls."""
import copy
import json
from time import monotonic
import numpy as np
import torch
from scipy.optimize import minimize
from rl_training.stage8c4n_learning import Learner
from .common import BASE,CONFIG,read,write
from .math_core import flat,forward,action_inputs,legal_action_jacobian
from .transaction import snapshot,restore,publish,new_audit,sampling_plan,digest,clone


def main():
    start=monotonic();config=read(CONFIG);torch.set_num_threads(1);names=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        names.append(name)
    c=read(BASE/'configs/stage8c4n.json');synthetic_publications=0
    for variant in ('B4','B5','B6'):
        live=Learner(variant,42,c)
        # Only a test instance receives fixture buffers and moments; no checkpoint.
        live.policy.register_buffer('test_buffer',torch.tensor([2.],dtype=torch.float64))
        live.value.register_buffer('test_buffer',torch.tensor([3.],dtype=torch.float64))
        for module,opt in ((live.policy,live.opt),(live.value,live.vopt)):
            for p in module.parameters():
                p.grad=torch.full_like(p,.03)
                opt.state[p]=dict(step=torch.tensor(3.),exp_avg=torch.full_like(p,.1),exp_avg_sq=torch.full_like(p,.2))
        live.optimizer_steps=3;live.teacher_exposures=256;live.value.eval()
        before=snapshot(live);plan,tail=sampling_plan(live,2560,7680)
        check(variant+' immutable original schedule has 40 positions and no live RNG mutation',len(plan)==40 and snapshot(live).fingerprint()==before.fingerprint())
        shadow=clone(live)
        check(variant+' optimizer deepcopy extra defaults removed exactly',snapshot(shadow).fingerprint()==before.fingerprint())
        with torch.no_grad():
            for p in shadow.policy.parameters():p.add_(.0001)
            if variant=='B4':
                for p in shadow.value.parameters():p.add_(.0002)
        for p in shadow.policy.parameters():
            shadow.opt.state[p]['step']+=1;shadow.opt.state[p]['exp_avg'].add_(.001)
        if variant=='B4':
            for p in shadow.value.parameters():shadow.vopt.state[p]['step']+=1
        shadow.rng.set_state(plan[0]['rng_after']);shadow.optimizer_steps+=1;shadow.teacher_exposures+=256
        candidate=snapshot(shadow)
        for stage in ('policy','value','opt','vopt','attrs','rng','global_rng'):
            audit=new_audit()
            try:
                publish(live,candidate,certified=True,parent_hash=before.fingerprint(),planned_rng_after=plan[0]['rng_after'],audit=audit,fault_after=stage)
                raise AssertionError('fault not raised')
            except RuntimeError:pass
            check(variant+' real tensor rollback after '+stage,snapshot(live).fingerprint()==before.fingerprint() and audit['rejected']==1 and audit['cursor']==1)
        audit=new_audit();publish(live,candidate,certified=False,parent_hash=before.fingerprint(),planned_rng_after=plan[0]['rng_after'],audit=audit)
        check(variant+' rejected complete candidate preserves live tensors and counters',snapshot(live).fingerprint()==before.fingerprint() and audit['rejected']==1)
        audit=new_audit();publish(live,candidate,certified=True,parent_hash=before.fingerprint(),planned_rng_after=plan[0]['rng_after'],audit=audit)
        synthetic_publications+=1
        check(variant+' publication matches full shadow fingerprint',snapshot(live).fingerprint()==candidate.fingerprint() and audit['accepted']==1)
        if variant!='B4':
            check(variant+' value and value optimizer are unchanged',digest(snapshot(live).payload['value'])==digest(before.payload['value']) and digest(snapshot(live).payload['vopt'])==digest(before.payload['vopt']))
        restore(live,before)
        check(variant+' final original synthetic state restored',snapshot(live).fingerprint()==before.fingerprint())

    learner=Learner('B4',42,c);theta=flat(learner.policy)
    x=torch.arange(2*9*27,dtype=torch.float64).reshape(2,9,27)/500
    present=torch.tensor([[True]*5+[False]*4,[True]*8+[False]])
    mask=torch.tensor([[True,False,True,False,True]+[False]*4,[False]*7+[True,False]])
    inputs=action_inputs(x,present);indices=torch.nonzero(mask,as_tuple=False)
    max_error=0.
    for nonzero in (False,True):
        t=theta.clone()
        if nonzero:t[2288:2304]=torch.arange(16,dtype=torch.float64)/50+.01
        analytic=legal_action_jacobian(t,inputs[indices[:,0],indices[:,1]])
        out=[]
        for i,j in indices:
            z=t.clone().requires_grad_(True);logit=forward(learner.policy,z,x,present,mask)[i,j]
            out.append(torch.autograd.grad(logit,z)[0])
        independent=torch.stack(out);error=float((analytic-independent).abs().max());max_error=max(error,max_error)
        check('analytic shared-parameter derivative versus autograd '+str(nonzero),torch.allclose(analytic,independent,atol=1e-10,rtol=1e-8))
        if not nonzero:check('zero readout correctly has zero hidden derivative',not bool(analytic[:,:2288].any()))
    # A present but masked candidate continues to affect original pooled features.
    a=forward(learner.policy,t,x,present,mask);changed=x.clone();changed[0,1]+=1
    b=forward(learner.policy,t,changed,present,mask)
    check('original pooling retains present illegal candidate information',not torch.equal(a[mask],b[mask]))
    result=minimize(lambda u:.5*np.dot(u-np.array([-1.,0.]),u-np.array([-1.,0.])),np.array([-1.,0.]),
                    method='SLSQP',jac=lambda u:u-np.array([-1.,0.]),
                    constraints=[dict(type='ineq',fun=lambda u:np.array([u[0]-.2,1-np.dot(u,u)]),
                                      jac=lambda u:np.array([[1.,0.],-2*u]))],
                    options=dict(maxiter=config['maxiter'],ftol=config['ftol'],disp=False))
    check('frozen SLSQP with analytic Jacobian solves known data-free constraint',result.success and np.allclose(result.x,[.2,0.],atol=1e-8))
    seconds=monotonic()-start;assert seconds<config['design_check_seconds']
    write('implementation_checks.json',dict(passed=True,checks=len(names),names=names,seconds=seconds,
           max_analytic_autograd_absolute_error=max_error,synthetic_original_architecture_publications=synthetic_publications,
           synthetic_SLSQP_calls=1,research_solver_calls=0,research_parameter_publications=0,
           optimizer_step_calls=0,Learner_update_calls=0,environment_replays=0,new_seeds=0,
           scope='no research traffic or checkpoint; only registered seed42 original architecture tensor fixtures'))
    print(json.dumps(dict(passed=True,checks=len(names),seconds=seconds,max_analytic_autograd_absolute_error=max_error),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
