"""Synthetic implementation verification; no original-state evaluation."""
import numpy as np
from . import torch_impl as ti,numpy_impl as ni
from .common import choose,gates


def check():
    ti.torch.set_num_threads(1)
    x=np.sin(np.arange(5*9*27).reshape(5,9,27)/19.)
    present=np.ones((5,9),dtype=bool);present[0,6:]=False
    mask=present.copy();mask[0,1:]=False;mask[1,3:]=False;mask[2,0]=False
    rho=np.tile(np.arange(9)/8.,(5,1));rho[0]=0;rho[3]=0;rho[~mask]=0
    target=np.array([0,0,1,0,0]);weight=np.array([1.,.1,1.,1.,.1])
    errors=[];cases=[]
    T=lambda a:ti.torch.tensor(a)
    for zero in (True,False):
        theta=.05*np.sin(np.arange(2305)/17.)
        if zero:theta[2288:]=0
        th=T(theta).requires_grad_(True)
        tz=ti.forward(th,T(x),T(present),T(mask));nz,tape=ni.forward(theta,x,present,mask)
        assert np.allclose(tz.detach().numpy(),nz,atol=1e-12,rtol=1e-10)
        for kind in ('R','CE','PPO'):
            if kind=='R':tv=ti.cost(tz,T(rho),T(weight));nv,dl=ni.cost(nz,mask,rho,weight)
            elif kind=='CE':tv=ti.ce(tz,T(target),T(weight));nv,dl=ni.ce(nz,mask,target,weight)
            else:
                c={'clip':.2,'entropy':.01};_,lp=ni.probability(nz,mask)
                old=lp[np.arange(5),target]-np.log(np.array([1.,1.4,.6,1.4,.6]));adv=np.array([1.,1.,-1.,-1.,1.])
                tv=ti.ppo(tz,T(target),T(old),T(adv),c);nv,dl=ni.ppo(nz,mask,target,old,adv,c)
            tg=ti.torch.autograd.grad(tv,th,retain_graph=True)[0].numpy();ng=ni.backprop(theta,tape,dl)
            error=float(np.max(np.abs(tg-ng)));errors.append(error)
            assert abs(float(tv)-nv)<1e-12 and np.allclose(tg,ng,atol=1e-12,rtol=1e-9)
            cases.append(dict(zero_readout=zero,kind=kind,maximum_gradient_error=error))
        assert np.all(dl[~mask]==0)
    # Deterministic finite differences include each parameter layer.
    indices=(0,1727,1728,1760,2272,2288,2304);eps=1e-6
    nz,tape=ni.forward(theta,x,present,mask);_,dl=ni.cost(nz,mask,rho,weight);analytic=ni.backprop(theta,tape,dl)
    fd=[]
    for j in indices:
        hi=theta.copy();lo=theta.copy();hi[j]+=eps;lo[j]-=eps
        h,_=ni.forward(hi,x,present,mask);l,_=ni.forward(lo,x,present,mask)
        numerical=(ni.cost(h,mask,rho,weight)[0]-ni.cost(l,mask,rho,weight)[0])/(2*eps)
        fd.append(abs(numerical-analytic[j]));assert fd[-1]<1e-8
    # Clip and historical Adam moments independently; nonzero history and clipped norm.
    g=np.cos(np.arange(2305)/13.);m=.01*np.sin(np.arange(2305)/11.);v=.002+np.arange(2305)*1e-6
    group={'betas':(.9,.999),'lr':.001,'eps':1e-8}
    cg,n,s=ti.clipped(T(g),.5);td=ti.adam(cg,T(m),T(v),121,group).numpy()
    nd,ncg,nn,ns=ni.adam(g,m,v,121,group,.5)
    assert np.allclose(td,nd,atol=1e-14,rtol=1e-10) and np.allclose(cg.numpy(),ncg,atol=1e-14)
    metadata={'actions':['p2','p1','idle'],'mask':[True,True,True],'deadlines':{'p2':10,'p1':5}}
    assert choose(np.array([1.,1.,0.,-np.inf,-np.inf,-np.inf,-np.inf,-np.inf,-np.inf]),metadata)==1
    metadata['deadlines']['p2']=5
    assert choose(np.array([1.,1.,0.,-np.inf,-np.inf,-np.inf,-np.inf,-np.inf,-np.inf]),metadata)==1
    # Full-tie and singleton static costs have exactly zero gradient.
    z=T(np.array([[1.,2.,-np.inf],[1.,-np.inf,-np.inf]])).requires_grad_(True)
    assert float(ti.cost(z,T(np.zeros((2,3))),T(np.ones(2))))==0
    assert not ti.torch.autograd.grad(ti.cost(z,T(np.zeros((2,3))),T(np.ones(2))),z)[0].any()
    sg={'all':{'counts':{'original_error':2,'corrected_to_zero':0,'regret_increased':0,'mask_error':0,'H_error':0,'last_error':0,'retry_error':0},'original_error_G_sum':'2','candidate_error_G_sum':'2'}}
    pg={'all':{'margin_violations':0}};o={k:{'total':0.} for k in ('original_after','original_before','proposed_after','proposed_before')}
    gg=gates(sg,pg,o,0.,1.)
    assert not gg['corrects_at_least_one_original_error'] and not gg['original_error_G_sum_strictly_decreases'] and not gg['displacement_not_degenerate']
    return dict(passed=True,original_states_evaluated=0,gradient_cases=cases,synthetic_autograd_calls=7,parameter_finite_differences=len(fd),
                maximum_finite_difference_error=max(fd),maximum_chain_rule_error=max(errors),
                scratch_Adam_comparison_passed=True,exact_tie_cases=2,zero_cost_cases=2,zero_update_and_unchanged_error_rejected=True,
                torch_synthetic_counts=ti.COUNTS,numpy_synthetic_counts=ni.COUNTS,optimizer_step_calls=0,checkpoint_saves=0)


if __name__=='__main__':
    import json
    print(json.dumps(check(),sort_keys=True))
