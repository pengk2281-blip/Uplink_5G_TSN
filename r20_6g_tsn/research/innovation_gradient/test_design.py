"""Counterexamples validate signs and the symmetry identity, without updates."""
from math import log
from .common import flatgrad, cosine, memory_hash


def checks():
    from rl_training.stage8c4n_learning import torch, Policy, Learner, pack, ce
    torch.set_num_threads(1)
    t=torch.tensor(-1.,dtype=torch.float64,requires_grad=True)
    logits=torch.stack((t,t*0)).reshape(1,2)
    g=torch.autograd.grad(ce(logits,torch.tensor([0]),torch.ones(1,dtype=torch.float64)),t)[0]
    assert -float(g)>0
    # Same scalar decision, one target0 and three target1 records: global
    # negative CE gradient harms the first record although its own signal helps.
    t=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
    logits=torch.stack((t,t*0)).reshape(1,2).expand(4,-1)
    g=torch.autograd.grad(ce(logits,torch.tensor([0,1,1,1]),torch.ones(4,dtype=torch.float64)),t)[0]
    assert -float(g)<0
    a=torch.tensor([1.,0.],dtype=torch.float64);z=torch.zeros_like(a)
    assert cosine(a,z) is None and cosine(a,a)==1.
    p=Policy(42)
    row=dict(features=[[0.]*27,[0.]*27,[1.]*27],mask=[True]*3,target=0,weight=1.)
    x,present,mask=pack([row]);logits=p(x,present,mask);params=tuple(p.parameters())
    lp=-logits.log_softmax(-1)[0,0]
    lc=-torch.logsumexp(logits.log_softmax(-1)[0,:2],0)
    gp=flatgrad(lp,params,torch,True);gc=flatgrad(lc,params,torch,True)
    assert abs(float((lp-lc).detach())-log(2))<1e-12 and float((gp-gc).abs().max())<1e-12
    zero=flatgrad(logits[0,0]-logits[0,0],params,torch)
    assert float(zero.norm())==0
    learner=Learner('B5',42,dict(learning_rate=.001,adam_eps=1e-8))
    before=memory_hash(learner,torch)
    ll=learner.policy(x,present,mask)
    flatgrad(ce(ll,torch.tensor([0]),torch.ones(1,dtype=torch.float64)),tuple(learner.policy.parameters()),torch)
    assert before==memory_hash(learner,torch) and all(p.grad is None for p in learner.policy.parameters())
    return dict(passed=True,checks=['self_CE_correct_margin_sign','aggregated_CE_interference_counterexample',
        'zero_margin_and_undefined_cosine','identical_feature_class_CE_gradient_identity','autograd_has_no_memory_or_grad_buffer_updates'])
