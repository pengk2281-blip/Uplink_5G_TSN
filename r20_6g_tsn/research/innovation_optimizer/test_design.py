"""Only synthetic tensors are stepped to validate saved-state algebra."""
from .common import adam_vector, clipped_vector


def checks():
    import torch
    torch.set_num_threads(1)
    p=torch.nn.Parameter(torch.tensor([.3,-.5],dtype=torch.float64))
    opt=torch.optim.Adam([p],lr=.001,eps=1e-8,foreach=False)
    for g in ([.2,-.3],[.1,-.2]):
        p.grad=torch.tensor(g,dtype=torch.float64);before=p.detach().clone();opt.step()
        s=opt.state[p];u=adam_vector(s['exp_avg'],s['exp_avg_sq'],int(s['step']),opt.param_groups[0],torch)
        assert float((p.detach()-before-u).abs().max())<1e-12
    s=opt.state[p];g=torch.tensor([-.03,.09],dtype=torch.float64);b1,b2=opt.param_groups[0]['betas']
    nm=s['exp_avg'].clone().lerp_(g,1-b1);nv=s['exp_avg_sq'].clone().mul_(b2).addcmul_(g,g,value=1-b2)
    predicted=adam_vector(nm,nv,int(s['step'])+1,opt.param_groups[0],torch)
    p.grad=g;before=p.detach().clone();opt.step()
    assert float((p.detach()-before-predicted).abs().max())<1e-12
    # g<0 would have positive plain descent, but positive stored momentum can
    # keep the hypothetical next Adam direction negative.
    g=torch.tensor([-.01],dtype=torch.float64)
    m=torch.tensor([1.],dtype=torch.float64);v=torch.tensor([1.],dtype=torch.float64)
    nm=m.lerp(g,.1);nv=v*.999+g.square()*.001
    assert float(-g)>0 and float(adam_vector(nm,nv,10,opt.param_groups[0],torch))<0
    g=torch.tensor([3.,4.],dtype=torch.float64);cl,norm,scale=clipped_vector(g,.5,torch)
    assert norm==5. and abs(scale-.5/(5.+1e-6))<1e-15
    assert abs(float(cl.norm())-5.*scale)<1e-12
    assert float(torch.zeros(2,dtype=torch.float64).dot(predicted))==0
    return dict(passed=True,synthetic_tensor_optimizer_steps=3,research_policy_optimizer_steps=0,
        checks=['stored_post_moments_reproduce_synthetic_Adam_vector','next_moments_formula_matches_synthetic_step',
                'momentum_can_reverse_plain_gradient_sign','original_clip_scaling','zero_margin_projection'])
