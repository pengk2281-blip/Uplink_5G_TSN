def checks(c):
    import numpy as np
    from rl_training.stage8c4n_learning import torch,Policy,pack,phash
    from .common import margin_changes
    # No first-order violation at t=0, but every nonzero finite step worsens -t^2.
    t=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
    assert float(torch.autograd.grad(-t*t,t)[0])==0 and -(.25**2)<-c['finite_tolerance']
    policy=Policy(42);before=phash(policy)
    row=dict(features=[[0.]*27,[1.]*27],mask=[True,True],target=0,weight=1.)
    x,p,m=pack([row]);params={k:v.detach().clone() for k,v in policy.named_parameters()}
    z=policy(x,p,m).detach();zz=torch.func.functional_call(policy,params,(x,p,m)).detach()
    assert torch.equal(z,zz)
    params['net.4.weight']=params['net.4.weight']+.01
    torch.func.functional_call(policy,params,(x,p,m))
    assert before==phash(policy) and all(q.grad is None for q in policy.parameters())
    r=.02;unit=np.array([.3,.4]);assert np.max(np.abs(.5*r*unit-[.003,.004]))<1e-15
    pairs=[dict(occurrences=[dict(config='prospective-v2/dev-normal')])]
    s=margin_changes(np.array([0.]),np.array([-1e-8]),np.array([0.]),pairs,c)
    assert s['decreased_pairs']==1 and not s['finite_pass']
    return dict(passed=True,checks=['curvature_counterexample','zero_functional_perturbation_identity',
        'functional_probe_preserves_original_policy','original_step_scale_reconstruction','finite_gate_rejects_margin_decrease'])
