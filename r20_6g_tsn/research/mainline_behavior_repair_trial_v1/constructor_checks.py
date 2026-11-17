"""Full nonlinear constraint Jacobian versus independent tensor autograd."""
from time import monotonic
import torch
from rl_training.stage8c4n_learning import Learner
from ..mainline_boundary_attribution.run import calculate
from .common import BASE,CONFIG,read,write
from .constructor import Constructor
from .math_core import flat,forward
from .worker import initial_counts


def main():
    start=monotonic();torch.set_num_threads(1);cfg=read(CONFIG);c=read(BASE/'configs/stage8c4n.json')
    l=Learner('B5',42,c);theta=flat(l.policy)
    x=torch.arange(2*9*27,dtype=torch.float64).reshape(2,9,27)/500
    present=torch.tensor([[True]*5+[False]*4,[True]*8+[False]])
    mask=torch.tensor([[True,False,True,False,True]+[False]*4,[False]*7+[True,False]])
    b=dict(dx=x,dp=present,dm=mask,dt=torch.tensor([0,7]),dw=torch.ones(2,dtype=torch.float64),
           idx=torch.tensor([0,1]),ids=torch.tensor([0,1]),second=torch.tensor([1,0]),lam=1.)
    meta=[dict(actions=['a'+str(i) for i in range(9)],mask=mask[k].tolist(),guidance=['1' if j==(0 if k==0 else 7) else '0' for j in range(9)],
               deadlines={'a'+str(i):i for i in range(9)},critical=True) for k in range(2)]
    with torch.no_grad():old=forward(l.policy,theta,x,present,mask).numpy();loss=float(calculate(l,b,'B5',c,theta)['total'])
    delta=torch.zeros_like(theta);delta[2288:2304]=torch.linspace(.002,.005,16,dtype=torch.float64)
    counts=initial_counts();obj=Constructor(l,b,meta,theta,delta,old,loss,cfg,counts,start+120)
    def reference(u):
        t=theta+obj.radius*u;zz=forward(l.policy,t,obj.x,obj.present,obj.mask);p=zz.softmax(-1)
        ee=(p*obj.reg).sum(1);pp=(p*obj.bad).sum(1)
        result=[zz[k,q]-zz[k,j] for k,q,j in obj.witness]
        result.extend(obj.e0[k]-ee[k] for k in obj.expected);result.extend(obj.p0[k]-pp[k] for k in obj.high)
        target=calculate(l,b,'B5',c,t)['total'];result.extend((loss-target,1-u.square().sum(),u.square().sum()-.0025))
        return torch.stack(result)
    max_error=0.
    points=[torch.tensor(obj.start),torch.tensor(obj.start)*.5]
    points[1][0]=.01
    for point in points:
        expected=torch.autograd.functional.jacobian(reference,point)
        actual=torch.tensor(obj.jacobian(point.numpy()))
        max_error=max(max_error,float((actual-expected).abs().max()))
        assert torch.allclose(actual,expected,atol=1e-10,rtol=1e-8)
        assert torch.allclose(torch.tensor(obj.values(point.numpy())['constraints']),reference(point).detach(),atol=1e-10,rtol=1e-8)
    write('constructor_checks.json',dict(passed=True,checks=4,fixture_parameter_points=2,seconds=monotonic()-start,
          max_constraint_Jacobian_absolute_error=max_error,nonlinear_risk_witness_loss_radius_values_and_derivatives_verified=True,
          new_solver_calls=0,research_parameter_points=0,research_updates=0,environment_replays=0,
          scope='original seed42 architecture, data-free shape fixtures; no business scenario'))
    print(dict(passed=True,checks=4,max_error=max_error),flush=True)


if __name__=='__main__':main()
