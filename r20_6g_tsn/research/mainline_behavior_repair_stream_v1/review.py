"""Independent fixture and constraint graph; no import of execution fixture/math functions."""
from fractions import Fraction as F
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from rl_training.stage8c4n_learning import Learner,ce
from ..mainline_behavior_repair_trial_v1.constructor import Constructor
from ..mainline_behavior_repair_trial_v1 import constructor as original
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from .constructor import StreamedConstructor
from .common import ROOT,OUT,CONFIG,read,write,verify,deadline


def independent_forward(l,theta,x,p,mask):
    named={};offset=0
    for name,v in l.policy.named_parameters():
        named[name]=theta[offset:offset+v.numel()].view_as(v);offset+=v.numel()
    return torch.func.functional_call(l.policy,named,(x,p,mask))


def loss(l,t,b):
    z=independent_forward(l,t,b['dx'][b['ids']],b['dp'][b['ids']],b['dm'][b['ids']])
    static=ce(z,b['dt'][b['ids']],b['dw'][b['ids']])
    if l.variant=='B5':
        z=independent_forward(l,t,b['dx'][b['second']],b['dp'][b['second']],b['dm'][b['second']])
        return (static+ce(z,b['dt'][b['second']],b['dw'][b['second']]))/2
    i=b['idx'];z=independent_forward(l,t,b['x'][i],b['p'][i],b['mask'][i])
    own=ce(z,b['t'][i],b['w'][i])
    if l.variant=='B6':return (own+static)/2
    distribution=torch.distributions.Categorical(logits=z)
    ratio=torch.exp(distribution.log_prob(b['action'][i])-b['oldlogp'][i])
    clip=torch.clamp(ratio,1-l.config['clip'],1+l.config['clip'])
    ppo=-torch.minimum(ratio*b['adv'][i],clip*b['adv'][i]).mean()-l.config['entropy']*distribution.entropy().mean()
    return ppo+(own+static)*b['lam']/2


def independent_fixture(variant,head,config):
    l=Learner(variant,42,config)
    theta=torch.cat([p.detach().flatten() for p in l.policy.parameters()])
    if head=='nonzero':theta[2288:2304]=torch.linspace(.07,-.09,16,dtype=torch.float64)
    x=torch.arange(4*9*27,dtype=torch.float64).view(4,9,27).remainder(101)/128
    present=torch.tensor([[1]*5+[0]*4,[1]*8+[0],[1]*9,[1]*7+[0]*2],dtype=torch.bool)
    mask=torch.tensor([[1,0,1,0,1]+[0]*4,[0]*7+[1,0],[1,1]+[0]*7,[0,1,0,1]+[0]*5],dtype=torch.bool)
    score=[['1','0','1','0','4/5']+['0']*4,['0']*7+['1','0'],['1']*9,['0','1','0','9/10']+['0']*5]
    meta=[dict(mask=mask[k].tolist(),actions=[str(i) for i in range(9)],guidance=score[k],
               deadlines={str(i):8-i for i in range(9)},critical=k!=3) for k in range(4)]
    target=torch.tensor([0,7,0,1]);idx=torch.tensor([0,1,2,3]);ids=torch.tensor([3,1,2,0])
    b=dict(dx=x,dp=present,dm=mask,dt=target,dw=torch.tensor([1,2,1,3],dtype=torch.float64),
           x=x,p=present,mask=mask,t=target,w=torch.ones(4,dtype=torch.float64),
           idx=idx,ids=ids,second=torch.tensor([2,0,1,3]),lam=.52,
           action=torch.tensor([4,7,0,3]),adv=torch.tensor([-1,.5,.2,1],dtype=torch.float64))
    with torch.no_grad():
        old=independent_forward(l,theta,x,present,mask)
        b['oldlogp']=torch.distributions.Categorical(logits=old).log_prob(b['action'])
        before=float(loss(l,theta,b))
    delta=torch.zeros_like(theta);delta[2288:2304]=torch.linspace(.003,.006,16,dtype=torch.float64);delta[24]=.0008
    return l,b,meta,theta,delta,old.numpy(),before


def graph(l,b,meta,theta,radius,u,old_loss,oldlogits):
    t=theta+radius*u
    active=[];witness=[];expect=[];high=[];risk=[];hflag=[]
    for i,row in enumerate(meta):
        legal=[j for j in range(9) if row['mask'][j]]
        g=[F(s) for s in row['guidance']];rr=[max(g[j] for j in legal)-g[j] for j in legal]
        if min(rr)==max(rr):continue
        top=max(oldlogits[i,j] for j in legal)
        a=sorted((j for j in legal if oldlogits[i,j]==top),key=lambda j:(row['deadlines'][row['actions'][j]],row['actions'][j]))[0]
        safe=[j for j in legal if g[j]>=g[a]]
        q=sorted(safe,key=lambda j:(-oldlogits[i,j],row['deadlines'][row['actions'][j]],row['actions'][j]))[0]
        k=len(active);active.append(i)
        witness.extend((k,q,j) for j in legal if g[j]<g[a])
        best=max(g[j] for j in legal)
        risk.append([float(best-g[z]) if z in legal else 0. for z in range(9)])
        hflag.append([float((max(g[j] for j in legal)-g[z])>F(1,20)) if z in legal else 0. for z in range(9)])
        if row['critical']:
            expect.append(k)
            if min(rr)<=F(1,20)<max(rr):high.append(k)
    # The selected layout and risk arrays are constructed independently above.
    z=independent_forward(l,t,b['dx'][active],b['dp'][active],b['dm'][active])
    r=torch.tensor(risk,dtype=torch.float64);h=torch.tensor(hflag,dtype=torch.float64)
    p=z.softmax(-1);pold=torch.tensor(oldlogits[active],dtype=torch.float64).softmax(-1)
    rows=[z[k,q]-z[k,j] for k,q,j in witness]
    rows += [(pold[k]*r[k]).sum()-(p[k]*r[k]).sum() for k in expect]
    rows += [(pold[k]*h[k]).sum()-(p[k]*h[k]).sum() for k in high]
    rows += [old_loss-loss(l,t,b),1-(u*u).sum(),(u*u).sum()-.0025]
    return torch.stack(rows)


def main():
    start=monotonic();cfg=read(CONFIG);end=start+cfg['review_seconds']
    entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external'])
    execution=read(OUT/'implementation_checks.json');assert execution['passed']
    torch.set_num_threads(1);learn=read(ROOT/cfg['original_learning_config']);c=read(ROOT/cfg['original_trial_config'])
    initial_rng=torch.random.get_rng_state().clone();checks=0;records=[];maximum=0.
    def denied(*a,**k):raise AssertionError('No solver, checkpoint read, or update permitted')
    with patch.object(original,'minimize',side_effect=denied) as solver,patch('torch.load',side_effect=denied) as load:
        for v in cfg['variants']:
            for head in cfg['head_fixture_modes']:
                deadline(end)
                l,b,meta,theta,delta,old,old_loss=independent_fixture(v,head,learn)
                l.update=l.opt.step=l.vopt.step=denied
                before=snapshot(l).fingerprint()
                ctr=dict(policy_forward_batches=0,policy_forward_states=0,autograd_calls=0,parameter_evaluations=0,
                         jacobian_evaluations=0,analytic_jacobian_legal_actions=0)
                obj=StreamedConstructor(l,b,meta,theta,delta,old,old_loss,c,ctr,end)
                points=[torch.tensor(obj.start.copy()),torch.tensor(obj.start.copy())*.5]
                points[1][100]=.007
                point_errors=[]
                for point in points:
                    fn=lambda u:graph(l,b,meta,theta,obj.radius,u,old_loss,old)
                    ref=fn(point).detach();actual=torch.tensor(obj.values(point.numpy())['constraints'])
                    assert torch.allclose(ref,actual,atol=cfg['independent_derivative_atol'],rtol=cfg['independent_derivative_rtol']);checks+=1
                    refjac=torch.autograd.functional.jacobian(fn,point)
                    actualjac=torch.tensor(obj.jacobian(point.numpy()))
                    assert torch.allclose(refjac,actualjac,atol=cfg['independent_derivative_atol'],rtol=cfg['independent_derivative_rtol']);checks+=1
                    error=float(torch.max(torch.abs(actualjac-refjac)));maximum=max(maximum,error);point_errors.append(error)
                assert snapshot(l).fingerprint()==before;checks+=1
                records.append(dict(variant=v,head=head,all_constraint_rows_independently_rebuilt=True,
                                    max_errors=point_errors,parameters=len(theta),constraints=obj.m))
        assert solver.call_count==load.call_count==0;checks+=1
    assert torch.equal(initial_rng,torch.random.get_rng_state());checks+=1
    # Confirm numerical records cover all six registered method/head fixture combinations.
    assert {(r['variant'],r['head']) for r in execution['cases']}=={(v,h) for v in cfg['variants'] for h in cfg['head_fixture_modes']};checks+=1
    assert execution['max_dense_streamed_absolute_error']==0 and all(p['bitwise_equal'] for r in execution['cases'] for p in r['points']);checks+=1
    verify(entry['bindings'],entry['external']);deadline(end)
    write('review.json',dict(passed=True,checks=checks,cases=records,independent_implementation=True,
          max_independent_autograd_absolute_error=maximum,original_architecture_unchanged=True,
          original_files_unchanged=True,synthetic_only=True,solver_calls=0,research_parameter_points=0,
          training_updates=0,seconds=monotonic()-start))
    print(dict(passed=True,checks=checks,max_error=maximum,seconds=monotonic()-start))


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        write('review_failure.json',dict(passed=False,type=type(exc).__name__,message=str(exc),scientific_trial_started=False))
        raise
