"""Original functional network/loss and analytic Linear/Tanh chain rule."""
import copy
import torch
from rl_training.stage8c4n_learning import ce


def flat(module):return torch.cat([p.detach().reshape(-1) for p in module.parameters()])


def named(module,theta):
    result={};offset=0
    for key,p in module.named_parameters():
        result[key]=theta[offset:offset+p.numel()].reshape(p.shape);offset+=p.numel()
    assert offset==len(theta)
    return result


def forward(module,theta,x,p,mask=None,counts=None):
    if counts is not None:
        key='value' if mask is None else 'policy'
        counts[key+'_forward_batches']+=1;counts[key+'_forward_states']+=len(x)
    args=(x,p) if mask is None else (x,p,mask)
    return torch.func.functional_call(module,named(module,theta),args)


def policy_loss(learner,b,theta,counts=None):
    c=learner.config;v=learner.variant;i=b['idx'];d=b['ids']
    sa=ce(forward(learner.policy,theta,b['dx'][d],b['dp'][d],b['dm'][d],counts),b['dt'][d],b['dw'][d])
    if v=='B5':
        s=b['second'];sb=ce(forward(learner.policy,theta,b['dx'][s],b['dp'][s],b['dm'][s],counts),b['dt'][s],b['dw'][s])
        return .5*(sa+sb)
    logits=forward(learner.policy,theta,b['x'][i],b['p'][i],b['mask'][i],counts);own=ce(logits,b['t'][i],b['w'][i])
    if v=='B6':return .5*(own+sa)
    dist=torch.distributions.Categorical(logits=logits)
    ratio=(dist.log_prob(b['action'][i])-b['oldlogp'][i]).exp();clipped=ratio.clamp(1-c['clip'],1+c['clip'])
    ppo=-torch.minimum(ratio*b['adv'][i],clipped*b['adv'][i]).mean()-c['entropy']*dist.entropy().mean()
    return ppo+b['lam']*.5*(own+sa)


def value_loss(learner,b,theta,counts=None):
    i=b['idx'];pred=forward(learner.value,theta,b['x'][i],b['p'][i],counts=counts)
    return learner.config['value_coef']*(pred-b['targetv'][i]).square().mean()


def predict_adam(module,optimizer,gradient,max_grad_norm):
    # Apply clipping on a copy exactly as the original Learner does. No step.
    shadow=copy.deepcopy(module);offset=0
    for p in shadow.parameters():
        p.grad=gradient[offset:offset+p.numel()].reshape(p.shape).clone();offset+=p.numel()
    norm=float(torch.nn.utils.clip_grad_norm_(shadow.parameters(),max_grad_norm))
    clipped=torch.cat([p.grad.reshape(-1) for p in shadow.parameters()])
    delta=[];states=[];offset=0
    assert len(optimizer.param_groups)==1
    group=optimizer.param_groups[0];beta1,beta2=group['betas']
    assert group['weight_decay']==0 and not group['amsgrad'] and not group.get('maximize',False)
    for p in module.parameters():
        old=optimizer.state.get(p,{})
        step=int(old['step'])+1 if old else 1
        g=clipped[offset:offset+p.numel()].reshape(p.shape);offset+=p.numel()
        m=old.get('exp_avg',torch.zeros_like(p)).clone().lerp_(g,1-beta1)
        vv=old.get('exp_avg_sq',torch.zeros_like(p)).clone().mul_(beta2).addcmul_(g,g,value=1-beta2)
        dd=torch.zeros_like(m).addcdiv_(m,vv.sqrt()/(1-beta2**step)**.5+group['eps'],value=-group['lr']/(1-beta1**step))
        delta.append(dd.reshape(-1));states.append(dict(step=(old['step'].clone()+1) if old else torch.tensor(float(step),dtype=torch.float32),exp_avg=m,exp_avg_sq=vv))
    return torch.cat(delta),states,norm,clipped


def install_prediction(module,optimizer,theta,states):
    offset=0
    with torch.no_grad():
        for p,state in zip(module.parameters(),states):
            p.copy_(theta[offset:offset+p.numel()].reshape(p.shape));offset+=p.numel();p.grad=None
            optimizer.state[p]=copy.deepcopy(state)
    assert offset==len(theta)


def action_inputs(x,present):
    pool=(x*present.unsqueeze(-1)).sum(1)/present.sum(1).unsqueeze(-1)
    return torch.cat((x,pool.unsqueeze(1).expand(-1,x.shape[1],-1)),dim=-1)


def legal_action_jacobian(theta,inputs):
    """Shape [legal actions,2305], exact chain rule at original hidden values."""
    w1=theta[:1728].reshape(32,54);b1=theta[1728:1760]
    w2=theta[1760:2272].reshape(16,32);b2=theta[2272:2288]
    w3=theta[2288:2304]
    h1=torch.tanh(torch.nn.functional.linear(inputs,w1,b1))
    h2=torch.tanh(torch.nn.functional.linear(h1,w2,b2))
    d2=(1-h2.square())*w3;d1=(d2@w2)*(1-h1.square())
    return torch.cat(((d1.unsqueeze(-1)*inputs.unsqueeze(-2)).flatten(1),d1,
                      (d2.unsqueeze(-1)*h1.unsqueeze(-2)).flatten(1),d2,h2,torch.ones((len(inputs),1),dtype=theta.dtype)),dim=1)
