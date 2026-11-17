"""Scratch tensor implementation; no Learner/optimizer/event imports."""
import torch
from .common import SIZES

COUNTS={'network_forward_batches':0,'network_forward_state_occurrences':0,'static_autograd_calls':0}


def forward(theta,x,present,mask):
    COUNTS['network_forward_batches']+=1;COUNTS['network_forward_state_occurrences']+=len(x)
    pool=(x*present.unsqueeze(-1)).sum(1)/present.sum(1).unsqueeze(-1)
    u=torch.cat((x,pool.unsqueeze(1).expand(-1,x.shape[1],-1)),dim=-1)
    a=torch.tanh(torch.nn.functional.linear(u,theta[:1728].view(32,54),theta[1728:1760]))
    h=torch.tanh(torch.nn.functional.linear(a,theta[1760:2272].view(16,32),theta[2272:2288]))
    logits=torch.nn.functional.linear(h,theta[2288:2304].view(1,16),theta[2304:2305]).squeeze(-1)
    return logits.masked_fill(~mask,-torch.inf)


def cost(logits,rho,weight):
    return ((logits.softmax(-1)*rho).sum(-1)*weight).mean()


def ce(logits,target,weight):
    return (torch.nn.functional.cross_entropy(logits,target,reduction='none')*weight).mean()


def ppo(logits,action,oldlogp,adv,c):
    dist=torch.distributions.Categorical(logits=logits)
    ratio=(dist.log_prob(action)-oldlogp).exp()
    return -torch.minimum(ratio*adv,ratio.clamp(1-c['clip'],1+c['clip'])*adv).mean()-c['entropy']*dist.entropy().mean()


def combine(variant,lam,own,sa,sb,pol):
    return pol+lam*.5*(own+sa) if variant=='B4' else .5*(sa+sb) if variant=='B5' else .5*(own+sa)


def clipped(g,maxnorm):
    parts=g.split(SIZES);norm=torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p,2) for p in parts]),2)
    scale=torch.clamp(maxnorm/(norm+1e-6),max=1.)
    return g*scale,float(norm),float(scale)


def adam(g,m,v,step,group):
    b1,b2=group['betas'];nm=m.clone().lerp_(g,1-b1);nv=v.clone().mul_(b2).addcmul_(g,g,value=1-b2)
    return torch.zeros_like(g).addcdiv_(nm,nv.sqrt()/((1-b2**step)**.5)+group['eps'],value=-group['lr']/(1-b1**step))
