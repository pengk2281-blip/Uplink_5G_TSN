"""Independent forward, explicit chain rule and scalar loss formulation."""
import numpy as np
import math
from .common import SIZES

COUNTS={'network_forward_batches':0,'network_forward_state_occurrences':0,'manual_backprop_calls':0}


def forward(theta,x,present,mask):
    COUNTS['network_forward_batches']+=1;COUNTS['network_forward_state_occurrences']+=len(x)
    pool=np.sum(x*present[:,:,None],axis=1)/np.sum(present,axis=1)[:,None]
    u=np.concatenate((x,np.repeat(pool[:,None,:],x.shape[1],axis=1)),axis=2)
    a=np.tanh(u@theta[:1728].reshape(32,54).T+theta[1728:1760])
    h=np.tanh(a@theta[1760:2272].reshape(16,32).T+theta[2272:2288])
    z=(h@theta[2288:2304])+theta[2304]
    return np.where(mask,z,-np.inf),(u,a,h)


def probability(z,mask):
    maximum=np.max(z,axis=1,keepdims=True);e=np.exp(z-maximum)
    denominator=np.sum(e,axis=1,keepdims=True)
    logp=z-maximum-np.log(denominator)
    return e/denominator,logp


def backprop(theta,tape,dl):
    COUNTS['manual_backprop_calls']+=1
    u,a,h=tape;flat=dl.reshape(-1)
    gw3=h.reshape(-1,16).T@flat;gb3=np.sum(dl)
    dz2=(dl[:,:,None]*theta[2288:2304])*(1-h*h)
    gw2=dz2.reshape(-1,16).T@a.reshape(-1,32);gb2=dz2.sum(axis=(0,1))
    dz1=(dz2@theta[1760:2272].reshape(16,32))*(1-a*a)
    gw1=dz1.reshape(-1,32).T@u.reshape(-1,54);gb1=dz1.sum(axis=(0,1))
    return np.concatenate((gw1.ravel(),gb1,gw2.ravel(),gb2,gw3,[gb3]))


def cost(z,mask,rho,weight):
    p,_=probability(z,mask);expected=np.sum(p*rho,axis=1)
    value=np.sum(weight*expected)/len(z)
    return float(value),weight[:,None]*p*(rho-expected[:,None])/len(z)


def ce(z,mask,target,weight):
    p,lp=probability(z,mask);residual=p.copy();residual[np.arange(len(z)),target]-=1
    return float(np.sum(-weight*lp[np.arange(len(z)),target])/len(z)),residual*weight[:,None]/len(z)


def ppo(z,mask,action,oldlogp,adv,c):
    p,lp=probability(z,mask);safe_lp=np.where(mask,lp,0.)
    ratio=np.exp(lp[np.arange(len(z)),action]-oldlogp)
    entropy=-np.sum(p*safe_lp,axis=1)
    value=-np.sum(np.minimum(ratio*adv,np.clip(ratio,1-c['clip'],1+c['clip'])*adv))/len(z)-c['entropy']*np.sum(entropy)/len(z)
    active=~(((adv>=0)&(ratio>1+c['clip']))|((adv<0)&(ratio<1-c['clip'])))
    indicator=np.zeros_like(p);indicator[np.arange(len(z)),action]=1.
    dl=-(active*adv*ratio)[:,None]*(indicator-p)/len(z)
    dl+=c['entropy']*p*(safe_lp+entropy[:,None])/len(z)
    return float(value),np.where(mask,dl,0.)


def adam(g,m,v,step,group,maxnorm):
    boundaries=np.cumsum((0,)+SIZES)
    norms=[math.sqrt(math.fsum(float(x)*float(x) for x in g[boundaries[i]:boundaries[i+1]])) for i in range(6)]
    norm=math.sqrt(math.fsum(x*x for x in norms));scale=min(1.,maxnorm/(norm+1e-6));cg=g*scale
    b1,b2=group['betas']
    delta=np.array([-group['lr']*(b1*float(mi)+(1-b1)*float(gi))/(1-b1**step)/
        (math.sqrt((b2*float(vi)+(1-b2)*float(gi)**2)/(1-b2**step))+group['eps']) for gi,mi,vi in zip(cg,m,v)])
    return delta,cg,norm,scale
