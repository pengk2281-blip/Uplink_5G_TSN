"""Independent GAE finite series and NumPy all-parameter chain rule."""
import numpy as np


def gae_series(signal,values,gamma=.99,lam=.95):
    n=len(signal);d=[signal[i]+gamma*(values[i+1] if i+1<n else 0)-values[i] for i in range(n)]
    advantage=np.array([sum((gamma*lam)**(j-i)*d[j] for j in range(i,n)) for i in range(n)])
    return advantage,advantage+values


def parameters(module):return [p.detach().numpy().copy() for p in module.parameters()]


def dense_forward(inputs,module):
    w0,b0,w1,b1,w2,b2=parameters(module)
    first=np.tanh(inputs@w0.T+b0);second=np.tanh(first@w1.T+b1)
    return (second@w2.T+b2).squeeze(-1),(inputs,first,second),(w0,w1,w2)


def dense_backward(derivative,cache,weights):
    inputs,first,second=cache;w0,w1,w2=weights
    d=derivative.reshape(-1,1);flat0=inputs.reshape(-1,inputs.shape[-1])
    flat1=first.reshape(-1,first.shape[-1]);flat2=second.reshape(-1,second.shape[-1])
    gw2=d.T@flat2;gb2=d.sum(0)
    d2=(d@w2)*(1-flat2**2);gw1=d2.T@flat1;gb1=d2.sum(0)
    d1=(d2@w1)*(1-flat1**2);gw0=d1.T@flat0;gb0=d1.sum(0)
    return np.concatenate([a.reshape(-1) for a in (gw0,gb0,gw1,gb1,gw2,gb2)])


def ce_gradient(module,x,present,mask,targets):
    x=x.detach().numpy();present=present.numpy();mask=mask.numpy()
    pooled=(x*present[...,None]).sum(1)/present.sum(1)[:,None]
    joined=np.concatenate([x,np.broadcast_to(pooled[:,None,:],x.shape)],axis=-1)
    logits,cache,weights=dense_forward(joined,module)
    probability=np.zeros_like(logits)
    for i in range(len(logits)):
        legal=np.flatnonzero(mask[i]);raw=np.exp(logits[i,legal]-max(logits[i,legal]));probability[i,legal]=raw/raw.sum()
    derivative=probability.copy();derivative[np.arange(len(logits)),targets]-=1
    derivative/=len(logits)
    return dense_backward(derivative,cache,weights)


def value_gradient(module,x,present,targets):
    x=x.detach().numpy();present=present.numpy()
    pooled=(x*present[...,None]).sum(1)/present.sum(1)[:,None]
    predicted,cache,weights=dense_forward(pooled,module)
    derivative=2*(predicted-targets)/len(predicted)
    return dense_backward(derivative,cache,weights)
