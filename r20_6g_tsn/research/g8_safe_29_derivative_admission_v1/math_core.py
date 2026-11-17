"""Shape-derived Linear/Tanh logit/value Jacobian; legacy sources unchanged."""
import torch


def named(module,theta):
    expected=sum(p.numel() for p in module.parameters())
    if theta.ndim!=1 or len(theta)!=expected:raise ValueError('full parameter column count mismatch')
    result={};offset=0
    for key,p in module.named_parameters():
        result[key]=theta[offset:offset+p.numel()].reshape(p.shape);offset+=p.numel()
    return result


def jacobian(module,theta,inputs):
    values=named(module,theta);names=tuple(values)
    if names!=('net.0.weight','net.0.bias','net.2.weight','net.2.bias','net.4.weight','net.4.bias'):raise ValueError('architecture')
    w0,b0,w1,b1,w2,b2=[values[n] for n in names]
    if inputs.ndim!=2 or inputs.shape[1]!=w0.shape[1] or w2.shape[0]!=1:raise ValueError('input layout')
    first=torch.tanh(torch.nn.functional.linear(inputs,w0,b0));second=torch.tanh(torch.nn.functional.linear(first,w1,b1))
    d2=(1-second.square())*w2[0];d1=(d2@w1)*(1-first.square())
    return torch.cat(((d1[...,None]*inputs[:,None,:]).flatten(1),d1,
                      (d2[...,None]*first[:,None,:]).flatten(1),d2,second,
                      torch.ones((len(inputs),1),dtype=theta.dtype)),dim=1)


def inputs(x,present):
    pooled=(x*present[...,None]).sum(1)/present.sum(1)[:,None]
    return torch.cat((x,pooled[:,None,:].expand(-1,x.shape[1],-1)),-1),pooled
