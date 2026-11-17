"""Full chain rule for the registered sum-message policy and value."""
import torch

def named(module,theta):
    if theta.ndim!=1 or len(theta)!=sum(p.numel() for p in module.parameters()):raise ValueError('full parameter shape')
    answer={};at=0
    for key,p in module.named_parameters():
        answer[key]=theta[at:at+p.numel()].reshape(p.shape);at+=p.numel()
    return answer

def jacobian(module,theta,data):
    v=named(module,theta);n=len(data['x']);a=9 if type(module).__name__=='Policy' else 1
    if module.schema!='G8-public-table-sum-v1.1':raise ValueError('schema')
    if module.mode=='original_information':
        p=torch.zeros((n,a,16,18),dtype=theta.dtype);f=torch.zeros((n,a,8,21),dtype=theta.dtype)
        pm=torch.ones((n,16),dtype=torch.bool);fm=torch.ones((n,8),dtype=torch.bool)
    else:
        p=data['packet_base'][:,None].expand(-1,a,-1,-1);f=data['flow_base'][:,None].expand(-1,a,-1,-1)
        if a==9:
            selfmark=(torch.arange(16)[None,None,:]==data['candidate_packet'][:,:,None])&(data['candidate_packet'][:,:,None]>=0)
            same=(data['packet_flow'][:,None,:]==data['candidate_flow'][:,:,None])&(data['candidate_flow'][:,:,None]>=0)
            flowmark=(torch.arange(8)[None,None,:]==data['candidate_flow'][:,:,None])&(data['candidate_flow'][:,:,None]>=0)
        else:
            selfmark=torch.zeros((n,1,16),dtype=torch.bool);same=selfmark;flowmark=torch.zeros((n,1,8),dtype=torch.bool)
        p=torch.cat((p,selfmark[...,None],same[...,None]),-1);f=torch.cat((f,flowmark[...,None]),-1)
        pm=data['packet_present'];fm=data['flow_present']
    nodes={}
    for label,x,mask in [('packet',p,pm),('flow',f,fm)]:
        h=torch.tanh(torch.nn.functional.linear(x,v[label+'.0.weight'],v[label+'.0.bias']))
        y=torch.tanh(torch.nn.functional.linear(h,v[label+'.2.weight'],v[label+'.2.bias']))
        nodes[label]=(x,h,y,mask)
    pooled=(data['x']*data['present'][...,None]).sum(1)/data['present'].sum(1)[:,None]
    msg=[(nodes[k][2]*nodes[k][3][:,None,:,None]).sum(2) for k in ('packet','flow')]
    base=torch.cat((data['x'],pooled[:,None].expand(-1,a,-1)),-1) if a==9 else pooled[:,None]
    joined=torch.cat((base,*msg),-1)
    h=torch.tanh(torch.nn.functional.linear(joined,v['head.0.weight'],v['head.0.bias']))
    y=torch.tanh(torch.nn.functional.linear(h,v['head.2.weight'],v['head.2.bias']))
    d2=(1-y.square())*v['head.4.weight'][0];d1=(d2@v['head.2.weight'])*(1-h.square());di=d1@v['head.0.weight']
    blocks=[];offset=54 if a==9 else 27
    for label in ('packet','flow'):
        x,u,z,mask=nodes[label];up=di[...,offset:offset+16];offset+=16
        dz=(1-z.square())*up[:,:,None,:]*mask[:,None,:,None]
        du=(dz@v[label+'.2.weight'])*(1-u.square())
        blocks.extend([torch.einsum('bakh,bakd->bahd',du,x).flatten(2),du.sum(2),torch.einsum('bakh,bakd->bahd',dz,u).flatten(2),dz.sum(2)])
    blocks.extend([(d1[...,None]*joined[:,:,None,:]).flatten(2),d1,(d2[...,None]*h[:,:,None,:]).flatten(2),d2,y,torch.ones((n,a,1),dtype=theta.dtype)])
    answer=torch.cat(blocks,-1)
    assert answer.shape==(n,a,len(theta)) and torch.isfinite(answer).all()
    return answer if a==9 else answer[:,0]
