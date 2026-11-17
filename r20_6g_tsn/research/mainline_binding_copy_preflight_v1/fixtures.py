"""Pure synthetic buffers. No policy, learner, forward, optimizer or solver."""
from types import SimpleNamespace
import numpy as np
import torch


def full_basis(states,active,parameters):
    assert states==7680 and parameters==2305 and active in (1636,7680)
    x=torch.zeros((states,9,27),dtype=torch.float64)
    x[:,:,0]=torch.arange(states,dtype=torch.float64)[:,None]/states
    present=torch.ones((states,9),dtype=torch.bool)
    mask=present.clone();mask[:,3:]=False
    features=[[float(j)/27 for j in range(27)] for _ in range(9)]
    metadata=[dict(synthetic_only=True,record_index=i,global_index=i,features=features,
        mask=[True,True,True,False,False,False,False,False,False],h_mask=[True]*9,
        actions=list(range(9)),guidance=['0','1/2','1']+['0']*6,target=2,weight=1.,
        critical=(i%2==0),deadlines={0:100,1:200,2:300},input_hash='0'*64) for i in range(states)]
    theta=torch.zeros(parameters,dtype=torch.float64)
    c=SimpleNamespace(cell='SYNTHETIC_FULL_BINDING',
        b=dict(dx=x,dp=present,dm=mask,dt=torch.full((states,),2,dtype=torch.int64),dw=torch.ones(states,dtype=torch.float64),
               obs=torch.zeros((256,27),dtype=torch.float64),oldlogp=torch.zeros(256,dtype=torch.float64),
               advantages=torch.ones(256,dtype=torch.float64)),meta=metadata,
        theta=theta,original_delta=torch.ones(parameters,dtype=torch.float64)/parameters,
        old=np.zeros((states,9),dtype=np.float64),old_loss=.5,active=np.arange(active,dtype=np.int64),
        reg=torch.ones((active,9),dtype=torch.float64),bad=torch.zeros((active,9),dtype=torch.float64),
        witness=[(i,0,1) for i in range(active)],expected=list(range(active)),high=list(range(0,active,2)),
        proxy_source_hash='a'*64,cfg=dict(synthetic_only=True,ftol=1e-9),
        l=SimpleNamespace(config=dict(synthetic_only=True),variant='SYNTHETIC'),radius=.01,
        start=np.zeros(parameters,dtype=np.float64),m=active*2+len(range(0,active,2))+3,total_states=states,
        x=x[:active],present=present[:active],mask=mask[:active],
        inputs=torch.zeros((active,9,54),dtype=torch.float64),e0=torch.zeros(active,dtype=torch.float64),
        p0=torch.zeros(active,dtype=torch.float64),legal=torch.nonzero(mask[:active],as_tuple=False),entry_errors=[])
    return c
