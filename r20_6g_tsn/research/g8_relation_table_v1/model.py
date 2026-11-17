import torch
from torch import nn
COUNTS=dict(policy_forward_batches=0,policy_forward_states=0,value_forward_batches=0,value_forward_states=0,
            packet_message_rows=0,flow_message_rows=0)

def pack(rows):
    return {key:torch.tensor(__import__('numpy').stack([r[key] for r in rows])) for key in rows[0]}

class Body(nn.Module):
    def init_body(self,seed,head_dim):
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.packet=nn.Sequential(nn.Linear(18,16),nn.Tanh(),nn.Linear(16,16),nn.Tanh()).double()
            self.flow=nn.Sequential(nn.Linear(21,16),nn.Tanh(),nn.Linear(16,16),nn.Tanh()).double()
            self.head=nn.Sequential(nn.Linear(head_dim,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1)).double()
            nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def messages(self,data,actions,mode):
        n=len(data['x']);a=actions
        if mode=='original_information':
            pb=torch.zeros((n,a,16,18),dtype=torch.float64);fb=torch.zeros((n,a,8,21),dtype=torch.float64)
            pm=torch.ones((n,16),dtype=torch.bool);fm=torch.ones((n,8),dtype=torch.bool)
        else:
            pb=data['packet_base'][:,None,:,:].expand(-1,a,-1,-1)
            fb=data['flow_base'][:,None,:,:].expand(-1,a,-1,-1)
            if a==9:
                self_marker=(torch.arange(16)[None,None,:]==data['candidate_packet'][:,:,None])&(data['candidate_packet'][:,:,None]>=0)
                same_flow=(data['packet_flow'][:,None,:]==data['candidate_flow'][:,:,None])&(data['candidate_flow'][:,:,None]>=0)
                flow_marker=(torch.arange(8)[None,None,:]==data['candidate_flow'][:,:,None])&(data['candidate_flow'][:,:,None]>=0)
            else:
                self_marker=torch.zeros((n,1,16),dtype=torch.bool);same_flow=self_marker;flow_marker=torch.zeros((n,1,8),dtype=torch.bool)
            pb=torch.cat((pb,self_marker[...,None],same_flow[...,None]),-1);fb=torch.cat((fb,flow_marker[...,None]),-1)
            pm=data['packet_present'];fm=data['flow_present']
        COUNTS['packet_message_rows']+=n*a*16;COUNTS['flow_message_rows']+=n*a*8
        packet=(self.packet(pb)*pm[:,None,:,None]).sum(2)/pm.sum(1).clamp_min(1)[:,None,None]
        flow=(self.flow(fb)*fm[:,None,:,None]).sum(2)/fm.sum(1).clamp_min(1)[:,None,None]
        return packet,flow

class Policy(Body):
    def __init__(self,seed=42,mode='public_table'):
        super().__init__();self.mode=mode;self.init_body(seed,86)
    def forward(self,data):
        COUNTS['policy_forward_batches']+=1;COUNTS['policy_forward_states']+=len(data['x'])
        packet,flow=self.messages(data,9,self.mode)
        x=data['x'];mean=(x*data['present'][...,None]).sum(1)/data['present'].sum(1)[:,None]
        joined=torch.cat((x,mean[:,None,:].expand(-1,9,-1),packet,flow),-1)
        return self.head(joined).squeeze(-1).masked_fill(~data['mask'],-torch.inf)

class Value(Body):
    def __init__(self,seed=42,mode='public_table'):
        super().__init__();self.mode=mode;self.init_body(seed+1000,59)
    def forward(self,data):
        COUNTS['value_forward_batches']+=1;COUNTS['value_forward_states']+=len(data['x'])
        packet,flow=self.messages(data,1,self.mode)
        mean=(data['x']*data['present'][...,None]).sum(1)/data['present'].sum(1)[:,None]
        return self.head(torch.cat((mean,packet[:,0],flow[:,0]),-1)).squeeze(-1)
