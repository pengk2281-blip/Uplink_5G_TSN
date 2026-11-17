"""Count-preserving public sets. Same nominal parameters as sealed v1."""
import hashlib
import torch
from torch import nn
from ..g8_relation_table_v1.model import pack
COUNTS=dict(policy_forward_batches=0,policy_forward_states=0,value_forward_batches=0,value_forward_states=0,
            packet_message_rows=0,flow_message_rows=0)
SCHEMA='G8-public-table-sum-v1.1'
KEYS={'x','present','mask','packet_base','packet_present','packet_flow','flow_base','flow_present','candidate_packet','candidate_flow'}

class Body(nn.Module):
    def init_body(self,seed,head_dim,mode):
        if mode not in ('public_table','original_information'):raise ValueError('unregistered information mode')
        self.mode=mode;self.schema=SCHEMA
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.packet=nn.Sequential(nn.Linear(18,16),nn.Tanh(),nn.Linear(16,16),nn.Tanh()).double()
            self.flow=nn.Sequential(nn.Linear(21,16),nn.Tanh(),nn.Linear(16,16),nn.Tanh()).double()
            self.head=nn.Sequential(nn.Linear(head_dim,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1)).double()
            nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def messages(self,data,actions):
        if set(data)!=KEYS:raise ValueError('only registered public table keys accepted')
        n=len(data['x']);a=actions
        if self.mode=='original_information':
            pb=torch.zeros((n,a,16,18),dtype=torch.float64);fb=torch.zeros((n,a,8,21),dtype=torch.float64)
            pm=torch.ones((n,16),dtype=torch.bool);fm=torch.ones((n,8),dtype=torch.bool)
        else:
            pb=data['packet_base'][:,None,:,:].expand(-1,a,-1,-1);fb=data['flow_base'][:,None,:,:].expand(-1,a,-1,-1)
            if a==9:
                self_marker=(torch.arange(16)[None,None,:]==data['candidate_packet'][:,:,None])&(data['candidate_packet'][:,:,None]>=0)
                same_flow=(data['packet_flow'][:,None,:]==data['candidate_flow'][:,:,None])&(data['candidate_flow'][:,:,None]>=0)
                flow_marker=(torch.arange(8)[None,None,:]==data['candidate_flow'][:,:,None])&(data['candidate_flow'][:,:,None]>=0)
            else:
                self_marker=torch.zeros((n,1,16),dtype=torch.bool);same_flow=self_marker;flow_marker=torch.zeros((n,1,8),dtype=torch.bool)
            pb=torch.cat((pb,self_marker[...,None],same_flow[...,None]),-1);fb=torch.cat((fb,flow_marker[...,None]),-1)
            pm=data['packet_present'];fm=data['flow_present']
        COUNTS['packet_message_rows']+=n*a*16;COUNTS['flow_message_rows']+=n*a*8
        return (self.packet(pb)*pm[:,None,:,None]).sum(2),(self.flow(fb)*fm[:,None,:,None]).sum(2)

class Policy(Body):
    def __init__(self,seed=42,mode='public_table'):super().__init__();self.init_body(seed,86,mode)
    def forward(self,data):
        COUNTS['policy_forward_batches']+=1;COUNTS['policy_forward_states']+=len(data['x'])
        packet,flow=self.messages(data,9);x=data['x'];mean=(x*data['present'][...,None]).sum(1)/data['present'].sum(1)[:,None]
        return self.head(torch.cat((x,mean[:,None,:].expand(-1,9,-1),packet,flow),-1)).squeeze(-1).masked_fill(~data['mask'],-torch.inf)

class Value(Body):
    def __init__(self,seed=42,mode='public_table'):super().__init__();self.init_body(seed+1000,59,mode)
    def forward(self,data):
        COUNTS['value_forward_batches']+=1;COUNTS['value_forward_states']+=len(data['x'])
        packet,flow=self.messages(data,1);mean=(data['x']*data['present'][...,None]).sum(1)/data['present'].sum(1)[:,None]
        return self.head(torch.cat((mean,packet[:,0],flow[:,0]),-1)).squeeze(-1)

def fingerprint(module):
    h=hashlib.sha256();h.update((module.schema+'|'+module.mode+'|'+type(module).__name__).encode())
    for key,value in module.state_dict().items():h.update(key.encode());h.update(str((value.dtype,tuple(value.shape))).encode());h.update(value.detach().numpy().tobytes())
    return h.hexdigest()
