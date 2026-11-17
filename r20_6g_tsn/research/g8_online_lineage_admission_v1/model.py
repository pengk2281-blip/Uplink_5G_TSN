"""New width-matched interface. No optimizer and no historical model mutation."""
import hashlib
import torch
from torch import nn

COUNTS=dict(policy_forward_batches=0,policy_forward_states=0,value_forward_batches=0,value_forward_states=0,
            autograd_calls=0)


def pack(rows):
    x=torch.zeros((len(rows),9,29),dtype=torch.float64);present=torch.zeros((len(rows),9),dtype=torch.bool);mask=present.clone()
    for i,row in enumerate(rows):
        k=len(row['features'])
        if not 1<=k<=9 or any(len(r)!=29 for r in row['features']):raise ValueError('29-dimensional interface')
        if len(row['mask'])!=k or not any(row['mask']):raise ValueError('mask')
        x[i,:k]=torch.tensor(row['features'],dtype=torch.float64);present[i,:k]=True
        mask[i,:k]=torch.tensor(row['mask'],dtype=torch.bool)
    return x,present,mask


class Policy(nn.Module):
    def __init__(self,seed=42):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.net=nn.Sequential(nn.Linear(58,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1)).double()
            nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,present,mask):
        COUNTS['policy_forward_batches']+=1;COUNTS['policy_forward_states']+=len(x)
        mean=(x*present.unsqueeze(-1)).sum(1)/present.sum(1).unsqueeze(-1)
        joined=torch.cat((x,mean[:,None,:].expand(-1,x.shape[1],-1)),-1)
        return self.net(joined).squeeze(-1).masked_fill(~mask,-torch.inf)


class Value(nn.Module):
    def __init__(self,seed=42):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed+1000)
            self.net=nn.Sequential(nn.Linear(29,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1)).double()
            nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,present):
        COUNTS['value_forward_batches']+=1;COUNTS['value_forward_states']+=len(x)
        return self.net((x*present.unsqueeze(-1)).sum(1)/present.sum(1).unsqueeze(-1)).squeeze(-1)


def fingerprint(module):
    h=hashlib.sha256()
    for key,value in module.state_dict().items():h.update(key.encode());h.update(value.detach().numpy().tobytes())
    return h.hexdigest()


def gradient(loss,module):
    COUNTS['autograd_calls']+=1
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss,tuple(module.parameters()))]).detach().numpy()
