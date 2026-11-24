"""One supervised full/residual comparison. Never a policy checkpoint."""
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from rl_training.stage8c4f_approximator import samples,reconstruct
torch.set_num_threads(1)

def data(rows,residual=False,labels=True):
    rr=deepcopy(rows)
    if residual and labels:
        for r in rr:r['target']=(np.asarray(r['target'])-np.asarray(r['local'])).tolist()
    d=samples(rr,'O1',with_labels=labels);edge=[];index=[]
    byid={r['id']:r for r in rows}
    for rid,a,j in d['meta']:
        graph=byid[rid]['features']['graph'];v=np.zeros(8,np.float32);v[:len(graph)]=graph[j]
        edge.append(v);index.append(j)
    d['edge']=np.stack(edge);d['index']=np.asarray(index,np.int64)
    return d

class PairModel(nn.Module):
    def __init__(self,d):
        super().__init__();self.enc=nn.Sequential(nn.Linear(d['pad'].shape[-1],16),nn.Tanh())
        self.msg=nn.Sequential(nn.Linear(32+d['local'].shape[1],16),nn.Tanh())
        self.dec=nn.Sequential(nn.Linear(d['local'].shape[1]+32,32),nn.Tanh(),nn.Linear(32,2))
    def forward(self,d):
        h=self.enc(d['pad']);n=len(h);idx=d['index'];focal=h[torch.arange(n),idx]
        z=d['local'];message=self.msg(torch.cat([focal[:,None].expand(-1,8,-1),h,z[:,None].expand(-1,8,-1)],-1))
        message=(message*d['edge'][...,None]*d['mask'][...,None]).sum(1)
        pooled=(h*d['mask'][...,None]).sum(1)/d['mask'].sum(1,keepdim=True).clamp(min=1)
        return self.dec(torch.cat([z,pooled,message],1))

class Fit:
    def __init__(self,rows,residual):
        self.residual=residual;d=data(rows,residual);self.scale={}
        for key in ('local','pad'):
            x=d[key] if key=='local' else d[key][d['mask'].astype(bool)]
            mu=x.mean(0);sd=x.std(0);sd[sd<1e-5]=1;self.scale[key]=(mu,sd)
        torch.manual_seed(42);self.net=PairModel(d);optim=torch.optim.Adam(self.net.parameters(),lr=.002)
        inp=self.tensor(d);y=torch.from_numpy(d['y']);self.losses=[]
        for k in range(240):
            optim.zero_grad();p=self.net(inp);loss=nn.functional.mse_loss(p,y)
            if not torch.isfinite(loss):raise ValueError('nonfinite supervised loss')
            loss.backward();optim.step()
            if k in (0,79,159,239):self.losses.append(float(loss.detach()))
        self.net.eval();self.params=sum(p.numel() for p in self.net.parameters())
    def tensor(self,d):
        t={k:torch.from_numpy(d[k]) for k in ('mask','edge','index')}
        for k in ('local','pad'):
            mu,sd=self.scale[k];t[k]=torch.from_numpy(((d[k]-mu)/sd).astype(np.float32))
        return t
    def predict(self,rows):
        d=data(rows,self.residual,labels=False)
        with torch.no_grad():p=self.net(self.tensor(d)).numpy().astype(float)
        if self.residual:
            rm={r['id']:r for r in rows}
            p+=np.asarray([rm[rid]['local'][a][j] for rid,a,j in d['meta']])
        out=reconstruct(rows,d,p,'O1')
        for r in rows:
            if r['analytic_exact']:
                # Analytic coordinates, not stored exact labels, at inference.
                out[r['id']]=np.asarray(r['analytic_output'],float)
        return out
    def save(self,path):
        torch.save(dict(weights=self.net.state_dict(),scale=self.scale,residual=self.residual,params=self.params,
            supervised_steps=240,diagnostic_only=True,policy=False),path)
    @classmethod
    def load(cls,path,rows):
        v=torch.load(path,weights_only=False,map_location='cpu');obj=object.__new__(cls);obj.residual=v['residual'];obj.params=v['params'];obj.scale=v['scale']
        obj.net=PairModel(data(rows,labels=False));obj.net.load_state_dict(v['weights']);obj.net.eval();return obj
