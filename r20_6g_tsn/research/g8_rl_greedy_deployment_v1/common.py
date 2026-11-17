from pathlib import Path
from fractions import Fraction as F
from time import monotonic
from hashlib import sha256
import torch
import numpy as np
from ..g8_rl_real_interface_v1.common import BASE,ROOT,read,write,sha
from ..g8_rl_frontier_v1 import exact
from ..g8_public_contract_rule_v1.run import rational

OUT=BASE/'artifacts/g8_rl_greedy_deployment_v1'
PROTO=BASE/'docs/G8_RL_GREEDY_DEPLOYMENT_V1_PROTOCOL.md'
REPORT=BASE/'docs/G8_RL_GREEDY_DEPLOYMENT_FINDINGS_20261015.md'
SEEDS=(42,43,44)
MODES=('full','sampled')


def thash(theta):return sha256(theta.detach().contiguous().numpy().tobytes()).hexdigest()


class Budget:
    def __init__(self):self.started=monotonic();self.passes=0;self.paths=0;self.updates=0
    def elapsed(self):return monotonic()-self.started
    def check(self):
        if self.elapsed()>=590:raise TimeoutError('10-minute budget reserve')
    def graph(self,label):
        self.check()
        if self.passes>=540:raise RuntimeError('540 full-graph passes exhausted')
        self.passes+=1
        write(OUT/'graph_counter'/f'{self.passes:03d}.json',dict(label=label,elapsed=self.elapsed()))
    def path(self,label):
        self.check()
        if self.paths>=768:raise RuntimeError('768 model paths exhausted')
        self.paths+=1
        write(OUT/'path_counter'/f'{self.paths:03d}.json',dict(label=label,elapsed=self.elapsed()))


class ModelGraph:
    def __init__(self,plan,path,reference,reference_policy,settled):
        self.plan=plan;self.g=exact.load(path);self.reference=tuple(map(F,reference));self.settled=settled
        self.ref_policy={int(n):[(a,F(w)) for a,w in aa] for n,aa in reference_policy.items()}
        self.nodes=self.g['nodes'];self.depth=self.g['depth'];self.root=self.g['root']
        self.nt=[n for n,node in enumerate(self.nodes) if node['k']<self.depth];self.row={n:i for i,n in enumerate(self.nt)}
        self.actions=[tuple(a for a,ee in self.nodes[n]['actions']) for n in self.nt]
        self.width=max(map(len,self.actions));self.mask=torch.zeros((len(self.nt),self.width),dtype=torch.bool)
        self.prior=torch.zeros(self.mask.shape,dtype=torch.float64);self.ref_index=[]
        for i,n in enumerate(self.nt):
            self.mask[i,:len(self.actions[i])]=True;j=self.actions[i].index(self.ref_policy[n][0][0])
            self.prior[i,j]=.1;self.ref_index.append(j)
        self.units=(F(1),F(1),F(1),F(1,settled),F(1));self.order=(1,0,2,3,4)
        self.terminal=torch.zeros((len(self.nodes),5),dtype=torch.float64);self.costs={}
        for n,node in enumerate(self.nodes):
            if node['k']==self.depth:
                values=tuple(100*self.units[j]*(node['cost'][j]-self.reference[j]) for j in self.order)
                self.costs[n]=values;self.terminal[n]=torch.tensor(list(map(float,values)),dtype=torch.float64)
        self.layers=[]
        for k in range(self.depth):
            nn=[n for n in self.nt if self.nodes[n]['k']==k];rows=[self.row[n] for n in nn]
            slots=[];dest=[];weight=[]
            for i,n in enumerate(nn):
                for j,(a,ee) in enumerate(self.nodes[n]['actions']):
                    assert all(p>0 and self.nodes[z]['k']==k+1 for p,z in ee)
                    assert sum(p for p,z in ee)==1
                    for p,z in ee:slots.append(i*self.width+j);dest.append(z);weight.append(float(p))
            self.layers.append(dict(nodes=torch.tensor(nn,dtype=torch.long),rows=torch.tensor(rows,dtype=torch.long),
                slots=torch.tensor(slots,dtype=torch.long),dest=torch.tensor(dest,dtype=torch.long),weight=torch.tensor(weight,dtype=torch.float64)))

    def probabilities(self,theta):return torch.softmax((theta+self.prior).masked_fill(~self.mask,-torch.inf),dim=1)

    def value(self,prob,budget,label):
        budget.graph(label);v=self.terminal.clone();qs=[]
        for layer in reversed(self.layers):
            nn,rows=layer['nodes'],layer['rows'];q=torch.zeros((len(nn)*self.width,5),dtype=torch.float64)
            q=q.index_add(0,layer['slots'],v[layer['dest']]*layer['weight'][:,None]).reshape(len(nn),self.width,5)
            v=v.index_copy(0,nn,(prob[rows,:,None]*q).sum(1));qs.append((rows,q))
        return v[self.root],v,qs

    def occupancy(self,prob,budget,label):
        budget.graph(label);flow=torch.zeros(len(self.nodes),dtype=torch.float64);flow[self.root]=1.
        for layer in self.layers:
            mass=(flow[layer['nodes'],None]*prob[layer['rows']]).flatten()[layer['slots']]*layer['weight']
            flow.index_add_(0,layer['dest'],mass)
        assert abs(float(flow[list(self.costs)].sum())-1)<1e-12
        assert abs(float(flow[self.nt].sum())-self.depth)<1e-11
        return flow

    def greedy(self,theta):
        scores=(theta.detach()+self.prior).numpy();policy={}
        for i,n in enumerate(self.nt):
            aa=self.actions[i];maximum=max(scores[i,:len(aa)]);ties=[j for j in range(len(aa)) if scores[i,j]==maximum]
            j=min(ties,key=lambda j:(j!=self.ref_index[i],aa[j] is None,aa[j] if aa[j] is not None else 10**30))
            policy[n]=[(aa[j],F(1))]
        return policy

    def quantized(self,prob):
        result={};denominator=1<<40;arr=prob.detach().numpy()
        for i,n in enumerate(self.nt):
            aa=self.actions[i];p=arr[i,:len(aa)];counts=[int(v*denominator) for v in p]
            ties=[j for j in range(len(aa)) if p[j]==max(p)]
            best=min(ties,key=lambda j:(j!=self.ref_index[i],aa[j] is None,aa[j] if aa[j] is not None else 10**30))
            counts[best]+=denominator-sum(counts);assert min(counts)>0
            result[n]=[(a,F(v,denominator)) for a,v in zip(aa,counts)]
        return result

    def canonical_value(self,policy,budget,label,backward=False):
        budget.graph(label);raw=exact.evaluate(self.g,policy) if backward else exact.forward(self.g,policy)
        delta=tuple(100*self.units[j]*(raw[j]-self.reference[j]) for j in self.order)
        return raw,delta


def preflight(graph,budget):
    theta=torch.zeros(graph.mask.shape,dtype=torch.float64,requires_grad=True);p=graph.probabilities(theta)
    root,v,qs=graph.value(p,budget,f'preflight/{graph.plan}/autograd_value')
    c=torch.tensor([1.,.7,.3,.2,.1],dtype=torch.float64);loss=(root*c).sum()/12
    grad,=torch.autograd.grad(loss,theta)
    with torch.no_grad():
        flow=graph.occupancy(p,budget,f'preflight/{graph.plan}/manual_occupancy');manual=torch.zeros_like(theta)
        for rows,q in qs:
            nn=torch.tensor([graph.nt[int(i)] for i in rows],dtype=torch.long)
            qcost=(q*c).sum(2);vcost=(v[nn]*c).sum(1)
            manual[rows]=flow[nn,None]*p[rows]*(qcost-vcost[:,None])/12
        error=float((grad-manual).abs().max())
        assert error<1e-11 and torch.isfinite(grad).all()
        assert torch.count_nonzero(grad[graph.mask.sum(1)==1])==0
        assert float(grad.norm())>0
        direction=grad/grad.norm();eps=1e-4
        plus,_,_=graph.value(graph.probabilities(theta+eps*direction),budget,f'preflight/{graph.plan}/positive_direction')
        minus,_,_=graph.value(graph.probabilities(theta-eps*direction),budget,f'preflight/{graph.plan}/negative_direction')
        fd=float(((plus-minus)*c).sum()/(24*eps));analytic=float((grad*direction).sum())
        assert abs(fd-analytic)<1e-8*max(1,abs(analytic)) and fd>0
    return dict(plan=graph.plan,passed=True,max_manual_gradient_error=error,directional_derivative=analytic,
        finite_difference=fd,parameters=theta.numel(),nonterminal=len(graph.nt),single_H=int((graph.mask.sum(1)==1).sum()))
