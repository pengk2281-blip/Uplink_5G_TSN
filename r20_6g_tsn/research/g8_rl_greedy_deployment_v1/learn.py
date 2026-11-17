from copy import deepcopy
from fractions import Fraction as F
import random
import math
import torch
import numpy as np
from .common import *


class Learner:
    def __init__(self,graph,mode,seed):
        self.graph=graph;self.mode=mode;self.seed=seed
        self.theta=torch.nn.Parameter(torch.zeros(graph.mask.shape,dtype=torch.float64))
        self.optimizer=torch.optim.Adam([self.theta],lr=.03,eps=1e-8)
        self.rng=random.Random(20261015+10007*graph.plan+seed);self.logs=[];self.paths=0
        self.initial_hash=thash(self.theta)

    def draw_batch(self,prob,budget,update):
        g=self.graph;arr=prob.detach().numpy();batch=[]
        for q in range(8):
            label=f'graph{g.plan}/sampled/seed{self.seed}/update{update}/path{q}'
            budget.path(label);node=g.root;steps=[]
            for k in range(g.depth):
                row=g.row[node];p=arr[row,:len(g.actions[row])];u=self.rng.random()
                chosen=min(int(np.searchsorted(np.cumsum(p),u,side='right')),len(p)-1)
                action,ee=g.nodes[node]['actions'][chosen];v=self.rng.random();running=0.;child=None
                for probability,destination in ee:
                    running+=float(probability)
                    if v<running:child=destination;break
                if child is None:child=ee[-1][1]
                assert p[chosen]>0 and g.nodes[child]['k']==k+1
                steps.append(dict(node=node,row=row,chosen=chosen,action=action,child=child,
                    action_uniform=u,transition_uniform=v,behavior_probability=float(p[chosen]),
                    behavior_logp=float(np.log(p[chosen])),behavior_probabilities=p.tolist()))
                node=child
            assert node in g.costs
            item=dict(label=label,plan=g.plan,seed=self.seed,update=update,steps=steps,behavior_parameter_hash=thash(self.theta),
                terminal_node=node,cost_delta_pp=g.costs[node])
            write(OUT/'paths'/f'{budget.paths:03d}.json',rational(item))
            batch.append(item);self.paths+=1
        return batch

    def update(self,budget):
        budget.check();g=self.graph;update=len(self.logs)+1;prob=g.probabilities(self.theta)
        oldprob=prob.detach().clone();oldtheta=self.theta.detach().clone();oldhash=thash(self.theta)
        batch=None;flow=None
        if self.mode=='full':
            mean,_,_=g.value(prob,budget,f'train/{g.plan}/full/{self.seed}/{update}/value_gradient')
            observed=mean.detach().clone()
            with torch.no_grad():flow=g.occupancy(oldprob,budget,f'train/{g.plan}/full/{self.seed}/{update}/occupancy')
        else:
            batch=self.draw_batch(prob,budget,update)
            returns=torch.tensor([[float(F(v)) for v in r['cost_delta_pp']] for r in batch],dtype=torch.float64)
            observed=returns.mean(0)
        active=observed[1:]>1e-8;coeff=torch.zeros(5,dtype=torch.float64)
        if active.any():coeff[1:]=active.double()/active.sum()
        else:coeff[0]=1.
        if self.mode=='full':loss=(mean*coeff).sum()/g.depth
        else:
            terms=[]
            for i,r in enumerate(batch):
                logp=sum(prob[s['row'],s['chosen']].log() for s in r['steps'])
                terms.append((returns[i]*coeff).sum().detach()*logp)
            loss=torch.stack(terms).mean()/g.depth
        state_before=deepcopy(self.optimizer.state_dict())
        self.optimizer.zero_grad();loss.backward()
        gradient_norm=float(torch.nn.utils.clip_grad_norm_([self.theta],1.))
        assert math.isfinite(gradient_norm) and torch.isfinite(loss) and torch.isfinite(self.theta.grad).all()
        assert torch.count_nonzero(self.theta.grad[g.mask.sum(1)==1])==0
        self.optimizer.step();proposal=self.theta.detach().clone();assert torch.isfinite(proposal).all()
        trials=[];accepted=False;fraction=0.
        for alpha in (1.,.5):
            budget.check()
            with torch.no_grad():
                self.theta.copy_(oldtheta+alpha*(proposal-oldtheta));p=g.probabilities(self.theta)
                rowkl=(oldprob*(oldprob.clamp_min(1e-300).log()-p.clamp_min(1e-300).log())).sum(1)
                if self.mode=='full':
                    proxy,_,_=g.value(p,budget,f'train/{g.plan}/full/{self.seed}/{update}/candidate{alpha}')
                    kl=float((flow[g.nt]*rowkl).sum()/g.depth);ratios=None
                else:
                    delta=[];visited=[]
                    for r in batch:
                        delta.append(sum(p[s['row'],s['chosen']].log()-s['behavior_logp'] for s in r['steps']))
                        visited.extend(s['row'] for s in r['steps'])
                    ratio=torch.stack(delta).exp();proxy=(ratio[:,None]*returns).mean(0)
                    kl=float(rowkl[visited].mean());ratios=ratio.tolist()
                assert torch.isfinite(proxy).all() and math.isfinite(kl) and kl>=-1e-12
                if active.any():cost_ok=float(proxy[1:].clamp_min(0).max())<=float(observed[1:].clamp_min(0).max())+1e-8
                else:cost_ok=float(proxy[1:].max())<=1e-8 and float(proxy[0])<=float(observed[0])+1e-8
                ok=cost_ok and kl<=.01
                trials.append(dict(alpha=alpha,cost_ok=cost_ok,KL=kl,proxy_cost_delta_pp=proxy.tolist(),
                    ratios=ratios,effective_sample_size=None if ratios is None else float(ratio.sum().square()/ratio.square().sum()),passed=ok))
                if ok:accepted=True;fraction=alpha;break
        if not accepted:
            with torch.no_grad():self.theta.copy_(oldtheta)
            self.optimizer.load_state_dict(state_before)
        log=dict(plan=g.plan,mode=self.mode,seed=self.seed,update=update,observed_cost_delta_pp=observed.tolist(),
            restoration=bool(active.any()),coefficients=coeff.tolist(),loss=float(loss.detach()),gradient_norm=gradient_norm,
            accepted=accepted,step_fraction=fraction,trials=trials,before_hash=oldhash,after_hash=thash(self.theta),
            changed=oldhash!=thash(self.theta),parameter_delta_l2=float((self.theta.detach()-oldtheta).norm()),
            parameter_delta_max=float((self.theta.detach()-oldtheta).abs().max()))
        self.logs.append(log);budget.updates+=1
        write(OUT/'updates'/f'graph{g.plan}_{self.mode}_seed{self.seed}_update{update:02d}.json',log)
        assert len(self.logs)<=16

    def save(self,label):
        p=OUT/'weights'/f'graph{self.graph.plan}_{self.mode}_seed{self.seed}_{label}.pt'
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as stream:torch.save(dict(plan=self.graph.plan,mode=self.mode,seed=self.seed,
            theta=self.theta.detach().clone(),optimizer=self.optimizer.state_dict(),rng_state=self.rng.getstate(),
            logs=self.logs,paths=self.paths,initial_hash=self.initial_hash),stream)
        return p
