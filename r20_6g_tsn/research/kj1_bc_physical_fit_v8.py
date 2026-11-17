"""One finite physical-head BC fit, only after externally verified gate.

The existing physical head serves maintenance and the conditional grant menu.
Both use complete original priority-tie targets and original logical counts.
Only its fitting adequacy changes; no action support, labels or features change.
"""
import copy
import math
from collections import Counter
import torch
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest,unpack31

FORMAT='KJ1_COMMON_PHYSICAL_HEAD_ONLY_BC_V8'


def fixed_digest(model):
    return content_digest((model.root_actor.state_dict(),model.gate_actor.state_dict(),model.critic.state_dict()))


class PhysicalFitter:
    def __init__(self,model,samples,*,config,identity,guard):
        if not identity or not samples or any(s['source'].get('role')!='TRAIN' or
                s['source'].get('split','').startswith('heldout') for s in samples):
            raise ValueError('fit TRAIN data required')
        self.model=copy.deepcopy(model);self.model.requires_grad_(False)
        self.model.grant_actor.requires_grad_(True)
        self.parameters=tuple(self.model.grant_actor.parameters())
        self.identity,self.config,self.guard=identity,copy.deepcopy(config),guard
        self.initial_digest=content_digest(self.model.state_dict())
        self.fixed_digest=fixed_digest(self.model)
        self.dataset_digest=content_digest(tuple(samples))
        self.denominator=len(samples);self.records=[]
        for sample in samples:
            head='root' if sample['mode']=='MAINTENANCE' else 'child'
            if sample[head+'_payload'] is None:continue
            f,c,inv=unpack31(sample[head+'_payload'])
            if bool(f[:,28:31].ne(0).any()):raise ValueError('common neutral VQ inputs required')
            tc=Counter(inv[i] for i in sample[head+'_targets'])
            groups=list(tc)
            self.records.append(dict(features=f,counts=c,inverse=tuple(inv),groups=groups,
                target_counts=torch.tensor([tc[g] for g in groups],dtype=torch.float64),
                mode=sample['mode'],identity=sample['identity']))
        if not self.records:raise ValueError('no physical labels')
        self.optimizer=torch.optim.LBFGS(self.parameters,**config['lbfgs'])
        self.calls=self.closures=self.internal_iterations=0
        self.logs=[];self.inflight=False

    def loss(self):
        losses=[]
        for r in self.records:
            self.guard()
            z=self.model.grant_actor(r['features']).squeeze(-1).to(torch.float64)
            normalizer=torch.logsumexp(z+r['counts'].to(torch.float64).log(),0)
            target=torch.logsumexp(z[r['groups']]+r['target_counts'].log(),0)
            losses.append(normalizer-target)
        return torch.stack(losses).sum()/self.denominator

    def representation(self):
        aliases=[];bounds=[]
        for r in self.records:
            ratios=r['target_counts']/r['counts'][r['groups']]
            bounds.append(float(ratios.max()))
            if bool(ratios.lt(1).any()):aliases.append(r['identity'])
        self.optimizer.zero_grad(set_to_none=True)
        loss=self.loss();loss.backward()
        grad=float(torch.cat([p.grad.flatten() for p in self.parameters]).norm())
        self.optimizer.zero_grad(set_to_none=True)
        return dict(heads=len(self.records),records_with_target_nontarget_feature_alias=aliases,
            per_record_feature_upper_bounds=bounds,initial_NLL=float(loss.detach()),gradient_norm=grad,
            finite_loss_and_nonzero_gradient=bool(torch.isfinite(loss)) and 0<grad<float('inf'),
            limitation='Per-menu feature ceiling only; not proof of global representability or eventual delivery.')

    @property
    def complete(self):return self.calls>=self.config['lbfgs_calls']

    def step(self):
        if self.complete:return None
        self.inflight=True
        def closure():
            self.guard()
            if self.closures>=self.config['max_lbfgs_closures']:
                raise TimeoutError('fixed physical solver evaluation bound')
            self.closures+=1;self.optimizer.zero_grad(set_to_none=True)
            loss=self.loss()
            if not bool(torch.isfinite(loss)):raise FloatingPointError('physical NLL')
            loss.backward()
            if any(not bool(torch.isfinite(p.grad).all()) for p in self.parameters):
                raise FloatingPointError('physical gradient')
            return loss
        self.optimizer.step(closure)
        self.calls+=1;self.internal_iterations=self.optimizer.state[self.parameters[0]]['n_iter']
        with torch.no_grad():nll=float(self.loss())
        if not math.isfinite(nll):raise FloatingPointError('physical post-step NLL')
        if fixed_digest(self.model)!=self.fixed_digest:raise ValueError('gate/ranker/critic changed')
        self.logs.append(dict(call=self.calls,NLL=nll,closures=self.closures,internal_iterations=self.internal_iterations))
        self.inflight=False
        return self.logs[-1]

    def snapshot(self):
        if self.inflight:raise ValueError('partial solver state')
        return copy.deepcopy(dict(format=FORMAT,identity=self.identity,config=self.config,
            initial_digest=self.initial_digest,fixed_digest=self.fixed_digest,dataset_digest=self.dataset_digest,
            model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),calls=self.calls,
            closures=self.closures,internal_iterations=self.internal_iterations,logs=self.logs,inflight=False))

    def restore(self,state):
        for name,expected in dict(format=FORMAT,identity=self.identity,config=self.config,
                initial_digest=self.initial_digest,fixed_digest=self.fixed_digest,
                dataset_digest=self.dataset_digest,inflight=False).items():
            if state.get(name)!=expected:raise ValueError('physical restore binding: '+name)
        self.model.load_state_dict(state['model']);self.optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
        for name in ('calls','closures','internal_iterations','logs'):setattr(self,name,copy.deepcopy(state[name]))
        if fixed_digest(self.model)!=self.fixed_digest:raise ValueError('fixed heads mismatch')
