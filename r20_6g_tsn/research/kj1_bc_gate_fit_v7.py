"""Bounded gate-only fitting; preserves the complete v6 probability family.

No rollouts or implicit fitting on import. The caller owns data, budget and
solver registration. Rank/child/maintenance/critic weights are immutable.
"""
import copy
import math
import torch
from torch.nn import functional as F
from r20_6g_tsn.research.kj1_bc_gate_rank_v6 import FreeDistribution
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest, unpack31

FORMAT = 'KJ1_FROZEN_RANK_GATE_ONLY_BC_V7'


def fixed_digest(model):
    return content_digest((model.root_actor.state_dict(), model.grant_actor.state_dict(),
                           model.critic.state_dict()))


class GateFitter:
    def __init__(self, model, samples, config, *, solver, identity, seed, guard=lambda: None):
        if solver not in ('adam', 'lbfgs') or not identity:
            raise ValueError('explicit registered solver and identity required')
        if not samples or any(s['source'].get('role') != 'TRAIN' or
                              s['source'].get('split', '').startswith('heldout') for s in samples):
            raise ValueError('registered fit TRAIN labels only')
        self.model = copy.deepcopy(model)
        self.model.requires_grad_(False)
        self.model.gate_actor.requires_grad_(True)
        self.parameters = tuple(self.model.gate_actor.parameters())
        self.identity, self.solver, self.seed = identity, solver, seed
        self.config = copy.deepcopy(config)
        self.guard = guard
        self.initial_digest = content_digest(self.model.state_dict())
        self.fixed_digest = fixed_digest(self.model)
        self.dataset_digest = content_digest(tuple(samples))
        self.records, pairs, labels = [], [], []
        with torch.no_grad():
            for sample in samples:
                if sample['mode'] != 'FREE_FACTORIZED':
                    self.records.append(None)
                    continue
                f,c,inv = unpack31(sample['root_payload'])
                if bool(f[:,28:31].ne(0).any()):
                    raise ValueError('common BC needs neutral VQ columns')
                d = FreeDistribution(self.model, f,c,inv)
                if not d.has_grants:
                    self.records.append(None)
                    continue
                grant = sample['action_kind'] != 'advance'
                target_wait = d.wait_index in sample['root_targets']
                if target_wait == grant:
                    raise ValueError('branch target mismatch')
                self.records.append(len(pairs))
                pairs.append(f[[d.summary_group,d.wait_group]].clone())
                labels.append(float(grant))
        if not pairs:
            raise ValueError('no nonforced gate examples')
        self.pairs = torch.stack(pairs)
        self.labels = torch.tensor(labels, dtype=torch.float64)
        self.optimizer = (torch.optim.Adam(self.parameters, lr=config['adam']['learning_rate'],
                          eps=config['adam']['adam_eps']) if solver == 'adam' else
                          torch.optim.LBFGS(self.parameters, **config['lbfgs']))
        self.generator = torch.Generator().manual_seed(seed)
        self.epoch, self.order, self.offset = 0, None, 0
        self.calls, self.closures, self.internal_iterations = 0, 0, 0
        self.logs, self.inflight = [], False

    def loss(self, indices=None):
        if indices is None:
            ids = list(range(len(self.pairs)))
            denominator = len(self.records)
        else:
            ids = [self.records[i] for i in indices if self.records[i] is not None]
            denominator = len(indices)
        if not ids:
            return self.parameters[0].sum()*0.
        pair = self.pairs[ids]
        scores = self.model.gate_actor(pair.reshape(-1,31)).reshape(-1,2).to(torch.float64)
        return F.binary_cross_entropy_with_logits(scores[:,0]-scores[:,1], self.labels[ids],
                                                  reduction='sum')/denominator

    @property
    def complete(self):
        return (self.epoch >= self.config['adam']['update_epochs'] if self.solver == 'adam'
                else self.calls >= self.config['lbfgs_calls'])

    def step(self):
        if self.complete:
            return None
        self.guard()
        self.inflight = True
        before_closures = self.closures
        if self.solver == 'adam':
            if self.order is None:
                self.order = torch.randperm(len(self.records),generator=self.generator).tolist()
                self.offset = 0
            ids = self.order[self.offset:self.offset+self.config['adam']['minibatch_size']]
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.loss(ids)
            if not bool(torch.isfinite(loss)): raise FloatingPointError('gate loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.parameters,self.config['adam']['max_grad_norm'])
            if not bool(torch.isfinite(norm)): raise FloatingPointError('gate gradient')
            self.guard(); self.optimizer.step(); self.closures += 1
            self.internal_iterations += 1
            self.offset += len(ids)
            if self.offset == len(self.records):
                self.epoch += 1; self.order = None; self.offset = 0
        else:
            def closure():
                self.guard()
                if self.closures >= self.config['max_lbfgs_closures']:
                    raise TimeoutError('registered finite solver evaluation limit')
                self.closures += 1
                self.optimizer.zero_grad(set_to_none=True)
                loss = self.loss()
                if not bool(torch.isfinite(loss)): raise FloatingPointError('gate loss')
                loss.backward()
                if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in self.parameters):
                    raise FloatingPointError('gate gradient')
                # A true gradient is required by the curvature/line search.
                # PPO and the inherited Adam control keep their original clip.
                return loss
            self.optimizer.step(closure)
            self.internal_iterations = self.optimizer.state[self.parameters[0]]['n_iter']
        self.calls += 1
        with torch.no_grad(): full_loss = float(self.loss())
        if not math.isfinite(full_loss): raise FloatingPointError('post-step loss')
        if fixed_digest(self.model) != self.fixed_digest:
            raise ValueError('frozen rank/other heads changed')
        self.logs.append(dict(call=self.calls, full_fit_gate_nll=full_loss,
            closures=self.closures, call_closures=self.closures-before_closures,
            internal_iterations=self.internal_iterations))
        self.inflight = False
        return self.logs[-1]

    def snapshot(self):
        if self.inflight: raise ValueError('incomplete optimizer boundary')
        return copy.deepcopy(dict(format=FORMAT,identity=self.identity,solver=self.solver,
            seed=self.seed,config=self.config,initial_digest=self.initial_digest,
            fixed_digest=self.fixed_digest,dataset_digest=self.dataset_digest,
            model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),
            generator=self.generator.get_state(),epoch=self.epoch,order=self.order,
            offset=self.offset,calls=self.calls,closures=self.closures,
            internal_iterations=self.internal_iterations,logs=self.logs,inflight=False))

    def restore(self, state):
        for name,expected in dict(format=FORMAT,identity=self.identity,solver=self.solver,
              seed=self.seed,config=self.config,initial_digest=self.initial_digest,
              fixed_digest=self.fixed_digest,dataset_digest=self.dataset_digest,inflight=False).items():
            if state.get(name) != expected: raise ValueError('restore binding mismatch: '+name)
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
        self.generator.set_state(state['generator'])
        for name in ('epoch','order','offset','calls','closures','internal_iterations','logs'):
            setattr(self,name,copy.deepcopy(state[name]))
        if fixed_digest(self.model) != self.fixed_digest: raise ValueError('fixed model mismatch')
