"""Common BC candidate: causal wait/grant gate and conditional cohort ranking.

The complete logical action support is unchanged. The probability law changes.
This module has no rollout, data access, implicit optimizer step, or PPO entry.
"""
import copy
import math
from collections import Counter
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from r20_6g_tsn.research.kj1_td_joint_learner_v1 import (
    Counted31Distribution, content_digest, unpack31, _validated_menu)


FORMAT = 'KJ1_COMMON_GATE_RANK_ROOT_BC_V6'


class GateRankModel(nn.Module):
    def __init__(self, source, *, gated):
        super().__init__()
        if type(gated) is not bool:
            raise ValueError('explicit policy family required')
        self.gated = gated
        self.root_actor = copy.deepcopy(source.root_actor)
        self.gate_actor = copy.deepcopy(source.root_actor) if gated else None
        self.grant_actor = copy.deepcopy(source.grant_actor)
        self.critic = copy.deepcopy(source.critic)
        for network in (self.grant_actor, self.critic):
            network.requires_grad_(False)
        self.source_digest = content_digest(source.state_dict())

    def root_parameters(self):
        return tuple(self.root_actor.parameters()) + (
            tuple(self.gate_actor.parameters()) if self.gated else ())

    def fixed_digest(self):
        return content_digest((self.grant_actor.state_dict(), self.critic.state_dict()))

    def grant_view(self):
        return SimpleNamespace(actor=self.grant_actor, critic=self.critic)


class FreeDistribution:
    """rho * pi(cohort|grant), or the matched original counted flat policy.

    Gate input: the original 31 public features of the best public-priority
    legal cohort summary and of wait. No target mask, UE identity, endpoint,
    or teacher action enters the forward pass. Ties use original logical order.
    Empty grant support forces wait. rho does not depend on multiplicity.
    """
    def __init__(self, model, features, counts, inverse):
        features, counts = _validated_menu(features, counts, inverse)
        self.features, self.counts, self.inverse = features, counts, tuple(inverse)
        wait = features[:, 3].bool() & counts.gt(0)
        waits = [i for i, g in enumerate(inverse) if bool(wait[g])]
        if len(waits) != 1 or bool(features[:, 3].ne(features[:, 3].bool().float()).any()):
            raise ValueError('FREE root needs exactly one actual binary-marked wait')
        self.wait_index, self.wait_group = waits[0], int(inverse[waits[0]])
        self.grant_mask = counts.gt(0) & ~wait
        self.has_grants = bool(self.grant_mask.any())
        self.logits = model.root_actor(features).squeeze(-1)
        if not bool(torch.isfinite(self.logits).all()):
            raise FloatingPointError('nonfinite root scores')
        z = self.logits.to(torch.float64)
        log_counts = counts.to(torch.float64).log()
        if not self.has_grants:
            zero = z.sum() * 0.
            self.log_grant = zero - torch.inf
            self.log_wait = zero
            self.conditional_log_probs = torch.full_like(z, -torch.inf)
            self.individual_log_probs = torch.where(wait, zero, -torch.inf)
            self.summary_group = None
        else:
            grant_z = torch.logsumexp((z + log_counts)[self.grant_mask], 0)
            self.conditional_log_probs = torch.where(self.grant_mask, z-grant_z, -torch.inf)
            if model.gated:
                # This four-component public priority is already present in v5
                # aligned cohort features. It is not the supervised target set.
                ranks = [tuple(float(row[k])*(1 if k in (23, 21) else -1)
                               for k in (23, 21, 17, 19)) for row in features]
                available = [i for i, g in enumerate(inverse) if bool(self.grant_mask[g])]
                best = max(available, key=lambda i: ranks[int(inverse[i])])
                self.summary_group = int(inverse[best])
                pair = features[[self.summary_group, self.wait_group]]
                gate_scores = model.gate_actor(pair).squeeze(-1).to(torch.float64)
                gate_logit = gate_scores[0] - gate_scores[1]
            else:
                self.summary_group = None
                gate_logit = grant_z-z[self.wait_group]
            self.log_grant = F.logsigmoid(gate_logit)
            self.log_wait = F.logsigmoid(-gate_logit)
            self.individual_log_probs = torch.where(
                self.grant_mask, self.log_grant+self.conditional_log_probs, self.log_wait)
        self.group_probs = self.individual_log_probs.exp()*counts.to(torch.float64)
        self.grant_probability = self.log_grant.exp()

    def log_prob(self, index):
        if type(index) is not int or not 0 <= index < len(self.inverse):
            raise ValueError('root index outside complete original menu')
        return self.individual_log_probs[self.inverse[index]]

    def target_terms(self, targets):
        target_counts = Counter(self.inverse[i] for i in targets)
        groups = list(target_counts)
        if not groups:
            raise ValueError('empty target')
        target_lp = torch.logsumexp(torch.stack([
            self.individual_log_probs[g]+math.log(target_counts[g]) for g in groups]), 0)
        grant_targets = [g for g in groups if bool(self.grant_mask[g])]
        if grant_targets and self.wait_group in groups:
            raise ValueError('mixed wait/grant label requires a separately registered objective')
        if grant_targets:
            conditional_lp = torch.logsumexp(torch.stack([
                self.conditional_log_probs[g]+math.log(target_counts[g]) for g in grant_targets]), 0)
            return target_lp, self.log_grant, conditional_lp
        return target_lp, self.log_wait, self.log_wait*0.

    def individual_argmax(self):
        best = self.individual_log_probs.max()
        return next(i for i,g in enumerate(self.inverse) if self.individual_log_probs[g]==best)

    def conditional_argmax(self):
        if not self.has_grants:
            return None
        best = self.conditional_log_probs.max()
        return next(i for i,g in enumerate(self.inverse) if self.conditional_log_probs[g]==best)

    def hierarchical_argmax(self):
        # Report separately from global joint MAP. This is not silently used
        # as the old policy's argmax metric or a new deployment evaluation.
        return self.wait_index if self.grant_probability <= .5 else self.conditional_argmax()

    def sample(self, generator):
        if not self.has_grants:
            return self.wait_index, float(self.log_wait.detach())
        if float(torch.rand((), generator=generator)) >= float(self.grant_probability.detach()):
            return self.wait_index, float(self.log_wait.detach())
        conditional = self.conditional_log_probs.exp()*self.counts
        group = int(torch.multinomial(conditional, 1, generator=generator))
        members = [i for i,g in enumerate(self.inverse) if g==group]
        picked = members[int(torch.randint(len(members), (1,), generator=generator))]
        return picked, float(self.log_prob(picked).detach())


class RootBC:
    """Matched fixed schedule from one saved v5 model; only FREE root trains."""
    def __init__(self, source, samples, config, *, gated, seed, identity, guard=lambda: None):
        if not identity or not samples or any(s['source'].get('role')!='TRAIN' or
                s['source'].get('split')=='heldout' for s in samples):
            raise ValueError('registered fit TRAIN examples only')
        keys = ('learning_rate','adam_eps','max_grad_norm','minibatch_size','update_epochs')
        self.config = {k:config[k] for k in keys}
        if any(not math.isfinite(self.config[k]) or self.config[k]<=0 for k in keys[:3]):
            raise ValueError('invalid optimizer configuration')
        if any(type(self.config[k]) is not int or self.config[k]<=0 for k in keys[3:]):
            raise ValueError('invalid finite schedule')
        self.model = GateRankModel(source, gated=gated)
        self.gated, self.seed, self.identity, self.guard = gated, seed, identity, guard
        self.dataset_digest = content_digest(tuple(samples))
        self.records = []
        for sample in samples:
            if sample['mode']=='MAINTENANCE':
                self.records.append(None)
                continue
            if sample['mode']!='FREE_FACTORIZED':
                raise ValueError('unknown head mode')
            f,c,i = unpack31(sample['root_payload'])
            if bool(f[:,28:31].ne(0).any()):
                raise ValueError('common BC must mask VQ inputs')
            self.records.append((f,c,i,tuple(sample['root_targets'])))
        self.parameters = self.model.root_parameters()
        self.fixed_digest = self.model.fixed_digest()
        self.initial_digest = content_digest(self.model.state_dict())
        # Explicit new diagnostic optimizer for BOTH control and candidate.
        # Prior Adam is preserved in its source artifact, not called resumed.
        self.optimizer = torch.optim.Adam(self.parameters, lr=config['learning_rate'], eps=config['adam_eps'])
        self.generator = torch.Generator().manual_seed(seed)
        self.epoch, self.order, self.offset, self.updates = 0, None, 0, 0
        self.logs, self.inflight = [], False

    @property
    def complete(self):
        return self.epoch >= self.config['update_epochs']

    def step(self):
        if self.complete:
            return None
        self.guard()
        if self.order is None:
            self.order = torch.randperm(len(self.records), generator=self.generator).tolist()
            self.offset = 0
        indices = self.order[self.offset:self.offset+self.config['minibatch_size']]
        self.optimizer.zero_grad(set_to_none=True)
        losses=[]; gates=[]; ranks=[]
        zero = self.parameters[0].sum()*0.
        for i in indices:
            self.guard()
            record = self.records[i]
            if record is None:
                losses.append(zero)
                continue
            f,c,inv,targets = record
            dist = FreeDistribution(self.model, f,c,inv)
            joint,gate,rank = dist.target_terms(targets)
            losses.append(-joint); gates.append(-gate); ranks.append(-rank)
        loss = torch.stack(losses).mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('nonfinite root BC loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.config['max_grad_norm'])
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError('nonfinite root gradient')
        self.guard(); self.inflight=True
        self.optimizer.step()
        self.updates+=1; self.offset+=len(indices)
        log=dict(update=self.updates, epoch=self.epoch, examples=len(indices),
            free_examples=len(gates), root_nll=float(loss.detach()),
            gate_nll_sum=float(torch.stack(gates).sum().detach()) if gates else 0.,
            conditional_nll_sum=float(torch.stack(ranks).sum().detach()) if ranks else 0.,
            gradient_norm=float(norm))
        self.logs.append(log)
        if self.offset>=len(self.records):
            self.epoch+=1; self.order=None; self.offset=0
        self.inflight=False
        if self.fixed_digest!=self.model.fixed_digest():
            raise ValueError('child/maintenance/critic changed')
        return log

    def snapshot(self):
        if self.inflight:
            raise ValueError('optimizer step is not a complete boundary')
        return copy.deepcopy(dict(format=FORMAT, identity=self.identity, gated=self.gated,
            source_digest=self.model.source_digest, dataset_digest=self.dataset_digest,
            config=self.config, seed=self.seed, initial_digest=self.initial_digest,
            fixed_digest=self.fixed_digest, model=self.model.state_dict(),
            optimizer=self.optimizer.state_dict(), generator=self.generator.get_state(),
            epoch=self.epoch, order=self.order, offset=self.offset, updates=self.updates,
            logs=self.logs, inflight=False))

    def restore_snapshot(self, state):
        expected=dict(format=FORMAT, identity=self.identity, gated=self.gated,
            source_digest=self.model.source_digest, dataset_digest=self.dataset_digest,
            config=self.config, seed=self.seed, initial_digest=self.initial_digest,
            fixed_digest=self.fixed_digest, inflight=False)
        if any(state.get(k)!=v for k,v in expected.items()):
            raise ValueError('BC restore source/identity/data/policy/config mismatch')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.generator.set_state(state['generator'])
        self.epoch,self.order = state['epoch'],copy.deepcopy(state['order'])
        self.offset,self.updates = state['offset'],state['updates']
        self.logs,self.inflight = copy.deepcopy(state['logs']),False
        if self.fixed_digest!=self.model.fixed_digest():
            raise ValueError('restored fixed heads differ')
