"""Actual PPO adapter for the validated complete counted-menu codec.

Training equations reuse the frozen CandidatePPO.update. This round calls only
select/record/codec and offline finish on a complete episode, never update.
"""
import math
from pathlib import Path
from typing import Callable
import torch
from torch import nn
from r20_6g_tsn.rl.interfaces import gae
from r20_6g_tsn.research.standard_nr_kj1_rl_learner_v1 import CandidatePPO,LearnerScopeExit
from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import CountedDistribution,pack,unpack


class SharedCandidatePPO(CandidatePPO):
    def __init__(self,*args,allow_updates=False,**kwargs):
        super().__init__(*args,**kwargs)
        self.allow_updates=allow_updates

    def select_menu(self,menu,*,deterministic=False,record=False):
        self.guard();menu._live()
        if self.frozen and (not deterministic or record):raise ValueError('frozen actor collection forbidden')
        with torch.no_grad():
            dist=CountedDistribution(self.model,menu.features,menu.multiplicities)
            mass=float((menu.multiplicities.double()*dist.individual_log_probs.exp()).sum())
            if abs(mass-1)>1e-12:raise FloatingPointError('counted mass')
            index=menu.deterministic_index(dist.logits) if deterministic else menu.sample_index(dist,self.generator)
            log_prob=float(dist.log_prob(index,menu.inverse));value=float(dist.value)
        if not all(math.isfinite(v) for v in (log_prob,value)):raise FloatingPointError('behavior stats')
        if record:self.record_menu(menu,index,log_prob,value)
        self.guard();return index,log_prob,value

    def record_menu(self,menu,index,log_prob,value):
        if self.frozen or (self.buffer and self.buffer[-1]['terminated']):raise ValueError('invalid collection state')
        if not 0<=index<menu.size:raise ValueError('outside complete menu')
        self.guard();payload=pack(menu);self.guard()
        if self.buffer_bytes+len(payload)>self.max_buffer_bytes:
            raise LearnerScopeExit('RL_REPLAY_STORAGE_BUDGET__NO_TRIM_OR_RETRY')
        self.buffer.append(dict(payload=payload,rows=menu.size,action=index,log_prob=log_prob,value=value,reward=0.,terminated=False))
        self.buffer_bytes+=len(payload)

    def save_session(self,path,*,bindings,complete):
        path=Path(path)
        if path.exists():raise FileExistsError(path)
        torch.save(dict(format='KJ1_SHARED_PPO_COLLECTION_SESSION_V1',config=self.config,seed=self.seed,
            feature_names=self.feature_names,model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),
            generator=self.generator.get_state(),updates=self.updates,completed_episode_updates=self.completed_episode_updates,
            replay_storage='zlib1_unique_binary32_counts_complete_inverse',buffer_bytes=self.buffer_bytes,
            bindings=bindings,complete=complete,allow_updates=False,torch_version=str(torch.__version__)),path)

    def update(self, *, guard: Callable[[], None] | None = None):
        if not self.allow_updates:
            raise ValueError('UPDATES_NOT_AUTHORIZED_IN_COLLECTION_PHASE')
        if self.frozen or not self.buffer or not self.buffer[-1]['terminated']:
            raise ValueError('PPO update requires one complete unfrozen trajectory')
        guard = guard or self.guard
        guard()
        c = self.config
        rows = self.buffer
        advantage, returns = gae([row['reward'] for row in rows],
            [row['value'] for row in rows], [row['terminated'] for row in rows],
            c['gamma'], c['gae_lambda'], bootstrap_value=0.)
        # Do not center a constant terminal return within a single episode.
        advantages = torch.tensor(advantage, dtype=torch.float32)
        targets = torch.tensor(returns, dtype=torch.float32)
        logs = []
        for epoch in range(c['update_epochs']):
            guard()
            order = torch.randperm(len(rows), generator=self.generator).tolist()
            for start in range(0, len(order), c['minibatch_size']):
                guard()
                policy_terms, value_terms, entropies = [], [], []
                for index in order[start:start+c['minibatch_size']]:
                    guard()
                    row = rows[index]
                    features, counts, inverse = unpack(row['payload'])
                    guard()
                    dist = CountedDistribution(self.model, features, counts)
                    value = dist.value
                    log_prob = dist.log_prob(row['action'], inverse)
                    ratio = (log_prob-row['log_prob']).exp()
                    raw = ratio*advantages[index]
                    clipped = ratio.clamp(1-c['clip_epsilon'], 1+c['clip_epsilon'])*advantages[index]
                    policy_terms.append(-torch.minimum(raw, clipped))
                    value_terms.append((value-targets[index]).square())
                    entropies.append(dist.entropy())
                policy_loss = torch.stack(policy_terms).mean()
                value_loss = torch.stack(value_terms).mean()
                entropy = torch.stack(entropies).mean()
                loss = policy_loss+c['value_coef']*value_loss-c['entropy_coef']*entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite K-J1 PPO objective')
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.model.parameters(), c['max_grad_norm'])
                if not torch.isfinite(norm):
                    raise FloatingPointError('nonfinite K-J1 PPO gradient')
                guard()
                self.optimizer.step()
                self.updates += 1
                logs.append(dict(epoch=epoch, update=self.updates, loss=float(loss.detach()),
                    policy_loss=float(policy_loss.detach()), value_loss=float(value_loss.detach()),
                    entropy=float(entropy.detach()), gradient_norm=float(norm)))
                guard()
        self.completed_episode_updates += 1
        self.buffer = []
        self.buffer_bytes = 0
        return logs
