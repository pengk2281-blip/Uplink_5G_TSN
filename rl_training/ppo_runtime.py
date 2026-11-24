"""Single-agent masked PPO: clipped objective and scalar GAE; no CMA or VQ.

Numerical dependency isolated like the existing baseline_training backend so
the protected migration/core modules remain free of direct learning imports.
"""
import hashlib
import io
import math
import torch
from torch import nn
from torch.distributions import Categorical
from r20_6g_tsn.rl.interfaces import gae, load_rl_config


class ActorCritic(nn.Module):
    def __init__(self, config):
        super().__init__()
        def mlp(output):
            layers = []; width = config['observation_dim']
            for _ in range(config['num_layers']):
                layers.extend((nn.Linear(width, config['hidden_dim']), nn.ReLU(),
                               nn.LayerNorm(config['hidden_dim'])))
                width = config['hidden_dim']
            layers.append(nn.Linear(width, output))
            return nn.Sequential(*layers)
        self.actor = mlp(config['action_dim'])
        self.critic = mlp(1)

    def forward(self, features, masks):
        if not masks.any(dim=-1).all():
            raise ValueError('categorical distribution needs a legal action')
        logits = self.actor(features).masked_fill(~masks, float('-inf'))
        return Categorical(logits=logits), self.critic(features).squeeze(-1)


class PPO:
    def __init__(self, config=None, *, seed=42):
        self.config = dict(config or load_rl_config())
        self.seed = seed
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(seed)
        self.model = ActorCritic(self.config).cpu()
        self.optimizer = torch.optim.Adam(self.model.parameters(),
            lr=self.config['learning_rate'], eps=self.config['adam_eps'])
        self.updates = 0

    @staticmethod
    def _inputs(observations):
        features = torch.tensor([o.features for o in observations], dtype=torch.float32)
        masks = torch.tensor([o.action_mask for o in observations], dtype=torch.bool)
        return features, masks

    def act(self, observation, *, deterministic=False):
        features, masks = self._inputs([observation])
        with torch.no_grad():
            dist, value = self.model(features, masks)
            action = dist.logits.argmax(-1) if deterministic else dist.sample()
            return int(action.item()), float(dist.log_prob(action).item()), float(value.item())

    def probabilities(self, observation):
        with torch.no_grad():
            features, masks = self._inputs([observation])
            dist, _ = self.model(features, masks)
            return tuple(dist.probs[0].tolist())

    def parameter_digest(self):
        h = hashlib.sha256()
        for key, tensor in sorted(self.model.state_dict().items()):
            h.update(key.encode()); h.update(tensor.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def update(self, trajectory):
        if not trajectory or not trajectory[-1]['terminated']:
            raise ValueError('acceptance training updates complete drained episodes only')
        c = self.config
        features, masks = self._inputs([row['observation'] for row in trajectory])
        actions = torch.tensor([row['action'] for row in trajectory], dtype=torch.long)
        if not masks[torch.arange(len(actions)), actions].all():
            raise ValueError('replay contains a masked action')
        old_log = torch.tensor([row['log_prob'] for row in trajectory], dtype=torch.float32)
        adv, returns = gae([row['reward'] for row in trajectory],
            [row['value'] for row in trajectory], [row['terminated'] for row in trajectory],
            c['gamma'], c['gae_lambda'], bootstrap_value=0.0)
        advantages = torch.tensor(adv, dtype=torch.float32)
        advantages = (advantages-advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
        targets = torch.tensor(returns, dtype=torch.float32)
        log = []
        for _ in range(c['update_epochs']):
            indices = torch.randperm(len(trajectory))
            for start in range(0, len(indices), c['minibatch_size']):
                batch = indices[start:start+c['minibatch_size']]
                dist, value = self.model(features[batch], masks[batch])
                ratio = (dist.log_prob(actions[batch])-old_log[batch]).exp()
                raw = ratio*advantages[batch]
                clipped = ratio.clamp(1-c['clip_epsilon'], 1+c['clip_epsilon'])*advantages[batch]
                policy_loss = -torch.minimum(raw, clipped).mean()
                value_loss = (value-targets[batch]).square().mean()
                entropy = dist.entropy().mean()
                loss = policy_loss+c['value_coef']*value_loss-c['entropy_coef']*entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError('non-finite PPO objective')
                self.optimizer.zero_grad()
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.model.parameters(), c['max_grad_norm'])
                if not torch.isfinite(norm):
                    raise FloatingPointError('non-finite PPO gradient')
                self.optimizer.step(); self.updates += 1
                row = dict(loss=float(loss.detach()), policy_loss=float(policy_loss.detach()),
                    value_loss=float(value_loss.detach()), entropy=float(entropy.detach()),
                    gradient_norm=float(norm), update=self.updates)
                if not all(math.isfinite(v) for v in row.values()):
                    raise FloatingPointError('non-finite update record')
                log.append(row)
        return log

    def save(self, path, bindings):
        data = {'format': 'G6-PPO-v1', 'config': self.config, 'seed': self.seed,
                'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
                'rng': torch.get_rng_state(), 'updates': self.updates,
                'bindings': dict(bindings), 'torch_version': str(torch.__version__),
                'virtual_queue': False, 'checkpoint_selection': 'last_not_best'}
        buffer = io.BytesIO(); torch.save(data, buffer)
        path.write_bytes(buffer.getvalue())
        return hashlib.sha256(buffer.getvalue()).hexdigest()

    @classmethod
    def load(cls, path, *, expected_bindings):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload.get('format') != 'G6-PPO-v1' or payload.get('virtual_queue') is not False:
            raise ValueError('old/foreign/VQ checkpoint rejected')
        if payload['bindings'] != expected_bindings or payload['config'] != load_rl_config():
            raise ValueError('checkpoint contract/profile/trace/runtime bindings mismatch')
        obj = cls(payload['config'], seed=payload['seed'])
        obj.model.load_state_dict(payload['model'])
        obj.optimizer.load_state_dict(payload['optimizer'])
        obj.updates = payload['updates']
        torch.set_rng_state(payload['rng'])
        return obj
