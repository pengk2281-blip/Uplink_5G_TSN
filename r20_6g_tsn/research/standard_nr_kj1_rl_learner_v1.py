"""Independent K-J1 candidate PPO backend; no environment or VQ access.

The parent protocol fixes the public feature names and the numerical recipe.
Shared candidate scoring follows the small [32, 16] Tanh encoder in
``rl_training/stage8c3c_actor.py``; none of its private packet features migrate.
PPO/GAE equations reuse ``rl_training/ppo_runtime.py`` and the pure ``gae``
helper.  Undiscounted terminal return and no per-episode centering follow the
existing message/batch learning recipes.  Those sources provide numerical
choices, not authorization or evidence for this independent experiment.

Only public feature matrices enter act/critic. Offline terminal reward enters
finish_episode/update exclusively, never the next actor observation. A buffer
limit is an explicit scope stop, never a reason to drop actions or history.
"""
from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path
from typing import Callable, Sequence
import zlib

import torch
from torch import nn
from torch.distributions import Categorical

from r20_6g_tsn.rl.interfaces import gae


class LearnerScopeExit(RuntimeError):
    """Finite interface/storage scope ended without a completed result."""


def _pack_public_tensors(features, mask):
    """Lossless replay encoding; feature precision and the full mask persist."""
    feature_bytes = features.detach().contiguous().numpy().tobytes()
    mask_bytes = mask.detach().contiguous().numpy().tobytes()
    return zlib.compress(feature_bytes + mask_bytes, level=1)


def _unpack_public_tensors(payload, rows, feature_dim):
    storage = bytearray(zlib.decompress(payload))
    feature_values = rows * feature_dim
    if len(storage) != feature_values * 4 + rows:
        raise ValueError('lossless replay payload length mismatch')
    # Writable bytearray avoids readonly-buffer warnings and keeps each decode
    # separate. Tensor storage owns its Python buffer for autograd's lifetime.
    features = torch.frombuffer(storage, dtype=torch.float32,
        count=feature_values).reshape(rows, feature_dim)
    mask = torch.frombuffer(storage, dtype=torch.bool,
        count=rows, offset=feature_values * 4)
    return features, mask


def replay_roundtrip_case():
    """Synthetic bitwise compression check; no model or optimizer is created."""
    features = torch.tensor([[0., -0., 1., -2.], [1e-30, 1e30, 0.5, -0.25]], dtype=torch.float32)
    mask = torch.tensor([True, False])
    payload = _pack_public_tensors(features, mask)
    decoded, decoded_mask = _unpack_public_tensors(payload, len(features), features.shape[1])
    feature_equal = decoded.contiguous().numpy().tobytes() == features.numpy().tobytes()
    mask_equal = decoded_mask.contiguous().numpy().tobytes() == mask.numpy().tobytes()
    if not feature_equal or not mask_equal:
        raise RuntimeError('lossless replay bitwise roundtrip failed')
    return dict(bitwise_features=True, bitwise_legal_mask=True,
        compressed_payload_bytes=len(payload), compression='zlib_level_1',
        model_constructions=0, optimizer_updates=0)


class CandidateActorCritic(nn.Module):
    def __init__(self, feature_dim: int, hidden_dims: Sequence[int]):
        super().__init__()

        def network():
            layers = []
            width = feature_dim
            for size in hidden_dims:
                layers.extend((nn.Linear(width, size), nn.Tanh()))
                width = size
            layers.append(nn.Linear(width, 1))
            return nn.Sequential(*layers)

        self.actor = network()
        self.critic = network()

    def forward(self, features, legal_mask):
        if not legal_mask.any():
            raise ValueError('candidate menu has no legal action')
        logits = self.actor(features).squeeze(-1)
        if not torch.isfinite(logits[legal_mask]).all():
            raise FloatingPointError('nonfinite candidate score')
        # A permutation invariant public context; no ordered UE-ID embedding.
        pooled = features[legal_mask].mean(dim=0)
        value = self.critic(pooled).squeeze(-1)
        if not torch.isfinite(value):
            raise FloatingPointError('nonfinite public-state critic')
        return Categorical(logits=logits.masked_fill(~legal_mask, -torch.inf)), value


class CandidatePPO:
    """Variable complete menus with a shared scorer and bounded replay storage.

    ``max_buffer_bytes`` counts losslessly compressed feature/mask payload bytes,
    not Python overhead or process RSS. Decoded tensors retain identical float32
    bits and the complete mask. The independent supervisor and ``guard`` callback
    enforce whole-process memory and wall.
    All config values must already be frozen by the parent protocol.
    """
    def __init__(self, config: dict, *, seed: int,
                 feature_names: Sequence[str], max_buffer_bytes: int,
                 guard: Callable[[], None] | None = None):
        self.config = dict(config)
        self.feature_names = tuple(feature_names)
        if not self.feature_names or len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError('feature names must be nonempty and unique')
        required = ('hidden_dims', 'learning_rate', 'adam_eps', 'gamma',
                    'gae_lambda', 'clip_epsilon', 'entropy_coef', 'value_coef',
                    'max_grad_norm', 'minibatch_size', 'update_epochs')
        missing = [key for key in required if key not in self.config]
        if missing:
            raise ValueError('unregistered learner configuration: ' + ','.join(missing))
        if self.config['gamma'] != 1 or self.config['gae_lambda'] != 1:
            raise ValueError('this terminal-objective recipe requires undiscounted MC')
        for key in ('learning_rate', 'adam_eps', 'clip_epsilon', 'value_coef', 'max_grad_norm'):
            if not math.isfinite(self.config[key]) or self.config[key] <= 0:
                raise ValueError('invalid learner coefficient: ' + key)
        if not math.isfinite(self.config['entropy_coef']) or self.config['entropy_coef'] < 0:
            raise ValueError('invalid entropy coefficient')
        for key in ('minibatch_size', 'update_epochs'):
            if type(self.config[key]) is not int or self.config[key] <= 0:
                raise ValueError('invalid positive integer: ' + key)
        if (not self.config['hidden_dims'] or
                any(type(width) is not int or width <= 0 for width in self.config['hidden_dims'])):
            raise ValueError('invalid shared scorer dimensions')
        if type(max_buffer_bytes) is not int or max_buffer_bytes <= 0:
            raise ValueError('replay tensor budget must be frozen and positive')
        self.seed = seed
        self.max_buffer_bytes = max_buffer_bytes
        self.buffer_bytes = 0
        self.buffer = []
        self.updates = 0
        self.completed_episode_updates = 0
        self.frozen = False
        self.guard = guard or (lambda: None)
        self.guard()
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.model = CandidateActorCritic(len(self.feature_names), self.config['hidden_dims']).cpu()
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.optimizer = torch.optim.Adam(self.model.parameters(),
            lr=self.config['learning_rate'], eps=self.config['adam_eps'])
        self.guard()

    def _inputs(self, feature_rows, legal_mask=None):
        features = torch.as_tensor(feature_rows, dtype=torch.float32, device='cpu')
        if features.ndim != 2 or features.shape[1] != len(self.feature_names) or not len(features):
            raise ValueError('public feature matrix does not match frozen schema')
        if not torch.isfinite(features).all():
            raise ValueError('public feature matrix contains nonfinite input')
        mask = (torch.ones(len(features), dtype=torch.bool) if legal_mask is None
                else torch.as_tensor(legal_mask, dtype=torch.bool, device='cpu'))
        if mask.shape != (len(features),) or not mask.any():
            raise ValueError('legal mask does not match complete candidate menu')
        return features, mask

    def score(self, feature_rows, legal_mask=None):
        self.guard()
        features, mask = self._inputs(feature_rows, legal_mask)
        with torch.no_grad():
            dist, value = self.model(features, mask)
            result = tuple(dist.logits.tolist()), float(value)
        self.guard()
        return result

    def probabilities(self, feature_rows, legal_mask=None):
        self.guard()
        features, mask = self._inputs(feature_rows, legal_mask)
        with torch.no_grad():
            dist, _ = self.model(features, mask)
            result = tuple(dist.probs.tolist())
        self.guard()
        return result

    def select(self, feature_rows, legal_mask=None, *, deterministic=False, record=False):
        self.guard()
        if self.frozen and (not deterministic or record):
            raise ValueError('evaluation policy must be deterministic and cannot collect replay')
        features, mask = self._inputs(feature_rows, legal_mask)
        self.guard()
        with torch.no_grad():
            dist, value = self.model(features, mask)
            action = (int(dist.logits.argmax()) if deterministic else
                      int(torch.multinomial(dist.probs, 1, generator=self.generator)))
            log_prob = float(dist.log_prob(torch.tensor(action)))
            value = float(value)
        self.guard()
        if record:
            self.record(features, mask, action, log_prob, value)
        self.guard()
        return action, log_prob, value

    def record(self, feature_rows, legal_mask, action, log_prob, value):
        if self.frozen or (self.buffer and self.buffer[-1]['terminated']):
            raise ValueError('cannot append to frozen or completed trajectory')
        features, mask = self._inputs(feature_rows, legal_mask)
        if type(action) is not int or not 0 <= action < len(mask) or not mask[action]:
            raise ValueError('recorded action is outside the common legal menu')
        if not all(math.isfinite(v) for v in (log_prob, value)):
            raise ValueError('nonfinite behavior statistic')
        self.guard()
        payload = _pack_public_tensors(features, mask)
        storage = len(payload)
        self.guard()
        if self.buffer_bytes + storage > self.max_buffer_bytes:
            raise LearnerScopeExit('RL_REPLAY_STORAGE_BUDGET__NO_TRIM_OR_RETRY')
        self.buffer.append(dict(payload=payload, rows=len(features),
            action=action, log_prob=log_prob, value=value, reward=0., terminated=False))
        self.buffer_bytes += storage

    def finish_episode(self, terminal_reward: float, *, complete: bool):
        # The parent verifies the full generated denominator, charged tail and
        # complete actual CQF settlement before setting complete=True.
        if not complete or not self.buffer or self.buffer[-1]['terminated']:
            raise ValueError('only a complete drained trajectory may receive offline reward')
        if not math.isfinite(terminal_reward):
            raise ValueError('nonfinite terminal training reward')
        self.buffer[-1]['reward'] = float(terminal_reward)
        self.buffer[-1]['terminated'] = True

    def update(self, *, guard: Callable[[], None] | None = None):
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
                    features, mask = _unpack_public_tensors(row['payload'], row['rows'], len(self.feature_names))
                    guard()
                    dist, value = self.model(features, mask)
                    log_prob = dist.log_prob(torch.tensor(row['action']))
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

    def freeze(self):
        if self.buffer:
            raise ValueError('unsettled replay cannot become an evaluation policy')
        self.frozen = True
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def parameter_digest(self):
        digest = hashlib.sha256()
        for key, tensor in sorted(self.model.state_dict().items()):
            digest.update(key.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def save(self, path, *, bindings: dict):
        path = Path(path)
        if path.exists():
            raise FileExistsError('independent diagnostic checkpoints cannot overwrite')
        payload = dict(format='KJ1-RL-ONLY-CANDIDATE-PPO-v1', config=self.config,
            seed=self.seed, feature_names=self.feature_names, model=self.model.state_dict(),
            optimizer=self.optimizer.state_dict(), updates=self.updates,
            completed_episode_updates=self.completed_episode_updates,
            bindings=dict(bindings), torch_version=str(torch.__version__),
            virtual_queue=False, checkpoint_selection='last_not_best',
            replay_storage_budget_bytes=self.max_buffer_bytes,
            replay_storage='zlib_level_1_lossless_float32_features_and_bool_mask')
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        data = buffer.getvalue()
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()
