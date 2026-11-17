"""TRAIN/0-only critic calibration; frozen actor, held-out whole TRAIN/1 gate.

No EVAL data, policy actions, environment advances or implicit fitting occur on
import. Calibration has its own Adam/RNG and scientific update counter. Its
TRAIN/0 trajectory is never relabelled for a subsequent actor PPO update.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from r20_6g_tsn.research.kj1_bc_stochastic_v11 import FAMILY
from r20_6g_tsn.research.kj1_rtg_joint_learner_v1 import returns_to_go
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import (
    ACTUAL_END_TICK, CompleteControlReplay, content_digest, unpack31)
from r20_6g_tsn.research.standard_nr_kj1_causal_adapter_v1 import control_ticks
from r20_6g_tsn.research.standard_nr_kj1_rl_learner_v1 import CandidatePPO

FORMAT = 'KJ1_BC_TRAIN0_CRITIC_ONLY_CALIBRATION_V1'


def model_behavior_digest(model):
    """Use the production behavior digest, distinct from framed provenance."""
    return CandidatePPO.parameter_digest(SimpleNamespace(model=model))


def actor_digest(model):
    """All model parameters/buffers other than the separate critic."""
    state = {k: v for k, v in model.state_dict().items() if not k.startswith('critic.')}
    if not state or not any(k.startswith('critic.') for k in model.state_dict()):
        raise ValueError('separate actor and critic model required')
    return content_digest(state)


@dataclass(frozen=True)
class CalibrationData:
    features: torch.Tensor
    targets: torch.Tensor
    ticks: torch.Tensor
    identity: str
    replay_identity: str
    bindings: dict
    role: str


def pooled_training_data(replay, *, role, training_identity, behavior_digest,
                         guard=lambda: None):
    """Exact first-root pooling used by the frozen production value head."""
    if role not in ('TRAIN/0', 'TRAIN/1') or not isinstance(replay, CompleteControlReplay):
        raise ValueError('registered complete TRAIN replay required')
    binding = replay.bindings
    if (replay.role != role or replay.technical_only or replay.end_tick != ACTUAL_END_TICK
            or replay.denominator != 11500 or binding.get('generated') != 11500
            or binding.get('complete_endpoint') is not True
            or binding.get('training_identity') != training_identity
            or binding.get('policy_family') != FAMILY
            or binding.get('behavior_policy_digest') != behavior_digest
            or not str(binding.get('namespace', '')).endswith('/' + role)
            or len(str(binding.get('tape_sha256', ''))) != 64
            or any(c not in '0123456789abcdef' for c in str(binding.get('tape_sha256', '')))
            or tuple(g.tick for g in replay.groups) != tuple(control_ticks(ACTUAL_END_TICK))):
        raise ValueError('calibration source/behavior/complete endpoint mismatch')
    features = []
    for group in replay.groups:
        guard()
        row = replay.rows[group.indices[0]]
        f, counts, _ = unpack31(row['root_payload'])
        weights = counts.double()
        # Identical float64 accumulation and float32 cast to RootDistribution
        # and Counted31Distribution; no distribution construction or sampling.
        features.append(((f.double() * weights[:, None]).sum(0) / weights.sum()).float())
    x = torch.stack(features)
    y = torch.tensor([float(g) for g in returns_to_go([g.reward for g in replay.groups])],
                     dtype=torch.float32)
    ticks = torch.tensor([g.tick for g in replay.groups], dtype=torch.int64)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise FloatingPointError('nonfinite public features/real endpoint targets')
    identity = content_digest((FORMAT, replay.identity, binding, x, y, ticks))
    return CalibrationData(x, y, ticks, identity, replay.identity, copy.deepcopy(binding), role)


def calibration_metrics(predicted, original, targets, *, train_targets,
                        train_ticks, heldout_ticks):
    """Pure arithmetic. A whole different TRAIN tape, not random-row holdout."""
    predicted, original, targets = [v.detach().double().reshape(-1)
                                    for v in (predicted, original, targets)]
    train_targets = train_targets.detach().double().reshape(-1)
    if (predicted.shape != targets.shape or original.shape != targets.shape
            or not torch.equal(train_ticks, heldout_ticks)
            or train_targets.shape != targets.shape):
        raise ValueError('complete control-clock aligned validation required')
    if not all(torch.isfinite(v).all() for v in (predicted, original, targets, train_targets)):
        raise FloatingPointError('nonfinite calibration validation')
    def mse(a): return float((a-targets).square().mean())
    calibrated_mse, original_mse = mse(predicted), mse(original)
    constant = float(train_targets.mean())
    constant_mse = mse(torch.full_like(targets, constant))
    return dict(passed=calibrated_mse < original_mse and calibrated_mse < constant_mse,
        calibrated_mse=calibrated_mse, original_mse=original_mse,
        train0_mean_return=constant, train0_mean_constant_mse=constant_mse,
        same_tick_train0_return_mse=mse(train_targets),
        calibrated_mae=float((predicted-targets).abs().mean()),
        calibrated_bias=float((predicted-targets).mean()),
        predicted_min=float(predicted.min()), predicted_max=float(predicted.max()),
        negative_predictions=int((predicted < 0).sum()),
        positive_advantages=int((targets-predicted > 0).sum()),
        zero_return_positive_advantages=int(((targets == 0) & (targets-predicted > 0)).sum()),
        gate='strict MSE improvement versus original critic AND TRAIN0-mean constant; no sign gate',
        same_tick_baseline_is_diagnostic_only=True)


class CriticCalibration:
    def __init__(self, model, config, *, seed, identity, initial_model_digest,
                 allow_updates=False, guard=None):
        if not identity or type(allow_updates) is not bool:
            raise ValueError('explicit identity and update permission required')
        if content_digest(model.state_dict()) != initial_model_digest:
            raise ValueError('original common BC model digest mismatch')
        if config['update_epochs'] != 4 or config['minibatch_size'] != 32:
            raise ValueError('inherited four epochs and batch32 required')
        if (config['learning_rate'] != .0003 or config['adam_eps'] != 1e-8
                or config['max_grad_norm'] != .5 or config['value_coef'] != .5):
            raise ValueError('inherited optimizer/value coefficients required')
        self.model, self.config = model, copy.deepcopy(config)
        self.seed, self.identity = seed, identity
        self.initial_model_digest = initial_model_digest
        self.initial_behavior_digest = model_behavior_digest(model)
        self.allow_updates, self.guard = allow_updates, guard or (lambda: None)
        self.original_critic = copy.deepcopy(model.critic)
        self.original_critic.requires_grad_(False)
        self.initial_actor_digest = actor_digest(model)
        self.requires_grad_initial = {k: p.requires_grad for k, p in model.named_parameters()}
        self.optimizer = torch.optim.Adam(model.critic.parameters(),
            lr=config['learning_rate'], eps=config['adam_eps'])
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.data = None
        self.cursor = dict(epoch=0, order=None, offset=0)
        self.updates = 0
        self.logs = []
        self.step_inflight = False

    def prepare(self, replay):
        if self.data is not None:
            raise ValueError('calibration dataset already bound; no refit or replacement')
        if content_digest(self.model.state_dict()) != self.initial_model_digest:
            raise ValueError('critic must start at registered common BC model')
        self.data = pooled_training_data(replay, role='TRAIN/0',
            training_identity=self.identity, behavior_digest=self.initial_behavior_digest, guard=self.guard)
        self._freeze_actor()
        return self.data

    def _freeze_actor(self):
        for k, parameter in self.model.named_parameters():
            parameter.requires_grad_(k.startswith('critic.'))

    def _restore_gradient_permissions(self):
        for k, parameter in self.model.named_parameters():
            parameter.requires_grad_(self.requires_grad_initial[k])

    @property
    def complete(self):
        return self.data is not None and self.cursor['epoch'] == self.config['update_epochs']

    @property
    def steps(self):
        return self.updates

    def step(self):
        if not self.allow_updates or self.data is None or self.complete or self.step_inflight:
            raise ValueError('unprepared, unauthorized, completed or partial calibration step')
        if actor_digest(self.model) != self.initial_actor_digest:
            raise ValueError('actor changed during critic-only calibration')
        self.guard()
        cursor = self.cursor
        if cursor['order'] is None:
            cursor['order'] = torch.randperm(len(self.data.targets), generator=self.generator).tolist()
            cursor['offset'] = 0
        ids = cursor['order'][cursor['offset']:cursor['offset']+self.config['minibatch_size']]
        predicted = self.model.critic(self.data.features[ids]).squeeze(-1)
        mse = (predicted-self.data.targets[ids]).square().mean()
        loss = self.config['value_coef'] * mse
        if not torch.isfinite(loss): raise FloatingPointError('nonfinite critic objective')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.critic.parameters(), self.config['max_grad_norm'])
        if not torch.isfinite(norm): raise FloatingPointError('nonfinite critic gradient')
        self.guard()
        self.step_inflight = True
        self.optimizer.step()
        self.updates += 1
        cursor['offset'] += len(ids)
        row = dict(update=self.updates, epoch=cursor['epoch'], samples=len(ids),
                   mse=float(mse.detach()), loss=float(loss.detach()), gradient_norm=float(norm))
        self.logs.append(row)
        if cursor['offset'] == len(cursor['order']):
            cursor.update(epoch=cursor['epoch']+1, order=None, offset=0)
        self.step_inflight = False
        if self.complete: self._restore_gradient_permissions()
        self.guard()
        return copy.deepcopy(row)

    def fit(self, replay=None, *, callback=lambda row: None):
        if replay is not None: self.prepare(replay)
        if self.complete: raise ValueError('completed calibration cannot be repeated')
        while not self.complete: callback(self.step())
        return copy.deepcopy(self.logs)

    def snapshot(self):
        if self.step_inflight: raise ValueError('partial optimizer step cannot be saved')
        return copy.deepcopy(dict(format=FORMAT, identity=self.identity, config=self.config, seed=self.seed,
            initial_model_digest=self.initial_model_digest, initial_actor_digest=self.initial_actor_digest,
            initial_behavior_digest=self.initial_behavior_digest,
            original_critic=self.original_critic.state_dict(), critic=self.model.critic.state_dict(),
            optimizer=self.optimizer.state_dict(), generator=self.generator.get_state(),
            data_identity=None if self.data is None else self.data.identity,
            source_replay_identity=None if self.data is None else self.data.replay_identity,
            cursor=self.cursor, updates=self.updates, logs=self.logs,
            step_inflight=False, scientific_critic_updates=self.updates, technical_updates=0))

    def restore_snapshot(self, state):
        if self.data is None: raise ValueError('bind exact original TRAIN0 replay before restoring')
        expected = dict(format=FORMAT, identity=self.identity, config=self.config, seed=self.seed,
            initial_model_digest=self.initial_model_digest, initial_actor_digest=self.initial_actor_digest,
            initial_behavior_digest=self.initial_behavior_digest,
            data_identity=self.data.identity, source_replay_identity=self.data.replay_identity,
            step_inflight=False, technical_updates=0)
        if any(state.get(k) != v for k, v in expected.items()):
            raise ValueError('calibration restoration identity mismatch')
        if content_digest(state['original_critic']) != content_digest(self.original_critic.state_dict()):
            raise ValueError('original baseline critic changed')
        c = state['cursor']; n = len(self.data.targets); batch = self.config['minibatch_size']
        if type(c['epoch']) is not int or not 0 <= c['epoch'] <= self.config['update_epochs']:
            raise ValueError('invalid calibration epoch')
        if c['order'] is None:
            if c['offset'] != 0: raise ValueError('offset without epoch order')
        elif (c['epoch'] == self.config['update_epochs'] or sorted(c['order']) != list(range(n))
              or type(c['offset']) is not int or not 0 <= c['offset'] < n or c['offset'] % batch):
            raise ValueError('invalid calibration batch cursor/order')
        expected_steps = c['epoch']*((n+batch-1)//batch) + c['offset']//batch
        if (state['updates'] != expected_steps or state['scientific_critic_updates'] != expected_steps
                or len(state['logs']) != expected_steps):
            raise ValueError('calibration update accounting mismatch')
        if actor_digest(self.model) != self.initial_actor_digest:
            raise ValueError('actor drift before calibration restore')
        self.model.critic.load_state_dict(state['critic'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.generator.set_state(state['generator'])
        self.cursor = copy.deepcopy(c); self.updates = state['updates']; self.logs = copy.deepcopy(state['logs'])
        self.step_inflight = False
        if self.complete: self._restore_gradient_permissions()
        else: self._freeze_actor()
        # Permissions remain constructor-owned; checkpoint cannot authorize updates.

    def validate_heldout(self, replay):
        if not self.complete or actor_digest(self.model) != self.initial_actor_digest:
            raise ValueError('completed critic-only calibration required before heldout gate')
        data = pooled_training_data(replay, role='TRAIN/1', training_identity=self.identity,
            behavior_digest=model_behavior_digest(self.model), guard=self.guard)
        if data.bindings['tape_sha256'] == self.data.bindings['tape_sha256']:
            raise ValueError('heldout must be a different whole TRAIN tape')
        with torch.no_grad():
            predicted = self.model.critic(data.features).squeeze(-1)
            original = self.original_critic(data.features).squeeze(-1)
        metrics = calibration_metrics(predicted, original, data.targets,
            train_targets=self.data.targets, train_ticks=self.data.ticks, heldout_ticks=data.ticks)
        return dict(metrics, source_replay_identity=self.data.replay_identity,
            heldout_replay_identity=data.replay_identity, heldout_data_identity=data.identity,
            heldout_role=data.role, heldout_fitted=False, independent_confirmation=False,
            scientific_critic_updates=self.updates, actor_digest_unchanged=True)
