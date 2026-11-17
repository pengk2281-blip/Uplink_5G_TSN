"""Bounded common TD(0) learner: 31 public features, whole-control PPO ratio.

The existing CandidateActorCritic and counted-softmax arithmetic are reused.
The dimension-tagged codec is deliberately distinct from the frozen 24-column
codec. Technical fixtures may compute losses/gradients, never optimizer steps.
No numerical learning hyperparameter is supplied by this module.
"""
from __future__ import annotations

from array import array
from collections import Counter
import copy
from fractions import Fraction
import hashlib
import math
import struct
import zlib

import torch
from torch import nn

from r20_6g_tsn.research.kj1_control_td_v1 import (
    group_control_occasions, require_training_role, td0_targets)
from r20_6g_tsn.research.standard_nr_kj1_rl_learner_v1 import CandidatePPO


FEATURE_DIM = 31
ACTUAL_END_TICK = 30873600
CODEC_MAGIC = b'TD31'


def content_digest(value):
    """Canonical content hash independent of Python object sharing/pickle memo.

    Explicit type and length framing avoid ambiguous concatenations. Byte
    payloads stream directly into SHA256 rather than becoming large hex/JSON
    strings. Dicts in replay metadata have string keys, sorted canonically.
    """
    digest = hashlib.sha256()

    def blob(tag, data):
        digest.update(tag)
        digest.update(struct.pack('<Q', len(data)))
        digest.update(data)

    def feed(item):
        if item is None:
            digest.update(b'n')
        elif isinstance(item, bool):
            digest.update(b'b1' if item else b'b0')
        elif isinstance(item, int):
            blob(b'i', str(item).encode('ascii'))
        elif isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError('nonfinite scalar cannot enter a replay identity')
            digest.update(b'f' + struct.pack('<d', item))
        elif isinstance(item, Fraction):
            digest.update(b'q'); feed(item.numerator); feed(item.denominator)
        elif isinstance(item, str):
            blob(b's', item.encode('utf-8'))
        elif isinstance(item, (bytes, bytearray, memoryview)):
            blob(b'y', item)
        elif isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(b'T'); feed(str(tensor.dtype)); feed(tuple(tensor.shape))
            blob(b'y', tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise TypeError('replay identity metadata requires string dictionary keys')
            digest.update(b'd' + struct.pack('<Q', len(item)))
            for key in sorted(item):
                feed(key); feed(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update((b'l' if isinstance(item, list) else b't') + struct.pack('<Q', len(item)))
            for part in item:
                feed(part)
        else:
            raise TypeError('unsupported replay identity value: ' + type(item).__name__)

    feed(value)
    return digest.hexdigest()


def _validated_menu(features, counts, inverse=None):
    features = torch.as_tensor(features, dtype=torch.float32, device='cpu')
    counts = torch.as_tensor(counts, device='cpu')
    if features.ndim != 2 or features.shape[1] != FEATURE_DIM or not len(features):
        raise ValueError('31-column nonempty public menu required')
    if counts.ndim != 1 or len(counts) != len(features) or counts.dtype != torch.int64:
        raise ValueError('exact int64 counted-menu multiplicities required')
    if not torch.isfinite(features).all() or (counts < 0).any() or int(counts.sum()) <= 0:
        raise ValueError('invalid counted public menu')
    if inverse is not None:
        ids = list(inverse)
        if any(type(i) is not int or i < 0 or i >= len(counts) for i in ids):
            raise ValueError('invalid complete inverse index')
        expected = Counter({i: int(n) for i, n in enumerate(counts) if n})
        if Counter(ids) != expected:
            raise ValueError('counts do not preserve all logical rows')
    return features, counts


class Counted31Distribution:
    """Original float32 scorer/float64 counted normalization, new dimension."""
    def __init__(self, model, features, counts, *, need_value=True):
        features, counts = _validated_menu(features, counts)
        self.logits = model.actor(features).squeeze(-1)
        if not torch.isfinite(self.logits[counts > 0]).all():
            raise FloatingPointError('nonfinite candidate logits')
        weights = counts.to(torch.float64)
        z = self.logits.to(torch.float64)
        masked = z + torch.where(counts > 0, weights.log(), -torch.inf)
        self.logZ = torch.logsumexp(masked, dim=0)
        self.individual_log_probs = z - self.logZ
        self.group_probs = torch.softmax(masked, dim=0)
        self.counts = counts
        self.value = None
        if need_value:
            pooled = ((features.to(torch.float64) * weights[:, None]).sum(0) / weights.sum()).to(torch.float32)
            self.value = model.critic(pooled).squeeze(-1)
            if not torch.isfinite(self.value):
                raise FloatingPointError('nonfinite public-state value')

    def log_prob(self, logical_index, inverse):
        if type(logical_index) is not int or not 0 <= logical_index < len(inverse):
            raise ValueError('logical action outside complete menu')
        return self.individual_log_probs[int(inverse[logical_index])]

    def entropy(self):
        return -(self.group_probs * self.individual_log_probs).sum()


def pack31(features, counts, inverse):
    features, counts = _validated_menu(features, counts, inverse)
    features = features.detach().contiguous()
    ci = array('Q', counts.tolist())
    ii = array('I', list(inverse))
    if ci.itemsize != 8 or ii.itemsize != 4:
        raise RuntimeError('codec requires 64-bit counts and 32-bit inverse')
    header = struct.pack('<4sIII', CODEC_MAGIC, FEATURE_DIM, len(features), len(ii))
    return zlib.compress(header + features.numpy().tobytes() + ci.tobytes() + ii.tobytes(), level=1)


def unpack31(payload):
    data = zlib.decompress(payload)
    if len(data) < 16:
        raise ValueError('truncated TD31 codec header')
    magic, dim, groups, rows = struct.unpack_from('<4sIII', data)
    if magic != CODEC_MAGIC or dim != FEATURE_DIM or groups == 0 or rows == 0:
        raise ValueError('unregistered codec or feature dimension')
    end = 16 + groups * FEATURE_DIM * 4
    if len(data) != end + groups * 8 + rows * 4:
        raise ValueError('TD31 payload length mismatch')
    features = torch.frombuffer(bytearray(data[16:end]), dtype=torch.float32).reshape(groups, FEATURE_DIM)
    counts = array('Q'); counts.frombytes(data[end:end + groups * 8])
    inverse = array('I'); inverse.frombytes(data[end + groups * 8:])
    counts = torch.tensor(counts, dtype=torch.int64)
    _validated_menu(features, counts, inverse)
    return features, counts, inverse


def macro_terms(model, row, *, need_value=True):
    features, counts, inverse = unpack31(row['root_payload'])
    root = Counted31Distribution(model, features, counts, need_value=need_value)
    log_prob = root.log_prob(row['root_index'], inverse)
    if row['child_payload'] is not None:
        features, counts, inverse = unpack31(row['child_payload'])
        child = Counted31Distribution(model, features, counts, need_value=False)
        log_prob = log_prob + child.log_prob(row['child_index'], inverse)
    elif row['child_index'] is not None:
        raise ValueError('child index without conditional menu')
    return log_prob, root.value


class CompleteControlReplay:
    """Frozen complete occasion sequences and detached adjacent-value targets.

    ``technical_only`` denotes a closed small fixture, not a complete business
    trajectory. It cannot pass update admission even if a caller grants updates.
    Bindings supplied by the runner retain the data namespace and source hashes;
    this object cannot authenticate data provenance from a role string alone.
    """
    def __init__(self, rows, *, role, end_tick, complete, denominator, bindings,
                 technical_only=False):
        require_training_role(role)
        if complete is not True or denominator != 11500:
            raise ValueError('closed sequence and unchanged full denominator required')
        if type(technical_only) is not bool:
            raise ValueError('explicit technical identity required')
        if not technical_only and (end_tick != ACTUAL_END_TICK or
                bindings.get('generated') != 11500 or bindings.get('complete_endpoint') is not True):
            raise ValueError('production replay needs actual complete 11500-message endpoint')
        self.role = role
        self.end_tick = end_tick
        self.denominator = denominator
        self.technical_only = technical_only
        self.bindings = copy.deepcopy(dict(bindings))
        self.rows = tuple(copy.deepcopy(rows))
        for row in self.rows:
            if not all(math.isfinite(float(row[k])) for k in ('value', 'log_prob')):
                raise ValueError('nonfinite frozen behavior values')
            if row.get('mode') not in ('FREE_FACTORIZED', 'MAINTENANCE'):
                raise ValueError('unregistered physical action factorization')
            for payload_key, action_key in (('root_payload', 'root_index'), ('child_payload', 'child_index')):
                if row[payload_key] is None:
                    if payload_key == 'root_payload' or row[action_key] is not None:
                        raise ValueError('missing stage payload')
                    continue
                _, _, inverse = unpack31(row[payload_key])
                if type(row[action_key]) is not int or not 0 <= row[action_key] < len(inverse):
                    raise ValueError('stage action outside complete menu')
            if row['mode'] == 'MAINTENANCE' and row['child_payload'] is not None:
                raise ValueError('maintenance cannot have a second decision stage')
            if row.get('reward', 0) < 0:
                raise ValueError('complete-delivery reward cannot be negative')
            if row['kind'] != 'advance' and row.get('reward', 0) != 0:
                raise ValueError('same-tick grants cannot receive elapsed-interval reward')
        self.groups = group_control_occasions(self.rows, end_tick=end_tick)
        if any(g.log_prob is None for g in self.groups):
            raise ValueError('all actual behavior probabilities required')
        if sum(g.reward for g in self.groups) > 1:
            raise ValueError('complete-delivery reward exceeds full denominator')
        targets, advantages = td0_targets(
            [g.reward for g in self.groups],
            [self.rows[g.indices[0]]['value'] for g in self.groups],
            [g.terminal for g in self.groups])
        self.targets = torch.tensor([float(x) for x in targets], dtype=torch.float32)
        self.advantages = torch.tensor([float(x) for x in advantages], dtype=torch.float32)
        self.identity = content_digest((self.role, self.end_tick, self.denominator,
            self.technical_only, self.bindings, self.rows))
        self.payload_bytes = sum(len(r['root_payload']) + len(r['child_payload'] or b'') for r in self.rows)

    def __len__(self):
        return len(self.groups)


def batch_loss(model, replay, indices, config, *, guard=lambda: None):
    if config['gamma'] != 1 or config['entropy_coef'] != 0:
        raise ValueError('only bound undiscounted TD(0) and exact zero-entropy recipe supported')
    if not indices:
        raise ValueError('nonempty opportunity batch required')
    policy_terms, value_terms, ratios = [], [], []
    for index in indices:
        guard()
        group = replay.groups[index]
        logs, first_value = [], None
        for offset, row_index in enumerate(group.indices):
            guard()
            log_prob, value = macro_terms(model, replay.rows[row_index], need_value=offset == 0)
            logs.append(log_prob)
            if offset == 0:
                first_value = value
        joint_log = torch.stack(logs).sum()
        ratio = (joint_log - group.log_prob).exp()
        advantage = replay.advantages[index].detach()
        target = replay.targets[index].detach()
        raw = ratio * advantage
        clipped = ratio.clamp(1 - config['clip_epsilon'], 1 + config['clip_epsilon']) * advantage
        policy_terms.append(-torch.minimum(raw, clipped))
        value_terms.append((first_value - target).square())
        ratios.append(ratio)
    policy_loss = torch.stack(policy_terms).mean()
    value_loss = torch.stack(value_terms).mean()
    loss = policy_loss + config['value_coef'] * value_loss
    if not torch.isfinite(loss):
        raise FloatingPointError('nonfinite control-sequence objective')
    return loss, dict(policy_loss=policy_loss, value_loss=value_loss,
                      ratios=torch.stack(ratios), opportunities=len(indices))


class TDJointLearner(CandidatePPO):
    """Shared 31-column learner, default no-update; resumable future update cursor."""
    def __init__(self, config, *, seed, feature_names, max_buffer_bytes, guard=None,
                 allow_updates=False, training_identity=None):
        if len(feature_names) != FEATURE_DIM or config.get('entropy_coef') != 0:
            raise ValueError('bound 31-column schema and zero joint-entropy coefficient required')
        if config.get('estimator', 'TD(0)') != 'TD(0)':
            raise ValueError('only control-occasion TD(0) is bound')
        super().__init__(config, seed=seed, feature_names=feature_names,
                         max_buffer_bytes=max_buffer_bytes, guard=guard)
        if allow_updates and not training_identity:
            raise ValueError('explicit frozen training identity required for optimizer permission')
        self.allow_updates = bool(allow_updates)
        self.training_identity = training_identity
        self.started_replays = set()
        self.update_cursor = None
        self.optimizer_step_inflight = False

    def select_menu(self, menu, *, deterministic=False, record=False):
        self.guard(); menu._live()
        if record:
            raise ValueError('runner records complete control sequences; per-macro buffer is disabled')
        with torch.no_grad():
            dist = Counted31Distribution(self.model, menu.features, menu.multiplicities)
            mass = float((menu.multiplicities.double() * dist.individual_log_probs.exp()).sum())
            if abs(mass - 1) > 1e-12:
                raise FloatingPointError('counted probability mass changed')
            index = (menu.deterministic_index(dist.logits) if deterministic else
                     menu.sample_index(dist, self.generator))
            lp, value = float(dist.log_prob(index, menu.inverse)), float(dist.value)
        if not all(math.isfinite(x) for x in (lp, value)):
            raise FloatingPointError('nonfinite behavior statistic')
        self.guard()
        return index, lp, value

    def update(self, *args, **kwargs):
        raise ValueError('use explicitly authorized complete control replay update_episode')

    def finish_episode(self, *args, **kwargs):
        raise ValueError('runner must provide TRAIN endpoint journal and complete control replay')

    def record(self, *args, **kwargs):
        raise ValueError('per-macro terminal-MC recording is disabled')

    def loss(self, replay, indices=None):
        if replay.payload_bytes > self.max_buffer_bytes:
            raise ValueError('complete replay exceeds registered storage cap; no trimming')
        return batch_loss(self.model, replay, list(range(len(replay))) if indices is None else list(indices),
                          self.config, guard=self.guard)

    def technical_backward(self, replay, indices=None):
        """One no-step gradient measurement; restores any preexisting gradients."""
        saved = [None if p.grad is None else p.grad.detach().clone() for p in self.model.parameters()]
        try:
            self.model.zero_grad(set_to_none=True)
            loss, terms = self.loss(replay, indices)
            loss.backward()
            norm = torch.linalg.vector_norm(torch.stack([
                torch.linalg.vector_norm(p.grad.detach().double())
                for p in self.model.parameters() if p.grad is not None]))
            if not torch.isfinite(norm):
                raise FloatingPointError('nonfinite technical gradient')
            return dict(loss=float(loss.detach()), policy_loss=float(terms['policy_loss'].detach()),
                        value_loss=float(terms['value_loss'].detach()), gradient_norm=float(norm),
                        opportunities=terms['opportunities'], optimizer_updates=0)
        finally:
            for p, old in zip(self.model.parameters(), saved):
                p.grad = old

    def _admit_update(self, replay):
        if not self.allow_updates or self.frozen or not self.training_identity:
            raise ValueError('optimizer updates not authorized')
        if replay.technical_only or replay.bindings.get('training_identity') != self.training_identity:
            raise ValueError('technical fixture or mismatched training registration cannot update')
        require_training_role(replay.role)
        if replay.payload_bytes > self.max_buffer_bytes:
            raise ValueError('complete replay exceeds registered storage cap')

    def update_episode(self, replay):
        self._admit_update(replay)
        if self.update_cursor is None:
            if replay.identity in self.started_replays:
                raise ValueError('completed replay cannot be updated again')
            if replay.bindings.get('behavior_policy_digest') != self.parameter_digest():
                raise ValueError('behavior model must match start of on-policy update')
            self.started_replays.add(replay.identity)
            self.update_cursor = dict(replay_identity=replay.identity, epoch=0, order=None,
                                      offset=0, logs=[])
        cursor = self.update_cursor
        if cursor['replay_identity'] != replay.identity:
            raise ValueError('resume requires exact frozen complete replay')
        while cursor['epoch'] < self.config['update_epochs']:
            self.guard()
            if cursor['order'] is None:
                cursor['order'] = torch.randperm(len(replay), generator=self.generator).tolist()
                cursor['offset'] = 0
            while cursor['offset'] < len(cursor['order']):
                self.guard()
                indices = cursor['order'][cursor['offset']:cursor['offset'] + self.config['minibatch_size']]
                loss, terms = self.loss(replay, indices)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.config['max_grad_norm'])
                if not torch.isfinite(norm):
                    raise FloatingPointError('nonfinite control-sequence gradient')
                self.guard()
                # A failing/partially applied optimizer step is not a resumable
                # boundary. Only publish a checkpoint after its cursor commits.
                self.optimizer_step_inflight = True
                self.optimizer.step()
                self.updates += 1
                cursor['offset'] += len(indices)
                cursor['logs'].append(dict(epoch=cursor['epoch'], update=self.updates,
                    opportunities=len(indices), loss=float(loss.detach()),
                    policy_loss=float(terms['policy_loss'].detach()), value_loss=float(terms['value_loss'].detach()),
                    gradient_norm=float(norm)))
                self.optimizer_step_inflight = False
                self.guard()
            cursor['epoch'] += 1
            cursor['order'] = None
            cursor['offset'] = 0
        logs = copy.deepcopy(cursor['logs'])
        self.completed_episode_updates += 1
        self.update_cursor = None
        return logs

    def snapshot(self):
        if self.optimizer_step_inflight:
            raise ValueError('cannot checkpoint a partially applied optimizer step')
        return copy.deepcopy(dict(format='KJ1_TD_JOINT_LEARNER_V1', config=self.config,
            feature_names=self.feature_names, seed=self.seed, max_buffer_bytes=self.max_buffer_bytes,
            model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
            generator=self.generator.get_state(), updates=self.updates,
            completed_episode_updates=self.completed_episode_updates, started_replays=self.started_replays,
            update_cursor=self.update_cursor, frozen=self.frozen, training_identity=self.training_identity,
            optimizer_step_inflight=False))

    def restore_snapshot(self, state):
        if state.get('optimizer_step_inflight') is not False:
            raise ValueError('checkpoint is not a complete optimizer boundary')
        if state['format'] != 'KJ1_TD_JOINT_LEARNER_V1' or state['config'] != self.config or (
                tuple(state['feature_names']) != self.feature_names or state['seed'] != self.seed or
                state['max_buffer_bytes'] != self.max_buffer_bytes):
            raise ValueError('learner checkpoint schema/config binding mismatch')
        if self.allow_updates and state['training_identity'] != self.training_identity:
            raise ValueError('restored state cannot broaden training authorization')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.generator.set_state(state['generator'])
        self.updates = state['updates']
        self.completed_episode_updates = state['completed_episode_updates']
        self.started_replays = copy.deepcopy(state['started_replays'])
        self.update_cursor = copy.deepcopy(state['update_cursor'])
        self.optimizer_step_inflight = False
        self.frozen = state['frozen']
        self.model.train(not self.frozen)
        for parameter in self.model.parameters():
            parameter.requires_grad_(not self.frozen)
        # Permissions remain constructor-owned, never granted by checkpoint data.

