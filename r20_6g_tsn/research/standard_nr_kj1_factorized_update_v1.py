"""Disk-backed, macro-action PPO update for the frozen factorized policy.

No environment access. Loading a complete replay does not authorize updating it.
The two log probabilities form ONE ratio, ONE clipped objective and ONE GAE
step. The critic uses the root only. Joint entropy is not approximated: this
interface requires the already registered entropy coefficient of zero.
"""
import hashlib
import json
import math
from pathlib import Path
import struct
import torch
from torch import nn

from r20_6g_tsn.rl.interfaces import gae
from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import unpack, CountedDistribution
from r20_6g_tsn.research.standard_nr_kj1_shared_ppo_v1 import SharedCandidatePPO


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CompleteMacroReplay:
    def __init__(self, folder, *, protocol_sha256, guard=lambda: None):
        self.folder = Path(folder)
        self.guard = guard
        guard()
        if sha(self.folder/'protocol.json') != protocol_sha256:
            raise ValueError('unbound collection protocol')
        self.protocol = read(self.folder/'protocol.json')
        self.manifest = read(self.folder/'replay_manifest.json')
        result = read(self.folder/'results.json')
        if not self.manifest['complete'] or not result['complete']:
            raise ValueError('partial replay cannot update')
        if self.manifest['format'] != 'KJ1_FACTORIZED_MACRO_RECORDS_V1':
            raise ValueError('not a factorized macro replay')
        for name, key in [('replay_payloads.bin', 'payload_sha256'),
                          ('replay_records.jsonl', 'metadata_sha256'),
                          ('collection_session.pt', 'session_sha256')]:
            guard()
            if sha(self.folder/name) != self.manifest[key]:
                raise ValueError('replay binding mismatch: '+name)
        self.rows = [json.loads(line) for line in (self.folder/'replay_records.jsonl').read_text().splitlines()]
        self.blob = (self.folder/'replay_payloads.bin').read_bytes()
        if len(self.rows) != self.manifest['records'] or len(self.rows) != result['records'] or not self.rows:
            raise ValueError('incomplete record count')
        terminal = result['evaluation']['timely']/result['evaluation']['generated']
        if result['evaluation']['generated'] != 11500 or terminal != self.manifest['terminal_return']:
            raise ValueError('terminal denominator or return mismatch')
        offset = 0
        for i, row in enumerate(self.rows):
            guard()
            if row['offset'] != offset or struct.unpack_from('<Q', self.blob, offset)[0] != row['payload_bytes']:
                raise ValueError('record offset/frame mismatch')
            offset += 8+row['payload_bytes']
            if row['terminated'] != (i == len(self.rows)-1) or row['reward'] != (terminal if i == len(self.rows)-1 else 0):
                raise ValueError('nonterminal or premature reward')
            if not math.isfinite(row['log_prob']) or not math.isfinite(row['value']):
                raise ValueError('nonfinite behavior statistic')
        if offset != len(self.blob):
            raise ValueError('payload trailing or missing bytes')
        self.protocol_sha256 = protocol_sha256
        self.identity = self.manifest['metadata_sha256']

    def __len__(self):
        return len(self.rows)

    def record(self, index):
        self.guard()
        row = self.rows[index]
        offset = row['offset']+8
        n, m = struct.unpack_from('<QQ', self.blob, offset)
        if n == 0 or 16+n+m != row['payload_bytes'] or (m == 0) != (row['child_index'] is None):
            raise ValueError('dual stage frame mismatch')
        if row['mode'] not in ('FREE_FACTORIZED', 'MAINTENANCE') or (row['mode'] == 'MAINTENANCE' and m):
            raise ValueError('macro mode mismatch')
        return dict(row, root_payload=self.blob[offset+16:offset+16+n],
                    child_payload=self.blob[offset+16+n:offset+16+n+m] if m else None)

    def targets(self, config):
        if config['gamma'] != 1 or config['gae_lambda'] != 1:
            raise ValueError('unregistered return contract')
        advantages, returns = gae([r['reward'] for r in self.rows], [r['value'] for r in self.rows],
            [r['terminated'] for r in self.rows], config['gamma'], config['gae_lambda'], bootstrap_value=0.)
        terminal = self.manifest['terminal_return']
        if max(abs(x-terminal) for x in returns) > 1e-12:
            raise ValueError('macro MC return mismatch')
        # No centering, rescaling, per-stage rewards, or additional discount step.
        return torch.tensor(advantages, dtype=torch.float32), torch.tensor(returns, dtype=torch.float32)


def joint_terms(model, record):
    features, counts, inverse = unpack(record['root_payload'])
    if not 0 <= record['root_index'] < len(inverse):
        raise ValueError('root action out of range')
    root = CountedDistribution(model, features, counts)
    root_log = root.log_prob(record['root_index'], inverse)
    child_log = root_log.new_zeros(())
    if record['child_payload'] is not None:
        features, counts, inverse = unpack(record['child_payload'])
        if not 0 <= record['child_index'] < len(inverse):
            raise ValueError('child action out of range')
        child = CountedDistribution(model, features, counts)
        child_log = child.log_prob(record['child_index'], inverse)
    return root_log+child_log, root.value, root_log, child_log


def clipped_terms(log_prob, old_log_prob, advantage, value, target, config):
    ratio = (log_prob-old_log_prob).exp()
    clipped = ratio.clamp(1-config['clip_epsilon'], 1+config['clip_epsilon'])
    return -torch.minimum(ratio*advantage, clipped*advantage), (value-target).square(), ratio


def batch_loss(model, replay, indices, advantages, targets, config, *, guard=lambda: None, inspect=None):
    if config['entropy_coef'] != 0:
        raise ValueError('joint entropy requires a separately bound implementation')
    policy_terms, value_terms = [], []
    for index in indices:
        guard()
        row = replay.record(index)
        log_prob, value, root_log, child_log = joint_terms(model, row)
        pt, vt, ratio = clipped_terms(log_prob, row['log_prob'], advantages[index], value, targets[index], config)
        if inspect is not None:
            inspect(index, row, log_prob, value, ratio, root_log, child_log)
        policy_terms.append(pt)
        value_terms.append(vt)
    policy_loss = torch.stack(policy_terms).mean()
    value_loss = torch.stack(value_terms).mean()
    loss = policy_loss+config['value_coef']*value_loss
    if not torch.isfinite(loss):
        raise FloatingPointError('nonfinite factorized PPO objective')
    return loss, dict(policy_loss=policy_loss, value_loss=value_loss)


class FactorizedCandidatePPO(SharedCandidatePPO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.started_replays = set()

    def update(self, *args, **kwargs):
        raise ValueError('use explicitly authorized update_episode with complete macro replay')

    def step_batch(self, replay, indices, advantages, targets):
        if not self.allow_updates or self.frozen:
            raise ValueError('factorized updates not authorized')
        self.guard()
        loss, terms = batch_loss(self.model, replay, indices, advantages, targets, self.config, guard=self.guard)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.config['max_grad_norm'])
        if not torch.isfinite(norm):
            raise FloatingPointError('nonfinite factorized gradient')
        self.guard()
        self.optimizer.step()
        self.updates += 1
        self.guard()
        return dict(loss=float(loss.detach()), policy_loss=float(terms['policy_loss'].detach()),
                    value_loss=float(terms['value_loss'].detach()), gradient_norm=float(norm),
                    entropy=None, entropy_coefficient=0., update=self.updates)

    def update_episode(self, replay):
        if not self.allow_updates or self.frozen:
            raise ValueError('factorized updates not authorized')
        if self.buffer or self.config != replay.protocol['learning']:
            raise ValueError('mixed replay formats or changed learning recipe')
        if self.parameter_digest() != replay.manifest['final_policy_digest']:
            raise ValueError('behavior policy does not match update start')
        if replay.identity in self.started_replays:
            raise ValueError('no automatic duplicate or interrupted-episode replay')
        self.started_replays.add(replay.identity)
        advantages, targets = replay.targets(self.config)
        logs = []
        for epoch in range(self.config['update_epochs']):
            self.guard()
            order = torch.randperm(len(replay), generator=self.generator).tolist()
            for start in range(0, len(order), self.config['minibatch_size']):
                indices = order[start:start+self.config['minibatch_size']]
                logs.append(dict(self.step_batch(replay, indices, advantages, targets), epoch=epoch, records=len(indices)))
        self.completed_episode_updates += 1
        return logs
