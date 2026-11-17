"""Restore the completed UPDATE0 boundary; never resume a partial environment.

The caller must verify its frozen ``inputs`` before invoking this helper.  Its
small fixture reads only the first public macro record/frame from the historical
TRAIN1 partial.  That fixture is not a replay admitted for updating and contains
no environment restoration.  All executable validation belongs inside the
caller's single metered attempt.
"""
from pathlib import Path
import hashlib
import json
import struct

import torch

from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic
from r20_6g_tsn.research.standard_nr_kj1_causal_adapter_v1 import FEATURE_NAMES
from r20_6g_tsn.research.standard_nr_kj1_factorized_update_v1 import FactorizedCandidatePPO
from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import (
    CountedDistribution, SharedMenu, unpack,
)


ROOT = Path(__file__).resolve().parents[2]
BASE_UPDATES = 3296
BASE_EPISODES = 1


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT/path


def _equal_tree(expected, actual, name):
    if isinstance(expected, torch.Tensor):
        _require(isinstance(actual, torch.Tensor), name+': tensor type')
        _require(expected.dtype == actual.dtype and expected.shape == actual.shape
                 and torch.equal(expected, actual), name+': tensor mismatch')
    elif isinstance(expected, dict):
        _require(isinstance(actual, dict) and expected.keys() == actual.keys(), name+': keys')
        for key in expected:
            _equal_tree(expected[key], actual[key], name+'/'+str(key))
    elif isinstance(expected, (list, tuple)):
        _require(type(expected) is type(actual) and len(expected) == len(actual), name+': sequence')
        for index, (left, right) in enumerate(zip(expected, actual)):
            _equal_tree(left, right, name+'/'+str(index))
    else:
        _require(type(expected) is type(actual) and expected == actual, name+': scalar')


def validate_session(session, p, feature_names=FEATURE_NAMES):
    """Validate an already loaded, source-bound complete UPDATE0 state."""
    binding = p['recovery']
    _require(session['format'] == 'KJ1_FACTORIZED_COLLECTION_SESSION_V1', 'checkpoint format')
    _require(session['record_format'] == 'KJ1_FACTORIZED_MACRO_RECORDS_V1', 'macro format')
    _require(session['complete'] is True and session['environment_resume'] is False,
             'only a complete learning boundary is admissible')
    _require(session['updates'] == BASE_UPDATES
             and session['completed_episode_updates'] == BASE_EPISODES, 'wrong UPDATE0 boundary')
    _require(session['protocol_sha256'] == binding['checkpoint_protocol_sha256'], 'checkpoint protocol')
    _require(session['config'] == p['learning'] and session['seed'] == p['seed'], 'learning recipe or seed')
    _require(tuple(session['feature_names']) == tuple(feature_names), 'feature identity')
    _require(len(binding['used_replay_identity']) == 64, 'missing consumed TRAIN0 identity')
    model = session['model']
    state = session['optimizer']['state']
    parameter_ids = [index for group in session['optimizer']['param_groups'] for index in group['params']]
    _require(len(model) == len(state) == len(parameter_ids) == 12, 'incomplete model/Adam state')
    _require(set(parameter_ids) == set(state), 'Adam parameter coverage')
    for name, value in model.items():
        _require(isinstance(value, torch.Tensor) and bool(torch.isfinite(value).all()),
                 'nonfinite model: '+name)
    for index, values in state.items():
        _require(float(values['step']) == BASE_UPDATES, 'Adam step mismatch')
        _require({'step', 'exp_avg', 'exp_avg_sq'} <= values.keys(), 'incomplete Adam moments')
        for key, value in values.items():
            if isinstance(value, torch.Tensor):
                _require(bool(torch.isfinite(value).all()), 'nonfinite Adam: '+str(index)+'/'+key)
    generator = session['generator']
    _require(isinstance(generator, torch.Tensor) and generator.dtype == torch.uint8
             and generator.ndim == 1 and generator.numel() == 5056, 'generator state format')


def _restore(session, p, guard):
    policy = FactorizedCandidatePPO(p['learning'], seed=p['seed'], feature_names=FEATURE_NAMES,
        max_buffer_bytes=256*1024**2, guard=guard, allow_updates=False)
    policy.model.load_state_dict(session['model'])
    policy.optimizer.load_state_dict(session['optimizer'])
    policy.generator.set_state(session['generator'])
    policy.updates = session['updates']
    policy.completed_episode_updates = session['completed_episode_updates']
    policy.started_replays = {p['recovery']['used_replay_identity']}
    policy.allow_updates = False
    policy.frozen = False
    _require(not policy.buffer and policy.buffer_bytes == 0, 'nonempty restored buffer')
    _require(policy.parameter_digest() == p['recovery']['model_digest'], 'restored model digest')
    _equal_tree(session['model'], policy.model.state_dict(), 'model')
    _equal_tree(session['optimizer'], policy.optimizer.state_dict(), 'optimizer')
    _equal_tree(session['generator'], policy.generator.get_state(), 'generator')
    guard()
    return policy


class _RecordedPublicMenu:
    """Immutable codec fixture only; no legal environment state is inferred."""
    sample_index = SharedMenu.sample_index

    def __init__(self, payload):
        self.features, self.multiplicities, self.inverse = unpack(payload)
        self.size = len(self.inverse)
        self.members = [[] for _ in self.multiplicities]
        for index, group in enumerate(self.inverse):
            self.members[group].append(index)

    def _live(self):
        pass


def _prefix_fixture(p):
    folder = _path(p['recovery']['first_record_folder'])
    # The caller binds and verifies all of these full files before the worker.
    for name in ('protocol.json', 'replay_manifest.json', 'replay_records.jsonl', 'replay_payloads.bin'):
        _require((folder/name).relative_to(ROOT).as_posix() in p['inputs'], 'unbound fixture: '+name)
    protocol = json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    manifest = json.loads((folder/'replay_manifest.json').read_text(encoding='utf-8'))
    _require(protocol['role'] == 'TRAIN/1'
             and protocol['namespace'] == p['design']['data']['TRAIN/1']['namespace'], 'fixture role')
    _require(manifest['complete'] is False and manifest['update_eligible'] is False
             and manifest['terminal_return'] is None and manifest['no_environment_resume'] is True,
             'fixture must remain a forbidden partial replay')
    _require(manifest['initial_policy_digest'] == p['recovery']['model_digest'], 'fixture initial actor')
    with (folder/'replay_records.jsonl').open('r', encoding='utf-8') as stream:
        row = json.loads(stream.readline())
    _require(row['offset'] == 0 and row['tick'] == 0 and row['used'] == 0
             and row['reward'] == 0 and row['terminated'] is False, 'not the first unadvanced macro')
    with (folder/'replay_payloads.bin').open('rb') as stream:
        header = stream.read(8)
        _require(len(header) == 8 and struct.unpack('<Q', header)[0] == row['payload_bytes'], 'macro frame')
        frame = stream.read(row['payload_bytes'])
    _require(len(frame) == row['payload_bytes'], 'short macro frame')
    root_bytes, child_bytes = struct.unpack_from('<QQ', frame)
    _require(root_bytes > 0 and len(frame) == 16+root_bytes+child_bytes
             and (child_bytes == 0) == (row['child_index'] is None), 'dual-stage frame')
    return row, [frame[16:16+root_bytes]] + ([frame[16+root_bytes:]] if child_bytes else [])


def restore_and_validate(p, guard, output):
    """Return an unconsumed restored policy; write the bounded binding evidence."""
    guard()
    binding = p['recovery']
    path = _path(binding['checkpoint_path'])
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == binding['checkpoint_sha256'], 'checkpoint hash')
    # Read the complete UPDATE0 asset only; no partial checkpoint is opened.
    import io
    session = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    validate_session(session, p)
    policy = _restore(session, p, guard)
    disposable = _restore(session, p, guard)
    row, payloads = _prefix_fixture(p)
    reference_generator = torch.Generator(device='cpu')
    reference_generator.set_state(session['generator'])
    observed_indices, observed_log_probs, observed_values = [], [], []
    for payload in payloads:
        guard()
        menu = _RecordedPublicMenu(payload)
        index, log_prob, value = disposable.select_menu(menu, deterministic=False, record=False)
        observed_indices.append(index)
        observed_log_probs.append(log_prob)
        observed_values.append(value)
        # Independent reconstruction of the original group/rank draw contract.
        with torch.no_grad():
            dist = CountedDistribution(policy.model, menu.features, menu.multiplicities)
            group = int(torch.multinomial(dist.group_probs, 1, generator=reference_generator))
            rank = int(torch.randint(int(menu.multiplicities[group]), (1,), generator=reference_generator))
            expected_index = [i for i, gid in enumerate(menu.inverse) if gid == group][rank]
            _require(index == expected_index and log_prob == float(dist.log_prob(index, menu.inverse))
                     and value == float(dist.value), 'sampler reconstruction')
        _equal_tree(reference_generator.get_state(), disposable.generator.get_state(), 'sampled generator')
    expected_indices = [row['root_index']] + ([row['child_index']] if len(payloads) == 2 else [])
    _require(observed_indices == expected_indices, 'historical first macro sampled indices')
    _require(sum(observed_log_probs) == row['log_prob'] and observed_values[0] == row['value'],
             'historical first macro behavior statistics')
    _equal_tree(session['model'], policy.model.state_dict(), 'formal model remains unchanged')
    _equal_tree(session['optimizer'], policy.optimizer.state_dict(), 'formal optimizer remains unchanged')
    _equal_tree(session['generator'], policy.generator.get_state(), 'formal generator unconsumed')
    _require(policy.updates == BASE_UPDATES and policy.completed_episode_updates == BASE_EPISODES
             and policy.started_replays == {binding['used_replay_identity']}
             and not policy.allow_updates and not policy.frozen and not policy.buffer,
             'formal restored state permissions')
    guard()
    atomic(Path(output)/'restore_validation.json', dict(status='PASS',
        checkpoint_sha256=binding['checkpoint_sha256'], model_digest=policy.parameter_digest(),
        model_optimizer_generator_exact=True, policy_updates=BASE_UPDATES,
        completed_episode_updates=BASE_EPISODES, consumed_TRAIN0_replay=binding['used_replay_identity'],
        prefix_fixture_only=True, partial_checkpoint_loaded=False, partial_update_authorized=False,
        environment_constructed=False, new_optimizer_updates=0, backward_calls=0,
        historical_first_macro_indices=observed_indices, joint_log_prob=sum(observed_log_probs),
        root_value=observed_values[0], historical_behavior_exact=True,
        RNG_matches_independent_original_sampler=True, formal_RNG_unconsumed=True,
        historical_post_first_macro_RNG_available=False,
        RNG_scope='direct frozen sampler reconstruction; historical per-record RNG was not logged',
        continuation='new empty TRAIN1 environment only'))
    return policy
