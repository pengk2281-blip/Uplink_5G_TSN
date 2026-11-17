"""Frozen-LAST admission and the approved shared evaluation budget.

No training or environment restoration. The public codec fixture is a bounded
deterministic decoder check, not an additional trajectory or EVAL sample.
"""
import io
import json
from pathlib import Path
import struct

import torch

from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic, sha
from r20_6g_tsn.research.kj1_completed_update_restore_v1 import _equal_tree, _require, _RecordedPublicMenu
from r20_6g_tsn.research.standard_nr_kj1_causal_adapter_v1 import FEATURE_NAMES
from r20_6g_tsn.research.standard_nr_kj1_factorized_update_v1 import FactorizedCandidatePPO
from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import SharedMenu, CountedDistribution

ROOT = Path(__file__).resolve().parents[2]
OVERHEAD = 'integration_data_import_save_closeout'
EVAL_PHASES = ('EVAL_RULE', 'EVAL_FINAL_RL')


def check_budget(seconds, now, deadline):
    if now >= deadline:
        raise TimeoutError('E1_TOTAL_WALL')
    if set(seconds) - {OVERHEAD, *EVAL_PHASES}:
        raise ValueError('unregistered evaluation-only phase')
    if sum(seconds.get(name, 0.) for name in EVAL_PHASES) >= 4200:
        raise TimeoutError('PHASE_WALL:EVAL_SHARED_4200')
    if seconds.get(OVERHEAD, 0.) >= 170:
        raise TimeoutError('PHASE_WALL:' + OVERHEAD)


def validate_budget():
    """Synthetic boundaries only; never sleep, sample, or consume an episode."""
    cases = [
        ({OVERHEAD: 0.}, 0., 1., None),
        ({OVERHEAD: 169.999, 'EVAL_RULE': 1799.}, 0., 1., None),
        ({'EVAL_RULE': 1801., 'EVAL_FINAL_RL': 0.}, 0., 1., None),
        ({'EVAL_RULE': 2100., 'EVAL_FINAL_RL': 2099.999}, 0., 1., None),
        ({'EVAL_RULE': 1000., 'EVAL_FINAL_RL': 2500.}, 0., 1., None),
        ({'EVAL_RULE': 4200.}, 0., 1., 'PHASE_WALL:EVAL_SHARED_4200'),
        ({'EVAL_RULE': 2100., 'EVAL_FINAL_RL': 2100.}, 0., 1., 'PHASE_WALL:EVAL_SHARED_4200'),
        ({'EVAL_RULE': 1., 'EVAL_FINAL_RL': 4200.}, 0., 1., 'PHASE_WALL:EVAL_SHARED_4200'),
        ({OVERHEAD: 170.}, 0., 1., 'PHASE_WALL:' + OVERHEAD),
        ({OVERHEAD: 180.}, 0., 1., 'PHASE_WALL:' + OVERHEAD),
        ({}, 1., 1., 'E1_TOTAL_WALL'),
        ({'EVAL_RULE': 4200., OVERHEAD: 180.}, 1., 1., 'E1_TOTAL_WALL'),
        ({'TRAIN_1': 0.}, 0., 1., 'unregistered evaluation-only phase'),
    ]
    for seconds, now, deadline, expected in cases:
        observed = None
        try:
            check_budget(seconds, now, deadline)
        except (TimeoutError, ValueError) as error:
            observed = str(error)
        _require(observed == expected, 'shared budget boundary: ' + str(seconds))
    return dict(status='PASS', cases=len(cases), evaluation_shared_cap_seconds=4200,
                planning_shares_not_hard_caps=True, common_cap_seconds=180,
                common_active_limit_seconds=170, closeout_reserved_seconds=10)


def assert_unchanged(policy, session, binding):
    _equal_tree(session['model'], policy.model.state_dict(), 'model')
    _equal_tree(session['optimizer'], policy.optimizer.state_dict(), 'Adam')
    _equal_tree(session['generator'], policy.generator.get_state(), 'Generator')
    _require(policy.updates == 6604 and policy.completed_episode_updates == 2,
             'completed learning boundary changed')
    _require(policy.frozen and not policy.allow_updates and not policy.buffer
             and policy.buffer_bytes == 0, 'frozen evaluation permissions')
    _require(policy.started_replays == set(binding['consumed_replays']), 'consumed replay set')
    _require(policy.parameter_digest() == binding['model_digest'], 'LAST digest changed')


class _DeterministicFixture(_RecordedPublicMenu):
    deterministic_index = SharedMenu.deterministic_index


def restore_and_validate(p, guard, output):
    guard()
    binding = p['recovery']
    path = ROOT / binding['checkpoint_path']
    _require(sha(path) == binding['checkpoint_sha256'], 'LAST hash')
    session = torch.load(io.BytesIO(path.read_bytes()), map_location='cpu', weights_only=True)
    _require(session['format'] == 'KJ1_FACTORIZED_COLLECTION_SESSION_V1'
             and session['record_format'] == 'KJ1_FACTORIZED_MACRO_RECORDS_V1', 'checkpoint format')
    _require(session['complete'] is True and session['environment_resume'] is False,
             'complete policy boundary only')
    _require(session['updates'] == 6604 and session['completed_episode_updates'] == 2,
             'wrong LAST learning boundary')
    _require(session['protocol_sha256'] == binding['checkpoint_protocol_sha256'], 'source protocol')
    _require(session['config'] == p['learning'] and session['seed'] == p['seed'], 'configuration')
    _require(tuple(session['feature_names']) == tuple(FEATURE_NAMES), 'feature schema')
    ids = [i for group in session['optimizer']['param_groups'] for i in group['params']]
    _require(len(session['model']) == len(ids) == len(session['optimizer']['state']) == 12,
             'incomplete model or optimizer')
    _require(set(ids) == set(session['optimizer']['state']), 'Adam coverage')
    for value in session['model'].values():
        _require(isinstance(value, torch.Tensor) and bool(torch.isfinite(value).all()), 'model finite')
    for values in session['optimizer']['state'].values():
        _require(float(values['step']) == 6604
                 and {'step', 'exp_avg', 'exp_avg_sq'} <= values.keys(), 'Adam boundary')
        for value in values.values():
            if isinstance(value, torch.Tensor):
                _require(bool(torch.isfinite(value).all()), 'Adam finite')
    generator = session['generator']
    _require(isinstance(generator, torch.Tensor) and generator.dtype == torch.uint8
             and generator.ndim == 1 and generator.numel() == 5056, 'Generator format')
    _require(len(set(binding['consumed_replays'])) == 2
             and all(len(x) == 64 for x in binding['consumed_replays']), 'consumed TRAIN identities')
    policy = FactorizedCandidatePPO(p['learning'], seed=p['seed'], feature_names=FEATURE_NAMES,
        max_buffer_bytes=256*1024**2, guard=guard, allow_updates=False)
    policy.model.load_state_dict(session['model'])
    policy.optimizer.load_state_dict(session['optimizer'])
    policy.generator.set_state(session['generator'])
    policy.updates = 6604
    policy.completed_episode_updates = 2
    policy.started_replays = set(binding['consumed_replays'])
    policy.frozen = True
    policy.allow_updates = False
    assert_unchanged(policy, session, binding)

    # Only the first completed TRAIN1 public codec frame; no private events or
    # episode continuation. These two menus do not represent a new action path.
    folder = ROOT / binding['codec_fixture_folder']
    with (folder/'replay_records.jsonl').open(encoding='utf-8') as stream:
        row = json.loads(stream.readline())
    _require(row['offset'] == 0 and row['tick'] == 0 and row['used'] == 0, 'first public record')
    with (folder/'replay_payloads.bin').open('rb') as stream:
        header = stream.read(8)
        _require(len(header) == 8 and struct.unpack('<Q', header)[0] == row['payload_bytes'], 'frame size')
        frame = stream.read(row['payload_bytes'])
    _require(len(frame) == row['payload_bytes'], 'complete first frame')
    a, b = struct.unpack_from('<QQ', frame)
    _require(a > 0 and len(frame) == 16+a+b, 'frame split')
    fixtures = [frame[16:16+a]] + ([frame[16+a:]] if b else [])
    checked = []
    for payload in fixtures:
        guard()
        menu = _DeterministicFixture(payload)
        index, log_prob, value = policy.select_menu(menu, deterministic=True, record=False)
        with torch.no_grad():
            dist = CountedDistribution(policy.model, menu.features, menu.multiplicities)
            expanded = dist.logits[torch.tensor(list(menu.inverse), dtype=torch.long)]
            expected = int(torch.argmax(expanded))
            _require(index == expected and log_prob == float(dist.log_prob(index, menu.inverse))
                     and value == float(dist.value), 'logical stable argmax or statistics')
        checked.append(dict(rows=menu.size, selected_index=index, stable_logical_argmax_exact=True))
    assert_unchanged(policy, session, binding)
    guard()
    atomic(Path(output)/'restore_validation.json', dict(status='PASS',
        checkpoint_sha256=binding['checkpoint_sha256'], policy_digest=policy.parameter_digest(),
        model_optimizer_generator_exact=True, policy_lifetime_updates=6604,
        complete_episode_updates=2, new_optimizer_updates=0, backward_calls=0,
        frozen=True, allow_updates=False, buffer_empty=True, codec_checks=checked,
        environment_constructed=False, partial_checkpoint_loaded=False,
        fixture_scope='fixed public codec menus only, not an episode or a causal two-stage path',
        same_registered_LAST_not_reselected=True))
    return policy, session
