"""Discarded synthetic calibration checks, never business trajectories.

Exactly three optimizer steps are exercised by the restore test. The metered
preflight runner must charge these as technical steps, not scientific updates.
All other tests perform only source admission, pooling and metric arithmetic.
"""
from array import array
import copy
from fractions import Fraction
import unittest
from unittest.mock import patch

import torch
from torch import nn

from r20_6g_tsn.research.kj1_bc_critic_calibration_v1 import (
    CriticCalibration, actor_digest, calibration_metrics, pooled_training_data, model_behavior_digest)
from r20_6g_tsn.research.kj1_bc_stochastic_v11 import FAMILY
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import (
    ACTUAL_END_TICK, CompleteControlReplay, content_digest, pack31)
from r20_6g_tsn.research.standard_nr_kj1_causal_adapter_v1 import control_ticks


CONFIG = dict(update_epochs=4, minibatch_size=32, learning_rate=.0003,
              adam_eps=1e-8, max_grad_norm=.5, value_coef=.5)
IDENTITY = 'discarded-synthetic-critic-calibration-test'


class FixtureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.root_actor = nn.Linear(31, 1)
        self.gate_actor = nn.Linear(31, 1)
        self.grant_actor = nn.Linear(31, 1)
        self.critic = nn.Sequential(nn.Linear(31, 8), nn.Tanh(), nn.Linear(8, 1))


def model_fixture():
    # Creation is deterministic without changing the outer actor/global RNG.
    with torch.random.fork_rng():
        torch.manual_seed(42)
        return FixtureModel()


def replay_fixture(model):
    """Production-shaped clock solely for admission tests, no simulated UE."""
    features = torch.arange(62, dtype=torch.float32).reshape(2, 31) / 64
    counts = torch.tensor([2, 1], dtype=torch.int64)
    inverse = array('I', [0, 0, 1])
    payload = pack31(features, counts, inverse)
    different_payload = pack31(features + 3, counts, inverse)
    ticks = tuple(control_ticks(ACTUAL_END_TICK))
    rows = []
    for index, tick in enumerate(ticks):
        # The value baseline belongs to the first root at each occasion, not
        # the terminal advance root or each grant independently.
        if index == 0:
            rows.append(dict(tick=tick, used=0, kind='small', mode='FREE_FACTORIZED',
                root_payload=payload, root_index=0, child_payload=payload,
                child_index=0, log_prob=-2., value=-.1, reward=0))
        reward = (Fraction(1, 10) if index in (0, len(ticks)//2)
                  else Fraction(1, 20) if index == len(ticks)-1 else Fraction(0))
        rows.append(dict(tick=tick, used=1 if index == 0 else 0, kind='advance',
            mode='FREE_FACTORIZED', root_payload=different_payload if index == 0 else payload,
            root_index=0, child_payload=None, child_index=None,
            log_prob=-1., value=-.1, reward=reward))
    bindings = dict(generated=11500, complete_endpoint=True, synthetic_only=True,
        training_identity=IDENTITY, policy_family=FAMILY,
        behavior_policy_digest=model_behavior_digest(model),
        namespace='discarded-calibration-test/TRAIN/0', tape_sha256='a'*64)
    replay = CompleteControlReplay(rows, role='TRAIN/0', end_tick=ACTUAL_END_TICK,
        complete=True, denominator=11500, bindings=bindings)
    return replay, features, counts, inverse


def calibration_fixture(model, **kwargs):
    return CriticCalibration(model, CONFIG, seed=42, identity=IDENTITY,
        initial_model_digest=content_digest(model.state_dict()), **kwargs)


def assert_nested_equal(test, first, second):
    """Adam has integer-key state maps; do not misuse replay content_digest."""
    test.assertEqual(type(first), type(second))
    if isinstance(first, torch.Tensor):
        test.assertEqual(first.dtype, second.dtype)
        test.assertTrue(torch.equal(first, second))
    elif isinstance(first, dict):
        test.assertEqual(first.keys(), second.keys())
        for key in first: assert_nested_equal(test, first[key], second[key])
    elif isinstance(first, (list, tuple)):
        test.assertEqual(len(first), len(second))
        for a, b in zip(first, second): assert_nested_equal(test, a, b)
    else:
        test.assertEqual(first, second)


class CriticCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = model_fixture()
        cls.replay, cls.features, cls.counts, cls.inverse = replay_fixture(cls.base)

    def test_first_root_counted_pool_and_exact_endpoint_rtg_without_actor(self):
        initial_rng = torch.get_rng_state().clone()
        with patch('r20_6g_tsn.research.kj1_bc_stochastic_v11.RootDistribution',
                   side_effect=AssertionError('calibration cannot construct policy distributions')):
            data = pooled_training_data(self.replay, role='TRAIN/0',
                training_identity=IDENTITY, behavior_digest=model_behavior_digest(self.base))
        dense = self.features[list(self.inverse)].double().mean(0).float()
        self.assertTrue(torch.equal(data.features[0], dense))
        self.assertTrue(torch.equal(data.features[-1], dense))
        self.assertTrue(torch.equal(data.targets[:1], torch.tensor([.25])))
        self.assertTrue(torch.equal(data.targets[-1:], torch.tensor([.05])))
        self.assertTrue(torch.equal(data.ticks, torch.tensor(tuple(control_ticks(ACTUAL_END_TICK)))))
        self.assertTrue(torch.equal(torch.get_rng_state(), initial_rng))
        self.assertFalse(hasattr(data, 'rows'))

    def test_role_behavior_family_clock_and_source_rejection(self):
        cases = [dict(role='EVAL/0'), dict(role='TRAIN/2'), dict(technical_only=True),
                 dict(end_tick=ACTUAL_END_TICK-1), dict(denominator=10000)]
        binding_cases = [dict(training_identity='other'), dict(policy_family='old-TD'),
            dict(behavior_policy_digest='old-initial-digest'), dict(complete_endpoint=False),
            dict(behavior_policy_digest=content_digest(self.base.state_dict())),
            dict(generated=10000), dict(namespace='other/EVAL/0'), dict(tape_sha256='x'*64)]
        for changes in cases:
            replay = copy.copy(self.replay)
            for key, value in changes.items(): setattr(replay, key, value)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                pooled_training_data(replay, role='TRAIN/0', training_identity=IDENTITY,
                    behavior_digest=model_behavior_digest(self.base))
        for changes in binding_cases:
            replay = copy.copy(self.replay)
            replay.bindings = dict(replay.bindings, **changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                pooled_training_data(replay, role='TRAIN/0', training_identity=IDENTITY,
                    behavior_digest=model_behavior_digest(self.base))
        replay = copy.copy(self.replay)
        replay.groups = replay.groups[:-1]
        with self.assertRaises(ValueError):
            pooled_training_data(replay, role='TRAIN/0', training_identity=IDENTITY,
                behavior_digest=model_behavior_digest(self.base))

    def test_initial_digest_and_permission_are_not_checkpoint_authorizations(self):
        model = copy.deepcopy(self.base)
        with self.assertRaises(ValueError):
            CriticCalibration(model, CONFIG, seed=42, identity=IDENTITY,
                initial_model_digest='old-common-BC-state')
        calibration = calibration_fixture(model, allow_updates=False)
        calibration.prepare(self.replay)
        with self.assertRaises(ValueError): calibration.step()
        state = calibration.snapshot()
        state['allow_updates'] = True
        calibration.restore_snapshot(state)
        with self.assertRaises(ValueError): calibration.step()
        with self.assertRaises(ValueError): calibration.validate_heldout(self.replay)

    def test_three_discarded_steps_restore_adam_cursor_rng_and_actor_bytes(self):
        first_model = copy.deepcopy(self.base)
        original_actor = actor_digest(first_model)
        initial_gradient_permissions = {k: p.requires_grad for k, p in first_model.named_parameters()}
        first = calibration_fixture(first_model, allow_updates=True)
        first.prepare(self.replay)
        external_actor_rng = torch.Generator().manual_seed(42)
        actor_rng_before = external_actor_rng.get_state().clone()
        global_rng_before = torch.get_rng_state().clone()
        first.step()  # Discarded technical step 1.
        state = first.snapshot()

        restored_model = copy.deepcopy(self.base)
        restored = calibration_fixture(restored_model, allow_updates=True)
        restored.prepare(self.replay)
        restored.restore_snapshot(state)
        assert_nested_equal(self, first.snapshot(), restored.snapshot())
        first.step()     # Discarded technical step 2.
        restored.step()  # Discarded technical step 3.
        assert_nested_equal(self, first.snapshot(), restored.snapshot())
        self.assertEqual(actor_digest(first_model), original_actor)
        self.assertEqual(actor_digest(restored_model), original_actor)
        self.assertTrue(torch.equal(external_actor_rng.get_state(), actor_rng_before))
        self.assertTrue(torch.equal(torch.get_rng_state(), global_rng_before))
        self.assertEqual(first.steps, 2)
        self.assertFalse(first.complete)
        self.assertEqual(first.snapshot()['scientific_critic_updates'], 2)

        # The final-step path calls the same permission restoration; inspect
        # its observable effect without executing 370 irrelevant fit steps.
        first._restore_gradient_permissions()
        self.assertEqual({k: p.requires_grad for k, p in first_model.named_parameters()},
                         initial_gradient_permissions)
        for changed in (dict(identity='other'), dict(step_inflight=True), dict(updates=1000)):
            invalid = dict(state, **changed)
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                restored.restore_snapshot(invalid)
        invalid = copy.deepcopy(state)
        invalid['cursor']['offset'] = 17
        with self.assertRaises(ValueError): restored.restore_snapshot(invalid)
        self.assertEqual(actor_digest(restored_model), original_actor)

    def test_holdout_gate_requires_both_mse_baselines_not_advantage_signs(self):
        targets = torch.tensor([.8, .4, .0])
        train = torch.tensor([.8, .4, .0])
        ticks = torch.tensor([0, 1, 2])
        kwargs = dict(train_targets=train, train_ticks=ticks, heldout_ticks=ticks)
        metrics = calibration_metrics(torch.tensor([.79, .39, -.01]),
            torch.tensor([-.4, -.4, -.4]), targets, **kwargs)
        self.assertTrue(metrics['passed'])
        self.assertEqual(metrics['negative_predictions'], 1)
        self.assertEqual(metrics['positive_advantages'], 3)
        self.assertEqual(metrics['zero_return_positive_advantages'], 1)
        self.assertLess(metrics['same_tick_train0_return_mse'], metrics['calibrated_mse'])
        self.assertTrue(metrics['same_tick_baseline_is_diagnostic_only'])
        # Better than the uncalibrated critic alone is insufficient.
        metrics = calibration_metrics(torch.tensor([.1, .1, .1]),
            torch.tensor([-.4, -.4, -.4]), targets, **kwargs)
        self.assertLess(metrics['calibrated_mse'], metrics['original_mse'])
        self.assertFalse(metrics['passed'])
        # Equality with the constant baseline is not an improvement.
        metrics = calibration_metrics(torch.full_like(targets, float(train.double().mean())),
            torch.tensor([-.4, -.4, -.4]), targets, **kwargs)
        self.assertFalse(metrics['passed'])
        with self.assertRaises(ValueError):
            calibration_metrics(targets, targets, targets, train_targets=train,
                train_ticks=ticks, heldout_ticks=torch.tensor([0, 1, 3]))


if __name__ == '__main__':
    unittest.main()
