"""Synthetic loss/gradient/restore checks; no optimizer.step or business replay."""
from array import array
import copy
from fractions import Fraction
import json
import math
from pathlib import Path
import pickle
import unittest
import zlib

import torch

from r20_6g_tsn.research.kj1_td_joint_learner_v1 import (
    TDJointLearner, CompleteControlReplay, Counted31Distribution,
    pack31, unpack31, batch_loss, macro_terms, content_digest)


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_collection_v2_20261030/protocol.json'


def fixture_learner(**kwargs):
    source = json.loads(SOURCE.read_text(encoding='utf-8'))
    return TDJointLearner(source['learning'], seed=source['seed'],
        feature_names=tuple('technical_public_' + str(i) for i in range(31)),
        max_buffer_bytes=1024 * 1024, **kwargs)


def fixture_tensors():
    features = torch.arange(62, dtype=torch.float32).reshape(2, 31) / 64
    features[0, 1] = -0.
    return features, torch.tensor([2, 1], dtype=torch.int64), array('I', [0, 0, 1])


def fixture_rows(learner):
    f, c, i = fixture_tensors()
    payload = pack31(f, c, i)
    with torch.no_grad():
        dist = Counted31Distribution(learner.model, f, c)
        lp, value = float(dist.log_prob(0, i)), float(dist.value)
    rows = []
    for tick, used, kind, child in [(0, 0, 'small', True), (0, 1, 'advance', False),
                                     (2, 0, 'advance', False)]:
        rows.append(dict(tick=tick, used=used, kind=kind, mode='FREE_FACTORIZED',
            root_payload=payload, root_index=0, child_payload=payload if child else None,
            child_index=0 if child else None, log_prob=lp * (2 if child else 1),
            value=value, reward=Fraction(1, 11500) if kind == 'advance' else 0))
    return rows


def fixture_replay(learner, rows=None):
    return CompleteControlReplay(fixture_rows(learner) if rows is None else rows,
        role='TRAIN/TECHNICAL', end_tick=4, complete=True, denominator=11500,
        bindings={'synthetic_only': True}, technical_only=True)


class TDJointLearnerTests(unittest.TestCase):
    def test_content_identity_ignores_aliasing_and_pickle_transport(self):
        shared = {'payload': b'fixed-content', 'reward': Fraction(1, 11500)}
        aliased = [shared, shared]
        separate = [dict(payload=bytes(bytearray(b'fixed-content')), reward=Fraction(1, 11500)),
                    dict(reward=Fraction(1, 11500), payload=bytes(bytearray(b'fixed-content')))]
        self.assertNotEqual(pickle.dumps(aliased), pickle.dumps(separate))
        self.assertEqual(content_digest(aliased), content_digest(separate))
        self.assertEqual(content_digest({'t': torch.tensor([1., -0.])}),
                         content_digest({'t': torch.tensor([1., -0.]).clone()}))
        with self.assertRaises(ValueError): content_digest(float('nan'))
        learner = fixture_learner()
        rows = fixture_rows(learner)
        original = fixture_replay(learner, rows)
        # A prefix transported through a checkpoint and later appended to must
        # retain the identity of the uninterrupted equal-content trajectory.
        prefix = pickle.loads(pickle.dumps(rows[:2], protocol=5))
        suffix = pickle.loads(pickle.dumps(rows[2:], protocol=5))
        reconstructed = fixture_replay(learner, prefix + suffix)
        self.assertEqual(original.identity, reconstructed.identity)
        self.assertEqual(original.groups, reconstructed.groups)
        self.assertTrue(torch.equal(original.targets, reconstructed.targets))

    def test_dimension_tagged_codec_bitwise_and_complete_counts(self):
        f, c, i = fixture_tensors()
        payload = pack31(f, c, i)
        ff, cc, ii = unpack31(payload)
        self.assertEqual(f.numpy().tobytes(), ff.numpy().tobytes())
        self.assertTrue(torch.equal(c, cc))
        self.assertEqual(i, ii)
        with self.assertRaises(ValueError): pack31(f[:, :24], c, i)
        with self.assertRaises(ValueError): pack31(f, c, array('I', [0, 1]))
        data = bytearray(zlib.decompress(payload)); data[:4] = b'OLD!'
        with self.assertRaises(ValueError): unpack31(zlib.compress(data))

    def test_counted_distribution_matches_complete_dense_probability_and_gradient(self):
        learner = fixture_learner()
        f, c, i = fixture_tensors()
        counted = Counted31Distribution(learner.model, f, c)
        dense = f[list(i)]
        logits = learner.model.actor(dense).squeeze(-1).double()
        dense_logs = torch.log_softmax(logits, 0)
        for j in range(len(i)):
            self.assertTrue(torch.allclose(counted.log_prob(j, i), dense_logs[j], atol=2e-6, rtol=0))
        dense_value = learner.model.critic(dense.double().mean(0).float()).squeeze(-1)
        self.assertTrue(torch.equal(counted.value, dense_value))
        objective = counted.log_prob(0, i) + counted.value
        oracle = dense_logs[0] + dense_value
        first = torch.autograd.grad(objective, tuple(learner.model.parameters()), retain_graph=True)
        second = torch.autograd.grad(oracle, tuple(learner.model.parameters()))
        for a, b in zip(first, second):
            self.assertTrue(torch.allclose(a, b, atol=2e-6, rtol=2e-5))

    def test_td_bootstrap_uses_first_root_only_and_frozen_values(self):
        learner = fixture_learner()
        rows = fixture_rows(learner)
        rows[0]['value'] = .25
        rows[1]['value'] = 999.
        rows[2]['value'] = .5
        replay = fixture_replay(learner, rows)
        self.assertEqual(len(replay), 2)
        self.assertAlmostEqual(float(replay.targets[0]), .5 + 1 / 11500, places=6)
        self.assertAlmostEqual(float(replay.targets[1]), 1 / 11500, places=7)
        rows[2]['value'] = 99.
        self.assertAlmostEqual(float(replay.targets[0]), .5 + 1 / 11500, places=6)
        self.assertFalse(replay.targets.requires_grad)
        self.assertFalse(replay.advantages.requires_grad)

    def test_one_ratio_and_clip_for_all_macros_and_child(self):
        learner = fixture_learner()
        rows = fixture_rows(learner)
        rows[0]['log_prob'] -= math.log(1.4)
        rows[1]['log_prob'] -= math.log(1.2)
        rows[0]['value'] = -1.
        replay = fixture_replay(learner, rows)
        _, terms = batch_loss(learner.model, replay, [0], learner.config)
        self.assertAlmostEqual(float(terms['ratios'][0]), 1.68, places=10)
        expected = -min(1.68, 1 + learner.config['clip_epsilon']) * float(replay.advantages[0])
        self.assertAlmostEqual(float(terms['policy_loss']), expected, places=6)
        lp0, _ = macro_terms(learner.model, rows[0])
        lp1, _ = macro_terms(learner.model, rows[1])
        self.assertAlmostEqual(float(terms['ratios'][0]), math.exp(float(lp0 + lp1) - replay.groups[0].log_prob), places=12)

    def test_technical_backward_preserves_model_optimizer_rng_and_gradients(self):
        learner = fixture_learner()
        replay = fixture_replay(learner)
        digest = learner.parameter_digest()
        generator = learner.generator.get_state().clone()
        optimizer = copy.deepcopy(learner.optimizer.state_dict())
        first = next(learner.model.parameters())
        first.grad = torch.ones_like(first)
        result = learner.technical_backward(replay)
        self.assertEqual(result['optimizer_updates'], 0)
        self.assertTrue(math.isfinite(result['gradient_norm']))
        self.assertEqual(learner.parameter_digest(), digest)
        self.assertEqual(learner.optimizer.state_dict(), optimizer)
        self.assertTrue(torch.equal(generator, learner.generator.get_state()))
        self.assertTrue(torch.equal(first.grad, torch.ones_like(first)))
        self.assertEqual(learner.updates, 0)

    def test_training_admission_rejects_eval_partial_and_technical_updates(self):
        learner = fixture_learner()
        rows = fixture_rows(learner)
        args = dict(end_tick=4, complete=True, denominator=11500, bindings={}, technical_only=True)
        with self.assertRaises(ValueError): CompleteControlReplay(rows, role='EVAL/0', **args)
        with self.assertRaises(ValueError): CompleteControlReplay(rows, role='TRAIN/0', **dict(args, complete=False))
        with self.assertRaises(ValueError): CompleteControlReplay(rows, role='TRAIN/0', **dict(args, technical_only=False))
        with self.assertRaises(ValueError): learner.update_episode(fixture_replay(learner))
        permitted = fixture_learner(allow_updates=True, training_identity='TECHNICAL_REJECTION_ONLY')
        with self.assertRaises(ValueError): permitted.update_episode(fixture_replay(permitted))
        self.assertEqual(permitted.updates, 0)
        bad = copy.deepcopy(rows); bad[0]['reward'] = Fraction(1, 11500)
        with self.assertRaises(ValueError): fixture_replay(learner, bad)

    def test_snapshot_restores_rng_optimizer_and_cursor_without_granting_permission(self):
        learner = fixture_learner()
        # Artificial transport fixture, explicitly not an executed Adam step.
        # Nonempty moments must survive along with the future-update cursor.
        parameter = next(learner.model.parameters())
        learner.optimizer.state[parameter] = dict(step=torch.tensor(1.),
            exp_avg=torch.zeros_like(parameter), exp_avg_sq=torch.ones_like(parameter))
        learner.update_cursor = dict(replay_identity='SYNTHETIC_CURSOR', epoch=1, order=[1, 0],
                                     offset=1, logs=[])
        learner.started_replays = {'SYNTHETIC_CURSOR'}
        state = learner.snapshot()
        expected_draw = torch.rand(3, generator=learner.generator)
        restored = fixture_learner()
        restored.restore_snapshot(state)
        self.assertEqual(restored.parameter_digest(), learner.parameter_digest())
        left, right = restored.optimizer.state_dict(), learner.optimizer.state_dict()
        self.assertEqual(left['param_groups'], right['param_groups'])
        self.assertEqual(left['state'].keys(), right['state'].keys())
        for key in left['state']:
            for name in left['state'][key]:
                self.assertTrue(torch.equal(left['state'][key][name], right['state'][key][name]))
        self.assertEqual(restored.update_cursor, learner.update_cursor)
        self.assertEqual(restored.started_replays, learner.started_replays)
        self.assertTrue(torch.equal(torch.rand(3, generator=restored.generator), expected_draw))
        self.assertFalse(restored.allow_updates)
        restored.optimizer_step_inflight = True
        with self.assertRaises(ValueError): restored.snapshot()
        restored.optimizer_step_inflight = False
        invalid = copy.deepcopy(state); invalid['optimizer_step_inflight'] = True
        with self.assertRaises(ValueError): restored.restore_snapshot(invalid)
        state['config']['learning_rate'] *= 2
        with self.assertRaises(ValueError): restored.restore_snapshot(state)


if __name__ == '__main__':
    unittest.main()
