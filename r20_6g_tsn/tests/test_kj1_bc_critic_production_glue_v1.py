"""Actual frozen v11 architecture, synthetic full-clock calibration/PPO glue.

No real environment, source tape, labels or EVAL is read. Exactly four discarded
technical optimizer steps: one critic-only and three joint PPO steps. Combined
with test_kj1_bc_critic_calibration_v1 this is seven technical steps total.
"""
from array import array
import copy
from fractions import Fraction
import json
from pathlib import Path
import pickle
import unittest

import torch

from r20_6g_tsn.research import kj1_bc_stochastic_v11 as Q
from r20_6g_tsn.research import kj1_bc_gate_rank_v6 as G
from r20_6g_tsn.research import kj1_bc_order_repair_v10 as O
from r20_6g_tsn.research import kj1_bc_stage_scorer_v3 as S
from r20_6g_tsn.research.kj1_bc_critic_calibration_v1 import CriticCalibration, actor_digest
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import (
    ACTUAL_END_TICK, CompleteControlReplay, content_digest, pack31)
from r20_6g_tsn.research.kj1_td_vq_public_v1 import FEATURE_NAMES
from r20_6g_tsn.research.standard_nr_kj1_causal_adapter_v1 import control_ticks
from r20_6g_tsn.research.standard_nr_kj1_rl_learner_v1 import CandidateActorCritic
from r20_6g_tsn.tests.test_kj1_bc_critic_calibration_v1 import assert_nested_equal


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'r20_6g_tsn/artifacts/kj1_bc_stochastic_v11_20261101/protocol.json'
CANDIDATE = ROOT/'r20_6g_tsn/artifacts/kj1_bc_stochastic_v11_20261101/candidate.pkl'
IDENTITY = 'discarded-production-v11-calibration-PPO-glue'


def actual_model_and_protocol():
    protocol = json.loads(SOURCE.read_text('utf-8'))
    with torch.random.fork_rng():
        stage = S.StageModel(CandidateActorCritic(31, protocol['learning']['hidden_dims']))
    architecture = G.GateRankModel(stage, gated=True)
    architecture.load_state_dict(pickle.loads((ROOT/protocol['source_architecture_model']).read_bytes())['model'])
    model = O.make_model(architecture)
    model.load_state_dict(pickle.loads(CANDIDATE.read_bytes())['model'])
    if content_digest(model.state_dict()) != protocol['fixed_model_digest']:
        raise ValueError('fixture requires the exact registered v11 initial BC')
    return model, protocol


def synthetic_complete_replay(learner, *, role):
    # Each control contains a non-forced FREE grant, physical selection, and
    # then actual advance. Thus sampled minibatches exercise all three actors.
    model = learner.model
    root_features = torch.arange(93, dtype=torch.float32).reshape(3, 31)/128
    root_features[:, 3] = 0
    root_features[2, 3] = 1
    root_features[:, 28:] = 0
    root_payload = pack31(root_features, torch.tensor([2, 1, 1]), array('I', [0, 0, 1, 2]))
    child_features = root_features[:2].clone()
    child_payload = pack31(child_features, torch.tensor([2, 1]), array('I', [0, 0, 1]))
    templates = [dict(mode='FREE_FACTORIZED', kind='small', used=0,
        root_payload=root_payload, root_index=0, child_payload=child_payload, child_index=0,
        policy_family=Q.FAMILY),
        dict(mode='FREE_FACTORIZED', kind='advance', used=1,
        root_payload=root_payload, root_index=3, child_payload=None, child_index=None,
        policy_family=Q.FAMILY)]
    with torch.no_grad():
        for row in templates:
            log_prob, value = Q.macro_terms(model, row)
            row.update(log_prob=float(log_prob), value=float(value))
    ticks = tuple(control_ticks(ACTUAL_END_TICK))
    rows = []
    for index, tick in enumerate(ticks):
        for template in templates:
            reward = (Fraction(1, 11500) if template['kind'] == 'advance'
                      and index in (len(ticks)//2, len(ticks)-1) else Fraction(0))
            rows.append(dict(template, tick=tick, reward=reward))
    bindings = dict(generated=11500, complete_endpoint=True, synthetic_only=True,
        training_identity=IDENTITY, policy_family=Q.FAMILY,
        behavior_policy_digest=learner.parameter_digest(),
        namespace='discarded-production-glue/'+role, tape_sha256=('a' if role == 'TRAIN/0' else 'b')*64)
    return CompleteControlReplay(rows, role=role, end_tick=ACTUAL_END_TICK,
        complete=True, denominator=11500, bindings=bindings)


class IntentionalTechnicalBoundary(RuntimeError):
    pass


class ProductionGlueTests(unittest.TestCase):
    def test_actual_calibrated_v11_authorized_ppo_and_committed_next_step_restore(self):
        source, protocol = actual_model_and_protocol()
        def learner():
            return Q.StochasticJointLearner(source, protocol['learning'], seed=protocol['seed'],
                feature_names=FEATURE_NAMES, max_buffer_bytes=protocol['replay_bytes'],
                allow_updates=True, training_identity=IDENTITY)
        first = learner()
        original = first.parameter_digest()
        original_provenance = content_digest(first.model.state_dict())
        self.assertNotEqual(original, original_provenance)
        original_actor = actor_digest(first.model)
        actor_rng_before = first.generator.get_state().clone()
        calibration = CriticCalibration(first.model, protocol['learning'], seed=protocol['seed'],
            identity=IDENTITY, initial_model_digest=original_provenance, allow_updates=True)
        self.assertEqual(calibration.initial_behavior_digest, original)
        calibration.prepare(synthetic_complete_replay(first, role='TRAIN/0'))
        calibration.step()  # Discarded technical step 4 overall (one actual-model critic step).
        self.assertNotEqual(first.parameter_digest(), original)
        self.assertEqual(actor_digest(first.model), original_actor)
        self.assertTrue(torch.equal(first.generator.get_state(), actor_rng_before))
        self.assertEqual(len(first.optimizer.state), 0)
        # Production restores these permissions at calibration completion.
        # Here stop after one discarded step, without spending 371 extra steps.
        calibration._restore_gradient_permissions()
        self.assertTrue(all(parameter.requires_grad for parameter in first.model.parameters()))

        fresh = synthetic_complete_replay(first, role='TRAIN/1')
        stale = copy.copy(fresh)
        stale.bindings = dict(fresh.bindings, behavior_policy_digest=original)
        with self.assertRaisesRegex(ValueError, 'behavior model must match'):
            first.update_episode(stale)
        self.assertEqual(first.updates, 0)
        self.assertIsNone(first.update_cursor)
        self.assertFalse(first.started_replays)
        self.assertEqual(len(first.optimizer.state), 0)

        def exactly_one_step(target):
            stop_at = target.updates + 1
            def stop_after_commit():
                if target.updates >= stop_at:
                    raise IntentionalTechnicalBoundary('one discarded committed PPO step')
            target.guard = stop_after_commit
            with self.assertRaises(IntentionalTechnicalBoundary):
                target.update_episode(fresh)
            self.assertEqual(target.updates, stop_at)
            self.assertFalse(target.optimizer_step_inflight)

        exactly_one_step(first)  # Discarded technical step 5 overall.
        self.assertEqual(first.update_cursor['offset'], protocol['learning']['minibatch_size'])
        self.assertGreater(len(first.optimizer.state), 0)
        for name in ('root_actor', 'gate_actor', 'grant_actor', 'critic'):
            network = getattr(first.model, name)
            self.assertTrue(any(parameter in first.optimizer.state for parameter in network.parameters()))
        state = first.snapshot()
        second = learner()
        second.restore_snapshot(state)
        assert_nested_equal(self, first.snapshot(), second.snapshot())
        exactly_one_step(first)   # Discarded technical step 6 overall.
        exactly_one_step(second)  # Discarded technical step 7 overall.
        assert_nested_equal(self, first.snapshot(), second.snapshot())
        self.assertEqual(first.completed_episode_updates, 0)
        self.assertEqual(second.completed_episode_updates, 0)


if __name__ == '__main__':
    unittest.main()
