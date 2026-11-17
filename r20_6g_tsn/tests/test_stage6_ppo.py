"""Masked distribution, checkpoint binding and reproducible optimization."""
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from rl_training.ppo_runtime import PPO
from r20_6g_tsn.env import R20Environment
from r20_6g_tsn.rl.interfaces import load_rl_config
from r20_6g_tsn.scenarios.scenario_trace import load_scenarios


class PPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        e = R20Environment(); scenarios, _ = load_scenarios(e.config)
        cls.scenario = scenarios[0]

    def trajectory(self, agent):
        env = R20Environment(); o, info = env.reset(self.scenario)
        rows = []
        while not info['terminated']:
            a, lp, v = agent.act(o)
            nxt, reward, done, _, _ = env.step(a)
            rows.append(dict(observation=o, action=a, log_prob=lp, value=v,
                             reward=reward, terminated=done))
            o = nxt; info = {'terminated': done}
        return rows

    def test_masked_actions_have_exact_zero_probability(self):
        agent = PPO(seed=11); env = R20Environment(); o, _ = env.reset(self.scenario)
        probabilities = agent.probabilities(o)
        self.assertAlmostEqual(sum(probabilities), 1, places=6)
        self.assertTrue(all(p == 0 for p, legal in zip(probabilities, o.action_mask) if not legal))
        self.assertTrue(all(o.action_mask[agent.act(o)[0]] for _ in range(20)))

    def test_idle_only_distribution_and_update_are_finite(self):
        agent = PPO(seed=42); env = R20Environment(); o, _ = env.reset(self.scenario)
        o = replace(o, action_mask=(True, False, False, False, False), candidate_ids=())
        self.assertEqual(agent.probabilities(o), (1, 0, 0, 0, 0))
        action, lp, value = agent.act(o)
        rows = [dict(observation=o, action=action, log_prob=lp, value=value,
                     reward=0, terminated=True)]
        log = agent.update(rows)
        self.assertTrue(log); self.assertGreater(agent.updates, 0)

    def test_same_seed_repeats_actions_gradients_and_parameters(self):
        outputs = []
        for _ in range(2):
            p = PPO(seed=42); rows = self.trajectory(p); log = p.update(rows)
            outputs.append(([r['action'] for r in rows], log, p.parameter_digest()))
        self.assertEqual(*outputs)

    def test_different_seeds_have_distinct_initial_parameters(self):
        self.assertNotEqual(PPO(seed=42).parameter_digest(), PPO(seed=7).parameter_digest())

    def test_checkpoint_restores_weights_optimizer_and_next_RNG_action(self):
        p = PPO(seed=42); p.update(self.trajectory(p))
        env = R20Environment(); o, _ = env.reset(self.scenario)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'last.pt'; expected = {'fixture': 'unit_checkpoint'}
            h = p.save(path, expected); action = p.act(o)
            q = PPO.load(path, expected_bindings=expected)
            self.assertEqual(action, q.act(o)); self.assertEqual(p.parameter_digest(), q.parameter_digest())
            self.assertEqual(p.updates, q.updates); self.assertEqual(len(h), 64)
            for k, v in p.optimizer.state_dict()['param_groups'][0].items():
                self.assertEqual(v, q.optimizer.state_dict()['param_groups'][0][k])

    def test_foreign_checkpoint_bindings_rejected(self):
        p = PPO(seed=42)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'last.pt'; p.save(path, {'profile': 'original'})
            with self.assertRaisesRegex(ValueError, 'bindings'):
                PPO.load(path, expected_bindings={'profile': 'changed'})

    def test_checkpoint_bytes_same_for_same_initialization(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'last.pt'; hashes = [PPO(seed=42).save(path, {'same': True}) for _ in range(2)]
            self.assertEqual(*hashes)

    def test_truncated_trajectory_not_accepted_as_terminal(self):
        with self.assertRaisesRegex(ValueError, 'complete drained'):
            PPO(seed=42).update([])


if __name__ == '__main__':
    unittest.main()
