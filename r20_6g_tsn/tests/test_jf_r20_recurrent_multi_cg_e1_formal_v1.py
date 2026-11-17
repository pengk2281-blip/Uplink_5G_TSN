import unittest
import tempfile
from pathlib import Path

from r20_6g_tsn.research import jf_r20_recurrent_multi_cg_e1_formal_v1 as F


class RecurrentFormalRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = F.load(F.DEFAULT_PROTOCOL)

    def test_generation_epoch_attribution_uses_all_generated_messages(self):
        rows = F.generation_epoch_contributions(F._synthetic_result(), 10, 4)
        self.assertEqual(rows["E2"], ((1, 1), (0, 1), (1, 1), (1, 1)))
        self.assertEqual(rows["A0"], ((1, 1), (1, 1), (1, 1), (1, 1)))

    def test_paired_gain_rejects_denominator_mismatch(self):
        with self.assertRaises(AssertionError):
            F.paired_gain(((1, 1),), ((1, 2),))

    def test_bootstrap_is_deterministic_and_paired(self):
        candidate = (((1, 1), (1, 1), (1, 1), (1, 1)),)
        baseline = (((1, 1), (0, 1), (1, 1), (1, 1)),)
        left = F.paired_moving_block_lower_bound(candidate, baseline, 2, 100, 9)
        right = F.paired_moving_block_lower_bound(candidate, baseline, 2, 100, 9)
        self.assertEqual(left, right)

    def test_split_is_isolated_and_formal_execution_locked(self):
        F.validate_split(self.protocol)
        with self.assertRaises(PermissionError):
            F.run_formal()

    def test_authorization_is_hash_and_scope_bound(self):
        authorization = F.validate_authorization(self.protocol, F.DEFAULT_PROTOCOL, F.DEFAULT_AUTHORIZATION)
        self.assertTrue(authorization["authorized"])
        self.assertEqual(authorization["allowed"]["maximum_complete_replays"], 74)

    def test_stationary_control_coordinates_are_read_from_primary_stage(self):
        stationary = self.protocol["stage_1_problem_suitability"]["stationary_control"]
        self.assertEqual(stationary, {"arrival_family": "POISSON10", "event_class": "E2"})

    def test_lexicographic_static_selection_is_frozen_and_deterministic(self):
        rows = [
            {"summary": {"E2": 0.8, "A0": 1.0, "A1": 1.0, "B0": 1.0, "B1": 1.0}},
            {"summary": {"E2": 0.9, "A0": 0.9, "A1": 0.9, "B0": 0.9, "B1": 0.9}},
            {"summary": {"E2": 0.9, "A0": 0.95, "A1": 0.95, "B0": 0.95, "B1": 0.95}},
        ]
        self.assertEqual(F.select_lexicographic_summary(rows, "E2"), 2)

    def test_endpoint_gate_returns_all_preregistered_checks(self):
        candidate = {
            "E2": ((91, 100),),
            "A0": ((100, 100),), "A1": ((100, 100),),
            "B0": ((100, 100),), "B1": ((100, 100),),
        }
        baseline = {
            "E2": ((90, 100),),
            "A0": ((100, 100),), "A1": ((100, 100),),
            "B0": ((100, 100),), "B1": ((100, 100),),
        }
        gate = F.endpoint_gate(candidate, baseline, "E2", ("A0", "A1", "B0", "B1"), 0.005, 0.10, 0.001, 0.001)
        self.assertTrue(gate["pass"])
        self.assertEqual(set(gate["checks"]), {"absolute_event_gain", "relative_miss_reduction", "periodic_protection", "confidence"})

    def test_synthetic_preflight_reads_no_registered_tape(self):
        result = F.run_preflight()
        self.assertTrue(all(value == 0 for value in result["accesses"].values()))
        self.assertFalse(result["checks"]["formal_execution_authorized"])
        self.assertTrue(result["checks"]["end_to_end_simulation_attribution_and_gate"])

    def test_checkpoint_is_atomic_reusable_and_identity_bound(self):
        with tempfile.TemporaryDirectory(dir=F.ROOT / "r20_6g_tsn/artifacts") as folder:
            path = Path(folder) / "one.json"
            calls = []
            first, reused_first = F._checkpointed_replay(path, {"key": 1}, lambda: calls.append(1) or {"value": 2})
            second, reused_second = F._checkpointed_replay(path, {"key": 1}, lambda: calls.append(2) or {"value": 3})
            self.assertEqual(first, second)
            self.assertFalse(reused_first)
            self.assertTrue(reused_second)
            self.assertEqual(calls, [1])
            with self.assertRaises(AssertionError):
                F._checkpointed_replay(path, {"key": 2}, lambda: {"value": 4})

    def test_poisson_control_does_not_receive_beta_phase_profile(self):
        e1_config = F.E1.load(F.E1.DEFAULT_CONFIG)
        cell = next(cell for cell in F.E1.capacity_cells(e1_config) if cell.g == 4)
        actions = F.E1.candidate_actions(cell, e1_config)
        policy = F._fresh_policy("ewma_mle", cell, e1_config, actions, 0, "POISSON10")
        self.assertEqual(policy.profile, tuple())


if __name__ == "__main__":
    unittest.main()
