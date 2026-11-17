import unittest

from r20_6g_tsn.research import jf_r20_recurrent_multi_cg_e1_v1 as E1
from r20_6g_tsn.research import jf_r20_vq_su_keyed_replay_preflight_v1 as R


class RecurrentMultiCgE1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = E1.load(E1.DEFAULT_CONFIG)
        _, cls.base, _ = E1.base_contract(cls.config)
        cls.cells = E1.capacity_cells(cls.config)

    def test_conditional_envelope_is_factorized_and_above_discovery_gate(self):
        self.assertEqual(len(self.cells), 10)
        for cell in self.cells:
            self.assertEqual(cell.g * cell.s, cell.q)
            self.assertGreater(float(cell.q * cell.p_det), 10.0 * __import__("math").e)

    def test_action_banks_preserve_each_cell_ledger(self):
        for cell in self.cells:
            actions = E1.candidate_actions(cell, self.config)
            self.assertGreaterEqual(len(actions), 2)
            self.assertLessEqual(len(actions), 14)
            self.assertEqual({sum(action[0]) for action in actions}, {cell.g})
            self.assertEqual({sum(action[1]) for action in actions}, {28})
            self.assertTrue(all(E1.legal_action(action, cell, self.config) for action in actions))

    def test_recurrent_runtime_decides_every_epoch_with_one_epoch_lead(self):
        cell = next(cell for cell in self.cells if cell.cell_id == "HISTORICAL_CONDITIONAL_Q40:G4:S10")
        actions = E1.candidate_actions(cell, self.config)
        tape = R.TapeRef(self.config["id"], 991)
        _, decisions = E1.simulate_policy(
            tape, cell, E1.PublicFeedbackPolicy(True), self.config, self.base, actions,
            "POISSON10", "E2", 4, 2,
        )
        self.assertEqual(len(decisions), 6)
        for index in range(5):
            self.assertEqual(decisions[index]["selected_for_next"], decisions[index + 1]["applied_action"])
        self.assertTrue(all(not row["public"]["unreported_event_count_exposed"] for row in decisions))
        self.assertTrue(all(not row["public"]["future_outcomes_exposed"] for row in decisions))
        self.assertTrue(all("collision_choices" not in row["public"]["previous"] for row in decisions))
        self.assertTrue(all("failed_reports" in row["public"]["previous"] for row in decisions))

    def test_beta_generator_conserves_registered_population(self):
        tape = R.TapeRef(self.config["id"], 17)
        counts = E1._arrival_counts(tape, self.config, "BETA10000", 1000)
        self.assertEqual(sum(counts), 10000)
        self.assertEqual(len(counts), 1000)

    def test_formal_execution_and_training_are_locked(self):
        self.assertFalse(self.config["data_and_execution"]["formal_execution_authorized"])
        self.assertEqual(self.config["data_and_execution"]["training_updates"], 0)
        self.assertEqual(self.config["data_and_execution"]["evaluation_or_confirmation_accesses"], 0)
        with self.assertRaises(PermissionError):
            E1.run_formal()


if __name__ == "__main__":
    unittest.main()
