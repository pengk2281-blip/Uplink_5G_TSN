import json
import unittest
from pathlib import Path

from r20_6g_tsn.research import jf_r20_cross_period_e1_v1 as E1
from r20_6g_tsn.research import jf_r20_vq_su_keyed_replay_preflight_v1 as R


class CrossPeriodE1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = E1.load(E1.DEFAULT_CONFIG)
        cls.base, _ = E1.base_contract(cls.config)

    def test_action_bank_is_fixed_ledger_and_geometry_only(self):
        actions = E1.candidate_actions(self.config, self.base)
        self.assertLessEqual(len(actions), 12)
        self.assertGreaterEqual(len(actions), 2)
        self.assertEqual({sum(action[0]) for action in actions}, {4})
        self.assertEqual({sum(action[1]) for action in actions}, {28})

    def test_candidate_cannot_change_common_prehistory_observation(self):
        actions = E1.candidate_actions(self.config, self.base)
        tape = R.TapeRef(self.config["development_split"]["namespace"], 0)
        _, first = E1.simulate(tape, actions[0], self.config, self.base)
        _, last = E1.simulate(tape, actions[-1], self.config, self.base)
        self.assertEqual(first, last)
        self.assertFalse(first["public"]["unreported_event_count_exposed"])
        self.assertFalse(first["public"]["future_outcomes_exposed"])

    def test_split_is_disjoint_and_protocol_is_no_training(self):
        tune = set(E1.tape_range(self.config["development_split"]["tuning_tapes"]))
        probe = set(E1.tape_range(self.config["development_split"]["probe_tapes"]))
        self.assertFalse(tune & probe)
        self.assertEqual(self.config["execution_bounds"]["training_updates"], 0)
        self.assertEqual(self.config["execution_bounds"]["evaluation_or_confirmation_accesses"], 0)

    def test_active_state_keeps_formal_e1_and_training_locked(self):
        state = json.loads((E1.ROOT / "r20_6g_tsn/configs/active_research_state.json").read_text(encoding="utf-8"))
        self.assertFalse(state["training_authorized"])
        self.assertIn("FORMAL_E1_LOCKED", state["status"])
        self.assertIn("Formal business-value E1", state["authorized_next"])


if __name__ == "__main__":
    unittest.main()
