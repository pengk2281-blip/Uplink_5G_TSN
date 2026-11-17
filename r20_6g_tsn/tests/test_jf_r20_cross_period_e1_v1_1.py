import unittest

from r20_6g_tsn.research import jf_r20_cross_period_e1_v1 as V1
from r20_6g_tsn.research import jf_r20_cross_period_e1_v1_1 as V11
from r20_6g_tsn.research import jf_r20_vq_su_keyed_replay_preflight_v1 as R


class CrossPeriodE1V11Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = V11.merged_config()
        cls.base, _ = V1.base_contract(cls.config)
        cls.actions = V1.candidate_actions(cls.config, cls.base)

    def test_repair_keeps_model_and_no_training_bounds(self):
        self.assertEqual(self.config["fixed_model"]["p_det"], "3/4")
        self.assertEqual(self.config["fixed_model"]["p_data"], "3/4")
        self.assertEqual(self.config["execution_bounds"]["training_updates"], 0)

    def test_full_calendar_selection_uses_tuning_only(self):
        tune = list(V1.tape_range(self.config["development_split"]["tuning_tapes"]))[:2]
        selected, rows = V11.select_full_calendar_common(tune, self.config, self.base, self.actions)
        self.assertIn(selected, range(len(self.actions)))
        self.assertEqual(len(rows[0]), 2)

    def test_candidate_does_not_change_repaired_prehistory(self):
        tape = R.TapeRef(self.config["development_split"]["namespace"], 0)
        common = self.actions[0]
        _, first = V11.simulate_with_common(tape, self.actions[0], self.config, self.base, common)
        _, last = V11.simulate_with_common(tape, self.actions[-1], self.config, self.base, common)
        self.assertEqual(first, last)


if __name__ == "__main__":
    unittest.main()
