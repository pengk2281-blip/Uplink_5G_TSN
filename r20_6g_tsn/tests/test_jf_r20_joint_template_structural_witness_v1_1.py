import unittest

from r20_6g_tsn.research import jf_r20_joint_template_structural_witness_v1_1 as W
from r20_6g_tsn.research import jf_r20_joint_template_structural_witness_v1 as V1


class CausalJointTemplateStructuralWitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = W.load(W.DEFAULT_CONFIG)
        cls.base, _ = W.contracts(cls.config)
        cls.repair = cls.config["causal_timing"]

    def test_reported_backlog_exists_before_decision_and_survives_to_effective_epoch(self):
        root = self.base["public_roots"][1]
        rows = [row for row in W.specs(root, self.base, self.repair) if row.class_id == "E_reported"]
        self.assertTrue(rows)
        self.assertTrue(all(row.generation_tick <= self.repair["reported_backlog_ready_tick"]
                            <= self.repair["decision_tick"] < self.repair["action_effective_tick"]
                            < row.deadline_tick for row in rows))

    def test_action_and_common_continuation_preserve_ledger(self):
        actions = V1.joint_actions(self.base)
        continuation = (tuple(self.repair["common_continuation"]["q_cb"]),
                        tuple(self.repair["common_continuation"]["q_data"]))
        self.assertEqual(5398, len(actions))
        self.assertTrue(V1.legal(continuation, self.base))

    def test_causal_reduced_simulation_is_deterministic(self):
        action = V1.joint_actions(self.base)[0]
        root = self.base["public_roots"][1]
        one = V1.business(W.simulate(root, action, self.base, self.repair))
        two = V1.business(W.simulate(root, action, self.base, self.repair))
        self.assertEqual(one, two)


if __name__ == "__main__":
    unittest.main()
