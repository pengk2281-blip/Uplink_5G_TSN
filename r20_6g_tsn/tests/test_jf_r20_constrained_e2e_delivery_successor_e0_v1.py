import unittest

from r20_6g_tsn.research import jf_r20_constrained_e2e_delivery_successor_e0_v1 as E0


class ConstrainedE2eDeliverySuccessorE0Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = E0.audit()

    def test_released_beta_recount(self):
        row = self.result["released_evidence_recount"]["beta_probe"]
        self.assertEqual(row["candidate"]["timely"], 13345)
        self.assertEqual(row["baseline"]["timely"], 16255)
        self.assertEqual(row["candidate"]["generated"], 46000)
        self.assertEqual(row["candidate_minus_baseline_timely"], -2910)

    def test_released_poisson_recount(self):
        row = self.result["released_evidence_recount"]["poisson_control"]
        self.assertEqual(row["candidate"]["timely"], 8136)
        self.assertEqual(row["baseline"]["timely"], 9888)
        self.assertEqual(row["candidate"]["generated"], 22763)
        self.assertEqual(row["candidate_minus_baseline_timely"], -1752)

    def test_recount_preserves_parent_failure_and_permissions(self):
        self.assertFalse(self.result["does_joint_flow_recount_reverse_current_result"])
        self.assertIn("STOP_STAGE1", self.result["parent_decision_preserved"])
        limits = self.result["scientific_limits"]
        self.assertEqual(limits["new_business_replays"], 0)
        self.assertEqual(limits["controller_evaluations"], 0)
        self.assertEqual(limits["training_updates"], 0)
        self.assertFalse(limits["rl_value_established"])

    def test_all_paired_exogenous_ledgers_match(self):
        self.assertTrue(all(
            row["paired_exogenous_equal"]
            for row in self.result["released_evidence_recount"].values()
        ))


if __name__ == "__main__":
    unittest.main()
