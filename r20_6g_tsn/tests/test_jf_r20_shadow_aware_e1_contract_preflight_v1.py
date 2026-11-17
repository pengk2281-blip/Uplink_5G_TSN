import unittest

from r20_6g_tsn.research.jf_r20_shadow_aware_e1_contract_preflight_v1 import run


class ShadowAwareContractPreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run()

    def test_preflight_passes_without_business_access(self):
        self.assertTrue(self.result["passed"])
        self.assertEqual(self.result["scope"]["business_replays"], 0)
        self.assertEqual(self.result["scope"]["business_tape_accesses"], 0)
        self.assertEqual(self.result["scope"]["training_updates"], 0)

    def test_every_periodic_class_is_service_informative(self):
        rows = self.result["primary_periodic_coverage"]
        self.assertEqual({row["class_id"] for row in rows}, {"A0", "A1", "B0", "B1"})
        self.assertTrue(all(row["service_informative"] for row in rows))

    def test_primary_deployment_is_explicit_not_seed_selected(self):
        self.assertTrue(self.result["checks"]["primary_is_not_seed_selected"])
        self.assertTrue(self.result["checks"]["same_worst_case_geometric_distance"])

    def test_coverage_stress_is_not_primary_evidence(self):
        self.assertIn("not pooled", self.result["corner_plus_2sigma_stress"]["interpretation"])
        self.assertTrue(self.result["checks"]["coverage_stress_tapes_are_disjoint"])


if __name__ == "__main__":
    unittest.main()

