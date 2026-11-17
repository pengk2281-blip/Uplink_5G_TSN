import unittest

from r20_6g_tsn.research import jf_r20_shadow_vq_pareto_preflight_v1 as P


class ShadowVqParetoPreflightTests(unittest.TestCase):
    def test_technical_integration_passes_without_business_access(self):
        result = P.execute()
        self.assertEqual(result["business_endpoint_accesses"], 0)
        self.assertEqual(result["training_updates"], 0)
        self.assertGreater(result["vq_selector_calls"], 0)
        self.assertTrue(result["nonzero_estimated_debt"])
        self.assertFalse(result["v6_reinterpreted"])


if __name__ == "__main__":
    unittest.main()
