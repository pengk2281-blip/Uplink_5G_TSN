import unittest

from r20_6g_tsn.research import jf_r20_shadow_aware_v2_source_shape_cost_gate_v1 as C


class ShadowAwareV2SourceShapeCostGateTests(unittest.TestCase):
    def test_projection_matches_frozen_matrix_structure(self):
        config = C.load(C.DEFAULT_CONFIG)
        seconds = {}
        for family in ("beta10000", "poisson10"):
            for label in config["measured_cases"][family]:
                seconds[f"{family}:{label}"] = 1.0
        projection = C.project_matrix(seconds, config)
        self.assertEqual(projection["development_seconds"], 12.0)
        self.assertEqual(projection["beta_pairs_seconds"], 8.0)
        self.assertEqual(projection["poisson_pairs_seconds"], 4.0)
        self.assertEqual(projection["raw_24_replay_seconds"], 24.0)
        self.assertEqual(projection["projected_seconds_with_safety"], 48.0)

    def test_config_uses_only_technical_namespace(self):
        config = C.load(C.DEFAULT_CONFIG)
        self.assertIn("TECH", config["technical_namespace"])
        self.assertTrue(all(value == 0 for value in config["execution_limits"].values()))


if __name__ == "__main__":
    unittest.main()
