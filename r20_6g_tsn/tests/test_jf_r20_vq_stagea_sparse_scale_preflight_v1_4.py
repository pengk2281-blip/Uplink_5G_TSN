import unittest

from r20_6g_tsn.research import jf_r20_vq_stagea_sparse_scale_preflight_v1_4 as P


class JfR20VqStageASparseScalePreflightV14Tests(unittest.TestCase):
    def setUp(self):
        self.result = P.sparse_scale_summary(P.load_contract())

    def test_reachable_state_lower_bound(self):
        witness = self.result["witness"]
        self.assertEqual(witness["formula"], "(K-1)*(K+1)^4")
        self.assertEqual(witness["reachable_unreported_age_vector_lower_bound"], 9_800_000_000)

    def test_registered_caps_are_exceeded_without_materialization(self):
        states = self.result["witness"]["reachable_unreported_age_vector_lower_bound"]
        caps = self.result["registered_caps"]
        storage = self.result["minimum_storage_lower_bound"]
        self.assertGreater(states, caps["maximum_materialized_states"])
        self.assertGreater(storage["bytes"], caps["maximum_estimated_memory_bytes"])

    def test_stops_exact_route_without_business_execution(self):
        self.assertEqual(
            self.result["status"],
            "E1A_INCOMPLETE_BUDGET__SPARSE_STATE_LOWER_BOUND_EXCEEDS_CAP",
        )
        self.assertFalse(self.result["decision"]["materialize_sparse_kernel"])
        self.assertFalse(self.result["decision"]["formal_stage_a_executed"])
        self.assertFalse(self.result["decision"]["exact_finite_state_route_continues"])
        self.assertEqual(self.result["business_objectives_evaluated"], 0)
        self.assertEqual(self.result["controllers_evaluated"], 0)


if __name__ == "__main__":
    unittest.main()
