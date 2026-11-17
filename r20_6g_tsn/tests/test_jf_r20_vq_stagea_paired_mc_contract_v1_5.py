import unittest

from r20_6g_tsn.research import jf_r20_vq_stagea_paired_mc_contract_v1_5 as C


class JfR20VqStageAPairedMcContractV15Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = C.load_contract()

    def test_contract_validation(self):
        checks = C.validate_contract(self.contract)
        self.assertEqual(len(checks), 8)
        self.assertIn("static_causal_and_noncausal_roles_not_conflated", checks)
        self.assertIn("clustered_inference_and_repeated_look_control_close", checks)

    def test_mc_does_not_change_scientific_model(self):
        model = self.contract["unchanged_model"]
        self.assertEqual(model["radio_profile"], "30 kHz primary profile")
        self.assertIn("no simulation truncation", model["arrivals"])
        self.assertIn("strict CQF boundary", model["service"])

    def test_static_is_not_silently_called_globally_optimal(self):
        static = self.contract["policy_roles"]["development_optimized_static"]
        self.assertIn("strongest-found static", static["claim_limit"])
        self.assertIn(
            "not globally optimized unless certified",
            self.contract["optimizer_closure"]["static_requirement"],
        )

    def test_noncausal_bound_is_not_a_controller(self):
        demand_oracle = self.contract["policy_roles"]["registered_current_demand_oracle"]
        self.assertIn("v1.3 extra information", demand_oracle["information"])
        self.assertIn("must not be called causal deployment performance", demand_oracle["role"])
        upper = self.contract["policy_roles"]["noncausal_information_upper_bound"]
        self.assertIn("never a deployable controller", upper["role"])
        self.assertIn("success alone does not admit RL", upper["claim_limit"])

    def test_cluster_and_repeated_look_inference(self):
        inference = self.contract["inference"]
        self.assertIn("correlated cluster", inference["unit"])
        self.assertEqual(inference["planned_looks"], [256, 512, 1024, 2048, 4096])
        self.assertIn("Bonferroni", inference["interval"])

    def test_only_preflight_is_authorized(self):
        execution = self.contract["execution"]
        self.assertTrue(execution["common_random_kernel_preflight_authorized"])
        self.assertFalse(execution["formal_business_evaluation_authorized"])
        self.assertTrue(execution["stage_b_closed"])
        self.assertTrue(execution["rl_closed"])


if __name__ == "__main__":
    unittest.main()
