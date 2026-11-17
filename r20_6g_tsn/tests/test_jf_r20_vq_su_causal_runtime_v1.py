import unittest

from r20_6g_tsn.research import jf_r20_vq_su_causal_runtime_v1 as R
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


class JfR20VqSuCausalRuntimeV1Tests(unittest.TestCase):
    def test_preflight_enforces_one_period_lead(self):
        result = R.preflight_summary()
        self.assertEqual(
            result["status"],
            "PASS_SU_CAUSAL_ONE_PERIOD_LEAD_RUNTIME__ALLOW_TARGET_BLIND_ACTION_EFFECT_CLOSURE",
        )
        self.assertEqual(result["applied_g_calendar"], [1, 2, 3])
        self.assertEqual(result["decided_g_calendar"], [2, 3, 1])
        self.assertTrue(all(result["controls"].values()))

    def test_initial_action_is_applied_before_first_decision(self):
        initial = K.SuSlowAction(1, 1, 1, R._quotas(periodic_s=1))
        chosen = K.SuSlowAction(1, 2, 1, R._quotas(event_s=1, event_u=1))
        spec = K.MessageSpec("p", "A0", "periodic", 0, 30720, 20, 1)
        result, observations, applied, decided = R.run_causal_episode(
            (spec,),
            1,
            K.ExplicitOutcomes({}, {}, {("p", 0, 0): True}),
            initial,
            lambda observation: chosen,
        )
        self.assertEqual(applied, (initial,))
        self.assertEqual(decided, (chosen,))
        self.assertEqual(observations[0]["selected_action_effective_period"], 1)
        self.assertEqual(result.timely_by_class()["A0"], (1, 1))

    def test_runtime_contract_forbids_standalone_error_pass_threshold(self):
        contract = R.load_contract()
        decision = contract["error_coordinate_decision"]
        self.assertIn("no absolute event SLA", decision["standalone_feasibility_pass_forbidden"])
        self.assertIn("protected static-versus-adaptive", decision["p_det_and_p_data"])


if __name__ == "__main__":
    unittest.main()
