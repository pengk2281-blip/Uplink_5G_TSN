import unittest

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_causal_runtime_v1 as R
from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


class JfR20VqSuAggregateCausalRuntimeV1Tests(unittest.TestCase):
    def test_preflight_enforces_one_period_lead(self):
        result = R.preflight_summary()
        self.assertEqual(
            result["status"],
            "PASS_SU_AGGREGATE_CAUSAL_ONE_PERIOD_LEAD_RUNTIME__ALLOW_FAIR_OPTIMIZER_PROTOCOL",
        )
        self.assertEqual(result["applied_g_calendar"], [1, 2, 3])
        self.assertEqual(result["decided_g_calendar"], [2, 3, 1])
        self.assertTrue(all(result["controls"].values()))

    def test_initial_aggregate_action_precedes_first_decision(self):
        initial = A.SuAggregateAction(1, 1, (1, 0, 30))
        chosen = A.SuAggregateAction(1, 2, (0, 31, 0))
        spec = K.MessageSpec("p", "A0", "periodic", 0, 30720, 20, 1)
        result, observations, applied, decided = R.run_causal_episode(
            (spec,),
            1,
            K.ExplicitOutcomes({}, {}, {("p", 0, 0): True}),
            initial,
            lambda observation: chosen,
            response_delay_ticks=2208,
        )
        self.assertEqual(applied, (initial,))
        self.assertEqual(decided, (chosen,))
        self.assertEqual(observations[0]["selected_action_effective_period"], 1)
        self.assertEqual(result.timely_by_class()["A0"], (1, 1))

    def test_response_delay_is_session_coordinate_not_action_field(self):
        self.assertNotIn(
            "response_delay_ticks", A.SuAggregateAction.__dataclass_fields__
        )
        result = R.preflight_summary()
        self.assertTrue(result["controls"]["response_delay_is_fixed_outside_actions"])

    def test_runtime_contract_has_zero_execution_bounds(self):
        contract = R.load_contract()
        self.assertTrue(all(value == 0 for value in contract["execution_bounds"].values()))


if __name__ == "__main__":
    unittest.main()
