import unittest

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_causal_reclaim_v1 as R
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


class JfR20VqSuCausalReclaimV1Tests(unittest.TestCase):
    def test_reclaim_witness(self):
        result = R.preflight_summary()
        self.assertEqual(
            result["status"],
            "PASS_SU_COMMON_CAUSAL_RECLAIM_PREFLIGHT__ALLOW_TARGET_BLIND_OPTIMIZER_COST_PREFLIGHT",
        )
        self.assertTrue(all(result["controls"].values()))

    def test_unknown_reclaim_mode_is_rejected(self):
        action = A.SuAggregateAction(1, 1, (31, 0, 0))
        with self.assertRaises(ValueError):
            A.simulate_episode(
                (),
                (action,),
                K.ExplicitOutcomes({}, {}, {}),
                response_delay_ticks=2208,
                reclaim_mode="clairvoyant_reclaim",
            )

    def test_default_remains_no_reclaim(self):
        action = A.SuAggregateAction(1, 1, (31, 0, 0))
        event = K.MessageSpec("e", "emergency_stop", "event", 0, 30720, 20, 2)
        outcomes = K.ExplicitOutcomes(
            access_units={("e", 0): 0},
            detections={("e", 0): True},
            data_success={("e", 0, 0): True},
        )
        default = A.simulate_episode(
            (event,), (action,), outcomes, response_delay_ticks=2208
        )
        explicit = A.simulate_episode(
            (event,),
            (action,),
            outcomes,
            response_delay_ticks=2208,
            reclaim_mode="no_cross_category_reclaim",
        )
        self.assertEqual(default.data_log, explicit.data_log)


if __name__ == "__main__":
    unittest.main()
