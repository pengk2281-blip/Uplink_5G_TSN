import unittest

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K
from r20_6g_tsn.research import jf_r20_vq_su_static_pareto_protocol_v1 as P


class JfR20VqSuStaticParetoProtocolV1Tests(unittest.TestCase):
    def test_calendar_requires_four_phases_and_one_period_lead(self):
        action = A.SuAggregateAction(1, 1, (1, 0, 30))
        with self.assertRaises(ValueError):
            P.StaticCalendar((action,))
        calendar = P.StaticCalendar((action,) * 4)
        self.assertEqual(calendar.applied(0), action)
        self.assertEqual(calendar.decision(0), calendar.applied(1))

    def test_calendar_actions_share_service_validation(self):
        service = K.load_contract()
        valid = A.SuAggregateAction(1, 1, (1, 0, 30))
        P.validate_calendar(P.StaticCalendar((valid,) * 4), 2208, service)
        invalid = A.SuAggregateAction(1, 1, (1, 0, 29))
        with self.assertRaises(ValueError):
            P.validate_calendar(P.StaticCalendar((invalid,) * 4), 2208, service)

    def test_frontier_uses_event_and_every_periodic_component(self):
        event = P.StaticMetricVector(0.9, (0.7, 0.7, 0.7, 0.7))
        balanced = P.StaticMetricVector(0.8, (0.8, 0.8, 0.8, 0.8))
        dominated = P.StaticMetricVector(0.7, (0.7, 0.7, 0.7, 0.7))
        frontier = P.nondominated(
            (("event", event), ("balanced", balanced), ("dominated", dominated))
        )
        self.assertEqual([label for label, _ in frontier], ["event", "balanced"])

    def test_pointwise_rho_uses_registered_relative_tolerance(self):
        self.assertEqual(
            P.rho_from_static((1.0, 0.8, 0.001, 0.0)),
            (0.999, 0.799, 0.0, 0.0),
        )

    def test_preflight_keeps_business_execution_closed(self):
        result = P.preflight_summary()
        self.assertEqual(
            result["status"],
            "PASS_SU_STATIC_PARETO_STRUCTURE__NAIVE_REPLAY_STOPPED_REQUIRE_SUCCESSOR_EVALUATOR",
        )
        self.assertTrue(all(result["controls"].values()))
        self.assertEqual(result["business_objectives_evaluated"], 0)


if __name__ == "__main__":
    unittest.main()
