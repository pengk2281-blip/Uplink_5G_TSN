import unittest
from copy import deepcopy

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K


class JfR20VqSuAggregateResourceActionV1Tests(unittest.TestCase):
    def setUp(self):
        self.service = K.load_contract()

    def test_action_is_aggregate_resource_configuration(self):
        self.assertEqual(
            tuple(A.SuAggregateAction.__dataclass_fields__),
            ("n_rb", "g", "budgets"),
        )

    def test_full_allocation_counts_match_materialized_menu(self):
        self.assertEqual(
            A.aggregate_action_count(self.service),
            len(A.enumerate_actions(self.service)),
        )
        conservative = deepcopy(self.service)
        conservative["resource_ledger"]["implemented_s_residual_branch"] = (
            "conservative_cb_exclusive"
        )
        self.assertEqual(
            A.aggregate_action_count(conservative),
            len(A.enumerate_actions(conservative)),
        )

    def test_budget_must_fully_allocate_geometric_lanes(self):
        with self.assertRaises(ValueError):
            A.validate_action(A.SuAggregateAction(1, 1, (1, 1, 1)), 1, self.service)
        valid = A.SuAggregateAction(1, 1, (1, 30, 0))
        A.validate_action(valid, 1, self.service)

    def test_fast_edf_respects_report_causality(self):
        action = A.SuAggregateAction(1, 1, (1, 30, 0))
        specs = (
            K.MessageSpec("p", "A0", "periodic", 0, 30720, 20, 1),
            K.MessageSpec("e", "emergency_stop", "event", 0, 30720, 20, 2),
        )
        outcomes = K.ExplicitOutcomes(
            access_units={("e", 0): 0},
            detections={("e", 0): True},
            data_success={("p", 0, 0): True, ("e", 0, 0): True},
        )
        result = A.simulate_episode(
            specs,
            (action,),
            outcomes,
            response_delay_ticks=2208,
            service_contract=self.service,
        )
        self.assertEqual([row["message_id"] for row in result.data_log], ["p", "e"])
        self.assertEqual([row["window"] for row in result.data_log], [0, 2])
        self.assertEqual(
            result.timely_by_class(),
            {"A0": (1, 1), "emergency_stop": (1, 1)},
        )

    def test_preflight(self):
        result = A.preflight_summary()
        self.assertEqual(
            result["status"],
            "PASS_SU_HIERARCHICAL_AGGREGATE_ACTION_PREFLIGHT__REQUIRE_CAUSAL_RUNTIME_AND_OPTIMIZER_PROTOCOL",
        )
        self.assertTrue(all(result["controls"].values()))
        self.assertEqual(result["business_objectives_evaluated"], 0)


if __name__ == "__main__":
    unittest.main()
