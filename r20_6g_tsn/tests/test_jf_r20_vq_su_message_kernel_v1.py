import unittest
from copy import deepcopy

from r20_6g_tsn.research import jf_r20_vq_su_message_kernel_v1 as K
from r20_6g_tsn.research import jf_r20_vq_su_endpoint_timing_diagnostic_v1 as D


class JfR20VqSuMessageKernelV1Tests(unittest.TestCase):
    def setUp(self):
        self.contract = K.load_contract()

    def test_registered_windows_are_nonoverlapping(self):
        windows = K.period_windows(self.contract, 0)
        self.assertEqual(len(windows), 8)
        self.assertEqual(windows[0], (13168, 15360))
        self.assertEqual(windows[-1], (28528, 30720))
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(windows, windows[1:])))

    def test_minimal_cb_keeps_exactly_31_geometric_lanes(self):
        quotas = [(3, 0, 0)] + [(4, 0, 0)] * 7
        action = K.SuSlowAction(1, 1, 1, tuple(quotas))
        K.validate_action(action, self.contract)
        self.assertEqual(K.lane_caps(action, self.contract), (3, 4, 4, 4, 4, 4, 4, 4))
        self.assertEqual(K.scalar_cost(action, self.contract), 746)

    def test_s_residual_cannot_exceed_frequency_geometry(self):
        quotas = [(4, 0, 0)] + [(0, 0, 0)] * 7
        with self.assertRaises(ValueError):
            K.validate_action(K.SuSlowAction(1, 1, 1, tuple(quotas)), self.contract)

    def test_response_classes_start_with_exact_first_eligible_boundary(self):
        classes = K.response_equivalence_classes(self.contract)
        self.assertEqual(
            classes[0],
            {
                "minimum_delay_ticks": 1,
                "maximum_delay_ticks": 2208,
                "first_eligible_window_start_tick": 17568,
            },
        )
        self.assertEqual(classes[-1]["maximum_delay_ticks"], 153600)
        self.assertIsNotNone(classes[-1]["first_eligible_window_start_tick"])

    def test_endpoint_threshold_and_current_event_causality(self):
        quotas = [(0, 0, 0)] + [(0, 1, 0)] * 7
        spec = K.MessageSpec("e", "emergency_stop", "event", 0, 30720, 20, 2)
        outcomes = K.ExplicitOutcomes(
            access_units={("e", 0): 0},
            detections={("e", 0): True},
            data_success={("e", 0, 0): True},
        )
        result = K.simulate_episode(
            (spec,), (K.SuSlowAction(1, 1, 2208, tuple(quotas)),), outcomes
        )
        self.assertEqual(result.data_log[0]["window"], 2)
        self.assertEqual(result.messages["e"].delivery_tick, 30720)

        late = K.simulate_episode(
            (spec,),
            (K.SuSlowAction(1, 1, 2209, tuple(quotas)),),
            K.ExplicitOutcomes({}, {}, {}),
        )
        self.assertEqual(late.access_log, ())
        self.assertIsNone(late.messages["e"].delivery_tick)

    def test_all_endpoint_thresholds_match_prior_timing_diagnostic(self):
        timing_contract = D.load_contract()
        conservative = deepcopy(self.contract)
        conservative["resource_ledger"]["implemented_s_residual_branch"] = (
            "conservative_cb_exclusive"
        )
        for deadline_ms in (1, 2, 5):
            deadline_ticks = deadline_ms * 30720
            for hops in range(1, 7):
                self.assertEqual(
                    K.maximum_feasible_response_delay(
                        deadline_ticks, hops, conservative
                    ),
                    D.maximum_feasible_delay(deadline_ticks, hops, timing_contract),
                )

    def test_frequency_coexistence_refines_two_endpoint_cells(self):
        self.assertEqual(
            K.maximum_feasible_response_delay(2 * 30720, 3, self.contract),
            28528,
        )
        self.assertEqual(
            K.maximum_feasible_response_delay(5 * 30720, 3, self.contract),
            120688,
        )

    def test_collision_keeps_full_arrival_denominator(self):
        quotas = [(0, 0, 0)] + [(0, 2, 0)] * 7
        specs = tuple(
            K.MessageSpec(f"e{i}", "level_alarm", "event", 0, 153600, 20, 1)
            for i in range(2)
        )
        outcomes = K.ExplicitOutcomes(
            access_units={("e0", 0): 0, ("e1", 0): 0},
            detections={("e0", 0): True, ("e1", 0): True},
            data_success={},
        )
        result = K.simulate_episode(
            specs, (K.SuSlowAction(1, 1, 1, tuple(quotas)),), outcomes
        )
        self.assertEqual(result.timely_by_class()["level_alarm"], (0, 2))
        self.assertTrue(all(not row["singleton"] for row in result.access_log))

    def test_preflight_is_technical_only(self):
        result = K.preflight_summary(self.contract)
        self.assertEqual(
            result["status"],
            "PASS_SU_SERVICE_ADAPTER_TECHNICAL_PREFLIGHT__ERROR_PHASE_DIAGRAM_NOT_EXECUTED",
        )
        self.assertTrue(all(result["controls"].values()))
        self.assertEqual(result["controllers_evaluated"], 0)
        self.assertEqual(result["training_updates"], 0)


if __name__ == "__main__":
    unittest.main()
