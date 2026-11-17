import unittest

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_contract_v1_5_1 as C
from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as K


class JfR20VqStageAMessageKernelV151Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = K.load_adapter_contract()
        cls.service = K.load_service_contract()

    def test_contract_closes_external_vs_internal_boundary(self):
        checks = C.validate_contract(C.load_contract())
        self.assertEqual(len(checks), 3)
        self.assertIn("external_strict_boundary_and_internal_pipeline_reconciled", checks)

    def test_two_event_complete_distribution_matches_independent_derivation(self):
        self.assertEqual(
            K.reduced_exact_distribution(),
            {0: 0.78125, 1: 0.1875, 2: 0.03125},
        )

    def test_two_period_access_and_data_recovery_matches_independent_derivation(self):
        self.assertEqual(
            K.reduced_two_period_exact_distribution(),
            {0: 0.4375, 1: 0.5625},
        )

    def test_periodic_failure_cannot_retry_before_feedback_and_prepare(self):
        spec = K.MessageSpec("p", "A0", "periodic", 0, 30720, 20, 1)
        action = K.SlowAction(1, 1, 1, 0, 0, 1000, ((1, 0, 0), (0, 0, 1)))
        outcomes = K.ExplicitOutcomes(
            access_units={},
            detections={},
            data_success={("p", 0, 0): False, ("p", 0, 1): True},
        )
        result = K.simulate_episode((spec,), (action,), outcomes)
        self.assertEqual([row["attempt"] for row in result.data_log], [0, 1])
        self.assertEqual([row["window"] for row in result.data_log], [0, 1])
        self.assertEqual(result.messages["p"].delivery_tick, 30720)
        self.assertEqual(result.timely_by_class()["A0"], (1, 1))

    def test_failed_detection_retries_same_message_next_period(self):
        spec = K.MessageSpec("e", "level", "event", 0, 153600, 31, 1)
        action = K.SlowAction(1, 1, 1, 0, 0, 1000, ((0, 1, 0), (0, 0, 0)))
        outcomes = K.ExplicitOutcomes(
            access_units={("e", 0): 0, ("e", 1): 0},
            detections={("e", 0): False, ("e", 1): True},
            data_success={("e", 0, 0): True},
        )
        result = K.simulate_episode((spec,), (action, action), outcomes)
        self.assertEqual(result.messages["e"].access_attempts, 2)
        self.assertEqual([row["detected"] for row in result.access_log], [False, True])
        self.assertIsNotNone(result.messages["e"].delivery_tick)

    def test_event_endpoint_filter_uses_registered_cqf_phase(self):
        spec = K.MessageSpec("e", "level", "event", 0, 18000, 31, 1)
        state = K._new_state(spec, self.adapter)
        action = K.SlowAction(1, 1, 1, 0, 0, 1000, ((0, 1, 0), (0, 0, 0)))
        self.assertFalse(
            K._optimistic_event_access_feasible(
                state, 0, action, self.adapter, phase_tick=0
            )
        )
        self.assertTrue(
            K._optimistic_event_access_feasible(
                state, 0, action, self.adapter, phase_tick=1920
            )
        )

    def test_expired_message_cannot_consume_a_later_radio_window(self):
        expired = K._new_state(
            K.MessageSpec("expired", "A0", "periodic", 0, 1, 20, 1),
            self.adapter,
        )
        viable = K._new_state(
            K.MessageSpec("viable", "A0", "periodic", 0, 100000, 20, 1),
            self.adapter,
        )
        candidates = K._candidate_fragments(
            {"expired": expired, "viable": viable}, 0, 7688
        )
        self.assertEqual([state.spec.message_id for state, _, _ in candidates], ["viable"])

    def test_permanently_failed_parent_cannot_consume_sibling_service(self):
        state = K._new_state(
            K.MessageSpec("broken", "A0", "periodic", 0, 100000, 62, 1),
            self.adapter,
        )
        state.fragments[0].failed = True
        candidates = K._candidate_fragments({"broken": state}, 0, 7688)
        self.assertEqual(candidates, [])

    def _gateway_state(self, message_id, entry, payload=20, hops=1, deadline=100000):
        spec = K.MessageSpec(message_id, "event", "event", 0, deadline, payload, hops)
        state = K._new_state(spec, self.adapter)
        state.gateway_entry_tick = entry
        return state

    def test_external_gateway_boundary_is_strict(self):
        before = self._gateway_state("before", 3839)
        on = self._gateway_state("on", 3840)
        _, deliveries = K.schedule_cqf({"before": before, "on": on}, self.adapter, 0)
        self.assertEqual(deliveries["before"], 7680)
        self.assertEqual(deliveries["on"], 11520)

    def test_internal_pipeline_uses_one_cycle_per_hop(self):
        state = self._gateway_state("m", 3839, hops=2)
        records, deliveries = K.schedule_cqf({"m": state}, self.adapter, 0)
        self.assertEqual(
            [(row.service_boundary_tick, row.completion_tick) for row in records],
            [(3840, 7680), (7680, 11520)],
        )
        self.assertEqual(deliveries["m"], 11520)

    def test_cqf_frame_and_bit_caps_apply_per_link_cycle(self):
        small = {
            f"s{i}": self._gateway_state(f"s{i}", 1000, payload=20)
            for i in range(4)
        }
        records, _ = K.schedule_cqf(small, self.adapter, 0)
        starts = [row.service_boundary_tick for row in records]
        self.assertEqual(starts.count(3840), 3)
        self.assertEqual(starts.count(7680), 1)

        large = {
            f"l{i}": self._gateway_state(f"l{i}", 1000, payload=1000)
            for i in range(2)
        }
        records, _ = K.schedule_cqf(large, self.adapter, 0)
        self.assertEqual([row.service_boundary_tick for row in records], [3840, 7680])

    def test_preflight_does_not_execute_business_comparison(self):
        result = K.preflight_summary()
        self.assertEqual(
            result["status"],
            "PASS_REDUCED_MESSAGE_SERVICE_PREFLIGHT__ALLOW_CAUSAL_RUNTIME_AND_ACTION_MENU_CLOSURE",
        )
        self.assertEqual(result["maximum_probability_error"], 0.0)
        self.assertEqual(result["maximum_two_period_probability_error"], 0.0)
        self.assertTrue(all(result["technical_controls"].values()))
        self.assertFalse(result["formal_business_evaluation_authorized"])
        self.assertEqual(result["controllers_evaluated"], 0)
        self.assertEqual(result["optimizer_constructions"], 0)


if __name__ == "__main__":
    unittest.main()
