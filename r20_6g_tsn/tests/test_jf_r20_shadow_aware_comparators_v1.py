import inspect
import json
import unittest

from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import (
    PublicCandidate,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import (
    action_vectors,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import (
    profile_adapter,
)
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v1 import (
    _branch_second_values,
    _stratified_public_draw,
    sampled_two_action_value,
    select_shadow_ce,
    select_shadow_h2,
)
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow


def _protocol():
    with open(
        "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json",
        encoding="utf-8",
    ) as handle:
        return json.load(handle)


def _candidate(candidate_id, generation_epoch, deadline_tick, probabilities, pool="reported_event"):
    return PublicCandidate(
        candidate_id,
        pool,
        generation_epoch,
        deadline_tick,
        1,
        0,
        probabilities,
    )


class ShadowAwareComparatorTests(unittest.TestCase):
    def setUp(self):
        self.protocol = _protocol()
        self.adapter = profile_adapter()
        self.shadow = VirtualGatewayShadow(self.adapter, 0, payload_bytes=20)
        self.probabilities = (
            ("p12s2m8", 0.8657874246092822),
            ("p6s4m7", 0.8859436402344425),
            ("p4s6m7", 0.883276),
        )

    def test_ce_recovers_known_shadow_timing_preference(self):
        candidates = tuple(
            _candidate(f"e{index}", 0, 30720, self.probabilities)
            for index in range(4)
        )
        decision = select_shadow_ce(
            self.shadow,
            candidates,
            observation_tick=0,
            application_epoch=0,
            protocol=self.protocol,
            sample_count=1024,
            namespace="SHADOW_COMPARATOR_TEST_V1",
            tape_index=1,
            decision_epoch=0,
        )
        self.assertEqual(decision.action_index, 0)
        self.assertGreater(
            decision.action_scores[0].mean_total_timely,
            decision.action_scores[1].mean_total_timely,
        )

    def test_two_action_value_counts_each_delivery_once(self):
        certain = tuple((profile_id, 1.0) for profile_id, _ in self.probabilities)
        first = (_candidate("first", 0, 10 * 30720, certain),)
        second = (_candidate("second", 1, 10 * 30720, certain),)
        action = action_vectors(self.protocol)[0]
        value = sampled_two_action_value(
            self.shadow,
            first,
            action,
            second,
            action,
            observation_tick=0,
            first_application_epoch=1,
            second_application_epoch=2,
            first_quantile=0.25,
            second_sample_count=3,
            protocol=self.protocol,
            adapter=self.adapter,
            payload_bytes=20,
            namespace="SHADOW_COMPARATOR_TEST_V1",
            tape_index=2,
            decision_epoch=0,
        )
        self.assertEqual(value, 2.0)

    def test_h2_enumerates_full_nine_by_nine_for_each_quantile(self):
        certain = tuple((profile_id, 1.0) for profile_id, _ in self.probabilities)
        candidates = (_candidate("first", 0, 10 * 30720, certain),)
        decision = select_shadow_h2(
            self.shadow,
            candidates,
            observation_tick=0,
            decision_epoch=0,
            protocol=self.protocol,
            adapter=self.adapter,
            quantiles=(0.25, 0.75),
            second_sample_count=2,
            future_periodic=(),
            event_report_mean=0.0,
            future_event_probabilities=certain,
            payload_bytes=20,
            namespace="SHADOW_COMPARATOR_TEST_V1",
            tape_index=3,
        )
        self.assertIn(decision.action_index, range(9))
        self.assertEqual(decision.sequence_evaluations, 9 * 9 * 2)
        self.assertEqual(decision.cqf_sample_paths, 9 * 9 * 2 * 2)

    def test_executor_path_preserves_serial_result(self):
        class ImmediateExecutor:
            @staticmethod
            def map(function, rows):
                return map(function, rows)

        certain = tuple((profile_id, 1.0) for profile_id, _ in self.probabilities)
        candidates = (_candidate("first", 0, 10 * 30720, certain),)
        common = dict(
            observation_tick=0,
            decision_epoch=0,
            protocol=self.protocol,
            adapter=self.adapter,
            quantiles=(0.25, 0.75),
            second_sample_count=2,
            future_periodic=(),
            event_report_mean=0.0,
            future_event_probabilities=certain,
            payload_bytes=20,
            namespace="SHADOW_COMPARATOR_EXECUTOR_TEST_V1",
            tape_index=5,
        )
        serial = select_shadow_h2(self.shadow, candidates, **common)
        parallel_interface = select_shadow_h2(
            self.shadow, candidates, executor=ImmediateExecutor(), **common
        )
        self.assertEqual(serial, parallel_interface)

    def test_shared_prefix_optimization_matches_independent_two_action_paths(self):
        candidates = tuple(
            _candidate(f"first-{index}", 0, 10 * 30720, self.probabilities)
            for index in range(4)
        )
        second = tuple(
            _candidate(f"second-{index}", 1, 10 * 30720, self.probabilities)
            for index in range(3)
        )
        actions = action_vectors(self.protocol)
        common = dict(
            observation_tick=0,
            first_application_epoch=1,
            second_application_epoch=2,
            first_quantile=0.25,
            second_sample_count=4,
            protocol=self.protocol,
            adapter=self.adapter,
            payload_bytes=20,
            namespace="SHADOW_COMPARATOR_EQUIVALENCE_V1",
            tape_index=9,
            decision_epoch=0,
        )
        optimized = _branch_second_values(
            self.shadow,
            candidates,
            actions[2],
            second,
            actions,
            **common,
        )
        reference = tuple(
            sampled_two_action_value(
                self.shadow,
                candidates,
                actions[2],
                second,
                action,
                **common,
            )
            for action in actions
        )
        self.assertEqual(optimized, reference)

    def test_h2_rejects_empty_quantiles(self):
        with self.assertRaisesRegex(ValueError, "quantiles"):
            select_shadow_h2(
                self.shadow,
                (),
                observation_tick=0,
                decision_epoch=0,
                protocol=self.protocol,
                adapter=self.adapter,
                quantiles=(),
                second_sample_count=1,
                future_periodic=(),
                event_report_mean=0.0,
                future_event_probabilities=self.probabilities,
                payload_bytes=20,
                namespace="SHADOW_COMPARATOR_TEST_V1",
                tape_index=4,
            )

    def test_public_interface_does_not_accept_actual_cqf_state(self):
        names = set(inspect.signature(select_shadow_h2).parameters)
        self.assertNotIn("actual_queue", names)
        self.assertNotIn("queue_snapshot", names)
        self.assertNotIn("actual_delivery", names)

    def test_stratified_draws_cover_one_equal_width_grid(self):
        candidate = _candidate("grid", 0, 30720, self.probabilities)
        draws = sorted(
            _stratified_public_draw(
                "SHADOW_STRATIFIED_TEST_V1", 0, 0, 0.25, candidate, sample, 4
            )
            for sample in range(4)
        )
        gaps = sorted(
            (draws[(index + 1) % 4] - draws[index]) % 1.0
            for index in range(4)
        )
        for gap in gaps:
            self.assertAlmostEqual(gap, 0.25)


if __name__ == "__main__":
    unittest.main()
