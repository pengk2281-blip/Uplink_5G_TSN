import unittest

from r20_6g_tsn.research import jf_r20_shadow_cost_root_cause_diagnostic_v1 as D
from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v1 import CausalCqfService
from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v2 import EventBucketCqfService
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import profile_adapter
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v2 import select_shadow_h2 as select_v2
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v3 import select_shadow_h2 as select_v3


class ShadowAwareComparatorV3Tests(unittest.TestCase):
    def setUp(self):
        self.protocol = D.load(D.DEFAULT_PROTOCOL)
        self.adapter = profile_adapter()
        self.probabilities = (("p12s2m8", 0.72), ("p6s4m7", 0.81), ("p4s6m7", 0.76))

    def test_event_bucket_service_matches_reference(self):
        shadow, observation_tick = D._make_shadow(512, self.adapter)
        snapshot = shadow._rebuild(observation_tick).snapshot()
        reference = CausalCqfService(self.adapter, 0, snapshot)
        successor = EventBucketCqfService(self.adapter, 0, snapshot)
        reference.drain()
        successor.drain()
        record_key = lambda row: (
            row.message_id, row.hop_index, row.service_boundary_tick, row.completion_tick
        )
        self.assertEqual(
            tuple(record_key(row) for row in reference.records),
            tuple(record_key(row) for row in successor.records),
        )
        self.assertEqual(reference.deliveries, successor.deliveries)
        self.assertEqual(reference.dropped, successor.dropped)
        self.assertEqual(reference.snapshot(), successor.snapshot())

    def test_v3_decision_is_exact_v2_successor(self):
        for history_count in (0, 256, 1024):
            with self.subTest(history_count=history_count):
                shadow, observation_tick = D._make_shadow(history_count, self.adapter)
                candidates = D._candidates(24, self.probabilities, observation_tick // 30720)
                common = D._common(
                    self.protocol,
                    self.adapter,
                    "JF_R20_SHADOW_V3_EQUIVALENCE_TECH",
                    observation_tick,
                    candidates,
                    self.probabilities,
                )
                self.assertEqual(
                    select_v2(shadow, candidates, **common),
                    select_v3(shadow, candidates, **common),
                )


if __name__ == "__main__":
    unittest.main()
