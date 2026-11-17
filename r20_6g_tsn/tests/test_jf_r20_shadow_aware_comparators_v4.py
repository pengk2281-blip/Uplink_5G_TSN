import unittest

from r20_6g_tsn.research import jf_r20_shadow_cost_root_cause_diagnostic_v1 as D
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import profile_adapter
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v2 import select_shadow_h2 as select_v2
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v4 import select_shadow_h2 as select_v4


class ShadowAwareComparatorV4Tests(unittest.TestCase):
    def test_cached_successor_is_exact(self):
        protocol = D.load(D.DEFAULT_PROTOCOL)
        adapter = profile_adapter()
        probabilities = (("p12s2m8", 0.72), ("p6s4m7", 0.81), ("p4s6m7", 0.76))
        for history_count, candidate_count in ((0, 8), (256, 24), (1024, 48)):
            with self.subTest(history_count=history_count, candidate_count=candidate_count):
                shadow, observation_tick = D._make_shadow(history_count, adapter)
                candidates = D._candidates(
                    candidate_count, probabilities, observation_tick // 30720
                )
                common = D._common(
                    protocol, adapter, "JF_R20_SHADOW_V4_EQUIVALENCE_TECH",
                    observation_tick, candidates, probabilities,
                )
                self.assertEqual(
                    select_v2(shadow, candidates, **common),
                    select_v4(shadow, candidates, **common),
                )


if __name__ == "__main__":
    unittest.main()
