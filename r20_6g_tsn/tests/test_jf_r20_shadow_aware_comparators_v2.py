import json
import time
import unittest

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import (
    PublicCandidate,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import (
    profile_adapter,
)
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v1 import (
    select_shadow_h2 as select_v1,
)
from r20_6g_tsn.research.jf_r20_shadow_aware_comparators_v2 import (
    select_shadow_h2 as select_v2,
)
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow


class CountingShadow(VirtualGatewayShadow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rebuild_calls = 0

    def _rebuild(self, observation_tick):
        self.rebuild_calls += 1
        return super()._rebuild(observation_tick)


class ImmediateExecutor:
    def map(self, function, rows):
        return tuple(function(row) for row in rows)


class ShadowAwareComparatorV2Tests(unittest.TestCase):
    def setUp(self):
        with open(
            "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json",
            encoding="utf-8",
        ) as handle:
            self.protocol = json.load(handle)
        self.adapter = profile_adapter()
        self.probabilities = (
            ("p12s2m8", 0.72),
            ("p6s4m7", 0.81),
            ("p4s6m7", 0.76),
        )
        self.candidates = tuple(
            PublicCandidate(
                f"candidate-{index}",
                "reported_event" if index % 2 else "periodic",
                3,
                12 * 30720,
                1 + index % 3,
                index % 2,
                self.probabilities,
            )
            for index in range(12)
        )

    def shadow(self, cls=VirtualGatewayShadow):
        shadow = cls(self.adapter, 0, payload_bytes=20)
        for index in range(24):
            spec = BASE.MessageSpec(
                f"history-{index}", "E2", "event", 0, 20 * 30720, 20, 1 + index % 3
            )
            decode = 1000 + index * 800
            shadow.observe_confirmed_success(spec, decode_tick=decode, known_tick=decode)
        return shadow

    def common(self):
        return dict(
            observation_tick=4 * 30720,
            decision_epoch=4,
            protocol=self.protocol,
            adapter=self.adapter,
            quantiles=(0.25, 0.75),
            second_sample_count=4,
            future_periodic=(),
            event_report_mean=6.0,
            future_event_probabilities=self.probabilities,
            payload_bytes=20,
            namespace="JF_R20_SHADOW_V2_EQUIVALENCE_TECH",
            tape_index=31,
            executor=ImmediateExecutor(),
        )

    def test_snapshot_successor_is_exactly_equal_to_v1(self):
        legacy = select_v1(self.shadow(), self.candidates, **self.common())
        successor = select_v2(self.shadow(), self.candidates, **self.common())
        self.assertEqual(legacy, successor)

    def test_snapshot_successor_rebuilds_shared_prefix_once(self):
        shadow = self.shadow(CountingShadow)
        select_v2(shadow, self.candidates, **self.common())
        self.assertEqual(shadow.rebuild_calls, 1)

    def test_expired_deadline_fails_before_planning(self):
        with self.assertRaises(TimeoutError):
            select_v2(
                self.shadow(),
                self.candidates,
                deadline_monotonic=time.perf_counter() - 1.0,
                **self.common(),
            )


if __name__ == "__main__":
    unittest.main()
