import unittest

from r20_6g_tsn.research import jf_r20_shadow_cost_root_cause_diagnostic_v1 as D
from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import profile_adapter
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v2 import IncrementalVirtualGatewayShadow


class IncrementalVirtualGatewayShadowTests(unittest.TestCase):
    @staticmethod
    def assert_reconstruction_equal(reference, successor):
        assert reference.snapshot() == successor.snapshot()
        assert reference.records == successor.records
        assert reference.deliveries == successor.deliveries
        assert reference.dropped == successor.dropped

    def test_monotone_prefixes_are_exact(self):
        adapter = profile_adapter()
        reference = VirtualGatewayShadow(adapter, 0, payload_bytes=20)
        successor = IncrementalVirtualGatewayShadow(adapter, 0, payload_bytes=20)
        for epoch in range(40):
            for ordinal in range(4):
                decode = epoch * 30720 + 1000 + ordinal * 1000
                spec = BASE.MessageSpec(
                    f"m-{epoch}-{ordinal}",
                    "E2",
                    "event",
                    epoch * 30720,
                    (epoch + 5) * 30720,
                    20,
                    1 + ordinal % 3,
                )
                reference.observe_confirmed_success(spec, decode_tick=decode, known_tick=decode)
                successor.observe_confirmed_success(spec, decode_tick=decode, known_tick=decode)
            cutoff = (epoch + 1) * 30720
            self.assert_reconstruction_equal(
                reference._rebuild(cutoff), successor._rebuild(cutoff)
            )
            # Repeated reads at the same tick are exact and do not reset.
            resets = successor.full_reset_count
            self.assert_reconstruction_equal(
                reference._rebuild(cutoff), successor._rebuild(cutoff)
            )
            self.assertEqual(successor.full_reset_count, resets)

    def test_delayed_knowledge_falls_back_exactly(self):
        adapter = profile_adapter()
        reference = VirtualGatewayShadow(adapter, 0, payload_bytes=20)
        successor = IncrementalVirtualGatewayShadow(adapter, 0, payload_bytes=20)
        successor._rebuild(2 * 30720)
        spec = BASE.MessageSpec("late", "E2", "event", 0, 5 * 30720, 20, 2)
        reference.observe_confirmed_success(spec, decode_tick=1000, known_tick=1000)
        successor.observe_confirmed_success(spec, decode_tick=1000, known_tick=1000)
        self.assert_reconstruction_equal(
            reference._rebuild(3 * 30720), successor._rebuild(3 * 30720)
        )
        self.assertGreaterEqual(successor.full_reset_count, 2)


if __name__ == "__main__":
    unittest.main()
