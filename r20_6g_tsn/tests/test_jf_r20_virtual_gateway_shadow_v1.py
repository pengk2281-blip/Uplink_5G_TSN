import inspect
import json
import unittest

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v1 import batch_equivalence
from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import (
    PublicCandidate,
    score_action,
)
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import action_vectors
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import profile_adapter
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow


def _protocol():
    with open("r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json", encoding="utf-8") as handle:
        return json.load(handle)


class VirtualGatewayShadowTests(unittest.TestCase):
    def test_shadow_interface_does_not_accept_actual_queue_or_delivery(self):
        init_names = set(inspect.signature(VirtualGatewayShadow).parameters)
        observe_names = set(inspect.signature(VirtualGatewayShadow.observe_confirmed_success).parameters)
        self.assertNotIn("actual_queue", init_names | observe_names)
        self.assertNotIn("queue_snapshot", init_names | observe_names)
        self.assertNotIn("delivery", init_names | observe_names)
        self.assertNotIn("gateway_entry_tick", observe_names)

    def test_incremental_engine_matches_frozen_batch_on_shared_boundary(self):
        adapter = profile_adapter()
        specs = tuple(
            BASE.MessageSpec(f"m{index}", "E2", "event", 0, 30720, 20, 1)
            for index in range(4)
        )
        entries = {spec.message_id: 20000 for spec in specs}
        result = batch_equivalence(specs, entries, adapter, 0)
        self.assertTrue(result["records_equal"])
        self.assertTrue(result["deliveries_equal"])
        self.assertEqual(result["batch_delivery_count"], 4)

    def test_shadow_reconstructs_from_local_decode_and_static_forwarding(self):
        adapter = profile_adapter()
        shadow = VirtualGatewayShadow(adapter, 0, payload_bytes=20)
        spec = BASE.MessageSpec("m", "E2", "event", 0, 30720, 20, 1)
        shadow.observe_confirmed_success(spec, decode_tick=20000, known_tick=20000)
        before = shadow.observation(20000)
        after = shadow.observation(30720)
        self.assertEqual(before.pending_frames, 1)
        self.assertEqual(after.pending_frames, 0)

    def test_shadow_detects_profile_timing_externality(self):
        protocol = _protocol()
        probabilities = (
            ("p12s2m8", 0.8657874246092822),
            ("p6s4m7", 0.8859436402344425),
            ("p4s6m7", 0.883276),
        )
        candidates = tuple(
            PublicCandidate(f"e{index}", "reported_event", 0, 30720, 1, 0, probabilities)
            for index in range(4)
        )
        action0, action1 = action_vectors(protocol)[:2]
        self.assertGreater(
            score_action(candidates, action1, 0, protocol).timely_mass,
            score_action(candidates, action0, 0, protocol).timely_mass,
        )
        shadow = VirtualGatewayShadow(profile_adapter(), 0, payload_bytes=20)
        common = dict(
            observation_tick=0,
            application_epoch=0,
            protocol=protocol,
            sample_count=1024,
            namespace="SHADOW_TEST_V1",
            tape_index=1,
            decision_epoch=0,
        )
        score0 = shadow.project_action(candidates, action0, **common)
        score1 = shadow.project_action(candidates, action1, **common)
        self.assertGreater(score0.mean_total_timely, score1.mean_total_timely)


if __name__ == "__main__":
    unittest.main()

