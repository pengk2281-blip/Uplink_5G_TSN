import unittest
import json
from pathlib import Path

from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import PublicCandidate
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import profile_adapter
from r20_6g_tsn.research.jf_r20_shadow_vq_pareto_comparator_v1 import (
    EstimatedServiceDebt,
    candidate_class_id,
    select_vq_shadow_h2,
)
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v2 import VirtualGatewayShadow
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import action_vectors


class ShadowVqParetoComparatorTests(unittest.TestCase):
    def test_candidate_class_id_uses_only_registered_public_identity(self):
        probabilities = (("x", 1.0),)
        self.assertEqual(candidate_class_id(PublicCandidate("p:A0:4", "periodic", 4, 5, 1, 0, probabilities)), "A0")
        self.assertEqual(candidate_class_id(PublicCandidate("periodic-release:B1:6", "periodic", 6, 7, 1, 0, probabilities)), "B1")
        self.assertEqual(candidate_class_id(PublicCandidate("e:4:9", "reported_event", 4, 6, 2, 0, probabilities)), "E2")

    def test_estimated_debt_uses_source_expectation_and_causal_shadow_service_only(self):
        adapter = profile_adapter()
        shadow = VirtualGatewayShadow(adapter, 0, payload_bytes=20)
        spec = BASE.MessageSpec("p:A0:0", "A0", "periodic", 0, 20 * 30720, 20, 1)
        shadow.observe_confirmed_success(spec, decode_tick=1, known_tick=1)
        debt = EstimatedServiceDebt({"A0": 0.5, "A1": 0.0, "B0": 0.0, "B1": 0.0, "E2": 0.3})
        values = debt.update(
            shadow,
            observation_tick=20 * 30720,
            expected_arrivals={"A0": 1.0, "A1": 0.0, "B0": 0.0, "B1": 0.0, "E2": 10.0},
        )
        self.assertEqual(values["A0"], 0.0)
        self.assertAlmostEqual(values["E2"], 3.0)
        self.assertAlmostEqual(debt.weights(5.0)["E2"], 8.0)

    def test_debt_rejects_hidden_or_unregistered_arrival_channels(self):
        debt = EstimatedServiceDebt({name: 0.0 for name in ("A0", "A1", "B0", "B1", "E2")})
        with self.assertRaises(ValueError):
            debt.update(None, observation_tick=0, expected_arrivals={"hidden_true_event_arrivals": 4.0})
        with self.assertRaises(ValueError):
            debt.weights(0.0)

    def test_weighted_h2_selector_executes_registered_action_bank(self):
        root = Path(__file__).resolve().parents[2]
        protocol = json.loads((root / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json").read_text(encoding="utf-8"))
        profiles = sorted({profile for action in action_vectors(protocol) for profile in action})
        probabilities = tuple((profile, 1.0) for profile in profiles)
        candidate = PublicCandidate("p:A0:0", "periodic", 0, 10 * 30720, 1, 0, probabilities)
        adapter = profile_adapter()
        shadow = VirtualGatewayShadow(adapter, int(protocol["resource_and_time_geometry"]["cqf_phase_tick"]), payload_bytes=20)
        decision = select_vq_shadow_h2(
            shadow,
            (candidate,),
            observation_tick=0,
            decision_epoch=0,
            protocol=protocol,
            adapter=adapter,
            quantiles=(0.5,),
            second_sample_count=1,
            future_periodic=(),
            event_report_mean=0.0,
            future_event_probabilities=probabilities,
            payload_bytes=20,
            namespace="TECH_VQ_H2",
            tape_index=1,
            class_weights={"A0": 2.0, "A1": 1.0, "B0": 1.0, "B1": 1.0, "E2": 3.0},
        )
        self.assertGreaterEqual(decision.action_index, 0)
        self.assertEqual(len(decision.first_action_values), len(action_vectors(protocol)))


if __name__ == "__main__":
    unittest.main()
