import json
from pathlib import Path
import unittest

from r20_6g_tsn.research.jf_r20_channel_aware_profile_comparator_repaired_v2 import PublicCandidate
from r20_6g_tsn.research.jf_r20_channel_aware_profile_e1_cost_preflight_v1 import action_vectors
from r20_6g_tsn.research.jf_r20_channel_aware_profile_message_integration_v1 import profile_adapter
from r20_6g_tsn.research.jf_r20_shadow_vq_cost_matched_ce_v1 import (
    CostMatchedCeSelector,
    WeightedCeActionScore,
    select_weighted_shadow_ce,
)
from r20_6g_tsn.research import jf_r20_vq_stagea_message_kernel_v1_5_1 as BASE
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v2 import (
    IncrementalVirtualGatewayShadow,
)


class CostMatchedCeTests(unittest.TestCase):
    def test_equal_weights_are_total_timely_objective(self):
        root = Path(__file__).resolve().parents[2]
        protocol = json.loads((root / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json").read_text(encoding="utf-8"))
        profiles = sorted({profile for action in action_vectors(protocol) for profile in action})
        probabilities = tuple((profile, 1.0) for profile in profiles)
        candidates = (
            PublicCandidate("p:A0:0", "periodic", 0, 10 * 30720, 1, 0, probabilities),
            PublicCandidate("e:0:0", "reported_event", 0, 10 * 30720, 1, 0, probabilities),
        )
        adapter = profile_adapter()
        shadow = VirtualGatewayShadow(adapter, int(protocol["resource_and_time_geometry"]["cqf_phase_tick"]), payload_bytes=20)
        telemetry = {}
        decision = select_weighted_shadow_ce(
            shadow, candidates, observation_tick=0, application_epoch=1,
            decision_epoch=0, protocol=protocol, adapter=adapter, payload_bytes=20,
            sample_count=4, namespace="JF_R20_VQ_CE_UNIT_TECH", tape_index=1,
            class_weights={name: 5.0 for name in ("A0", "A1", "B0", "B1", "E2")},
            telemetry=telemetry,
        )
        self.assertEqual(len(decision.action_scores), len(action_vectors(protocol)))
        self.assertAlmostEqual(decision.score.weighted_timely, 5.0 * decision.score.total_timely)
        self.assertEqual(telemetry["decision_calls"], 1.0)
        self.assertGreaterEqual(telemetry["scenario_cache_misses"], 1.0)
        self.assertGreaterEqual(telemetry["projection_total_seconds"], 0.0)

    def test_requires_complete_positive_class_weights(self):
        adapter = profile_adapter()
        shadow = VirtualGatewayShadow(adapter, 0, payload_bytes=20)
        with self.assertRaises(ValueError):
            select_weighted_shadow_ce(
                shadow, (), observation_tick=0, application_epoch=1, decision_epoch=0,
                protocol={"profile_action": {}}, adapter=adapter, payload_bytes=20,
                sample_count=1, namespace="TECH", tape_index=1,
                class_weights={"E2": 1.0},
            )

    def test_primary_objective_ties_use_registered_action_order(self):
        first = WeightedCeActionScore(1.0, 1.0, (), 99.0, 0, 4)
        second = WeightedCeActionScore(1.0, 9.0, (), 0.0, 99, 4)
        self.assertGreater(first.key(0), second.key(1))

    def test_incremental_shared_reconstruction_preserves_debt_scores_and_actions(self):
        root = Path(__file__).resolve().parents[2]
        protocol = json.loads((root / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json").read_text(encoding="utf-8"))
        profiles = sorted({profile for action in action_vectors(protocol) for profile in action})
        probabilities = tuple((profile, 0.35 + 0.2 * index) for index, profile in enumerate(profiles))
        adapter = profile_adapter()
        reference = VirtualGatewayShadow(adapter, 0, payload_bytes=20)
        successor = IncrementalVirtualGatewayShadow(adapter, 0, payload_bytes=20)
        common = dict(
            targets={"A0": 0.5, "A1": 0.5, "B0": 0.5, "B1": 0.5, "E2": 0.3},
            utility_v=5.0,
            arrival_family="POISSON10",
            sample_count=4,
            adapter=adapter,
            payload_bytes=20,
            use_vq=True,
        )
        original_selector = CostMatchedCeSelector(**common, share_reconstruction=False)
        successor_selector = CostMatchedCeSelector(**common, share_reconstruction=True)
        for epoch in range(8):
            class_id = ("A0", "A1", "B0", "B1", "E2")[epoch % 5]
            decode = epoch * 30720 + 1000
            spec = BASE.MessageSpec(
                f"history-{epoch}", class_id,
                "event" if class_id == "E2" else "periodic",
                epoch * 30720, (epoch + 3) * 30720, 20, 1 + epoch % 3,
            )
            reference.observe_confirmed_success(spec, decode_tick=decode, known_tick=decode)
            successor.observe_confirmed_success(spec, decode_tick=decode, known_tick=decode)
            deadline = (epoch + 5) * 30720
            candidates = (
                PublicCandidate(f"p:A0:{epoch}", "periodic", epoch + 1, deadline, 1, 0, probabilities),
                PublicCandidate(f"p:A1:{epoch}", "periodic", epoch + 1, deadline, 2, 0, probabilities),
                PublicCandidate(f"e:{epoch}:0", "reported_event", epoch + 1, deadline, 3, 0, probabilities),
            )
            kwargs = dict(
                observation_tick=(epoch + 1) * 30720,
                decision_epoch=epoch,
                protocol=protocol,
                namespace="JF_R20_INCREMENTAL_EQUIVALENCE_TECH",
                tape_index=7,
            )
            original_decision = original_selector(reference, candidates, **kwargs)
            successor_decision = successor_selector(successor, candidates, **kwargs)
            self.assertEqual(original_decision, successor_decision)
            self.assertEqual(original_selector.debt.values, successor_selector.debt.values)
            self.assertEqual(
                original_selector.debt_ranking_change_trace,
                successor_selector.debt_ranking_change_trace,
            )
            original_service = reference._rebuild(kwargs["observation_tick"])
            successor_service = successor._rebuild(kwargs["observation_tick"])
            self.assertEqual(original_service.snapshot(), successor_service.snapshot())
            self.assertEqual(original_service.deliveries, successor_service.deliveries)
            self.assertEqual(original_service.dropped, successor_service.dropped)
        self.assertEqual(successor.full_reset_count, 1)


if __name__ == "__main__":
    unittest.main()
