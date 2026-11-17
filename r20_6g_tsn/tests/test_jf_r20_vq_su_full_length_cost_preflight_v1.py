import unittest

from r20_6g_tsn.research import jf_r20_vq_su_aggregate_resource_action_v1 as A
from r20_6g_tsn.research import jf_r20_vq_su_factorized_static_evaluator_preflight_v1 as F
from r20_6g_tsn.research import jf_r20_vq_su_full_length_cost_preflight_v1 as L
from r20_6g_tsn.research import jf_r20_vq_su_optimizer_cost_preflight_v1 as C


class JfR20VqSuFullLengthCostPreflightV1Tests(unittest.TestCase):
    def test_target_blind_anchors_are_valid_and_effect_unique(self):
        for branch, expected in (
            ("frequency_disjoint_coexistence", 12),
            ("conservative_cb_exclusive", 9),
        ):
            service = F._service_contract(branch)
            anchors = L.target_blind_anchors(service)
            self.assertEqual(len(anchors), expected)
            signatures = {C.transition_effect_signature(action, service) for action in anchors}
            self.assertEqual(len(signatures), len(anchors))
            for action in anchors:
                A.validate_action(action, 2208, service)

    def test_registered_full_length_replay_count_matches_anchor_design(self):
        contract = L.load_contract()
        total = 0
        for branch in (
            "frequency_disjoint_coexistence",
            "conservative_cb_exclusive",
        ):
            service = F._service_contract(branch)
            total += 2 * 2 * len(L.target_blind_anchors(service))
        self.assertEqual(total, contract["execution_bounds"]["technical_full_length_replays"])

    def test_contract_keeps_scientific_execution_closed(self):
        bounds = L.load_contract()["execution_bounds"]
        self.assertEqual(bounds["technical_full_length_replays"], 84)
        self.assertTrue(
            all(
                bounds[key] == 0
                for key in bounds
                if key != "technical_full_length_replays"
            )
        )


if __name__ == "__main__":
    unittest.main()
