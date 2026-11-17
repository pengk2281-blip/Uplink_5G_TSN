import json
import unittest
from pathlib import Path

from r20_6g_tsn.research import jf_r20_rl_successor_e1a0_transition_endpoint_preflight_v1 as P


class TransitionEndpointPreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = P.load(P.DEFAULT_CONFIG)
        cls.parent = P.load(P.ROOT / cls.config["parent_contract"])
        cls.fixture = cls.config["technical_fixture"]

    def test_specs_are_mixed_and_boundary_generated(self):
        specs = P.technical_specs(4, 3, self.fixture)
        self.assertTrue(any(spec.kind == "periodic" for spec in specs))
        self.assertTrue(any(spec.kind == "event" for spec in specs))
        self.assertTrue(all(spec.generation_tick % 30720 == 0 for spec in specs))

    def test_fixed_total_and_lane_accounting(self):
        for row in self.fixture["templates"]:
            template = tuple(row)
            self.assertEqual(sum(template), 4)
            for branch in self.fixture["resource_branches"]:
                caps = P.lane_caps(template, 1, branch)
                self.assertEqual(len(caps), 8)
                self.assertTrue(all(0 <= value <= 4 for value in caps))

    def test_direct_and_indexed_match_on_hand_fixture(self):
        template = tuple(self.fixture["templates"][1])
        response = P.S.response_equivalence_classes(self.parent)[0][0]
        specs = P.technical_specs(3, 3, self.fixture)
        outcomes = P.TechnicalOutcomes(self.fixture["detection_probability"])
        direct = P.simulate_direct(specs, template, response, "frequency_disjoint_coexistence", 1, outcomes, 8, self.parent, 0)
        indexed = P.simulate_indexed(specs, template, response, "frequency_disjoint_coexistence", 1, outcomes, 8, self.parent, 0)
        self.assertEqual(P.state_signature(direct), P.state_signature(indexed))

    def test_effect_counts_are_bounded_by_raw_pairs(self):
        counts = P.effect_counts(self.parent)
        self.assertGreater(counts["access_transition_signature_count"], 0)
        self.assertLessEqual(counts["combined_action_response_resource_signature_count"], 330 * 240 * 2)

    def test_no_scientific_or_training_authority(self):
        bounds = self.config["execution_bounds"]
        self.assertTrue(all(value == 0 for value in bounds.values()))
        self.assertEqual(self.config["decision"]["preflight_wall_clock_cap_seconds"], 120)


if __name__ == "__main__":
    unittest.main()
