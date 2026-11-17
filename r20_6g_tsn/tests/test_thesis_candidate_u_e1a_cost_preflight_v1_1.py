import json
import unittest
from pathlib import Path

from r20_6g_tsn.research.thesis_candidate_u_e1a_cost_preflight_v1_1 import run as R


class CandidateUE1ACostPreflightRepairTests(unittest.TestCase):
    def test_old_failure_and_repair_bindings(self):
        old_result = json.loads((R.ROOT / "r20_6g_tsn" / "artifacts"
                                 / "thesis_candidate_u_e1a_cost_preflight_v1"
                                 / "results.json").read_text(encoding="utf-8"))
        self.assertEqual("STOP_COST_PREFLIGHT_ERROR", old_result["decision"])
        self.assertIn("Observation", old_result["error"])
        self.assertTrue(set(R.SPEC["repair_bindings"]).issubset(R.validate_bindings()))

    def test_only_sorting_representation_changes(self):
        old = json.loads((R.ROOT / "r20_6g_tsn" / "configs"
                          / "thesis_candidate_u_e1a_cost_preflight_v1.json")
                         .read_text(encoding="utf-8"))
        for key in ("bindings", "representative_root", "decision_index",
                    "lead_interval_indices", "effective_indices",
                    "common_continuation_indices", "candidate_ues", "profile_count",
                    "hard_budget", "formal_budget_rule", "outputs_forbidden", "after_pass"):
            self.assertEqual(old[key], R.SPEC[key])
        root = R.V1.build_root26()
        keys = [R.stable_state_key(root), R.stable_state_key(root)]
        self.assertEqual(keys, sorted(keys))


if __name__ == "__main__":
    unittest.main()
