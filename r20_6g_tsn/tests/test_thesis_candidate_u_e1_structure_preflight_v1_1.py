import json
import unittest
from pathlib import Path

from r20_6g_tsn.research.thesis_candidate_s_e1a_v1 import run as S
from r20_6g_tsn.research.thesis_candidate_u_e1_structure_preflight_v1 import run as V1
from r20_6g_tsn.research.thesis_candidate_u_e1_structure_preflight_v1_1 import run as R


class CandidateUE1StructurePreflightRepairTests(unittest.TestCase):
    def test_scientific_semantics_and_budgets_unchanged(self):
        old_path = (Path(__file__).resolve().parents[1] / "configs"
                    / "thesis_candidate_u_e1_structure_preflight_v1.json")
        old = json.loads(old_path.read_text(encoding="utf-8"))
        new = R.SPEC
        for key in ("technical_witness_only", "reclaim_bounds", "fixed_invariants",
                    "outputs_allowed", "outputs_forbidden", "hard_budget", "after_pass"):
            self.assertEqual(old[key], new[key])

    def test_repair_bindings(self):
        actual = R.validate_bindings()
        self.assertTrue(set(R.SPEC["repair_bindings"]).issubset(actual))

    def test_grouping_preserves_all_exclusions(self):
        root = S.build_root("EV_FRESH", 0)
        conservative = R.grouped_actions(root.observation, "conservative")
        optimistic = R.grouped_actions(root.observation, "optimistic")
        self.assertEqual(set(V1.UES), {x for group in conservative for x in group["exclusions"]})
        self.assertEqual(set(V1.UES), {x for group in optimistic for x in group["exclusions"]})
        self.assertEqual(1, len(optimistic))


if __name__ == "__main__":
    unittest.main()
