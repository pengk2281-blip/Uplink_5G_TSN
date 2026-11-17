import json
import unittest
from pathlib import Path

from r20_6g_tsn.research import jf_r20_constrained_e2e_action_value_bound_v1 as BOUND


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_constrained_e2e_action_value_bound_v1.json"


class ConstrainedE2eActionValueBoundTest(unittest.TestCase):
    def test_registered_split_is_disjoint(self):
        protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        BOUND.validate_split(protocol)
        self.assertEqual(protocol["execution"]["expected_complete_replays"], 72)

    def test_total_rows_counts_every_registered_class(self):
        contributions = {
            "A0": ((1, 1), (0, 1)),
            "A1": ((0, 1), (1, 1)),
            "B0": ((1, 2), (1, 2)),
            "B1": ((0, 2), (2, 2)),
            "E2": ((3, 5), (4, 5)),
        }
        rows = BOUND.total_rows(contributions, ("A0", "A1", "B0", "B1", "E2"))
        self.assertEqual(rows, ((5, 11), (8, 11)))

    def test_anchor_uses_total_then_class_protection(self):
        classes = ("A0", "A1", "B0", "B1", "E2")
        action_rows = {
            0: [{"contributions": {name: ((8, 10),) for name in classes}}],
            1: [{"contributions": {
                "A0": ((9, 10),), "A1": ((9, 10),), "B0": ((9, 10),),
                "B1": ((9, 10),), "E2": ((4, 10),),
            }}],
        }
        action, summary = BOUND.choose_anchor(action_rows, classes)
        self.assertEqual(action, 0)
        self.assertAlmostEqual(summary["TOTAL"], 0.8)

    def test_oracle_cannot_trade_one_class_for_total(self):
        classes = ("A0", "A1", "B0", "B1", "E2")
        baseline = {name: 0.8 for name in classes}
        baseline["TOTAL"] = 0.8
        harmful = {name: 0.9 for name in classes}
        harmful["A0"] = 0.79
        harmful["TOTAL"] = 0.878
        safe = {name: 0.801 for name in classes}
        safe["TOTAL"] = 0.801
        rows = {
            0: {"summary_all": baseline},
            1: {"summary_all": harmful},
            2: {"summary_all": safe},
        }
        chosen, eligible = BOUND.choose_tape_oracle(rows, 0, classes, 0.001)
        self.assertEqual(chosen, 2)
        self.assertNotIn(1, eligible)


if __name__ == "__main__":
    unittest.main()
