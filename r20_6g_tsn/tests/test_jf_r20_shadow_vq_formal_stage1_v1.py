from copy import deepcopy
import json
from pathlib import Path
import unittest

from r20_6g_tsn.research.jf_r20_shadow_vq_formal_stage1_v1 import (
    primary_gate,
    select_vq_development,
)


CLASSES = ("A0", "A1", "B0", "B1", "E2")


def row(counts, action=0, ranking=False, utility_v=None):
    contributions = {}
    for name in CLASSES:
        timely = int(counts[name])
        contributions[name] = [[1 if index < timely else 0, 1] for index in range(20)]
    result = {
        "contributions": contributions,
        "diagnostics": {
            "applied_action_trace": [action] * 20,
            "matched_ce": {"debt_ranking_change_trace": [ranking] * 20},
        },
    }
    if utility_v is not None:
        result["utility_v"] = float(utility_v)
    return result


class ShadowVqFormalStage1Tests(unittest.TestCase):
    def protocol(self):
        root = Path(__file__).resolve().parents[2]
        protocol = json.loads((root / "r20_6g_tsn/configs/jf_r20_shadow_vq_formal_stage1_v1.json").read_text(encoding="utf-8"))
        protocol["gates"]["bootstrap_resamples"] = 100
        return protocol

    def test_primary_gate_passes_only_when_all_registered_checks_hold(self):
        fixed = row({name: 10 for name in CLASSES}, action=0)
        no_vq = row({"A0": 12, "A1": 12, "B0": 12, "B1": 12, "E2": 8}, action=1)
        vq = row({name: 11 for name in CLASSES}, action=2, ranking=True)
        result = primary_gate([fixed], [no_vq], [vq], self.protocol())
        self.assertTrue(result["pass"])
        self.assertTrue(all(result["checks"].values()))

    def test_nonpositive_no_vq_gain_cannot_be_rescued_by_retention_ratio(self):
        fixed = row({name: 10 for name in CLASSES}, action=0)
        no_vq = row({name: 9 for name in CLASSES}, action=1)
        vq = row({name: 11 for name in CLASSES}, action=2, ranking=True)
        result = primary_gate([fixed], [no_vq], [vq], self.protocol())
        self.assertFalse(result["pass"])
        self.assertFalse(result["checks"]["no_vq_positive_total_gain_vs_fixed"])
        self.assertFalse(result["checks"]["positive_gain_retention"])
        self.assertIsNone(result["positive_no_vq_gain_retained_fraction"])

    def test_development_selection_enforces_class_protection_before_total_rate(self):
        fixed = row({name: 10 for name in CLASSES})
        harmful = row({"A0": 20, "A1": 20, "B0": 20, "B1": 20, "E2": 0}, utility_v=20)
        safe_low_v = row({name: 11 for name in CLASSES}, utility_v=1)
        safe_high_v = deepcopy(safe_low_v)
        safe_high_v["utility_v"] = 5.0
        selected = select_vq_development(
            [harmful, safe_low_v, safe_high_v], fixed, CLASSES, 0.001
        )
        self.assertEqual(selected, 2)


if __name__ == "__main__":
    unittest.main()
