"""Unit & Non-Blind Smoke Tests for Read-Only Blind Disjoint-Seed Retraining Replication (`CERT19` + `REP20`)."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.std_rl.v9_1_blind_indep_retrain_study import (
    BLIND_INDEP_SUMMARY_PATH,
    clopper_pearson_lower_pct,
    execute_blind_indep_retrain_once,
)
from r20_6g_tsn.std_rl.v9_1_dev64_indep_retrain_and_joint64 import INDEP_RETRAIN_WEIGHTS_PATH
from tools.audit_v9_1_blind_indep_retrain import run_audit_v91_blind_indep_retrain


class TestV91BlindIndepRetrain(unittest.TestCase):
    def test_exact_clopper_pearson_bounds(self) -> None:
        # 208/208 zero-failure 2-sided 95% LB = 0.025^(1/208) = 98.24%
        self.assertAlmostEqual(clopper_pearson_lower_pct(208, 208, 0.025), 98.24, places=2)
        # 207/208 1-failure 2-sided 95% LB = 97.35%, 1-sided 95% LB = 97.74%
        self.assertAlmostEqual(clopper_pearson_lower_pct(207, 208, 0.025), 97.35, places=2)
        self.assertAlmostEqual(clopper_pearson_lower_pct(207, 208, 0.05), 97.74, places=2)
        # 104/104 zero-failure 2-sided 95% LB = 96.52%
        self.assertAlmostEqual(clopper_pearson_lower_pct(104, 104, 0.025), 96.52, places=2)

    def test_dry_run_smoke_non_blind_if_weights_present(self) -> None:
        if not INDEP_RETRAIN_WEIGHTS_PATH.exists():
            self.skipTest("Full 10-seed retrain weights omitted from lightweight cleanroom archive.")
        with tempfile.TemporaryDirectory(prefix="test_v91_blind_indep_smoke_") as td:
            res = execute_blind_indep_retrain_once(workers=4, smoke_dir=Path(td))
            self.assertTrue(res["smoke_mode"])
            self.assertFalse(res["allow_cert"])
            self.assertEqual(res["cross_language_parity_cpp17"]["total_mismatches"], 0)
            self.assertIn("IndepRetrain_Adapt", res["cert19"]["panel_a_16ue"])
            self.assertIn("IndepRetrain_FinalIter", res["rep20"]["panel_a_16ue"])

    def test_locked_blind_audit_if_executed(self) -> None:
        if not (ROOT / BLIND_INDEP_SUMMARY_PATH).exists():
            self.skipTest("Blind disjoint-seed retrain summary not yet executed.")
        r = run_audit_v91_blind_indep_retrain()
        self.assertEqual(r["status"], "PASS")


if __name__ == "__main__":
    unittest.main(verbosity=2)
