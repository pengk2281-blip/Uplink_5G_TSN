"""Unit & Non-Blind Smoke Tests for Read-Only Blind Supplementary Controls (`CERT19` + `REP20`)."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.std_rl.v9_1_blind_supp_controls_study import (
    BLIND_SUPP_SUMMARY_PATH,
    PredVQZeroRLBnBPolicy,
    execute_blind_supp_controls_once,
)
from r20_6g_tsn.std_rl.v9_1_dev64_rl_attrib_and_joint_sens import RL_ATTRIB_WEIGHTS_PATH
from tools.audit_v9_1_blind_supp_controls import run_audit_v91_blind_supp_controls


class TestV91BlindSuppControls(unittest.TestCase):
    def test_zero_rl_predvq_bnb_has_zero_learned_weights(self) -> None:
        p1 = PredVQZeroRLBnBPolicy(lookahead_2batch=False)
        p2 = PredVQZeroRLBnBPolicy(lookahead_2batch=True)
        self.assertFalse(hasattr(p1, "weights"))
        self.assertFalse(hasattr(p2, "weights"))
        self.assertEqual(p1.name, "PredVQ_1Batch_BnB")
        self.assertEqual(p2.name, "PredVQ_2Batch_BnB")

    def test_dry_run_smoke_non_blind_if_weights_present(self) -> None:
        if not RL_ATTRIB_WEIGHTS_PATH.exists():
            self.skipTest("Full 10-seed Linear46_CPPO weights omitted from lightweight cleanroom archive.")
        with tempfile.TemporaryDirectory(prefix="test_v91_blind_supp_smoke_") as td:
            res = execute_blind_supp_controls_once(workers=4, smoke_dir=Path(td))
            self.assertTrue(res["smoke_mode"])
            self.assertFalse(res["allow_cert"])
            for arm in ("Linear46_CPPO_BestVal", "Linear46_CPPO_FinalIter", "PredVQ_1Batch_BnB", "PredVQ_2Batch_BnB", "Causal_3Batch_RHC_LP"):
                self.assertIn(arm, res["cert19"]["panel_a_16ue"])
                self.assertIn(arm, res["rep20"]["panel_a_16ue"])
            self.assertTrue(res["cert19"]["non_causal_oracle_in_dist"]["non_causal_not_deployable"])
            self.assertIn("PredVQ_1Batch_BnB_16ue", res["python_latency_profiles_non_blind"])

    def test_locked_blind_audit_if_executed(self) -> None:
        if not (ROOT / BLIND_SUPP_SUMMARY_PATH).exists():
            self.skipTest("Blind supplementary controls summary not yet executed.")
        r = run_audit_v91_blind_supp_controls()
        self.assertEqual(r["status"], "PASS")


if __name__ == "__main__":
    unittest.main(verbosity=2)
