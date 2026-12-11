"""Read-Only Cryptographic & Invariant Audit for Byte-Conserving C++17 HARQ-Fix & Two-Pool Bootstrap (`397 + 3 = 400` Locks).

Verifies all `397` untouched prior locks plus the `3` new additive files in
`v9_1_harqfix_and_stats_audit_20261211/` (`total_locks = 400`), asserting:
  - Built-in `--unit-test-harq-conservation` passed;
  - Exact `0/384` cross-language grant parity mismatches (`8` arms x `48` snapshots) on `v9_2_harqfix`;
  - Strictly `0` lost leftover bytes and `0` byte imbalance across 100% of episodes on BOTH `CERT19` and `REP20` + sync;
  - Valid 20,000-draw two-pool independent-seed bootstrap receipts.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.std_rl.v9_1_harqfix_and_stats_audit import (
    HARQFIX_LOCK_PATH,
    HARQFIX_SUMMARY_PATH,
)
from tools.audit_v9_1_blind_supp_controls import run_audit_v91_blind_supp_controls


def run_audit_v91_harqfix_stats() -> dict:
    full_repo = (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists()
    prior = run_audit_v91_blind_supp_controls()
    n_prior = int(prior["total_locks"])
    if full_repo:
        assert n_prior == 397, f"Expected 397 prior locks in full repo, got {n_prior}"

    lock_doc = json.loads(HARQFIX_LOCK_PATH.read_text(encoding="utf-8"))
    files = lock_doc["files"]
    assert len(files) == 3, f"Expected 3 harqfix locks, got {len(files)}"
    checked = 0
    for rel_p, exp_h in files.items():
        fp = ROOT / rel_p
        cur_h = sha256_file(fp)
        if cur_h != exp_h:
            raise AssertionError(
                f"SHA-256 mismatch on locked harqfix file {rel_p}: expected {exp_h}, got {cur_h}"
            )
        checked += 1

    s = json.loads(HARQFIX_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert s["epistemic_status"] == "read_only_bugfix_and_statistical_correction_audit_non_confirmatory"
    assert s["harq_unit_test_passed"] is True
    assert "HARQ_BYTE_CONSERVATION_UNIT_TEST: PASS" in s["harq_unit_test_stdout"]
    assert s["fixed_cpp17_zero_byte_imbalance_verified"] is True
    assert s["parity_v92_harqfix"]["total_mismatches"] == 0
    assert s["parity_v92_harqfix"]["total_snapshot_checks"] == 384

    for sl_k in ("fixed_totals_cert19", "fixed_totals_rep20"):
        assert s[sl_k]["lost_leftover_bytes"] == 0
        assert s[sl_k]["total_byte_imbalance_bytes"] == 0
        assert s[sl_k]["fallback_merge_cnt"] == 0
        assert s[sl_k]["all8_skip_cnt"] == 0

    for tbl_k in ("cert19_cpp17_fixed", "rep20_cpp17_fixed"):
        for rg, arms in s[tbl_k].items():
            for arm, d in arms.items():
                assert d["byte_imbalance"] == 0 and d["lost_leftover_bytes"] == 0, f"{tbl_k}/{rg}/{arm}"

    for sl_k in ("cert19", "rep20"):
        tp = s["two_pool_independent_seed_bootstrap_20k"][sl_k]
        for cmp_k, metrics in tp.items():
            for mk, mv in metrics.items():
                assert mv["n_boot"] == 20000
                assert mv["resampling_design"] == "independent_two_pool_seed_bootstrap_paired_on_episode_cluster"

    tot = (397 + checked) if full_repo else (n_prior + checked)
    prior_tag = "397/397" if full_repo else f"standalone({n_prior})"
    fx19 = s["cert19_cpp17_fixed"]
    sd19 = s["cert19_fixed_cross_stack_decomposition"]["PredVQ_v9_1_Adapt"]
    print(
        f"AUDIT V9.1 HARQFIX & STATS: PASS | prior_locks={prior_tag} | new_locks={checked} | total_locks={tot} | "
        f"parity=0/384 | byte_imbal=0 | CERT19 Exog={fx19['cpp_16ue_bler20_imp']['PredVQ_v9_1_Adapt']['sla_pct']:.2f}% | "
        f"EESM20={fx19['cpp_16ue_eesm_bler20']['PredVQ_v9_1_Adapt']['sla_pct']:.2f}% | "
        f"sync_delta={sd19['fixed_stack_mechanics_delta_pp']:+.2f}pp",
        flush=True,
    )
    return {
        "status": "PASS",
        "prior_locks": n_prior,
        "harqfix_locks": checked,
        "total_locks": tot,
    }


if __name__ == "__main__":
    run_audit_v91_harqfix_stats()
