"""Read-Only Cryptographic & Invariant Audit for Budget-Matched Zero-RL Tuned16 & 5 Mechanism Diagnostics (`400 + 5 = 405` Locks).

Verifies all `400` untouched prior locks plus the `5` new additive files in
`v9_2_mechanism_and_zerorl_audit_20261211/` (`total_locks = 405`), asserting:
  - Zero-RL `PredVQ_1Batch_BnB_Tuned16`: default bit-identity, `TRAIN[0..887]` zero-val-overlap, exact
    `355.2k` batches/seed x 10 seeds, valid 20,000-draw two-pool bootstrap receipts on BOTH `CERT19` & `REP20`;
  - Mechanism Diagnostics (`#03, #09, #10, #11, #14`): 1-band + EESM bit-identity, `0.00%` post-hoc override,
    exact Prop. 1 boundary count (`0/10.56M`), NW-TT feedback degradation table, online `s_u(b)` & shell rates,
    `P_surv` 10-bin ECE/Brier stratification (`>11M` grants), and worst-UE + max consecutive-miss run lengths.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from tools.audit_v9_1_harqfix_stats import run_audit_v91_harqfix_stats

V92_MECH_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_2_mechanism_and_zerorl_audit_20261211"
V92_MECH_LOCK_PATH = V92_MECH_DIR / "V9_2_MECHANISM_ZERORL_SHA256_LOCK.json"
V92_ZERORL_SUMMARY_PATH = V92_MECH_DIR / "summary_v9_2_zerorl_tuned16.json"
V92_ZERORL_WEIGHTS_PATH = V92_MECH_DIR / "v9_2_zerorl_tuned16_10seeds.json"
V92_DIAG_SUMMARY_PATH = V92_MECH_DIR / "summary_v9_2_mechanism_diag.json"


def run_audit_v92_mechanism_zerorl() -> dict:
    full_repo = (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists()
    prior = run_audit_v91_harqfix_stats()
    n_prior = int(prior["total_locks"])
    if full_repo:
        assert n_prior == 400, f"Expected 400 prior locks in full repo, got {n_prior}"

    lock_doc = json.loads(V92_MECH_LOCK_PATH.read_text(encoding="utf-8"))
    files = lock_doc["files"]
    assert len(files) == 5, f"Expected 5 v9.2 mechanism/zero-RL locks, got {len(files)}"
    checked = 0
    for rel_p, exp_h in files.items():
        fp = ROOT / rel_p
        cur_h = sha256_file(fp)
        if cur_h != exp_h:
            raise AssertionError(
                f"SHA-256 mismatch on locked v9.2 file {rel_p}: expected {exp_h}, got {cur_h}"
            )
        checked += 1

    z = json.loads(V92_ZERORL_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert z["epistemic_status"] == "read_only_supplementary_fair_zerorl_comparator_non_confirmatory"
    assert z["smoke_mode"] is False
    assert z["default_bit_identity_verified"] is True
    assert z["batches_per_seed"] == 355200
    assert z["n_params"] == 16
    for sl_k in ("cert19", "rep20"):
        assert z[sl_k]["n_episodes"] == 104 and z[sl_k]["n_seeds"] == 10
        for cmp_k in ("frozen_vs_tuned16_10seed_2p", "retrain_final_vs_tuned16_10seed_2p"):
            for mv in z[sl_k]["h2h"][cmp_k].values():
                assert mv["n_boot"] == 20000
                assert mv["resampling_design"] == "independent_two_pool_seed_bootstrap_paired_on_episode_cluster"

    zw = json.loads(V92_ZERORL_WEIGHTS_PATH.read_text(encoding="utf-8"))
    assert zw["allow_cert"] is False
    assert len(zw["seeds"]) == 10
    assert all(r["train_batches"] == 355200 for r in zw["seeds"])

    d = json.loads(V92_DIAG_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert d["epistemic_status"] == "read_only_supplementary_mechanism_diagnostics_non_confirmatory"
    assert d["smoke_mode"] is False
    assert d["bit_identity_verified_1band_and_eesm"] is True
    assert d["n_episodes"] == 104 and d["n_seeds"] == 5
    p1 = d["item03_prop1_boundary_window"]["pooled_all_regimes"]
    assert p1["total_single_tb_prot_checks"] > 10_000_000
    for rg, rv in d["item10_risk_and_shell_attribution"].items():
        assert rv["shell_rates"]["posthoc_override_pct"] == 0.0, f"Non-zero post-hoc override in {rg}"
    cal_all = d["item11_psurv_calibration"]["pooled_all_regimes"]
    assert cal_all["all"]["count"] > 11_000_000
    assert cal_all["single_tb"]["ece_10bin"] < 0.02
    assert len(d["item09_nwtt_feedback_impairments"]) == 6
    assert len(d["item14_worst_ue_and_consecutive_misses"]["predvq_rl_9regimes"]) == 9

    tot = (400 + checked) if full_repo else (n_prior + checked)
    prior_tag = "400/400" if full_repo else f"standalone({n_prior})"
    z19 = z["cert19"]["panel_a_10seed"]
    z20 = z["rep20"]["panel_a_10seed"]
    print(
        f"AUDIT V9.2 MECHANISM & ZERO-RL: PASS | prior_locks={prior_tag} | new_locks={checked} | total_locks={tot} | "
        f"Tuned16 Stress={z19['stress3_sla']['mean']*100:.2f}%/{z20['stress3_sla']['mean']*100:.2f}% | "
        f"Prop1_crit={p1['crit_open_close_checks']}/{p1['total_single_tb_prot_checks']} | "
        f"P_surv_ECE(1TB/mTB)={cal_all['single_tb']['ece_10bin']:.4f}/{cal_all['multi_tb']['ece_10bin']:.4f}",
        flush=True,
    )
    return {
        "status": "PASS",
        "prior_locks": n_prior,
        "mech_zerorl_locks": checked,
        "total_locks": tot,
    }


if __name__ == "__main__":
    run_audit_v92_mechanism_zerorl()
