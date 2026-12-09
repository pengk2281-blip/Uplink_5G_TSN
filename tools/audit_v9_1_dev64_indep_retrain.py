"""Read-Only Cryptographic & Scientific Consistency Audit for `v9.1` DEV64 Independent Retraining & 64-Draw Joint Perturbation (`384 + 3 = 387` Locks)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.std_rl.v9_1_dev64_indep_retrain_and_joint64 import (
    INDEP_RETRAIN_LOCK_PATH,
    INDEP_RETRAIN_SUMMARY_PATH,
    verify_all_384_prior_locks_untouched,
)
from tools.audit_v9_1_dev64_rl_attrib import run_audit_v91_dev64_rl_attrib


def run_audit_v91_dev64_indep_retrain() -> dict:
    full_repo = (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists()
    if full_repo:
        prior = verify_all_384_prior_locks_untouched()
        assert prior["total_all_prior"] == 384
        n_prior = 384
    else:
        att_r = run_audit_v91_dev64_rl_attrib()
        n_prior = att_r["total_locks"]

    omitted_weights = (
        "r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/v9_1_dev64_indep_retrain_10seeds.json"
    )
    lock_doc = json.loads(INDEP_RETRAIN_LOCK_PATH.read_text(encoding="utf-8"))
    files = lock_doc["files"]
    assert len(files) == 3
    checked = 0
    for rel_p, exp_h in files.items():
        if not full_repo and rel_p == omitted_weights and not (ROOT / rel_p).exists():
            continue
        cur_h = sha256_file(ROOT / rel_p)
        if cur_h != exp_h:
            raise AssertionError(
                f"SHA-256 mismatch on locked DEV64 indep-retrain file {rel_p}: expected {exp_h}, got {cur_h}"
            )
        checked += 1

    s = json.loads(INDEP_RETRAIN_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert s["slice"] == "dev[1016..1079]"
    assert s["allow_cert"] is False
    assert s["n_episodes"] == 64
    assert s["seeds_disjoint"] is True
    assert s["per_seed_permuted_train_episode_order"] is True
    assert len(s["indep_retrain_seeds"]) == 10

    j64 = s["joint_16const_random_20pct_perturbation_64draws"]
    assert j64["n_constants_simultaneously_perturbed"] == 16
    assert j64["n_random_draws"] == 64
    assert len(j64["draws"]) == 64
    assert j64["wilks_p95_coverage_prob"] >= 0.96

    iv = s["paired_indep_vs_orig_dev64"]["Adapt_Indep_vs_Orig"]
    jm = j64["max_abs_deltas_pp"]
    cpp_b20 = s["cpp17_cross_stack_dev64"]["cpp_16ue_eesm_bler20"]
    tot = n_prior + checked
    prior_tag = "384/384" if full_repo else f"standalone({n_prior})"
    print(
        f"AUDIT V9.1 DEV64 INDEP RETRAIN & JOINT64: PASS | prior_locks={prior_tag} | indep_locks={checked} | total_locks={tot} | "
        f"Indep_vs_Orig(SLA/Asy/3Str/Tight)="
        f"{iv['nom_sla']['indep_mean_pct']:.2f}%({iv['nom_sla']['mean_diff_pp']:+.2f})/"
        f"{iv['nom_async']['indep_mean_pct']:.2f}%({iv['nom_async']['mean_diff_pp']:+.2f})/"
        f"{iv['stress3_sla']['indep_mean_pct']:.2f}%({iv['stress3_sla']['mean_diff_pp']:+.2f})/"
        f"{iv['tighten_sla']['indep_mean_pct']:.2f}%({iv['tighten_sla']['mean_diff_pp']:+.2f}) | "
        f"CPP17_EESM20(Indep/Orig)={cpp_b20['PredVQ_v9_1_IndepRetrain_Adapt']['sla_pct']:.2f}%/"
        f"{cpp_b20['PredVQ_v9_1_Orig_Adapt']['sla_pct']:.2f}% | "
        f"Joint64_max_abs_d(SLA/Asy/3Str/Tight/EESM20)="
        f"{jm['max_abs_nom_sla_delta_pp']:.2f}/{jm['max_abs_nom_async_delta_pp']:.2f}/"
        f"{jm['max_abs_stress3_sla_delta_pp']:.2f}/{jm['max_abs_tighten_sla_delta_pp']:.2f}/"
        f"{jm['max_abs_eesm_bler20_sla_delta_pp']:.2f} pp"
    )
    return {"status": "PASS", "prior_locks": n_prior, "indep_locks": checked, "total_locks": tot}


if __name__ == "__main__":
    run_audit_v91_dev64_indep_retrain()
