"""Read-Only Cryptographic & Scientific Consistency Audit for `v9.1` DEV64 RL Attribution & Joint 16-Constant Sensitivity (`381 + 3 = 384` Locks)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.std_rl.v9_1_dev64_rl_attrib_and_joint_sens import (
    RL_ATTRIB_LOCK_PATH,
    RL_ATTRIB_SUMMARY_PATH,
    verify_all_381_prior_locks_untouched,
)
from tools.audit_v9_1_dev64_diag import run_audit_v91_dev64_diag


def run_audit_v91_dev64_rl_attrib() -> dict:
    full_repo = (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists()
    if full_repo:
        prior = verify_all_381_prior_locks_untouched()
        assert prior["total_all_prior"] == 381
        n_prior = 381
    else:
        diag_r = run_audit_v91_dev64_diag()
        n_prior = diag_r["total_locks"]

    omitted_weights = "r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/v9_1_dev64_rl_attrib_10seeds.json"
    lock_doc = json.loads(RL_ATTRIB_LOCK_PATH.read_text(encoding="utf-8"))
    files = lock_doc["files"]
    assert len(files) == 3
    checked = 0
    for rel_p, exp_h in files.items():
        if not full_repo and rel_p == omitted_weights and not (ROOT / rel_p).exists():
            continue
        cur_h = sha256_file(ROOT / rel_p)
        if cur_h != exp_h:
            raise AssertionError(f"SHA-256 mismatch on locked DEV64 RL-attrib file {rel_p}: expected {exp_h}, got {cur_h}")
        checked += 1

    s = json.loads(RL_ATTRIB_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert s["slice"] == "dev[1016..1079]"
    assert s["allow_cert"] is False
    assert s["n_episodes"] == 64
    assert s["n_seeds"] == 10
    j = s["joint_16const_random_20pct_perturbation"]
    assert j["n_constants_simultaneously_perturbed"] == 16
    assert j["n_random_draws"] == 16
    assert len(j["draws"]) == 16

    p_lin = s["paired_vs_predvq_v9_1_adapt_dev64"]["Linear46_CPPO_BestVal"]
    p_imm = s["paired_vs_predvq_v9_1_adapt_dev64"]["MLP255_ImmShaped_BestVal"]
    jm = j["max_abs_deltas_pp"]
    pa = s["bounded_logit_preemption_empirical_audit_dev64"]
    tot = n_prior + checked
    prior_tag = "381/381" if full_repo else f"standalone({n_prior})"
    print(
        f"AUDIT V9.1 DEV64 RL ATTRIB & JOINT16 SENS: PASS | prior_locks={prior_tag} | attrib_locks={checked} | total_locks={tot} | "
        f"vs_Lin46_CPPO(Asy/3Str/Tight)={p_lin['nom_async']['mean_diff_pp']:+.2f}/"
        f"{p_lin['stress3_sla']['mean_diff_pp']:+.2f}/{p_lin['tighten_sla']['mean_diff_pp']:+.2f} pp | "
        f"vs_MLP_NoXBCredit(Asy/3Str/Tight)={p_imm['nom_async']['mean_diff_pp']:+.2f}/"
        f"{p_imm['stress3_sla']['mean_diff_pp']:+.2f}/{p_imm['tighten_sla']['mean_diff_pp']:+.2f} pp | "
        f"Joint16_max_abs_d(SLA/Asy/3Str/Tight/EESM20)="
        f"{jm['max_abs_nom_sla_delta_pp']:.2f}/{jm['max_abs_nom_async_delta_pp']:.2f}/"
        f"{jm['max_abs_stress3_sla_delta_pp']:.2f}/{jm['max_abs_tighten_sla_delta_pp']:.2f}/"
        f"{jm['max_abs_eesm_bler20_sla_delta_pp']:.2f} pp | "
        f"Preempt_dl>=0(above_2.42)={pa['dl_nonneg_above_emp_thresh_pct']:.2f}% "
        f"(AET_preempt={pa['empirical_aet_preemption_rate_pct']:.2f}%)"
    )
    return {"status": "PASS", "prior_locks": n_prior, "attrib_locks": checked, "total_locks": tot}


if __name__ == "__main__":
    run_audit_v91_dev64_rl_attrib()
