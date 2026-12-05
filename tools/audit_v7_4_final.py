"""Read-Only Cryptographic & Scientific Audit for `v7.4` (`301/301` Total SHA-256 Locks)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.std_rl.v7_4_core_and_baselines import V74_OUT_DIR, verify_all_291_prior_locks_untouched


def run_audit_v74() -> dict:
    prior = verify_all_291_prior_locks_untouched()
    if prior["total"] != 291:
        raise AssertionError(f"Expected 291 prior locks, got {prior}")

    lock_path = V74_OUT_DIR / "V74_SHA256_LOCK.json"
    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    files = lock_doc["files"]
    for rel_p, exp_h in files.items():
        cur_h = sha256_file(Path(rel_p))
        if cur_h != exp_h:
            raise AssertionError(f"SHA-256 mismatch on locked v7.4 file {rel_p}: expected {exp_h}, got {cur_h}")

    prot_txt = (V74_OUT_DIR / "PROTOCOL_V7_4_UNIFIED_CLOSURE.md").read_text(encoding="utf-8")
    for pre_k in (
        "r20_6g_tsn/std_rl/v7_4_core_and_baselines.py",
        "r20_6g_tsn/std_rl/v7_4_trainers_and_study.py",
        "r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v74.cpp",
        (V74_OUT_DIR / "v74_harq_slack_vq_and_novq_pareto_10seeds.json").as_posix(),
        (V74_OUT_DIR / "v74_qmix_5s_stabilized_10seeds_curves.json").as_posix(),
    ):
        if f"- `{pre_k}`: `{files[pre_k]}`" not in prot_txt:
            raise AssertionError(f"Protocol pre-lock hash mismatch (post-lock edit detected!) for {pre_k}")

    s = json.loads((V74_OUT_DIR / "summary_v7_4.json").read_text(encoding="utf-8"))
    assert s["cert_accessed"] is False
    assert s["new_evaluation_slice_opened"] is False
    assert s["zero_post_lock_edits"] is True

    par = s["cross_language_parity_13arms"]
    assert par["n_arms_tested"] == 13 and par["exact_100pct_parity_all_arms"] is True and par["total_mismatches"] == 0

    pa = s["panel_a_confclean64_16ue"]
    vq_raw = pa["HARQSlack_225p_VQ_Raw"]
    assert vq_raw["batch_override_frac"] == 0.0
    assert vq_raw["nom_met"]["mean"] >= 0.995

    qm_curve = s["training_convergence_summary"]["mean_qmix_5s_learning_curve"]
    assert qm_curve[-1]["val5s_met_mean"] >= 0.85, f"5s QMIX diverged: {qm_curve[-1]}"
    assert qm_curve[-1]["td_loss_huber_mean"] <= qm_curve[0]["td_loss_huber_mean"] + 0.05

    for comp_nm, c_obj in s["h2h_paired_comparisons"].items():
        assert c_obj["exact_sign_p_fmt"] != "0.0", f"Invalid p=0.0 formatting in {comp_nm}"

    repro_p = V74_OUT_DIR / "CLEANROOM_V74_E2E_SIM_REPRO_RECEIPT.json"
    if repro_p.exists():
        rep = json.loads(repro_p.read_text(encoding="utf-8"))
        assert rep["max_abs_deviation"] <= 1e-6
        assert abs(rep["cpp17_live_10seed_64ep_async_timely"] - rep["locked_summary_async_timely"]) == 0.0

    print(
        f"AUDIT V7.4: PASS | prior_locks={prior['total']}/291 | v74_locks={len(files)} | "
        f"parity_13arms_mismatches={par['total_mismatches']} | "
        f"VQ_Raw_SLA={vq_raw['nom_met']['mean']*100:.2f}% (0.00% ovr) | "
        f"VQ_Raw_Async={vq_raw['async_timely']['mean']*100:.2f}% | "
        f"QMIX5s_FinalValSLA={qm_curve[-1]['val5s_met_mean']*100:.2f}%"
    )
    return {"status": "PASS", "prior_locks": prior["total"], "v74_locks": len(files)}


if __name__ == "__main__":
    run_audit_v74()
