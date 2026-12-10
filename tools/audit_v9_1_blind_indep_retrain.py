"""Read-Only Cryptographic, Pre-Registration, & Statistical Audit for Blind Disjoint-Seed Retraining (`387 + 5 = 392` Locks).

Runs the full `392/392` lock cascade in the complete repository, and automatically runs standalone
cryptographic + protocol + statistical verification (`4/4` packaged locks, excluding the large raw
details dump) when executed inside the lightweight double-blind review archive.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.std_rl.v9_1_blind_indep_retrain_study import (
    BLIND_INDEP_LOCK_PATH,
    BLIND_INDEP_PROTOCOL_PATH,
    BLIND_INDEP_RECEIPT_PATH,
    BLIND_INDEP_SUMMARY_PATH,
    _required_blind_indep_pre_lock_inputs,
    clopper_pearson_lower_pct,
    verify_all_387_prior_locks_untouched,
)
from tools.audit_v9_1_cert19 import restore_v9_gzipped_details_if_missing
from tools.audit_v9_1_dev64_indep_retrain import run_audit_v91_dev64_indep_retrain


def run_audit_v91_blind_indep_retrain() -> dict:
    restore_v9_gzipped_details_if_missing()
    full_repo = (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists()
    if full_repo:
        prior = verify_all_387_prior_locks_untouched()
        assert prior["total_all_prior"] == 387
        n_prior = 387
    else:
        dev_r = run_audit_v91_dev64_indep_retrain()
        n_prior = dev_r["total_locks"]

    lock_doc = json.loads((ROOT / BLIND_INDEP_LOCK_PATH).read_text(encoding="utf-8"))
    files = lock_doc["files"]
    assert len(files) == 5
    checked = 0
    for rel_p, exp_h in files.items():
        if not full_repo and rel_p.endswith("_details.json") and not (ROOT / rel_p).exists():
            continue
        cur_h = sha256_file(ROOT / rel_p)
        if cur_h != exp_h:
            raise AssertionError(
                f"SHA-256 mismatch on locked blind indep-retrain file {rel_p}: expected {exp_h}, got {cur_h}"
            )
        checked += 1

    prot_txt = (ROOT / BLIND_INDEP_PROTOCOL_PATH).read_text(encoding="utf-8")
    for p in _required_blind_indep_pre_lock_inputs():
        if not full_repo and not (ROOT / p).exists():
            continue
        cur_h = sha256_file(ROOT / p)
        if f"- `{p.as_posix()}`: `{cur_h}`" not in prot_txt:
            raise AssertionError(f"Post-lock modification detected for {p.as_posix()} against {BLIND_INDEP_PROTOCOL_PATH}!")

    rec = json.loads((ROOT / BLIND_INDEP_RECEIPT_PATH).read_text(encoding="utf-8"))
    assert rec["status"] == "COMPLETED_ONCE"
    assert rec["slices"] == ["cert[3000..3103]", "cert[4000..4103]"]
    assert rec["n_episodes_per_slice"] == 104
    assert rec["allow_cert"] is True
    assert rec["summary_sha256"] == sha256_file(ROOT / BLIND_INDEP_SUMMARY_PATH)

    s = json.loads((ROOT / BLIND_INDEP_SUMMARY_PATH).read_text(encoding="utf-8"))
    assert s["smoke_mode"] is False
    assert s["epistemic_status"] == "read_only_supplementary_disjoint_seed_retrain_replication_non_confirmatory"
    assert s["allow_cert"] is True
    assert s["n_episodes_per_slice"] == 104
    assert s["orig_seeds"] == [11, 22, 33, 44, 55, 66, 77, 88, 99, 110]
    assert s["indep_retrain_seeds"] == [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]
    assert s["seeds_disjoint"] is True
    assert s["per_seed_permuted_train_episode_order"] is True
    assert s["cpp17_regression_vs_locked_v91_verified"] is True
    assert s["cross_language_parity_cpp17"]["total_mismatches"] == 0
    assert s["cross_language_parity_cpp17"]["total_snapshot_checks"] == 96

    for arm_nm in ("IndepRetrain_Adapt", "IndepRetrain_FinalIter"):
        cb = s["combined_cert19_rep20_clopper_pearson"][arm_nm]
        assert cb["n_episodes"] == 208
        exp_lb2 = round(clopper_pearson_lower_pct(int(cb["clean_episodes"]), 208, 0.025), 2)
        exp_lb1 = round(clopper_pearson_lower_pct(int(cb["clean_episodes"]), 208, 0.05), 2)
        assert abs(float(cb["two_sided_95_cp_lb_pct"]) - exp_lb2) < 1e-9
        assert abs(float(cb["one_sided_95_cp_lb_pct"]) - exp_lb1) < 1e-9

    for sl_key in ("cert19", "rep20"):
        h2h = s[sl_key]["paired_h2h"]
        for k_h, obj_h in h2h.items():
            assert "boot_p_raw_str" in obj_h and "exact_sign_p_fmt" in obj_h, f"Missing dual stats in {sl_key}.{k_h}"

    c19a = s["cert19"]["panel_a_16ue"]["IndepRetrain_Adapt"]
    r20a = s["rep20"]["panel_a_16ue"]["IndepRetrain_Adapt"]
    cb_a = s["combined_cert19_rep20_clopper_pearson"]["IndepRetrain_Adapt"]
    tot = (387 + checked) if full_repo else (n_prior + checked)
    prior_tag = "387/387" if full_repo else f"standalone({n_prior})"
    print(
        f"AUDIT V9.1 BLIND INDEP RETRAIN: PASS | prior_locks={prior_tag} | blind_indep_locks={checked} | "
        f"total_locks={tot} | parity=0/96 | "
        f"CERT19={c19a['nom_sla']['mean']*100:.2f}%/{c19a['nom_async']['mean']*100:.2f}% "
        f"(3Str={c19a['stress3_sla']['mean']*100:.2f}%, Tight={c19a['tighten_sla']['mean']*100:.2f}%) | "
        f"REP20={r20a['nom_sla']['mean']*100:.2f}%/{r20a['nom_async']['mean']*100:.2f}% "
        f"(3Str={r20a['stress3_sla']['mean']*100:.2f}%, Tight={r20a['tighten_sla']['mean']*100:.2f}%) | "
        f"CombCP={cb_a['two_sided_95_cp_lb_pct']:.2f}% ({cb_a['clean_episodes']}/208)",
        flush=True,
    )
    return {
        "status": "PASS",
        "prior_locks": n_prior,
        "blind_indep_locks": checked,
        "total_locks": tot,
    }


if __name__ == "__main__":
    run_audit_v91_blind_indep_retrain()
