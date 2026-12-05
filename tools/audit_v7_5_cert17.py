"""Read-Only Cryptographic & Scientific Consistency Audit for `v7.5` (`301` Prior + `v7.5` `CERT17` Locks)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.std_rl.v7_4_trainers_and_study import V74_QMIX_5S_BUNDLE, V74_RL_PARETO_BUNDLE
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import (
    V75_CLEANROOM_PATH,
    V75_LOCK_PATH,
    V75_PROTOCOL_PATH,
    V75_REPORT_PATH,
    V75_SUMMARY_PATH,
    V75_TAU_SENS_PATH,
    _required_v75_pre_lock_inputs,
    detect_generalization_boundaries,
    verify_all_301_prior_locks_untouched,
)


def run_audit_v75() -> dict:
    prior = verify_all_301_prior_locks_untouched()
    if prior["total"] != 301:
        raise AssertionError(f"Expected 301 prior locks, got {prior}")

    lock_doc = json.loads(V75_LOCK_PATH.read_text(encoding="utf-8"))
    files = lock_doc["files"]
    for rel_p, exp_h in files.items():
        cur_h = sha256_file(Path(rel_p))
        if cur_h != exp_h:
            raise AssertionError(f"SHA-256 mismatch on locked v7.5 file {rel_p}: expected {exp_h}, got {cur_h}")

    prot_txt = V75_PROTOCOL_PATH.read_text(encoding="utf-8")
    for p in _required_v75_pre_lock_inputs(V74_RL_PARETO_BUNDLE, V74_QMIX_5S_BUNDLE, V75_TAU_SENS_PATH):
        cur_h = sha256_file(p)
        if f"- `{p.as_posix()}`: `{cur_h}`" not in prot_txt:
            raise AssertionError(f"Post-lock modification detected for {p.as_posix()}!")

    s = json.loads(V75_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert s["evaluation_slice"] == "cert[2832..2895]"
    assert s["is_untouched_virgin_blind_cert"] is True
    assert s["zero_post_lock_edits"] is True
    assert s["zero_retraining_of_main_or_qmix_weights"] is True

    par = s["cross_language_parity_13arms"]
    assert par["n_arms_tested"] == 13 and par["total_mismatches"] == 0

    cm5 = s["primary_confirmatory_family_holm_m5"]
    assert cm5["family_size_m"] == 5
    for hid, hobj in cm5["hypotheses"].items():
        assert "boot_p_raw_str" in hobj and "p_holm_str" in hobj and "exact_sign_p_fmt" in hobj, f"Missing dual p in {hid}"
        assert hobj["exact_sign_p_fmt"] != "0.0"

    # Programmatic `S0-2` check: verify boundary ledger matches recomputed `Table II` boundaries & report never claims universal dominance
    recomp_bnd = detect_generalization_boundaries(s["panel_c_cert17_generalization_11regimes"])
    assert recomp_bnd == s["panel_c_programmatic_boundary_ledger"]
    rep_txt = V75_REPORT_PATH.read_text(encoding="utf-8")
    assert "在全部受限扩容" not in rep_txt and "wins in all regimes" not in rep_txt.lower()
    assert "eesm_bler20" in rep_txt and "FixedPLCPrio_LearnedRes" in rep_txt

    if V75_CLEANROOM_PATH.exists():
        rep = json.loads(V75_CLEANROOM_PATH.read_text(encoding="utf-8"))
        assert rep["max_abs_deviation"] <= 1e-6

    pa = s["panel_a_cert17_16ue"]
    print(
        f"AUDIT V7.5 CERT17: PASS | prior_locks={prior['total']}/301 | v75_locks={len(files)} | "
        f"total_locks={prior['total']+len(files)} | Holm_m5={cm5['n_passed']}/5 (ALL={cm5['ALL_V75_CERT17_CONFIRMATORY_PASS']}) | "
        f"Backstop={pa['HARQSlack_225p_VQ_Backstop']['nom_met']['mean']*100:.2f}%/{pa['HARQSlack_225p_VQ_Backstop']['async_timely']['mean']*100:.2f}% | "
        f"Raw={pa['HARQSlack_225p_VQ_Raw']['nom_met']['mean']*100:.2f}%/{pa['HARQSlack_225p_VQ_Raw']['async_timely']['mean']*100:.2f}%"
    )
    return {"status": "PASS", "prior_locks": prior["total"], "v75_locks": len(files)}


if __name__ == "__main__":
    run_audit_v75()
