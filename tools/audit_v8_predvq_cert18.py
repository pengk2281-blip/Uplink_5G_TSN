"""Read-Only Cryptographic, Pre-Registration, & Scientific Consistency Audit for `v8` (`313` Prior + `v8` `CERT18` Locks)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.std_rl.v8_cert18_core_and_study import (
    V8_CLEANROOM_PATH,
    V8_LOCK_PATH,
    V8_PROTOCOL_PATH,
    V8_REPORT_PATH,
    V8_STAGE1_BUNDLE,
    V8_STAGE2_BUNDLE,
    V8_SUMMARY_PATH,
    _required_v8_pre_lock_inputs,
    detect_v8_boundaries,
    verify_all_313_prior_locks_untouched,
)
from tools.audit_v7_6_fortification import run_audit_v76


def _resolve_repo_path(raw_p: str) -> Path:
    p = Path(raw_p)
    if p.exists():
        return p
    norm = raw_p.replace("\\", "/")
    if "/r20_6g_tsn/" in norm:
        cand = ROOT / ("r20_6g_tsn/" + norm.split("/r20_6g_tsn/", 1)[1])
        if cand.exists():
            return cand
    return ROOT / norm


def run_audit_v8() -> dict:
    run_audit_v76()
    prior = verify_all_313_prior_locks_untouched()
    if prior["total"] != 313:
        raise AssertionError(f"Expected 313 prior locks, got {prior}")

    lock_doc = json.loads(V8_LOCK_PATH.read_text(encoding="utf-8"))
    files = lock_doc["files"]
    for rel_p, exp_h in files.items():
        cur_h = sha256_file(_resolve_repo_path(rel_p))
        if cur_h != exp_h:
            raise AssertionError(f"SHA-256 mismatch on locked v8 file {rel_p}: expected {exp_h}, got {cur_h}")

    prot_txt = V8_PROTOCOL_PATH.read_text(encoding="utf-8")
    for p in _required_v8_pre_lock_inputs(V8_STAGE1_BUNDLE, V8_STAGE2_BUNDLE):
        cur_h = sha256_file(p)
        rel_posix = p.resolve().relative_to(ROOT.resolve()).as_posix() if p.is_absolute() else p.as_posix()
        if f"{rel_posix}`: `{cur_h}`" not in prot_txt:
            raise AssertionError(f"Post-lock modification detected for {rel_posix}!")

    s = json.loads(V8_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert s["smoke_mode"] is False
    assert s["evaluation_slice"] == "cert[2896..2999]"
    assert s["n_episodes"] == 104
    assert s["is_untouched_virgin_blind_cert"] is True
    assert s["zero_post_lock_edits"] is True

    par = s["cross_language_parity_8arms"]
    assert par["n_arms_tested"] >= 8 and par["total_mismatches"] == 0

    pa = s["panel_a_cert18_16ue"]
    assert pa["PredVQ_RL_Adapt"]["batch_override_frac"] == 0.0

    cm6 = s["primary_confirmatory_family_holm_m6"]
    assert cm6["family_size_m"] == 6
    for hid, hobj in cm6["hypotheses"].items():
        assert "boot_p_raw_str" in hobj and "p_holm_str" in hobj and "exact_sign_p_fmt" in hobj, f"Missing dual p in {hid}"

    recomp_bnd = detect_v8_boundaries(s["panel_c_cert18_generalization_11regimes"], ref_arm="PredVQ_RL_Adapt")
    assert recomp_bnd == s["panel_c_programmatic_boundary_ledger"]

    rep_txt = V8_REPORT_PATH.read_text(encoding="utf-8")
    assert "wins in all regimes" not in rep_txt.lower()

    if V8_CLEANROOM_PATH.exists():
        cr = json.loads(V8_CLEANROOM_PATH.read_text(encoding="utf-8"))
        assert cr["max_abs_deviation"] <= 1e-6

    tot_locks = prior["total"] + len(files)
    print(
        f"AUDIT V8 CERT18: PASS | prior_locks={prior['total']}/313 | v8_locks={len(files)} | "
        f"total_locks={tot_locks} | Holm_m6={cm6['n_passed']}/6 (ALL={cm6['ALL_V8_CERT18_CONFIRMATORY_PASS']}) | "
        f"PredVQ_Adapt={pa['PredVQ_RL_Adapt']['nom_met']['mean']*100:.2f}%/{pa['PredVQ_RL_Adapt']['async_timely']['mean']*100:.2f}% "
        f"(BLER20={pa['PredVQ_RL_Adapt']['bler20_met']['mean']*100:.2f}%, ovr=0.00%)"
    )
    return {"status": "PASS", "prior_locks": prior["total"], "v8_locks": len(files), "total_locks": tot_locks}


if __name__ == "__main__":
    run_audit_v8()
