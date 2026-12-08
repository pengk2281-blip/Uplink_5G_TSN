"""Read-Only Cryptographic, Pre-Registration, & Scientific Consistency Audit for `v9.1` `CERT19` (`351` Prior + `12` CERT19 Locks)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.std_rl.v9_1_cert19_study import (
    CERT19_LOCK_PATH,
    CERT19_PROTOCOL_PATH,
    CERT19_RECEIPT_PATH,
    CERT19_SUMMARY_PATH,
    _required_cert19_pre_lock_inputs,
    detect_cert19_dual_boundaries,
    verify_all_351_prior_locks_untouched,
)
from tools.audit_v8_predvq_cert18 import run_audit_v8
from tools.verify_cleanroom_v9_1_cert19 import CERT19_CLEANROOM_PATH


def run_audit_v91_cert19() -> dict:
    run_audit_v8()
    prior = verify_all_351_prior_locks_untouched()
    assert prior["total_all_prior"] == 351

    lock_doc = json.loads(CERT19_LOCK_PATH.read_text(encoding="utf-8"))
    files = lock_doc["files"]
    for rel_p, exp_h in files.items():
        cur_h = sha256_file(ROOT / rel_p)
        if cur_h != exp_h:
            raise AssertionError(f"SHA-256 mismatch on locked CERT19 file {rel_p}: expected {exp_h}, got {cur_h}")

    prot_txt = CERT19_PROTOCOL_PATH.read_text(encoding="utf-8")
    for p in _required_cert19_pre_lock_inputs():
        cur_h = sha256_file(ROOT / p)
        if f"- `{p.as_posix()}`: `{cur_h}`" not in prot_txt:
            raise AssertionError(f"Post-lock modification detected for {p.as_posix()} against {CERT19_PROTOCOL_PATH}!")

    rec = json.loads(CERT19_RECEIPT_PATH.read_text(encoding="utf-8"))
    assert rec["status"] == "COMPLETED_ONCE"
    assert rec["slice"] == "cert[3000..3103]"
    assert rec["allow_cert"] is True
    assert rec["summary_sha256"] == sha256_file(CERT19_SUMMARY_PATH)

    s = json.loads(CERT19_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert s["slice"] == "cert[3000..3103]"
    assert s["n_episodes"] == 104
    assert s["allow_cert"] is True
    assert s["cross_language_parity_5arms"]["total_mismatches"] == 0

    cm6 = s["primary_confirmatory_family_holm_m6"]
    assert cm6["family_size_m"] == 6
    for hid, hobj in cm6["hypotheses"].items():
        assert "boot_p_raw_str" in hobj and "p_holm_str" in hobj and "exact_sign_p_fmt" in hobj, f"Missing dual p in {hid}"

    recomp_bnd = detect_cert19_dual_boundaries(s["panel_c_cert19_generalization_11regimes"], ref_arm="PredVQ_v9_1_Adapt")
    assert recomp_bnd == s["panel_c_dual_boundary_ledger"]

    if CERT19_CLEANROOM_PATH.exists():
        cr = json.loads(CERT19_CLEANROOM_PATH.read_text(encoding="utf-8"))
        assert cr["max_abs_deviation"] <= 1e-9 and cr["c99_vs_python_bit_identical"] is True

    pa = s["panel_a_cert19_16ue"]["PredVQ_v9_1_Adapt"]
    tot = prior["total_all_prior"] + len(files)
    print(
        f"AUDIT V9.1 CERT19: PASS | prior_locks={prior['total_all_prior']}/351 | cert19_locks={len(files)} | "
        f"total_locks={tot} | Holm_m6={cm6['n_passed']}/6 (ALL={cm6['ALL_V9_1_CERT19_CONFIRMATORY_PASS']}) | "
        f"PredVQ_v9_1_Adapt={pa['nom_sla']['mean']*100:.2f}%/{pa['nom_async']['mean']*100:.2f}% "
        f"(3Str={pa['stress3_sla']['mean']*100:.2f}%, Tight={pa['tighten_sla']['mean']*100:.2f}%)"
    )
    return {"status": "PASS", "prior_locks": prior["total_all_prior"], "cert19_locks": len(files), "total_locks": tot}


if __name__ == "__main__":
    run_audit_v91_cert19()
