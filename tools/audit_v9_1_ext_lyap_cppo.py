"""Read-Only Cryptographic, Pre-Registration, & Scientific Consistency Audit for `Lyap-CPPO-PID` (`370` Prior + `9` Ext = `379` Locks).

Runs the full `379/379` lock cascade in the complete repository, and automatically runs standalone
cryptographic + protocol + statistical verification (`8/8` packaged `ext_lyap_cppo` locks, excluding the
large raw blind details dump) when executed inside the lightweight double-blind review archive.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.std_rl.v9_1_ext_lyap_cppo_study import (
    EXT_BLIND_SUMMARY_PATH,
    EXT_LOCK_PATH,
    EXT_PROTOCOL_PATH,
    EXT_RECEIPT_PATH,
    _required_ext_pre_lock_inputs,
    verify_all_370_prior_locks_untouched,
)
from tools.audit_v9_1_cert19 import restore_v9_gzipped_details_if_missing, run_audit_v91_cert19
from tools.audit_v9_1_rep20 import run_audit_v91_rep20


def run_audit_v91_ext_lyap_cppo() -> dict:
    full_repo = (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists()
    if full_repo:
        restore_v9_gzipped_details_if_missing()
        prior = verify_all_370_prior_locks_untouched()
        assert prior["total_all_prior"] == 370
        n_prior = prior["total_all_prior"]
    else:
        c19_r = run_audit_v91_cert19()
        r20_r = run_audit_v91_rep20()
        n_prior = c19_r["total_locks"] + r20_r["rep20_locks"]

    lock_doc = json.loads((ROOT / EXT_LOCK_PATH).read_text(encoding="utf-8"))
    files = lock_doc["files"]
    n_ext_checked = 0
    for rel_p, exp_h in files.items():
        if not full_repo and rel_p.endswith("_blind_details.json") and not (ROOT / rel_p).exists():
            continue
        cur_h = sha256_file(ROOT / rel_p)
        if cur_h != exp_h:
            raise AssertionError(f"SHA-256 mismatch on locked ext_lyap_cppo file {rel_p}: expected {exp_h}, got {cur_h}")
        n_ext_checked += 1

    prot_txt = (ROOT / EXT_PROTOCOL_PATH).read_text(encoding="utf-8")
    for p in _required_ext_pre_lock_inputs():
        if not full_repo and not (ROOT / p).exists():
            continue
        cur_h = sha256_file(ROOT / p)
        if f"- `{p.as_posix()}`: `{cur_h}`" not in prot_txt:
            raise AssertionError(f"Post-lock modification detected for {p.as_posix()} against {EXT_PROTOCOL_PATH}!")

    rec = json.loads((ROOT / EXT_RECEIPT_PATH).read_text(encoding="utf-8"))
    assert rec["status"] == "COMPLETED_ONCE"
    assert rec["slices"] == ["cert[3000..3103]", "cert[4000..4103]"]
    assert rec["n_episodes_per_slice"] == 104
    assert rec["allow_cert"] is True
    assert rec["summary_sha256"] == sha256_file(ROOT / EXT_BLIND_SUMMARY_PATH)

    s = json.loads((ROOT / EXT_BLIND_SUMMARY_PATH).read_text(encoding="utf-8"))
    assert s["baseline_name"] == "Lyap_CPPO_PID"
    assert s["runtime_override_pct"] == 0.0
    assert s["num_active_params"] == 293
    assert s["cpp17_regression_vs_locked_v91_verified"] is True
    assert s["cross_language_parity_6arms"]["n_arms_tested"] == 6
    assert s["cross_language_parity_6arms"]["total_snapshot_checks"] == 288
    assert s["cross_language_parity_6arms"]["total_mismatches"] == 0

    for sl_key in ("cert19", "rep20"):
        h2h = s[sl_key]["paired_h2h_predvq_v9_1_vs_lyap_cppo_pid"]
        for k_h, obj_h in h2h.items():
            assert "boot_p_raw_str" in obj_h and "exact_sign_p_fmt" in obj_h, f"Missing dual stats in {sl_key}.{k_h}"

    pa19 = s["cert19"]["panel_a_16ue"]["Lyap_CPPO_PID"]
    pa20 = s["rep20"]["panel_a_16ue"]["Lyap_CPPO_PID"]
    tot = (370 + n_ext_checked) if full_repo else (n_prior + n_ext_checked)
    prior_tag = "370/370" if full_repo else f"standalone({n_prior})"
    print(
        f"AUDIT V9.1 EXT LYAP-CPPO-PID: PASS | prior_locks={prior_tag} | ext_locks={n_ext_checked} | "
        f"total_locks={tot} | parity_6arms=0/288 | "
        f"CERT19_Lyap={pa19['nom_sla']['mean']*100:.2f}%/{pa19['nom_async']['mean']*100:.2f}% "
        f"(3Str={pa19['stress3_sla']['mean']*100:.2f}%, Tight={pa19['tighten_sla']['mean']*100:.2f}%) | "
        f"REP20_Lyap={pa20['nom_sla']['mean']*100:.2f}%/{pa20['nom_async']['mean']*100:.2f}% "
        f"(3Str={pa20['stress3_sla']['mean']*100:.2f}%, Tight={pa20['tighten_sla']['mean']*100:.2f}%)"
    )
    return {"status": "PASS", "prior_locks": n_prior, "ext_locks": n_ext_checked, "total_locks": tot}


if __name__ == "__main__":
    run_audit_v91_ext_lyap_cppo()
