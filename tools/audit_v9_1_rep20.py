"""Read-Only Cryptographic, Pre-Registration, & Scientific Consistency Audit for `v9.1` `REP20` (`365` Prior + `5` REP20 = `370` Locks).

Runs the full `370/370` cascade in the complete repository, and automatically runs standalone `REP20`
cryptographic + protocol + statistical verification (`4/4` packaged `REP20` locks, excluding the large raw details dump)
when executed inside the lightweight double-blind review archive.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.std_rl.v9_1_rep20_replication_study import (
    REP20_LOCK_PATH,
    REP20_PROTOCOL_PATH,
    REP20_RECEIPT_PATH,
    REP20_SUMMARY_PATH,
    _required_rep20_pre_lock_inputs,
    verify_all_365_prior_locks_untouched,
)


from tools.audit_v9_1_cert19 import restore_v9_gzipped_details_if_missing


def run_audit_v91_rep20() -> dict:
    full_repo = (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists()
    if full_repo:
        restore_v9_gzipped_details_if_missing()
        prior = verify_all_365_prior_locks_untouched()
        assert prior["total_all_prior"] == 365
        n_prior = prior["total_all_prior"]
    else:
        n_prior = 0

    lock_doc = json.loads((ROOT / REP20_LOCK_PATH).read_text(encoding="utf-8"))
    files = lock_doc["files"]
    n_rep_checked = 0
    for rel_p, exp_h in files.items():
        if not full_repo and rel_p.endswith("_full_details.json") and not (ROOT / rel_p).exists():
            continue
        cur_h = sha256_file(ROOT / rel_p)
        if cur_h != exp_h:
            raise AssertionError(f"SHA-256 mismatch on locked REP20 file {rel_p}: expected {exp_h}, got {cur_h}")
        n_rep_checked += 1

    prot_txt = (ROOT / REP20_PROTOCOL_PATH).read_text(encoding="utf-8")
    for p in _required_rep20_pre_lock_inputs():
        if not full_repo and not (ROOT / p).exists():
            continue
        cur_h = sha256_file(ROOT / p)
        if f"- `{p.as_posix()}`: `{cur_h}`" not in prot_txt:
            raise AssertionError(f"Post-lock modification detected for {p.as_posix()} against {REP20_PROTOCOL_PATH}!")

    rec = json.loads((ROOT / REP20_RECEIPT_PATH).read_text(encoding="utf-8"))
    assert rec["status"] == "COMPLETED_ONCE"
    assert rec["slice"] == "cert[4000..4103]"
    assert rec["allow_cert"] is True
    assert rec["summary_sha256"] == sha256_file(ROOT / REP20_SUMMARY_PATH)

    s = json.loads((ROOT / REP20_SUMMARY_PATH).read_text(encoding="utf-8"))
    assert s["slice"] == "cert[4000..4103]"
    assert s["n_episodes"] == 104
    assert s["allow_cert"] is True
    assert s["cross_language_parity_5arms"]["total_mismatches"] == 0

    cm5 = s["primary_replication_family_holm_m5"]
    assert cm5["family_size_m"] == 5
    for hid, hobj in cm5["hypotheses"].items():
        assert "boot_p_raw_str" in hobj and "p_holm_str" in hobj and "exact_sign_p_fmt" in hobj, f"Missing dual p in {hid}"

    pa = s["panel_a_rep20_16ue"]["PredVQ_v9_1_Adapt"]
    en = s["panel_eesm_rep20_python"]["eesm_nom"]["PredVQ_v9_1_Adapt"]
    tot = n_prior + n_rep_checked
    prior_tag = f"{n_prior}/365" if full_repo else "standalone"
    print(
        f"AUDIT V9.1 REP20: PASS | prior_locks={prior_tag} | rep20_locks={n_rep_checked} | "
        f"total_locks={tot} | Holm_m5={cm5['n_passed']}/5 (ALL={cm5['ALL_V9_1_REP20_REPLICATION_PASS']}) | "
        f"PredVQ_v9_1_Adapt={pa['nom_sla']['mean']*100:.2f}%/{pa['nom_async']['mean']*100:.2f}% "
        f"(3Str={pa['stress3_sla']['mean']*100:.2f}%, Tight={pa['tighten_sla']['mean']*100:.2f}%, "
        f"EESM-Nom={en['async_timely']['mean']*100:.2f}%)"
    )
    return {"status": "PASS", "prior_locks": n_prior, "rep20_locks": n_rep_checked, "total_locks": tot}


if __name__ == "__main__":
    run_audit_v91_rep20()
