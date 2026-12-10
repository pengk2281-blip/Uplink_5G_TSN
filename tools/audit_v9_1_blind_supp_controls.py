"""Read-Only Cryptographic, Pre-Registration, & Statistical Audit for Blind Supplementary Controls (`392 + 5 = 397` Locks).

Runs the full `397/397` lock cascade in the complete repository, and automatically runs standalone
cryptographic + protocol + statistical verification (`4/4` packaged locks, excluding the large raw
details dump) when executed inside the lightweight double-blind review archive.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.std_rl.v9_1_blind_supp_controls_study import (
    BLIND_SUPP_LOCK_PATH,
    BLIND_SUPP_PROTOCOL_PATH,
    BLIND_SUPP_RECEIPT_PATH,
    BLIND_SUPP_SUMMARY_PATH,
    _required_blind_supp_pre_lock_inputs,
    verify_all_392_prior_locks_untouched,
)
from tools.audit_v9_1_blind_indep_retrain import run_audit_v91_blind_indep_retrain


def run_audit_v91_blind_supp_controls() -> dict:
    full_repo = (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists()
    if full_repo:
        prior = verify_all_392_prior_locks_untouched()
        assert prior["total_all_prior"] == 392
        n_prior = 392
    else:
        bi_r = run_audit_v91_blind_indep_retrain()
        n_prior = bi_r["total_locks"]

    lock_doc = json.loads((ROOT / BLIND_SUPP_LOCK_PATH).read_text(encoding="utf-8"))
    files = lock_doc["files"]
    assert len(files) == 5
    checked = 0
    for rel_p, exp_h in files.items():
        fp = ROOT / rel_p
        if not fp.exists():
            gz_p = fp.with_suffix(fp.suffix + ".gz")
            if gz_p.exists():
                with gzip.open(gz_p, "rb") as src_f, fp.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
            elif not full_repo and rel_p.endswith("_details.json"):
                continue
        cur_h = sha256_file(fp)
        if cur_h != exp_h:
            raise AssertionError(
                f"SHA-256 mismatch on locked blind supp-controls file {rel_p}: expected {exp_h}, got {cur_h}"
            )
        checked += 1

    prot_txt = (ROOT / BLIND_SUPP_PROTOCOL_PATH).read_text(encoding="utf-8")
    for p in _required_blind_supp_pre_lock_inputs():
        if not full_repo and not (ROOT / p).exists():
            continue
        cur_h = sha256_file(ROOT / p)
        if f"- `{p.as_posix()}`: `{cur_h}`" not in prot_txt:
            raise AssertionError(f"Post-lock modification detected for {p.as_posix()} against {BLIND_SUPP_PROTOCOL_PATH}!")

    rec = json.loads((ROOT / BLIND_SUPP_RECEIPT_PATH).read_text(encoding="utf-8"))
    assert rec["status"] == "COMPLETED_ONCE"
    assert rec["slices"] == ["cert[3000..3103]", "cert[4000..4103]"]
    assert rec["n_episodes_per_slice"] == 104
    assert rec["allow_cert"] is True
    assert rec["summary_sha256"] == sha256_file(ROOT / BLIND_SUPP_SUMMARY_PATH)

    s = json.loads((ROOT / BLIND_SUPP_SUMMARY_PATH).read_text(encoding="utf-8"))
    assert s["smoke_mode"] is False
    assert s["epistemic_status"] == "read_only_supplementary_controls_non_confirmatory"
    assert s["allow_cert"] is True
    assert s["n_episodes_per_slice"] == 104
    assert float(s["zero_rl_bnb_hyperparams_train_calibrated"]["runtime_override_pct"]) == 0.0

    req_arms = (
        "Linear46_CPPO_BestVal",
        "Linear46_CPPO_FinalIter",
        "PredVQ_1Batch_BnB",
        "PredVQ_2Batch_BnB",
        "Causal_3Batch_RHC_LP",
    )
    for sl_key in ("cert19", "rep20"):
        pa = s[sl_key]["panel_a_16ue"]
        for a in req_arms:
            assert a in pa, f"Missing {a} in {sl_key}.panel_a_16ue"
        assert s[sl_key]["non_causal_oracle_in_dist"]["non_causal_not_deployable"] is True
        h2h = s[sl_key]["paired_h2h"]
        for k_h, obj_h in h2h.items():
            assert "boot_p_raw_str" in obj_h and "exact_sign_p_fmt" in obj_h, f"Missing dual stats in {sl_key}.{k_h}"

    c19 = s["cert19"]
    l19 = c19["panel_a_16ue"]["Linear46_CPPO_BestVal"]
    b19 = c19["panel_a_16ue"]["PredVQ_1Batch_BnB"]
    o19 = c19["non_causal_oracle_in_dist"]
    tot = (392 + checked) if full_repo else (n_prior + checked)
    prior_tag = "392/392" if full_repo else f"standalone({n_prior})"
    print(
        f"AUDIT V9.1 BLIND SUPP CONTROLS: PASS | prior_locks={prior_tag} | supp_locks={checked} | "
        f"total_locks={tot} | CERT19 Lin46-CPPO={l19['nom_async']['mean']*100:.2f}%/{l19['stress3_sla']['mean']*100:.2f}% | "
        f"PredVQ-1B-BnB={b19['nom_async']['mean']*100:.2f}%/{b19['stress3_sla']['mean']*100:.2f}% | "
        f"Oracle={o19['nom_async']['mean']*100:.2f}%",
        flush=True,
    )
    return {
        "status": "PASS",
        "prior_locks": n_prior,
        "supp_locks": checked,
        "total_locks": tot,
    }


if __name__ == "__main__":
    run_audit_v91_blind_supp_controls()
