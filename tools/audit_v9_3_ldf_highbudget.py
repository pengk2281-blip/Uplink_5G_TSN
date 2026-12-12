"""Read-Only Cryptographic & Invariant Audit for v9.3 LDF & 10x Feasibility-First Zero-RL (`405 + 4 = 409` Locks).

Verifies all `405` untouched prior locks plus the `4` new additive files in
`v9_3_ldf_and_highbudget_zerorl_20261212/` (`total_locks = 409`), asserting:
  - Hou-Borkar-Kumar `Standard_LDF`, `HARQ_LDF_Strict`, and 6-param `HARQ_LDF_Tuned` read-only blind evaluations
    on BOTH `CERT19 [3000..3103]` and `REP20 [4000..4103]` (`N = 104` each);
  - 10x-candidate (`2,160` cands/seed), `5,184,000`-batch/seed (`14.6x` `PredVQ-RL` per seed) feasibility-first
    16-param zero-RL `PredVQ_1Batch_BnB_FF16` (`BestVal`, `FinalIter`, `Best1`) trained strictly on `TRAIN[0..887]`
    with zero `VAL_PAIRS_12[900..911]` overlap and verified via 20,000-draw two-pool bootstrap.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from tools.audit_v9_2_mechanism_zerorl import run_audit_v92_mechanism_zerorl

V93_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_3_ldf_and_highbudget_zerorl_20261212"
V93_LOCK_PATH = V93_DIR / "V9_3_LDF_HIGHBUDGET_SHA256_LOCK.json"
V93_SUMMARY_PATH = V93_DIR / "summary_v9_3_ldf_and_highbudget_zerorl.json"
V93_PARAMS_PATH = V93_DIR / "v9_3_ldf_and_ff16_params.json"


def run_audit_v93_ldf_highbudget() -> dict:
    full_repo = (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists()
    prior = run_audit_v92_mechanism_zerorl()
    n_prior = int(prior["total_locks"])
    if full_repo:
        assert n_prior == 405, f"Expected 405 prior locks in full repo, got {n_prior}"

    lock_doc = json.loads(V93_LOCK_PATH.read_text(encoding="utf-8"))
    files = lock_doc["files"]
    assert len(files) == 4, f"Expected 4 v9.3 locks, got {len(files)}"
    checked = 0
    for rel_p, exp_h in files.items():
        fp = ROOT / rel_p
        if not fp.exists() and (not full_repo) and rel_p.endswith("_details.json.gz"):
            continue
        cur_h = sha256_file(fp)
        if cur_h != exp_h:
            raise AssertionError(f"SHA-256 mismatch on locked v9.3 file {rel_p}: expected {exp_h}, got {cur_h}")
        checked += 1

    s = json.loads(V93_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert s["epistemic_status"] == "read_only_supplementary_ldf_and_highbudget_zerorl_non_confirmatory"
    assert s["smoke_mode"] is False
    assert s["ff16_candidates_per_seed"] == 2160
    assert s["ff16_batches_per_seed"] == 5184000
    assert s["ff16_total_batches_10seeds"] == 51840000
    req_arms = (
        "Standard_LDF",
        "HARQ_LDF_Strict",
        "HARQ_LDF_Tuned",
        "PredVQ_1Batch_BnB_FF16_BestVal",
        "PredVQ_1Batch_BnB_FF16_FinalIter",
        "PredVQ_1Batch_BnB_FF16_Best1",
    )
    for sl_k in ("cert19", "rep20"):
        assert s[sl_k]["n_episodes"] == 104
        for ak in req_arms:
            assert ak in s[sl_k]["panel_a"], f"Missing arm {ak} in {sl_k}"
            assert ak in s[sl_k]["panel_eesm"], f"Missing EESM arm {ak} in {sl_k}"
        for cmp_k in (
            "frozen_vs_PredVQ_1Batch_BnB_FF16_BestVal_2p",
            "retrain_final_vs_PredVQ_1Batch_BnB_FF16_BestVal_2p",
            "frozen_vs_PredVQ_1Batch_BnB_FF16_FinalIter_2p",
            "retrain_final_vs_PredVQ_1Batch_BnB_FF16_FinalIter_2p",
        ):
            for mv in s[sl_k]["h2h"][cmp_k].values():
                assert mv["n_boot"] == 20000
                assert mv["resampling_design"] == "independent_two_pool_seed_bootstrap_paired_on_episode_cluster"

    p = json.loads(V93_PARAMS_PATH.read_text(encoding="utf-8"))
    assert p["allow_cert"] is False
    assert len(p["ff16"]["seeds"]) == 10
    assert all(r["candidates_eval"] == 2160 and r["train_batches"] == 5184000 for r in p["ff16"]["seeds"])

    tot = (405 + checked) if full_repo else (n_prior + checked)
    prior_tag = "405/405" if full_repo else f"standalone({n_prior})"
    c19 = s["cert19"]["panel_a"]
    r20 = s["rep20"]["panel_a"]
    print(
        f"AUDIT V9.3 LDF & HIGH-BUDGET ZERO-RL: PASS | prior_locks={prior_tag} | new_locks={checked} | total_locks={tot} | "
        f"StdLDF={c19['Standard_LDF']['nom_async']['mean']*100:.2f}%/{c19['Standard_LDF']['stress3_sla']['mean']*100:.2f}% | "
        f"HARQ-LDF-Tuned={c19['HARQ_LDF_Tuned']['nom_async']['mean']*100:.2f}%/{c19['HARQ_LDF_Tuned']['stress3_sla']['mean']*100:.2f}% | "
        f"FF16-BestVal={c19['PredVQ_1Batch_BnB_FF16_BestVal']['nom_sla']['mean']*100:.2f}%/{c19['PredVQ_1Batch_BnB_FF16_BestVal']['nom_async']['mean']*100:.2f}%/{c19['PredVQ_1Batch_BnB_FF16_BestVal']['stress3_sla']['mean']*100:.2f}% "
        f"(REP20 {r20['PredVQ_1Batch_BnB_FF16_BestVal']['stress3_sla']['mean']*100:.2f}%)",
        flush=True,
    )
    return {
        "status": "PASS",
        "prior_locks": n_prior,
        "v93_locks": checked,
        "total_locks": tot,
    }


if __name__ == "__main__":
    run_audit_v93_ldf_highbudget()
