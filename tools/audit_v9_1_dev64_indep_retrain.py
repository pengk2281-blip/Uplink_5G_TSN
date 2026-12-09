"""Read-Only Cryptographic & Scientific Consistency Audit for `v9.1` DEV64 Independent Retraining & 64-Draw Joint Perturbation (`384 + 3 = 387` Locks)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.std_rl.v9_1_dev64_indep_retrain_and_joint64 import (
    INDEP_RETRAIN_LOCK_PATH,
    INDEP_RETRAIN_SUMMARY_PATH,
    verify_all_384_prior_locks_untouched,
)
from tools.audit_v9_1_dev64_rl_attrib import run_audit_v91_dev64_rl_attrib


def run_audit_v91_dev64_indep_retrain() -> dict:
    full_repo = (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists()
    if full_repo:
        prior = verify_all_384_prior_locks_untouched()
        assert prior["total_all_prior"] == 384
        n_prior = 384
    else:
        att_r = run_audit_v91_dev64_rl_attrib()
        n_prior = att_r["total_locks"]

    omitted_weights = (
        "r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/v9_1_dev64_indep_retrain_10seeds.json"
    )
    lock_doc = json.loads(INDEP_RETRAIN_LOCK_PATH.read_text(encoding="utf-8"))
    files = lock_doc["files"]
    assert len(files) == 3
    checked = 0
    for rel_p, exp_h in files.items():
        if not full_repo and rel_p == omitted_weights and not (ROOT / rel_p).exists():
            continue
        cur_h = sha256_file(ROOT / rel_p)
        if cur_h != exp_h:
            raise AssertionError(
                f"SHA-256 mismatch on locked DEV64 indep-retrain file {rel_p}: expected {exp_h}, got {cur_h}"
            )
        checked += 1

    s = json.loads(INDEP_RETRAIN_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert s["slice"] == "dev[1016..1079]"
    assert s["allow_cert"] is False
    assert s["n_episodes"] == 64
    assert s["orig_seeds"] == [11, 22, 33, 44, 55, 66, 77, 88, 99, 110]
    assert s["indep_retrain_seeds"] == [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]
    assert len(set(s["indep_retrain_seeds"])) == 10
    assert set(s["orig_seeds"]).isdisjoint(set(s["indep_retrain_seeds"]))
    assert s["seeds_disjoint"] is True
    assert s["per_seed_permuted_train_episode_order"] is True
    assert s["indep_retrain_convergence"]["strict_100pct_val_seeds"] == "10/10"
    assert s["indep_retrain_convergence"]["zero_fallback_seeds"] == "10/10"

    weights_p = ROOT / omitted_weights
    frozen_p = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_dev104_20261208" / "v9_1_stage2_10seeds.json"
    if weights_p.exists():
        w_doc = json.loads(weights_p.read_text(encoding="utf-8"))
        assert w_doc["allow_cert"] is False
        assert w_doc["batches_per_seed"] == 355200
        assert w_doc["seeds"] == s["indep_retrain_seeds"]
        b_map = w_doc["checkpoints_best_val"]["predvq_v9_1_indep"]
        f_map = w_doc["checkpoints_final_iter"]["predvq_v9_1_indep"]
        m_map = w_doc["train_metadata"]
        assert len(b_map) == 10 and len(f_map) == 10 and len(m_map) == 10
        perm_prefixes = set()
        indep_vecs = []
        for sd in s["indep_retrain_seeds"]:
            sk = str(sd)
            vb, vf, md = b_map[sk], f_map[sk], m_map[sk]
            assert len(vb) == 256 and len(vf) == 256
            assert all(math.isfinite(float(x)) for x in vb) and all(math.isfinite(float(x)) for x in vf)
            assert md["zero_fallback_verified"] is True
            assert float(md["val5s_met"]) >= 0.9999
            pref = tuple(md["first_8_permuted_train_eps"])
            assert len(pref) == 8 and pref != tuple(range(8))
            perm_prefixes.add(pref)
            indep_vecs.append([float(x) for x in vb])
        assert len(perm_prefixes) == 10, "Each retrained seed must use a distinct shuffled episode permutation!"
        for i in range(10):
            for j in range(i + 1, 10):
                d_ij = math.sqrt(sum((a - b) ** 2 for a, b in zip(indep_vecs[i], indep_vecs[j])))
                assert d_ij > 1.0, f"Unexpected near-duplicate retrained seed weights ({i}, {j}): L2={d_ij}"
        if frozen_p.exists():
            fr_doc = json.loads(frozen_p.read_text(encoding="utf-8"))
            fr_map = fr_doc["checkpoints_best_val"]["predvq_v9_1"]
            for iv_vec in indep_vecs:
                for fr_vec in fr_map.values():
                    d_fr = math.sqrt(sum((a - float(b)) ** 2 for a, b in zip(iv_vec, fr_vec)))
                    assert d_fr > 1.0, f"Retrained weights unexpectedly close to frozen checkpoint: L2={d_fr}"

    j64 = s["joint_16const_random_20pct_perturbation_64draws"]
    assert j64["n_constants_simultaneously_perturbed"] == 16
    assert j64["n_random_draws"] == 64
    assert len(j64["draws"]) == 64
    exp_wilks = round(1.0 - (0.95 ** 64), 4)
    assert abs(float(j64["wilks_p95_coverage_prob"]) - exp_wilks) < 1e-9
    assert j64["wilks_p95_coverage_prob"] >= 0.96

    base_orig = s["indep_retrain_arms_dev64"]["PredVQ_v9_1_Orig_Adapt"]
    joint_metrics = ("nom_sla", "nom_async", "stress3_sla", "tighten_sla", "eesm_nom_async", "eesm_bler20_sla")
    p95_idx = min(63, max(0, int(math.ceil(0.95 * 64)) - 1))
    for dr in j64["draws"].values():
        mults = dr["multipliers"]
        assert len(mults) == 16 and all(0.80 - 1e-9 <= float(v) <= 1.20 + 1e-9 for v in mults.values())
    for mk in joint_metrics:
        b_pct = float(base_orig[mk]["mean"]) * 100.0
        d_vals = [float(dr["metrics_pct"][mk]) for dr in j64["draws"].values()]
        adiffs = sorted(abs(v - b_pct) for v in d_vals)
        assert abs(adiffs[-1] - float(j64["max_abs_deltas_pp"][f"max_abs_{mk}_delta_pp"])) <= 0.015
        assert abs(adiffs[p95_idx] - float(j64["p95_abs_deltas_pp"][f"p95_abs_{mk}_delta_pp"])) <= 0.015
    cm64 = j64["same_slice_comparator_margins_pp"]
    assert all(cm64["vs_Linear46_CEM"]["n_joint64_positive_margins"][mk] == 64 for mk in joint_metrics)
    assert all(cm64["vs_Lyap_CPPO_PID_FinalIter"]["n_joint64_positive_margins"][mk] == 64 for mk in joint_metrics)
    assert all(cm64["vs_Lyap_CPPO_PID_BestVal"]["n_joint64_positive_margins"][mk] == 64 for mk in joint_metrics)
    assert all(
        cm64["vs_Linear46_CPPO_BestVal"]["n_joint64_positive_margins"][mk] == 64
        for mk in ("nom_sla", "nom_async", "stress3_sla", "eesm_nom_async", "eesm_bler20_sla")
    )
    assert cm64["vs_Linear46_CPPO_BestVal"]["n_joint64_positive_margins"]["tighten_sla"] == 32
    assert all(
        cm64["vs_PredVQ_v8_Adapt"]["n_joint64_positive_margins"][mk] == 64
        for mk in ("nom_sla", "stress3_sla", "tighten_sla", "eesm_nom_async")
    )
    assert cm64["vs_PredVQ_v8_Adapt"]["n_joint64_positive_margins"]["nom_async"] == 0
    assert cm64["vs_PredVQ_v8_Adapt"]["n_joint64_positive_margins"]["eesm_bler20_sla"] == 0

    iv = s["paired_indep_vs_orig_dev64"]["Adapt_Indep_vs_Orig"]
    jm = j64["max_abs_deltas_pp"]
    cpp_b20 = s["cpp17_cross_stack_dev64"]["cpp_16ue_eesm_bler20"]
    tot = n_prior + checked
    prior_tag = "384/384" if full_repo else f"standalone({n_prior})"
    print(
        f"AUDIT V9.1 DEV64 INDEP RETRAIN & JOINT64: PASS | prior_locks={prior_tag} | indep_locks={checked} | total_locks={tot} | "
        f"Indep_vs_Orig(SLA/Asy/3Str/Tight)="
        f"{iv['nom_sla']['indep_mean_pct']:.2f}%({iv['nom_sla']['mean_diff_pp']:+.2f})/"
        f"{iv['nom_async']['indep_mean_pct']:.2f}%({iv['nom_async']['mean_diff_pp']:+.2f})/"
        f"{iv['stress3_sla']['indep_mean_pct']:.2f}%({iv['stress3_sla']['mean_diff_pp']:+.2f})/"
        f"{iv['tighten_sla']['indep_mean_pct']:.2f}%({iv['tighten_sla']['mean_diff_pp']:+.2f}) | "
        f"CPP17_EESM20(Indep/Orig)={cpp_b20['PredVQ_v9_1_IndepRetrain_Adapt']['sla_pct']:.2f}%/"
        f"{cpp_b20['PredVQ_v9_1_Orig_Adapt']['sla_pct']:.2f}% | "
        f"Joint64_max_abs_d(SLA/Asy/3Str/Tight/EESM20)="
        f"{jm['max_abs_nom_sla_delta_pp']:.2f}/{jm['max_abs_nom_async_delta_pp']:.2f}/"
        f"{jm['max_abs_stress3_sla_delta_pp']:.2f}/{jm['max_abs_tighten_sla_delta_pp']:.2f}/"
        f"{jm['max_abs_eesm_bler20_sla_delta_pp']:.2f} pp"
    )
    return {"status": "PASS", "prior_locks": n_prior, "indep_locks": checked, "total_locks": tot}


if __name__ == "__main__":
    run_audit_v91_dev64_indep_retrain()
