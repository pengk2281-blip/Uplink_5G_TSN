r"""v9.1 Post-CERT19 Red-Team Reviewer Fortification (`DEV64 [1016..1079]` ONLY, `allow_cert=False`, ZERO Retrain).

Strictly additive — ZERO modifications to any `363/363` locked files (`v4..v9.1-cert19`) and ZERO access to `cert`!
Answers three specific reviewer attribution, sensitivity, & comparator questions on `DEV64 [1016..1079]` (`N = 64`, `10` frozen seeds):
  1. Hyperparameter Sensitivity of ALL 16 Fixed Deployment Observer/PredVQ Constants (`±20%` Joint Perturbations)
     WITH Same-Slice Head-to-Head Comparators (`PredVQ_v8_Adapt`, `LinearIdxV91_46p`, `NoVQ_lam6_Raw`):
     - `Base_v91`: frozen `V91_FROZEN_ARCH`
     - `Sens_Thresh_Minus20` (all 8 threshold/span/cap constants shifted 20% toward earlier/wider activation)
     - `Sens_Thresh_Plus20` (all 8 threshold/span/cap constants shifted 20% toward later/tighter activation)
     - `Sens_Gain_Minus20` (all 8 PredVQ & observer gain/exponent constants `-20%`)
     - `Sens_Gain_Plus20` (all 8 PredVQ & observer gain/exponent constants `+20%`)
     - `PredVQ_v8_Adapt` (frozen unconditioned-risk predecessor/ablation on the exact same `DEV64` episodes)
     - `LinearIdxV91_46p` (frozen equal-pool 46-param linear RL baseline on the exact same `DEV64` episodes)
  2. Clean 2x2 Orthogonal Attribution of VQ-in-Scoring vs. VQ-in-Link-Adaptation (`enable_la_vq_term`) +
     Pure 1-Step Survival Drift (`PredVQ_Adapt_Eta0`, `eta_pred=0.0` vs `0.15`):
     - `NoVQ_lam6_Raw`, `NoVQ_lam6_Plus_VQLA`, `PredVQ_s0_NoVQLA`, `PredVQ_s0_Full`,
       `PredVQ_Adapt_NoVQLA`, `PredVQ_Adapt_Eta0`, `Base_v91` (`PredVQ_Adapt_Full`)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import SeedSplitConfig, make_v4_cell_config, sha256_file
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import _run_c8_regime_eps
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10 as SEEDS_10, IN_DIST_REGIMES
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import clustered_mean_ci95
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel
from r20_6g_tsn.std_rl.v8_baselines_and_c99 import PredVQv8NativeC99Policy
from r20_6g_tsn.std_rl.v8_cert18_core_and_study import V8_STAGE2_BUNDLE, _run_episode_indep_eesm_v8
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import LinearIdxV91Policy, PredVQv91NativeC99Policy
from r20_6g_tsn.std_rl.v9_1_cert19_study import CERT19_LOCK_PATH, verify_all_351_prior_locks_untouched
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH, V91_STAGE2_BUNDLE
from r20_6g_tsn.std_rl.v9_1_predvq_core import V91ArchConfig

FORT_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_redteam_fortification_20261208"
FORT_SUMMARY_PATH = FORT_DIR / "summary_v9_1_fortification_dev64.json"
FORT_LOCK_PATH = FORT_DIR / "V9_1_FORTIFICATION_SHA256_LOCK.json"

DEV64_EPS: Tuple[int, ...] = tuple(range(1016, 1080))
SHIFT_4: Tuple[str, ...] = (
    "imp_high_bler_20pct",
    "phy_olla_inspired_shock",
    "ns_bler_recover_28pct_10s",
    "ood_sla_tighten_pure",
)


def build_sensitivity_archs() -> Dict[str, V91ArchConfig]:
    b = V91_FROZEN_ARCH
    return {
        "Base_v91": b,
        "Sens_Thresh_Minus20": replace(
            b,
            cusum_h=round(b.cusum_h * 0.80, 4),
            cusum_max=round(b.cusum_max * 1.20, 4),
            avg_la_thresh_db=round(b.avg_la_thresh_db * 0.80, 4),
            vt_la_thresh_db=round(b.vt_la_thresh_db * 0.80, 4),
            debt_risk_deadband=round(b.debt_risk_deadband * 0.80, 4),
            budget_r_safe=round(b.budget_r_safe * 1.20, 4),
            budget_frac_start=round(b.budget_frac_start * 0.80, 4),
            budget_frac_span=round(b.budget_frac_span * 0.80, 4),
        ),
        "Sens_Thresh_Plus20": replace(
            b,
            cusum_h=round(b.cusum_h * 1.20, 4),
            cusum_max=round(b.cusum_max * 0.80, 4),
            avg_la_thresh_db=round(b.avg_la_thresh_db * 1.20, 4),
            vt_la_thresh_db=round(b.vt_la_thresh_db * 1.20, 4),
            debt_risk_deadband=round(b.debt_risk_deadband * 1.20, 4),
            budget_r_safe=round(b.budget_r_safe * 0.80, 4),
            budget_frac_start=min(0.85, round(b.budget_frac_start * 1.20, 4)),
            budget_frac_span=round(b.budget_frac_span * 1.20, 4),
        ),
        "Sens_Gain_Minus20": replace(
            b,
            contract_weight_exp=round(b.contract_weight_exp * 0.80, 4),
            pert_coef=round(b.pert_coef * 0.80, 4),
            eta_pred=round(b.eta_pred * 0.80, 4),
            cusum_slope=round(b.cusum_slope * 0.80, 4),
            avg_la_gain=round(b.avg_la_gain * 0.80, 4),
            vt_la_gain=round(b.vt_la_gain * 0.80, 4),
            debt_risk_coef=round(b.debt_risk_coef * 0.80, 4),
            budget_lin_gain=round(b.budget_lin_gain * 0.80, 4),
        ),
        "Sens_Gain_Plus20": replace(
            b,
            contract_weight_exp=round(b.contract_weight_exp * 1.20, 4),
            pert_coef=round(b.pert_coef * 1.20, 4),
            eta_pred=round(b.eta_pred * 1.20, 4),
            cusum_slope=round(b.cusum_slope * 1.20, 4),
            avg_la_gain=round(b.avg_la_gain * 1.20, 4),
            vt_la_gain=round(b.vt_la_gain * 1.20, 4),
            debt_risk_coef=round(b.debt_risk_coef * 1.20, 4),
            budget_lin_gain=round(b.budget_lin_gain * 1.20, 4),
        ),
    }


def _eval_worker(args: tuple) -> tuple:
    arm_nm, seed, pol_kind, theta, mode, fixed_s, arch, la_vq, force_novq_la = args
    assert max(DEV64_EPS) < 2000, "Strictly DEV64 only!"
    sc = SeedSplitConfig()
    if pol_kind == "v8":
        pol = PredVQv8NativeC99Policy(theta, name=f"{arm_nm}_s{seed}", mode="pred_vq", fixed_risk_s=None)
    elif pol_kind == "lin91":
        pol = LinearIdxV91Policy(theta, name=f"{arm_nm}_s{seed}", arch=V91_FROZEN_ARCH)
    else:
        pol = PredVQv91NativeC99Policy(
            theta,
            name=f"{arm_nm}_s{seed}",
            mode=mode,
            fixed_risk_s=fixed_s,
            arch=arch,
            enable_la_vq_term=la_vq,
        )
        if force_novq_la:
            pol.frontend.enable_la_vq_term = True

    base_cfg = make_v4_cell_config()
    nom_m, nom_a, nom_w = [], [], []
    for rg in IN_DIST_REGIMES:
        _, rows = _run_c8_regime_eps(rg, pol, "dev", DEV64_EPS, False, base_cfg, sc)
        for rw in rows:
            nom_m.append(float(rw["met"]))
            nom_a.append(float(rw["async"]))
            nom_w.append(float(rw["wue"]))

    sh_m: Dict[str, List[float]] = {}
    for rg in SHIFT_4:
        _, rows = _run_c8_regime_eps(rg, pol, "dev", DEV64_EPS, False, base_cfg, sc)
        sh_m[rg] = [float(rw["met"]) for rw in rows]

    enom_a = []
    for ep in DEV64_EPS:
        ce, che = make_indep_eesm_cfg_and_channel("eesm_nom", "dev", ep)
        r = _run_episode_indep_eesm_v8("dev", ep, ce, pol, sc, che, False)
        enom_a.append(float(r.class_timely_rate["async_event"]))

    eb20_m, eb20_a = [], []
    for ep in DEV64_EPS:
        ce, che = make_indep_eesm_cfg_and_channel("eesm_bler20", "dev", ep)
        r = _run_episode_indep_eesm_v8("dev", ep, ce, pol, sc, che, False)
        eb20_m.append(1.0 if r.all_protected_slas_met else 0.0)
        eb20_a.append(float(r.class_timely_rate["async_event"]))

    return arm_nm, seed, {
        "nom_m": nom_m,
        "nom_a": nom_a,
        "nom_w": nom_w,
        "b20": sh_m["imp_high_bler_20pct"],
        "oll": sh_m["phy_olla_inspired_shock"],
        "r10": sh_m["ns_bler_recover_28pct_10s"],
        "tight": sh_m["ood_sla_tighten_pure"],
        "enom_a": enom_a,
        "eb20_m": eb20_m,
        "eb20_a": eb20_a,
    }


def _agg_arm(by_seed: Dict[int, dict]) -> dict:
    n_ep = len(DEV64_EPS)
    seeds = sorted(by_seed.keys())

    def _mat_3x(key: str) -> List[List[float]]:
        out = []
        for s in seeds:
            v = by_seed[s][key]
            out.append([(v[i] + v[i + n_ep] + v[i + 2 * n_ep]) / 3.0 for i in range(n_ep)])
        return out

    def _mat_1x(key: str) -> List[List[float]]:
        return [by_seed[s][key] for s in seeds]

    m_s3 = [
        [(by_seed[s]["b20"][i] + by_seed[s]["oll"][i] + by_seed[s]["r10"][i]) / 3.0 for i in range(n_ep)]
        for s in seeds
    ]
    return {
        "nom_sla": clustered_mean_ci95(_mat_3x("nom_m"), seed=901),
        "nom_async": clustered_mean_ci95(_mat_3x("nom_a"), seed=902),
        "nom_wue": clustered_mean_ci95(_mat_3x("nom_w"), seed=903),
        "stress3_sla": clustered_mean_ci95(m_s3, seed=904),
        "bler20_sla": clustered_mean_ci95(_mat_1x("b20"), seed=905),
        "olla_sla": clustered_mean_ci95(_mat_1x("oll"), seed=906),
        "recov10s_sla": clustered_mean_ci95(_mat_1x("r10"), seed=907),
        "tighten_sla": clustered_mean_ci95(_mat_1x("tight"), seed=908),
        "eesm_nom_async": clustered_mean_ci95(_mat_1x("enom_a"), seed=909),
        "eesm_bler20_sla": clustered_mean_ci95(_mat_1x("eb20_m"), seed=910),
        "eesm_bler20_async": clustered_mean_ci95(_mat_1x("eb20_a"), seed=911),
    }


def run_dev64_fortification(workers: int = 56, reuse_existing_arms: bool = False) -> dict:
    t0 = time.perf_counter()
    prior351 = verify_all_351_prior_locks_untouched()
    assert prior351["total_all_prior"] == 351
    c19_locks = json.loads((ROOT / CERT19_LOCK_PATH).read_text(encoding="utf-8"))["files"]
    for rp, eh in c19_locks.items():
        assert sha256_file(ROOT / rp) == eh, f"SHA-256 mismatch on {rp}"
    assert len(c19_locks) == 12

    s2_doc = json.loads((ROOT / V91_STAGE2_BUNDLE).read_text(encoding="utf-8"))
    b91 = s2_doc["checkpoints_best_val"]
    lin91 = s2_doc["linear_v9_1_46p_checkpoints"]
    v8b = json.loads((ROOT / V8_STAGE2_BUNDLE).read_text(encoding="utf-8"))["checkpoints_best_val"]
    sens_archs = build_sensitivity_archs()
    eta0_arch = replace(V91_FROZEN_ARCH, eta_pred=0.0)

    existing_agg: Dict[str, dict] = {}
    prev_wall = 0.0
    if reuse_existing_arms and FORT_SUMMARY_PATH.exists():
        prev_doc = json.loads(FORT_SUMMARY_PATH.read_text(encoding="utf-8"))
        existing_agg = dict(prev_doc.get("arms", {}))
        prev_wall = float(prev_doc.get("wall_seconds", 0.0))

    all_job_specs = []
    for s_nm, s_arch in sens_archs.items():
        for sd in SEEDS_10:
            all_job_specs.append((s_nm, sd, "v91", b91["predvq_v9_1"][str(sd)], "pred_vq", None, s_arch, True, False))
    for sd in SEEDS_10:
        th_p = b91["predvq_v9_1"][str(sd)]
        th_n = b91["novq_v9_1_lam6.0"][str(sd)]
        all_job_specs.append(("NoVQ_lam6_Raw", sd, "v91", th_n, "no_vq", 0.0, V91_FROZEN_ARCH, False, False))
        all_job_specs.append(("NoVQ_lam6_Plus_VQLA", sd, "v91", th_n, "no_vq", 0.0, V91_FROZEN_ARCH, True, True))
        all_job_specs.append(("PredVQ_s0_NoVQLA", sd, "v91", th_p, "pred_vq", 0.0, V91_FROZEN_ARCH, False, False))
        all_job_specs.append(("PredVQ_s0_Full", sd, "v91", th_p, "pred_vq", 0.0, V91_FROZEN_ARCH, True, False))
        all_job_specs.append(("PredVQ_Adapt_NoVQLA", sd, "v91", th_p, "pred_vq", None, V91_FROZEN_ARCH, False, False))
        all_job_specs.append(("PredVQ_Adapt_Eta0", sd, "v91", th_p, "pred_vq", None, eta0_arch, True, False))
        all_job_specs.append(("PredVQ_v8_Adapt", sd, "v8", v8b["predvq_ms"][str(sd)], "pred_vq", None, V91_FROZEN_ARCH, True, False))
        all_job_specs.append(("LinearIdxV91_46p", sd, "lin91", lin91[str(sd)], "pred_vq", None, V91_FROZEN_ARCH, True, False))

    jobs = [jb for jb in all_job_specs if jb[0] not in existing_agg]
    raw_by_arm: Dict[str, Dict[int, dict]] = {}
    if jobs:
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_eval_worker, jb) for jb in jobs]
            for f in as_completed(futs):
                arm_nm, sd, res = f.result()
                raw_by_arm.setdefault(arm_nm, {})[sd] = res

    agg = dict(existing_agg)
    for arm_nm, smap in raw_by_arm.items():
        agg[arm_nm] = _agg_arm(smap)

    base = agg["Base_v91"]
    sens_keys = ("Base_v91", "Sens_Thresh_Minus20", "Sens_Thresh_Plus20", "Sens_Gain_Minus20", "Sens_Gain_Plus20")
    max_deltas = {
        "max_abs_nom_sla_delta_pp": round(max(abs(agg[k]["nom_sla"]["mean"] - base["nom_sla"]["mean"]) * 100.0 for k in sens_keys), 2),
        "max_abs_nom_async_delta_pp": round(max(abs(agg[k]["nom_async"]["mean"] - base["nom_async"]["mean"]) * 100.0 for k in sens_keys), 2),
        "max_abs_stress3_delta_pp": round(max(abs(agg[k]["stress3_sla"]["mean"] - base["stress3_sla"]["mean"]) * 100.0 for k in sens_keys), 2),
        "max_abs_tighten_delta_pp": round(max(abs(agg[k]["tighten_sla"]["mean"] - base["tighten_sla"]["mean"]) * 100.0 for k in sens_keys), 2),
        "max_abs_eesm_nom_delta_pp": round(max(abs(agg[k]["eesm_nom_async"]["mean"] - base["eesm_nom_async"]["mean"]) * 100.0 for k in sens_keys), 2),
        "max_abs_eesm_bler20_delta_pp": round(max(abs(agg[k]["eesm_bler20_sla"]["mean"] - base["eesm_bler20_sla"]["mean"]) * 100.0 for k in sens_keys), 2),
    }

    # Same-slice DEV64 sensitivity margins vs. Linear-46, NoVQ, and unconditioned-risk v8 (`S1-1`)
    same_slice_margins_pp: Dict[str, dict] = {}
    for comp_nm in ("LinearIdxV91_46p", "NoVQ_lam6_Raw", "PredVQ_v8_Adapt"):
        c_arm = agg[comp_nm]
        same_slice_margins_pp[f"vs_{comp_nm}"] = {
            "base_v91_minus_comp_pp": {
                mk: round((base[mk]["mean"] - c_arm[mk]["mean"]) * 100.0, 2)
                for mk in ("nom_sla", "nom_async", "stress3_sla", "tighten_sla", "eesm_nom_async", "eesm_bler20_sla")
            },
            "worst_perturbed_v91_minus_comp_pp": {
                mk: round(min((agg[sk][mk]["mean"] - c_arm[mk]["mean"]) * 100.0 for sk in sens_keys), 2)
                for mk in ("nom_sla", "nom_async", "stress3_sla", "tighten_sla", "eesm_nom_async", "eesm_bler20_sla")
            },
            "all_4_perturbed_arms_minus_comp_stress3_pp": {
                sk: round((agg[sk]["stress3_sla"]["mean"] - c_arm["stress3_sla"]["mean"]) * 100.0, 2)
                for sk in sens_keys
            },
            "all_4_perturbed_arms_minus_comp_tighten_pp": {
                sk: round((agg[sk]["tighten_sla"]["mean"] - c_arm["tighten_sla"]["mean"]) * 100.0, 2)
                for sk in sens_keys
            },
            "all_4_perturbed_arms_minus_comp_eesm_nom_pp": {
                sk: round((agg[sk]["eesm_nom_async"]["mean"] - c_arm["eesm_nom_async"]["mean"]) * 100.0, 2)
                for sk in sens_keys
            },
        }

    novq_raw_s3 = agg["NoVQ_lam6_Raw"]["stress3_sla"]["mean"] * 100.0
    novq_la_s3 = agg["NoVQ_lam6_Plus_VQLA"]["stress3_sla"]["mean"] * 100.0
    s0_nola_s3 = agg["PredVQ_s0_NoVQLA"]["stress3_sla"]["mean"] * 100.0
    s0_full_s3 = agg["PredVQ_s0_Full"]["stress3_sla"]["mean"] * 100.0
    ad_nola_s3 = agg["PredVQ_Adapt_NoVQLA"]["stress3_sla"]["mean"] * 100.0
    eta0_s3 = agg["PredVQ_Adapt_Eta0"]["stress3_sla"]["mean"] * 100.0
    ad_full_s3 = base["stress3_sla"]["mean"] * 100.0
    vq_2x2_attribution_stress3_pp = {
        "NoVQ_lam6_Raw_pct": round(novq_raw_s3, 2),
        "NoVQ_lam6_Plus_VQLA_pct": round(novq_la_s3, 2),
        "PredVQ_s0_NoVQLA_pct": round(s0_nola_s3, 2),
        "PredVQ_s0_Full_pct": round(s0_full_s3, 2),
        "PredVQ_Adapt_NoVQLA_pct": round(ad_nola_s3, 2),
        "PredVQ_Adapt_Eta0_pct": round(eta0_s3, 2),
        "PredVQ_Adapt_Full_pct": round(ad_full_s3, 2),
        "pure_vq_la_on_novq_gain_pp": round(novq_la_s3 - novq_raw_s3, 2),
        "pure_settled_vq_scoring_no_vqla_gain_pp": round(s0_nola_s3 - novq_raw_s3, 2),
        "pure_predvq_scoring_no_vqla_gain_pp": round(ad_nola_s3 - novq_raw_s3, 2),
        "vq_la_marginal_on_predvq_adapt_pp": round(ad_full_s3 - ad_nola_s3, 2),
        "huang_neely_pert_over_settled_pp": round(eta0_s3 - s0_full_s3, 2),
        "pure_eta_pred_1step_drift_marginal_pp": round(ad_full_s3 - eta0_s3, 2),
        "pred_pert_marginal_over_settled_full_pp": round(ad_full_s3 - s0_full_s3, 2),
        "total_predvq_full_over_novq_raw_pp": round(ad_full_s3 - novq_raw_s3, 2),
    }

    summary = {
        "version": "v9_1_redteam_fortification_20261208",
        "slice": "dev[1016..1079]",
        "n_episodes": len(DEV64_EPS),
        "n_seeds": len(SEEDS_10),
        "allow_cert": False,
        "prior_locks_verified": 363,
        "n_fixed_deployment_observer_and_predvq_constants": 16,
        "n_training_only_shaping_constants": 4,
        "wall_seconds": round(prev_wall + (time.perf_counter() - t0), 2),
        "sensitivity_archs": {k: asdict(v) for k, v in sens_archs.items()},
        "sensitivity_20pct_max_deltas": max_deltas,
        "same_slice_sensitivity_margins_pp": same_slice_margins_pp,
        "vq_2x2_attribution_stress3_pp": vq_2x2_attribution_stress3_pp,
        "arms": agg,
    }
    FORT_DIR.mkdir(parents=True, exist_ok=True)
    FORT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lock_files = {
        "r20_6g_tsn/std_rl/v9_1_redteam_fortification.py": sha256_file(Path(__file__).resolve()),
        "r20_6g_tsn/artifacts/v9_1_redteam_fortification_20261208/summary_v9_1_fortification_dev64.json": sha256_file(FORT_SUMMARY_PATH),
    }
    FORT_LOCK_PATH.write_text(
        json.dumps(
            {
                "version": "v9_1_redteam_fortification_20261208",
                "prior_locks_verified": 363,
                "fortification_locks": len(lock_files),
                "files": lock_files,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"V9.1 DEV64 FORTIFICATION COMPLETE | same_slice={json.dumps(same_slice_margins_pp)} | 2x2={vq_2x2_attribution_stress3_pp}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=56)
    ap.add_argument("--reuse-existing-arms", action="store_true")
    ns = ap.parse_args()
    run_dev64_fortification(workers=ns.workers, reuse_existing_arms=ns.reuse_existing_arms)
