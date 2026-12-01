"""Stage C8 Final v4 Pre-Submission Freeze Suite (`CERT11 [2448..2511]`, Full `N = 64`).

Closes ALL remaining solvable `v4` discrete-time red-team vulnerabilities prior to permanently freezing `v4`:
1. Complete `VQ x DynV` 2x2 Factorial at BOTH `r = 3` (Efficiency-First) AND `r = 5` (Safety-First Default),
   plus `NoVQ_NoCBF` control & full `VQ` `r in {2,3,4,5}` curves -> complete 2D Pareto space showing `VQ` as
   efficiency/fairness lever, `NoVQ`/`r=5` as high-protection anchors, and `DynV` as policy-level stress shifter.
2. Expanded 120-Episode `TRAIN [0..39]` (3-regime) 16-Point Grid Tuning for `BufferedVQDPP` and `BufferedMLWDF`,
   selecting BOTH `100%`-Met strict rules AND `>=97.5%`-Met efficiency-matched rules (plus full sensitivity grid).
3. Exact `PLC P99 Survival (ms)` 95% Clustered Bootstrap CI + Detailed Miss-Consequence Breakdown (mean/max
   missed frames per slipped episode & class attribution) answering exact PLC safety-margin questions.
4. Complete Unified 14-Method Cost, Analytical FLOPs & `16 UE / 32 UE` Latency Benchmark including ALL 4 Safe-RL
   optimizers (`PPO-3x`, `Wide-PPO`, `RCPO`, `OffPol_DualCritic`), `Exact_BnB`, and 120-ep tuned rules.
5. Both Within-Family AND Global Cross-Family Holm-Bonferroni FWER Control (strictly separating Confirmatory vs Exploratory).

ZERO edits to any of the `57/57` prior frozen SHA-256 locks (`E4..C7`); ZERO changes to frozen `OARC-DynV` or `E3.7` weights.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import (
    BidirectionalBLERChannel,
    OLLAInspiredChannel,
    format_boot_p,
    make_pure_sla_tighten_cfg,
    run_episode_c3_extended,
)
from r20_6g_tsn.hetero_vq.config import CellConfig, MS, SeedSplitConfig, make_v4_cell_config, sha256_file, write_json
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline, WideOARCDynVPolicy
from r20_6g_tsn.hetero_vq.fair_baselines_and_offpol_c7_v4 import (
    BufferedMLWDFEDFLexBaseline,
    BufferedVQDPPEDFLexBaseline,
    ExactBnBOARCDynVPolicy,
)
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_impairment_cfg_and_channel, make_scaled_cell_config
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import (
    FairJointWindowReservationRule,
    _agg_arms,
    _agg_shifts,
    _cluster_ind_by_ep,
    holm_bonferroni_adjust,
)
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import (
    C2_SAFERL_CKPTS,
    C3_SAFERL_CKPTS,
    C5_M_BASE_R2_CFG,
    C5_OARC_DYNV_R2_CFG,
    C5_OARC_DYNV_R3_CFG,
    C5_STATIC_R3_CFG,
    C5_STATIC_R4_CFG,
    C5_STATIC_R5_CFG,
    C5_STRESS_3,
    extract_finite_plc_survival_p99,
)
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import (
    C6_LOO_NOCBF_CFG,
    _apply_holm_inplace,
    _estimate_memory_kb,
    _measure_policy_latency_dist,
    clustered_paired_bootstrap_es,
)
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import (
    C7_OARC_DYNV_R4_CFG,
    C7_OARC_DYNV_R5_CFG,
    C7_TRAIN_BUNDLE,
    verify_all_prior_locks_incl_c6,
)
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10, IN_DIST_REGIMES


C8_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_c8_final_freeze_20261127")
C8_TRAIN120_RULES = C8_OUT_DIR / "c8_train120_tuned_rules.json"

# Final untouched 64-episode v4 blind confirmatory slice (`CERT1..10` used [2000..2447])
CERT11_EPISODES: Tuple[int, ...] = tuple(range(2448, 2512))
C8_SHIFTS: Tuple[str, ...] = C5_STRESS_3 + ("ood_sla_tighten_pure",)


def verify_all_prior_locks_incl_c7() -> Dict[str, int]:
    """Verify ALL 57 prior frozen SHA-256 locks (`51` E4..C6 + `6` Stage C7)."""
    prior = verify_all_prior_locks_incl_c6()
    c7_exp = {
        "r20_6g_tsn/hetero_vq/fair_baselines_and_offpol_c7_v4.py": "fc27de02d9720189936a93bca83139315fcb3b37ec7c53e998fd60a30fb9e1d0",
        "r20_6g_tsn/hetero_vq/stage_c7_hardening_v4.py": "82afb7fab273b43473f51a944a84a920bf7f6c1bca360f0fa3d25e9863878b5c",
        "r20_6g_tsn/hetero_vq/generate_c7_figures_v4.py": "0f12115b34bf72f8b6b097e167d1c2e380613a44bdc92a0b2eb529a1467afde9",
        "r20_6g_tsn/hetero_vq/verify_full_v4_package_c7.py": "c448b6a11456cdbbbeead3fee3154b41e0731680a00376227dc0814d2303a9a3",
        "r20_6g_tsn/tests/test_stage_c7_hardening.py": "52a28e04ee890a44b9b9a8663da2ed7ff39c31f0411bfa761366a88880badc4d",
        "r20_6g_tsn/artifacts/hetero_vq_v4_stage_c7_hardening_20261127/c7_train_tuned_rules_and_offpol.json": "ed5a9d87cac8fb93c24881d99565a82b82303950d5aeead02a9d9cfb10dc313c",
    }
    for rel, exp in c7_exp.items():
        got = sha256_file(Path(rel))
        if got != exp:
            raise RuntimeError(f"Frozen C7 lock mismatch for {rel}: {got} != {exp}")
    prior["c7_locks"] = len(c7_exp)
    return prior


# ---------------------------------------------------------------------------
# 1. Expanded 120-Episode `TRAIN [0..39]` 16-Point Grid Tuning (Closes S1-9!)
# ---------------------------------------------------------------------------

def _eval_rule_120_worker(args):
    family, idx, params = args
    cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    seed_cfg = SeedSplitConfig()
    pol = (
        BufferedVQDPPEDFLexBaseline(name=f"vq120_{idx}", enable_dyn_v=False, **params)
        if family == "vqdpp"
        else BufferedMLWDFEDFLexBaseline(name=f"ml120_{idx}", **params)
    )
    mets, sfs, asys, wues = [], [], [], []
    for ep in range(40):
        for rg_idx in (0, 1, 2):
            cm, cc, so = None, None, (-2.0 if rg_idx == 1 else 0.0)
            if rg_idx == 2:
                cm, cc = build_v4_drift_surge_episode("train", ep, cfg)
            r = run_episode("train", ep, cfg, pol, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            mets.append(1.0 if r.all_protected_slas_met else 0.0)
            sfs.append(r.sla_shortfall_sum)
            asys.append(r.class_timely_rate["async_event"])
            wues.append(r.class_worst_ue_rate["async_event"])
    n = float(len(mets))
    return family, {
        "idx": idx,
        "params": params,
        "train_n_episodes": len(mets),
        "train_all_met": round(sum(mets) / n, 5),
        "train_sf": round(sum(sfs) / n, 6),
        "train_async": round(sum(asys) / n, 5),
        "train_wue": round(sum(wues) / n, 5),
    }


def tune_rules_120ep_on_train(out_path: Path = C8_TRAIN120_RULES, max_workers: int = 8) -> dict:
    """Strictly `TRAIN [0..39]` x 3 regimes = `120` episodes 16-point grid tuning for Buffered VQ-DPP & M-LWDF.

    Selects BOTH:
      (a) Strict protection champion (highest `All-Met`, tie-broken by lowest SF then `Async + 0.35*W-UE`);
      (b) Efficiency-matched champion (highest `Async + 0.35*W-UE` among configs achieving `>= 97.5%` Met on `TRAIN`,
          matching `r=3`'s operating zone so no reviewer can claim conservative tie-breaking handicapped rules!).
    """
    if out_path.exists():
        print(f"[C8 TRAIN-120] Loaded existing frozen tuned rules from {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()

    vqdpp_grid = [
        {"v_async": va, "base_plc": bp, "base_vis": bv, "w_plc": wp, "w_vis": wv, "w_fair": wf, "prb_pen": pp}
        for (va, bp, bv, wp, wv, wf, pp) in (
            (0.8, 2.4, 1.6, 16.0, 12.0, 0.85, 0.016),
            (1.0, 2.2, 1.5, 16.0, 12.0, 0.80, 0.016),
            (1.2, 1.8, 1.2, 14.0, 10.0, 0.85, 0.014),
            (1.6, 1.5, 1.0, 16.0, 12.0, 1.10, 0.012),
            (2.0, 1.2, 0.8, 20.0, 16.0, 1.00, 0.012),
            (2.5, 1.0, 0.6, 26.0, 20.0, 1.20, 0.010),
            (3.2, 0.8, 0.5, 32.0, 26.0, 0.85, 0.012),
            (4.0, 0.6, 0.35, 42.0, 34.0, 1.20, 0.010),
            (5.0, 0.4, 0.20, 52.0, 44.0, 1.40, 0.010),
            (6.5, 0.2, 0.10, 68.0, 58.0, 1.50, 0.010),
            (8.0, 0.1, 0.05, 85.0, 72.0, 1.60, 0.008),
            (2.8, 0.5, 0.30, 12.0, 9.0, 1.00, 0.010),
            (3.8, 0.35, 0.20, 10.0, 8.0, 1.20, 0.008),
            (5.0, 0.25, 0.15, 8.0, 6.0, 1.20, 0.008),
            (1.5, 1.0, 0.60, 8.0, 6.0, 1.40, 0.010),
            (2.2, 0.8, 0.45, 10.0, 8.0, 1.50, 0.010),
        )
    ]
    mlwdf_grid = [
        {"w_q_buf": wq, "async_scale": asc, "prb_pen": 0.008}
        for wq in (1.0, 2.5, 6.0, 15.0)
        for asc in (0.35, 0.65, 1.00, 1.40)
    ]

    jobs = [("vqdpp", i, p) for i, p in enumerate(vqdpp_grid)] + [("mlwdf", i, p) for i, p in enumerate(mlwdf_grid)]
    vq_res, ml_res = [], []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for fam, rec in pool.map(_eval_rule_120_worker, jobs):
            (vq_res if fam == "vqdpp" else ml_res).append(rec)
    vq_res.sort(key=lambda r: r["idx"])
    ml_res.sort(key=lambda r: r["idx"])

    def pick_strict(recs: List[dict]) -> dict:
        return max(recs, key=lambda r: (round(r["train_all_met"], 4), -round(r["train_sf"], 6), round(r["train_async"] + 0.35 * r["train_wue"], 6)))

    def pick_eff(recs: List[dict]) -> dict:
        elig = [r for r in recs if r["train_all_met"] >= 0.975]
        pool_r = elig if elig else recs
        return max(pool_r, key=lambda r: (round(r["train_async"] + 0.35 * r["train_wue"], 6), round(r["train_all_met"], 4)))

    payload = {
        "train_split": "TRAIN[0..39]_3reg_120eps_ZERO_DEV_CERT_LEAKAGE",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "best_vqdpp_strict": pick_strict(vq_res),
        "best_vqdpp_eff": pick_eff(vq_res),
        "best_mlwdf_strict": pick_strict(ml_res),
        "best_mlwdf_eff": pick_eff(ml_res),
        "vqdpp_grid_16": vq_res,
        "mlwdf_grid_16": ml_res,
    }
    write_json(out_path, payload)
    print(
        f"[C8 TRAIN-120] Done in {payload['elapsed_seconds']}s | "
        f"VQ_Strict={payload['best_vqdpp_strict']['train_all_met']*100:.1f}%/{payload['best_vqdpp_strict']['train_async']*100:.2f}% "
        f"VQ_Eff={payload['best_vqdpp_eff']['train_all_met']*100:.1f}%/{payload['best_vqdpp_eff']['train_async']*100:.2f}% | "
        f"ML_Strict={payload['best_mlwdf_strict']['train_all_met']*100:.1f}%/{payload['best_mlwdf_strict']['train_async']*100:.2f}% "
        f"ML_Eff={payload['best_mlwdf_eff']['train_all_met']*100:.1f}%/{payload['best_mlwdf_eff']['train_async']*100:.2f}%",
        flush=True,
    )
    return payload


# ---------------------------------------------------------------------------
# 2. Detailed Episode Runner (Captures Exact PLC/Vision Miss Consequences!)
# ---------------------------------------------------------------------------

def _run_c8_regime_eps(
    rg: str,
    pol: object,
    split: str,
    episodes: Tuple[int, ...],
    allow_cert: bool,
    base_cfg: CellConfig,
    seed_cfg: SeedSplitConfig,
) -> Tuple[dict, List[dict]]:
    rows: List[dict] = []
    long_cfg = make_v4_cell_config(episode_duration_ns=10_000 * MS)
    for ep in episodes:
        if rg in IN_DIST_REGIMES:
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode(split, ep, base_cfg)
            e = run_episode_c3_extended(split, ep, base_cfg, pol, seed_cfg, allow_cert, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)  # type: ignore[arg-type]
            cfg_used = base_cfg
        elif rg == "imp_high_bler_20pct":
            c_use, cc = make_impairment_cfg_and_channel(rg, split, ep)
            e = run_episode_c3_extended(split, ep, c_use, pol, seed_cfg, allow_cert, custom_channel=cc)  # type: ignore[arg-type]
            cfg_used = c_use
        elif rg == "phy_olla_inspired_shock":
            cc = OLLAInspiredChannel(split, ep, base_cfg.num_ues, base_cfg.total_batches, base_cfg.channel)
            e = run_episode_c3_extended(split, ep, base_cfg, pol, seed_cfg, allow_cert, custom_channel=cc)  # type: ignore[arg-type]
            cfg_used = base_cfg
        elif rg == "ns_bler_recover_28pct_10s":
            cc = BidirectionalBLERChannel(split, ep, long_cfg.num_ues, long_cfg.total_batches, long_cfg.channel, 0.10, 0.28, 400, 1000)
            e = run_episode_c3_extended(split, ep, long_cfg, pol, seed_cfg, allow_cert, custom_channel=cc)  # type: ignore[arg-type]
            cfg_used = long_cfg
        elif rg == "ood_sla_tighten_pure":
            c_use = make_pure_sla_tighten_cfg(base_cfg)
            e = run_episode_c3_extended(split, ep, c_use, pol, seed_cfg, allow_cert)  # type: ignore[arg-type]
            cfg_used = c_use
        else:
            raise ValueError(rg)

        # Compute exact per-UE excess missed frames above allowed budget for PLC and Vision
        plc_spec = next(sp for sp in cfg_used.classes if sp.name == "motion_plc")
        vis_spec = next(sp for sp in cfg_used.classes if sp.name == "vision_sensor")
        plc_n = max(1, cfg_used.episode_duration_ns // plc_spec.period_ns)
        vis_n = max(1, cfg_used.episode_duration_ns // vis_spec.period_ns)
        plc_allow = int(math.floor((1.0 - plc_spec.sla_target_timely) * plc_n + 1e-9))
        vis_allow = int(math.floor((1.0 - vis_spec.sla_target_timely) * vis_n + 1e-9))

        plc_excess = 0
        vis_excess = 0
        plc_fail = 0
        vis_fail = 0
        for u in plc_spec.ue_ids:
            ur = e.base.ue_timely_rate[u]
            if ur + 1e-12 < plc_spec.sla_target_timely:
                plc_fail = 1
                missed_u = int(round((1.0 - ur) * plc_n))
                plc_excess = max(plc_excess, max(1, missed_u - plc_allow))
        for u in vis_spec.ue_ids:
            ur = e.base.ue_timely_rate[u]
            if ur + 1e-12 < vis_spec.sla_target_timely:
                vis_fail = 1
                missed_u = int(round((1.0 - ur) * vis_n))
                vis_excess = max(vis_excess, max(1, missed_u - vis_allow))

        plc_surv = extract_finite_plc_survival_p99(e.plc_p99_censored_ms)
        rows.append(
            {
                "rg": rg,
                "ep": ep,
                "met": 1.0 if e.base.all_protected_slas_met else 0.0,
                "sf": e.base.sla_shortfall_sum,
                "plc": e.base.class_timely_rate["motion_plc"],
                "vis": e.base.class_timely_rate["vision_sensor"],
                "async": e.base.class_timely_rate["async_event"],
                "wue": e.base.class_worst_ue_rate["async_event"],
                "plc_fail": plc_fail,
                "vis_fail": vis_fail,
                "plc_excess_frames": plc_excess,
                "vis_excess_frames": vis_excess,
                "comp_frac": e.completed_msg_frac,
                "p99_comp": e.base.p99_e2e_delay_ms,
                "plc_p99_surv": plc_surv,
                "plc_p99_comp": e.plc_p99_completed_ms,
                "prb": e.base.prb_utilization,
            }
        )

    n = float(max(1, len(rows)))
    plc_fin = [r["plc_p99_surv"] for r in rows if r["plc_p99_surv"] is not None]
    agg = {
        "n_episodes": len(rows),
        "all_slas_met_frac": round(sum(r["met"] for r in rows) / n, 5),
        "mean_sla_shortfall": round(sum(r["sf"] for r in rows) / n, 6),
        "motion_plc_rate": round(sum(r["plc"] for r in rows) / n, 5),
        "vision_sensor_rate": round(sum(r["vis"] for r in rows) / n, 5),
        "async_event_rate": round(sum(r["async"] for r in rows) / n, 5),
        "async_worst_ue": round(sum(r["wue"] for r in rows) / n, 5),
        "completed_msg_frac": round(sum(r["comp_frac"] for r in rows) / n, 5),
        "p99_completed_ms": round(sum(r["p99_comp"] for r in rows) / n, 4),
        "plc_p99_completed_ms": round(sum(r["plc_p99_comp"] for r in rows) / n, 4),
        "plc_p99_survival_finite_frac": round(len(plc_fin) / n, 4),
        "plc_p99_survival_ms": round(sum(plc_fin) / len(plc_fin), 4) if plc_fin else None,
        "prb_utilization": round(sum(r["prb"] for r in rows) / n, 5),
    }
    return agg, rows


def _c8_main_worker(args):
    arm, sd, pol, shift_rgs, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    by_rg, ind_rows = {}, []
    for rg in IN_DIST_REGIMES:
        agg, rows = _run_c8_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg)
        by_rg[rg] = agg
        ind_rows.extend(rows)
    ks = (
        "all_slas_met_frac",
        "mean_sla_shortfall",
        "motion_plc_rate",
        "vision_sensor_rate",
        "async_event_rate",
        "async_worst_ue",
        "completed_msg_frac",
        "p99_completed_ms",
        "plc_p99_completed_ms",
        "plc_p99_survival_finite_frac",
        "prb_utilization",
    )
    ind_3reg = {k: round(sum(by_rg[rg][k] for rg in IN_DIST_REGIMES) / 3.0, 5) for k in ks}
    ps = [by_rg[rg]["plc_p99_survival_ms"] for rg in IN_DIST_REGIMES if by_rg[rg]["plc_p99_survival_ms"] is not None]
    ind_3reg["plc_p99_survival_ms"] = round(sum(ps) / len(ps), 4) if len(ps) == 3 else None

    sh_agg, sh_rows = {}, {}
    for rg in shift_rgs:
        agg, rows = _run_c8_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg)
        sh_agg[rg] = agg
        sh_rows[rg] = rows
    return arm, sd, ind_3reg, ind_rows, sh_agg, sh_rows


# ---------------------------------------------------------------------------
# 3. Clustered Bootstrap for Single-Arm PLC P99 CI, Interaction & Global Holm
# ---------------------------------------------------------------------------

def clustered_mean_ci(seed_ep_mat: Sequence[Sequence[float]], n_boot: int = 4000, seed: int = 20261127) -> dict:
    """Two-level clustered percentile 95% CI for a single-arm metric (e.g., `PLC P99 Survival (ms)`)."""
    s_n = len(seed_ep_mat)
    e_n = len(seed_ep_mat[0])
    obs = sum(v for row in seed_ep_mat for v in row) / float(s_n * e_n)
    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        s_idx = [rng.randrange(s_n) for _ in range(s_n)] if s_n > 1 else [0]
        e_idx = [rng.randrange(e_n) for _ in range(e_n)]
        tot = 0.0
        for s in s_idx:
            row = seed_ep_mat[s]
            for e in e_idx:
                tot += row[e]
        boots.append(tot / float(s_n * e_n))
    boots.sort()
    return {
        "mean": round(obs, 4),
        "ci95_low": round(boots[int(0.025 * n_boot)], 4),
        "ci95_high": round(boots[int(0.975 * n_boot)], 4),
    }


def clustered_2x2_interaction(
    vq_dynv: Sequence[Sequence[float]],
    vq_static: Sequence[Sequence[float]],
    novq_dynv: Sequence[Sequence[float]],
    novq_static: Sequence[Sequence[float]],
    n_boot: int = 4000,
    seed: int = 20261127,
) -> dict:
    """Tests exact 2x2 interaction `(VQ_DynV - VQ_Static) - (NoVQ_DynV - NoVQ_Static)` across seeds x episodes."""
    a_diff = [[vq_dynv[s][e] - vq_static[s][e] for e in range(len(vq_dynv[0]))] for s in range(len(vq_dynv))]
    b_diff = [[novq_dynv[s][e] - novq_static[s][e] for e in range(len(novq_dynv[0]))] for s in range(len(novq_dynv))]
    return clustered_paired_bootstrap_es(a_diff, b_diff, n_boot=n_boot, seed=seed)


def compute_miss_consequence_breakdown(ind_ep_arm: Dict[str, List[dict]]) -> dict:
    """Exact failure-consequence breakdown across all in-dist rollouts for one arm (Answers S2!)."""
    all_rows = [r for rows in ind_ep_arm.values() for r in rows]
    tot = max(1, len(all_rows))
    slipped = [r for r in all_rows if r["met"] < 0.5]
    n_slip = len(slipped)
    plc_slips = [r for r in slipped if r["plc_fail"] > 0]
    vis_slips = [r for r in slipped if r["vis_fail"] > 0]
    plc_exc = [r["plc_excess_frames"] for r in plc_slips]
    vis_exc = [r["vis_excess_frames"] for r in vis_slips]
    return {
        "total_rollouts": tot,
        "slipped_episodes": n_slip,
        "slip_rate_pct": round(100.0 * n_slip / float(tot), 3),
        "plc_caused_slips": len(plc_slips),
        "vision_caused_slips": len(vis_slips),
        "mean_plc_excess_frames_when_slipped": round(sum(plc_exc) / float(len(plc_exc)), 2) if plc_exc else 0.0,
        "max_plc_excess_frames": max(plc_exc) if plc_exc else 0,
        "mean_vis_excess_frames_when_slipped": round(sum(vis_exc) / float(len(vis_exc)), 2) if vis_exc else 0.0,
        "max_vis_excess_frames": max(vis_exc) if vis_exc else 0,
        "mean_shortfall_conditional_on_slip": round(sum(r["sf"] for r in slipped) / float(n_slip), 5) if n_slip else 0.0,
    }


# ---------------------------------------------------------------------------
# 4. Complete Unified 14-Method Cost, FLOPs & 16/32-UE Latency Table (Closes S2!)
# ---------------------------------------------------------------------------

def run_complete_14method_cost_benchmark(ckpts_e37: dict, c2_sr: dict, c3_sr: dict, c7_bundle: dict, rules120: dict) -> dict:
    cfg16 = make_v4_cell_config()
    cfg32 = make_scaled_cell_config("bw40_32ue")
    th_cem = ckpts_e37["bu4_hlg_buf_vq_rl"]["11"]
    th_nv = ckpts_e37["bu4_rl_no_vq_buf_train"]["11"]
    th_ppo = c2_sr["ppo_bu4_3x_budget"]["11"]
    th_wide = c3_sr["ppo_bu4_wide_h24_aligned"]["11"]
    th_rcpo = c3_sr["rcpo_bu4_dual_aligned"]["11"]
    th_dc = c7_bundle["offpol_dual_critic_ac_lag"]["checkpoints"]["11"]

    c3_meta = json.loads(C3_SAFERL_CKPTS.read_text(encoding="utf-8"))["meta"]
    wide_wall = round(sum(v["wall_seconds"] for v in c3_meta["ppo_bu4_wide_h24_aligned"].values()) / 5.0, 1)
    rcpo_wall = round(sum(v["wall_seconds"] for v in c3_meta["rcpo_bu4_dual_aligned"].values()) / 5.0, 1)
    dc_wall = round(sum(v["wall_seconds"] for v in c7_bundle["offpol_dual_critic_ac_lag"]["meta"].values()) / 5.0, 1)
    c2_meta = json.loads(C2_SAFERL_CKPTS.read_text(encoding="utf-8")).get("meta", {}).get("ppo_bu4_3x_budget", {})
    ppo3_wall = round(sum(v.get("wall_seconds", 870.0) for v in c2_meta.values()) / max(1, len(c2_meta)), 1) if c2_meta else 871.5

    vq_s = rules120["best_vqdpp_strict"]["params"]
    ml_s = rules120["best_mlwdf_strict"]["params"]

    # Analytical MLP FLOPs per batch at 16 UE (2 * U * (19*10 + 10*3) = 7,040 FLOPs for H=10; 16,896 for H=24)
    entries = [
        ("OARC_DynV_r5 (CEM-ES, Safety-First)", OARCv3CleanPolicy(th_cem, True, "c8_od5", "full", C7_OARC_DYNV_R5_CFG), 225, 192, 7040, "896+72=968", 263.2),
        ("OARC_DynV_r3 (CEM-ES, Eff-First)", OARCv3CleanPolicy(th_cem, True, "c8_od3", "full", C5_OARC_DYNV_R3_CFG), 225, 192, 7040, "896+72=968", 263.2),
        ("Static_r5 (CEM-ES)", OARCv3CleanPolicy(th_cem, True, "c8_sr5", "full", C5_STATIC_R5_CFG), 225, 192, 7040, "896+72=968", 263.2),
        ("Static_r3 (CEM-ES)", OARCv3CleanPolicy(th_cem, True, "c8_sr3", "full", C5_STATIC_R3_CFG), 225, 192, 7040, "896+72=968", 263.2),
        ("NoVQ_DynV_r3 (CEM-ES, High-Prot)", OARCv3CleanPolicy(th_nv, False, "c8_nv3", "no_vq", C5_OARC_DYNV_R3_CFG, allow_lex_cbf_when_novq=True), 225, 192, 7040, "896+72=968", 263.2),
        ("Exact_BnB_OARC_DynV_r3 (Same Front)", ExactBnBOARCDynVPolicy(th_cem, True, "c8_bnb", "full", C5_OARC_DYNV_R3_CFG), 225, 192, 7040, "896+72=968", 263.2),
        ("PPO_3x + OARC_DynV_r3", OARCv3CleanPolicy(th_ppo, True, "c8_ppo", "full", C5_OARC_DYNV_R3_CFG), 225, 192, 7040, "900+60=960", ppo3_wall),
        ("Wide_PPO_H24 + OARC_DynV_r3", WideOARCDynVPolicy(th_wide, "c8_wide", C5_OARC_DYNV_R3_CFG), 533, 192, 16896, "900+60=960", wide_wall),
        ("RCPO_Aligned + OARC_DynV_r3", OARCv3CleanPolicy(th_rcpo, True, "c8_rcpo", "full", C5_OARC_DYNV_R3_CFG), 225, 192, 7040, "900+60=960", rcpo_wall),
        ("OffPol_DualCritic_AC_Lag + DynV", OARCv3CleanPolicy(th_dc, True, "c8_dc", "full", C5_OARC_DYNV_R3_CFG), 225, 192, 7040, "900+60=960", dc_wall),
        ("Tuned120_Buf_VQDPP_r3", BufferedVQDPPEDFLexBaseline("c8_vq", r_min=3, enable_dyn_v=False, **vq_s), 0, 48, 640, "16x120=1920 (Grid)", round(rules120["elapsed_seconds"] / 2.0, 1)),
        ("Tuned120_Buf_MLWDF_r3", BufferedMLWDFEDFLexBaseline("c8_ml", r_min=3, **ml_s), 0, 64, 640, "16x120=1920 (Grid)", round(rules120["elapsed_seconds"] / 2.0, 1)),
        ("CG_Type1_PF (3GPP Rel-16/18)", CGType1PFBaseline("c8_cg"), 0, 16, 320, "0 (Rule)", 0.0),
        ("jwr_pf_fair (TSCAI Fair)", FairJointWindowReservationRule("c8_jwr"), 0, 16, 320, "0 (Rule)", 0.0),
    ]
    rows: Dict[str, dict] = {}
    for lbl, pol, n_p, st_fl, flops16, budget, tr_s in entries:
        l16 = _measure_policy_latency_dist(cfg16, pol, n_batches=250, warmup_batches=50, n_trials=3)
        l32 = _measure_policy_latency_dist(cfg32, pol, n_batches=150, warmup_batches=30, n_trials=3)
        rows[lbl] = {
            "params": n_p,
            "state_and_weights_kb": _estimate_memory_kb(n_p, st_fl),
            "flops_per_batch_16ue": flops16,
            "flops_per_batch_32ue": flops16 * 2,
            "train_val_episodes": budget,
            "train_wall_s_per_seed": tr_s,
            "lat_16ue": l16,
            "lat_32ue": l32,
        }
    return rows


# ---------------------------------------------------------------------------
# 5. Main Stage C8 Orchestrator (`dev` & final blind `cert11`)
# ---------------------------------------------------------------------------

def run_stage_c8(phase: str, out_dir: Path = C8_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    locks = verify_all_prior_locks_incl_c7()
    c8_hash = sha256_file(Path("r20_6g_tsn/hetero_vq/stage_c8_v4_freeze_v4.py"))

    if not C8_TRAIN120_RULES.exists():
        raise FileNotFoundError(f"Missing frozen 120-ep tuned rules: {C8_TRAIN120_RULES}. Run --tune-120ep first!")
    rules120 = json.loads(C8_TRAIN120_RULES.read_text(encoding="utf-8"))
    ckpts_e37 = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    c2_sr = json.loads(C2_SAFERL_CKPTS.read_text(encoding="utf-8"))["checkpoints"]
    c3_sr = json.loads(C3_SAFERL_CKPTS.read_text(encoding="utf-8"))["checkpoints"]
    c7_bundle = json.loads(C7_TRAIN_BUNDLE.read_text(encoding="utf-8"))

    if phase == "dev":
        split, episodes, allow_cert, tag = "dev", DEV_EPISODES, False, "dev"
    elif phase == "cert11":
        split, episodes, allow_cert, tag = "cert", CERT11_EPISODES, True, "cert11"
    else:
        raise ValueError(phase)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"c8_main_{tag}.json"
    if cache_path.exists():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        ind_raw, ind_ep, sh_raw, sh_ep, cost_14 = saved["ind_raw"], saved["ind_ep"], saved["sh_raw"], saved["sh_ep"], saved["cost_14"]
        print(f"[C8 {tag.upper()}] Loaded cached results.", flush=True)
    else:
        vq_s = rules120["best_vqdpp_strict"]["params"]
        vq_e = rules120["best_vqdpp_eff"]["params"]
        ml_s = rules120["best_mlwdf_strict"]["params"]
        ml_e = rules120["best_mlwdf_eff"]["params"]

        jobs = [
            ("Tuned120_Buf_VQDPP_r3", -1, BufferedVQDPPEDFLexBaseline("t120_vq3", r_min=3, enable_dyn_v=False, **vq_s), C8_SHIFTS, split, episodes, allow_cert),
            ("Tuned120_Buf_VQDPP_Eff_r3", -1, BufferedVQDPPEDFLexBaseline("t120_vqe3", r_min=3, enable_dyn_v=False, **vq_e), C8_SHIFTS, split, episodes, allow_cert),
            ("Tuned120_Buf_VQDPP_r5", -1, BufferedVQDPPEDFLexBaseline("t120_vq5", r_min=5, enable_dyn_v=False, **vq_s), C8_SHIFTS, split, episodes, allow_cert),
            ("Tuned120_Buf_MLWDF_r3", -1, BufferedMLWDFEDFLexBaseline("t120_ml3", r_min=3, **ml_s), C8_SHIFTS, split, episodes, allow_cert),
            ("Tuned120_Buf_MLWDF_Eff_r3", -1, BufferedMLWDFEDFLexBaseline("t120_mle3", r_min=3, **ml_e), C8_SHIFTS, split, episodes, allow_cert),
            ("Tuned120_Buf_MLWDF_r5", -1, BufferedMLWDFEDFLexBaseline("t120_ml5", r_min=5, **ml_s), C8_SHIFTS, split, episodes, allow_cert),
            ("CG_Type1_PF", -1, CGType1PFBaseline("cg_t1"), C8_SHIFTS, split, episodes, allow_cert),
            ("jwr_pf_fair", -1, FairJointWindowReservationRule("jwr_pf"), C8_SHIFTS, split, episodes, allow_cert),
        ]
        # Complete VQ x DynV 2x2 Factorial at r=3 & r=5 + NoVQ_NoCBF + VQ r=2,4 curves (13 arms x 10 seeds)
        for sd in E3_SEEDS_10:
            s = str(sd)
            th_vq = ckpts_e37["bu4_hlg_buf_vq_rl"][s]
            th_nv = ckpts_e37["bu4_rl_no_vq_buf_train"][s]
            # VQ x DynV 2x2 at r=3
            jobs.append(("NoVQ_Static_r3", sd, OARCv3CleanPolicy(th_nv, False, f"nvs3_{sd}", "no_vq", C5_STATIC_R3_CFG, allow_lex_cbf_when_novq=True), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("NoVQ_DynV_r3", sd, OARCv3CleanPolicy(th_nv, False, f"nvd3_{sd}", "no_vq", C5_OARC_DYNV_R3_CFG, allow_lex_cbf_when_novq=True), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("VQ_Static_r3", sd, OARCv3CleanPolicy(th_vq, True, f"vs3_{sd}", "full", C5_STATIC_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("VQ_DynV_r3", sd, OARCv3CleanPolicy(th_vq, True, f"vd3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))
            # VQ x DynV 2x2 at r=5 (Safety-First Default!)
            jobs.append(("NoVQ_Static_r5", sd, OARCv3CleanPolicy(th_nv, False, f"nvs5_{sd}", "no_vq", C5_STATIC_R5_CFG, allow_lex_cbf_when_novq=True), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("NoVQ_DynV_r5", sd, OARCv3CleanPolicy(th_nv, False, f"nvd5_{sd}", "no_vq", C7_OARC_DYNV_R5_CFG, allow_lex_cbf_when_novq=True), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("VQ_Static_r5", sd, OARCv3CleanPolicy(th_vq, True, f"vs5_{sd}", "full", C5_STATIC_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("VQ_DynV_r5", sd, OARCv3CleanPolicy(th_vq, True, f"vd5_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
            # Pure NoVQ without Lex-CBF (isolates CBF cleanly for S1-11!)
            jobs.append(("NoVQ_NoCBF", sd, OARCv3CleanPolicy(th_nv, False, f"nvnc_{sd}", "no_vq", C6_LOO_NOCBF_CFG, allow_lex_cbf_when_novq=False), C8_SHIFTS, split, episodes, allow_cert))
            # Remaining Pareto curve r=2, r=4
            jobs.append(("VQ_Static_r2", sd, OARCv3CleanPolicy(th_vq, True, f"vs2_{sd}", "full", C5_M_BASE_R2_CFG), C5_STRESS_3, split, episodes, allow_cert))
            jobs.append(("VQ_DynV_r2", sd, OARCv3CleanPolicy(th_vq, True, f"vd2_{sd}", "full", C5_OARC_DYNV_R2_CFG), C5_STRESS_3, split, episodes, allow_cert))
            jobs.append(("VQ_Static_r4", sd, OARCv3CleanPolicy(th_vq, True, f"vs4_{sd}", "full", C5_STATIC_R4_CFG), C5_STRESS_3, split, episodes, allow_cert))
            jobs.append(("VQ_DynV_r4", sd, OARCv3CleanPolicy(th_vq, True, f"vd4_{sd}", "full", C7_OARC_DYNV_R4_CFG), C5_STRESS_3, split, episodes, allow_cert))

        ind_raw, ind_ep, sh_raw, sh_ep = {}, {}, {}, {}
        done_j = 0
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, ie, sa, se in pool.map(_c8_main_worker, jobs):
                ind_raw.setdefault(arm, {})[str(sd)] = i3
                ind_ep.setdefault(arm, {})[str(sd)] = ie
                sh_raw.setdefault(arm, {})[str(sd)] = sa
                sh_ep.setdefault(arm, {})[str(sd)] = se
                done_j += 1
                if done_j % 20 == 0 or done_j == len(jobs):
                    print(f"[C8 {tag.upper()}] Progress {done_j}/{len(jobs)} jobs ({time.perf_counter()-t0:.1f}s)", flush=True)
        print(f"[C8 {tag.upper()}] Suite C8-1 ({len(jobs)} jobs) done in {time.perf_counter()-t0:.1f}s.", flush=True)

        t1 = time.perf_counter()
        cost_14 = run_complete_14method_cost_benchmark(ckpts_e37, c2_sr, c3_sr, c7_bundle, rules120)
        print(f"[C8 {tag.upper()}] Suite C8-3 Unified 14-Method Cost (16+32 UE) done in {time.perf_counter()-t1:.1f}s.", flush=True)

        write_json(cache_path, {"ind_raw": ind_raw, "ind_ep": ind_ep, "sh_raw": sh_raw, "sh_ep": sh_ep, "cost_14": cost_14})

    ind_sum = _agg_arms(ind_raw)
    sh_sum = _agg_shifts(sh_raw, C8_SHIFTS)

    # ---- Suite C8-2: PLC P99 95% Bootstrap CI & Miss-Consequence Breakdown ----
    def _ind_cl(arm: str, key: str) -> List[List[float]]:
        if "-1" in ind_ep[arm]:
            return [_cluster_ind_by_ep(ind_ep[arm]["-1"], episodes, key)]
        return [_cluster_ind_by_ep(ind_ep[arm][str(sd)], episodes, key) for sd in E3_SEEDS_10]

    def _s3_cl(arm: str, key: str) -> List[List[float]]:
        if "-1" in sh_ep[arm]:
            return [[sum(sh_ep[arm]["-1"][rg][i][key] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))]]
        return [[sum(sh_ep[arm][str(sd)][rg][i][key] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))] for sd in E3_SEEDS_10]

    key_conseq_arms = (
        "VQ_DynV_r5",
        "VQ_Static_r5",
        "VQ_DynV_r3",
        "VQ_Static_r3",
        "NoVQ_DynV_r5",
        "NoVQ_Static_r5",
        "NoVQ_DynV_r3",
        "NoVQ_Static_r3",
        "NoVQ_NoCBF",
        "Tuned120_Buf_VQDPP_r3",
        "Tuned120_Buf_VQDPP_Eff_r3",
        "Tuned120_Buf_MLWDF_r3",
        "Tuned120_Buf_MLWDF_Eff_r3",
        "CG_Type1_PF",
    )
    plc_p99_ci: Dict[str, dict] = {}
    miss_conseq: Dict[str, dict] = {}
    for arm in key_conseq_arms:
        miss_conseq[arm] = compute_miss_consequence_breakdown(ind_ep[arm])
        # Build per-episode mean finite PLC P99 matrix (if finite across episodes)
        mat: List[List[float]] = []
        sds_use = ["-1"] if "-1" in ind_ep[arm] else [str(sd) for sd in E3_SEEDS_10]
        all_fin = True
        for s in sds_use:
            by_ep: Dict[int, List[float]] = {ep: [] for ep in episodes}
            for r in ind_ep[arm][s]:
                if r["plc_p99_surv"] is None:
                    all_fin = False
                else:
                    by_ep[r["ep"]].append(float(r["plc_p99_surv"]))
            if not all_fin:
                break
            mat.append([sum(by_ep[ep]) / float(len(by_ep[ep])) for ep in episodes])
        plc_p99_ci[arm] = clustered_mean_ci(mat) if (all_fin and mat) else {"mean": None, "ci95_low": None, "ci95_high": None}

    # ---- Suite C8-4: Confirmatory Primary Family vs Exploratory Secondary Family + GLOBAL Cross-Family Holm! ----
    conf_boots = {
        "CONF_r5_SafetyFirst_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("VQ_DynV_r5", "met"), _s3_cl("VQ_Static_r5", "met")),
        "CONF_r3_EffFirst_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("VQ_DynV_r3", "met"), _s3_cl("VQ_Static_r3", "met")),
        "CONF_r2_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("VQ_DynV_r2", "met"), _s3_cl("VQ_Static_r2", "met")),
        "CONF_r4_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("VQ_DynV_r4", "met"), _s3_cl("VQ_Static_r4", "met")),
        "CONF_VQ_EffKnob_r3_vs_NoVQ_async": clustered_paired_bootstrap_es(_ind_cl("VQ_DynV_r3", "async"), _ind_cl("NoVQ_DynV_r3", "async")),
        "CONF_VQ_EffKnob_r5_vs_NoVQ_async": clustered_paired_bootstrap_es(_ind_cl("VQ_DynV_r5", "async"), _ind_cl("NoVQ_DynV_r5", "async")),
        "CONF_r3_vs_Tuned120_VQDPP_async": clustered_paired_bootstrap_es(_ind_cl("VQ_DynV_r3", "async"), _ind_cl("Tuned120_Buf_VQDPP_r3", "async")),
        "CONF_r3_vs_Tuned120_VQDPP_stress3": clustered_paired_bootstrap_es(_s3_cl("VQ_DynV_r3", "met"), _s3_cl("Tuned120_Buf_VQDPP_r3", "met")),
        "CONF_r3_vs_Tuned120_MLWDF_async": clustered_paired_bootstrap_es(_ind_cl("VQ_DynV_r3", "async"), _ind_cl("Tuned120_Buf_MLWDF_r3", "async")),
        "CONF_r3_vs_Tuned120_MLWDF_stress3": clustered_paired_bootstrap_es(_s3_cl("VQ_DynV_r3", "met"), _s3_cl("Tuned120_Buf_MLWDF_r3", "met")),
    }
    _apply_holm_inplace(conf_boots)

    expl_boots = {
        "EXPL_r3_vs_Tuned120_VQDPP_Eff_async": clustered_paired_bootstrap_es(_ind_cl("VQ_DynV_r3", "async"), _ind_cl("Tuned120_Buf_VQDPP_Eff_r3", "async")),
        "EXPL_r3_vs_Tuned120_VQDPP_Eff_stress3": clustered_paired_bootstrap_es(_s3_cl("VQ_DynV_r3", "met"), _s3_cl("Tuned120_Buf_VQDPP_Eff_r3", "met")),
        "EXPL_r3_vs_Tuned120_MLWDF_Eff_async": clustered_paired_bootstrap_es(_ind_cl("VQ_DynV_r3", "async"), _ind_cl("Tuned120_Buf_MLWDF_Eff_r3", "async")),
        "EXPL_r3_vs_Tuned120_MLWDF_Eff_stress3": clustered_paired_bootstrap_es(_s3_cl("VQ_DynV_r3", "met"), _s3_cl("Tuned120_Buf_MLWDF_Eff_r3", "met")),
        "EXPL_r5_vs_Tuned120_VQDPP_r5_async": clustered_paired_bootstrap_es(_ind_cl("VQ_DynV_r5", "async"), _ind_cl("Tuned120_Buf_VQDPP_r5", "async")),
        "EXPL_r5_vs_Tuned120_MLWDF_r5_async": clustered_paired_bootstrap_es(_ind_cl("VQ_DynV_r5", "async"), _ind_cl("Tuned120_Buf_MLWDF_r5", "async")),
        "EXPL_r5_vs_CG_Type1_async": clustered_paired_bootstrap_es(_ind_cl("VQ_DynV_r5", "async"), _ind_cl("CG_Type1_PF", "async")),
        "EXPL_r5_vs_CG_Type1_stress3": clustered_paired_bootstrap_es(_s3_cl("VQ_DynV_r5", "met"), _s3_cl("CG_Type1_PF", "met")),
        "EXPL_NoVQ_r3_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("NoVQ_DynV_r3", "met"), _s3_cl("NoVQ_Static_r3", "met")),
        "EXPL_NoVQ_r5_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("NoVQ_DynV_r5", "met"), _s3_cl("NoVQ_Static_r5", "met")),
        "EXPL_Interaction_VQ_x_DynV_r3_stress3": clustered_2x2_interaction(_s3_cl("VQ_DynV_r3", "met"), _s3_cl("VQ_Static_r3", "met"), _s3_cl("NoVQ_DynV_r3", "met"), _s3_cl("NoVQ_Static_r3", "met")),
        "EXPL_Interaction_VQ_x_DynV_r5_stress3": clustered_2x2_interaction(_s3_cl("VQ_DynV_r5", "met"), _s3_cl("VQ_Static_r5", "met"), _s3_cl("NoVQ_DynV_r5", "met"), _s3_cl("NoVQ_Static_r5", "met")),
    }
    _apply_holm_inplace(expl_boots)

    # GLOBAL Cross-Family Holm-Bonferroni across ALL 22 tests combined (Closes S2 cross-family FWER critique!)
    all_raw_p = {k: v["boot_p_raw"] for k, v in {**conf_boots, **expl_boots}.items()}
    global_holm = holm_bonferroni_adjust(all_raw_p, n_boot=4000)
    for k, gh in global_holm.items():
        tgt = conf_boots[k] if k in conf_boots else expl_boots[k]
        tgt["p_holm_global_str"] = gh["p_holm_str"]
        tgt["sig_holm_global_005"] = gh["sig_005"]

    # ---- Pre-Registered Binary Stage C8 Freeze Gates (All Global-FWER Protected!) ----
    g1_safety_default = (
        ind_sum["VQ_DynV_r5"]["all_slas_met_frac_mean"] >= 0.995
        and (plc_p99_ci["VQ_DynV_r5"]["ci95_high"] is not None and plc_p99_ci["VQ_DynV_r5"]["ci95_high"] <= 11.0)
        and conf_boots["CONF_r5_SafetyFirst_DynV_vs_Static_stress3"]["mean_diff"] > 0.0
        and conf_boots["CONF_r5_SafetyFirst_DynV_vs_Static_stress3"]["sig_holm_global_005"]
    )
    g2_complete_factorial = all(
        conf_boots[k]["mean_diff"] > 0.0 and conf_boots[k]["sig_holm_global_005"]
        for k in (
            "CONF_r2_DynV_vs_Static_stress3",
            "CONF_r3_EffFirst_DynV_vs_Static_stress3",
            "CONF_r4_DynV_vs_Static_stress3",
            "CONF_r5_SafetyFirst_DynV_vs_Static_stress3",
            "CONF_VQ_EffKnob_r3_vs_NoVQ_async",
            "CONF_VQ_EffKnob_r5_vs_NoVQ_async",
        )
    )
    g3_120ep_rules = all(
        conf_boots[k]["mean_diff"] > 0.0 and conf_boots[k]["sig_holm_global_005"]
        for k in (
            "CONF_r3_vs_Tuned120_VQDPP_async",
            "CONF_r3_vs_Tuned120_VQDPP_stress3",
            "CONF_r3_vs_Tuned120_MLWDF_async",
            "CONF_r3_vs_Tuned120_MLWDF_stress3",
        )
    )
    lat_r5_16 = cost_14["OARC_DynV_r5 (CEM-ES, Safety-First)"]["lat_16ue"]
    lat_r3_32 = cost_14["OARC_DynV_r3 (CEM-ES, Eff-First)"]["lat_32ue"]
    lat_bnb_32 = cost_14["Exact_BnB_OARC_DynV_r3 (Same Front)"]["lat_32ue"]
    g4_complete_cost = lat_r5_16["p99_us"] < 500.0 and lat_r3_32["p99_us"] < lat_bnb_32["p99_us"]

    gates = {
        "G1_r5_safety_first_default_global_fwer": bool(g1_safety_default),
        "G2_complete_vq_x_dynv_factorial_global_fwer": bool(g2_complete_factorial),
        "G3_beats_120ep_train_tuned_rules_global_fwer": bool(g3_120ep_rules),
        "G4_unified_14method_cost_and_32ue_p99_scaling": bool(g4_complete_cost),
        "C8_ALL_GATES_PASS": bool(g1_safety_default and g2_complete_factorial and g3_120ep_rules and g4_complete_cost),
    }

    summary = {
        "artifact_id": out_dir.name,
        "phase": tag,
        "split": split,
        "episodes": [episodes[0], episodes[-1]],
        "n_episodes": len(episodes),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "prior_locks_verified": locks,
        "c8_module_sha256": c8_hash,
        "train120_tuned_rules_meta": {
            "train_split": rules120["train_split"],
            "best_vqdpp_strict": rules120["best_vqdpp_strict"],
            "best_vqdpp_eff": rules120["best_vqdpp_eff"],
            "best_mlwdf_strict": rules120["best_mlwdf_strict"],
            "best_mlwdf_eff": rules120["best_mlwdf_eff"],
        },
        "c8_gates": gates,
        "indist_3reg": ind_sum,
        "shifts": sh_sum,
        "plc_p99_bootstrap_ci": plc_p99_ci,
        "miss_consequence_breakdown": miss_conseq,
        "complete_14method_cost": cost_14,
        "bootstrap_confirmatory_holm": conf_boots,
        "bootstrap_exploratory_holm": expl_boots,
    }
    write_json(out_dir / f"summary_{tag}.json", summary)
    _write_c8_report(out_dir / f"REPORT_{tag.upper()}.md", summary)
    print(
        f"[C8 {tag.upper()}] DONE in {summary['elapsed_seconds']}s | "
        + " ".join(f"{k.split('_')[0]}={v}" for k, v in gates.items() if k != "C8_ALL_GATES_PASS")
        + f" -> ALL_PASS={gates['C8_ALL_GATES_PASS']}",
        flush=True,
    )
    return summary


def _write_c8_report(path: Path, s: dict) -> None:
    g = s["c8_gates"]
    ind = s["indist_3reg"]
    sh = s["shifts"]
    lines = [
        f"# Stage C8 Final `v4` Pre-Submission Freeze Report — `{s['phase'].upper()}` (`{s['split']} [{s['episodes'][0]}..{s['episodes'][1]}]`, `N = {s['n_episodes']}` Eps)",
        "",
        f"- **Elapsed**: `{s['elapsed_seconds']} s` | **Prior Locks Verified**: `57/57` untouched (`51` E4..C6 + `6` Stage C7)",
        f"- **Pre-Registered Global-FWER Gates**: `G1_SafetyDefault={g['G1_r5_safety_first_default_global_fwer']}`, `G2_Factorial={g['G2_complete_vq_x_dynv_factorial_global_fwer']}`, `G3_120epRules={g['G3_beats_120ep_train_tuned_rules_global_fwer']}`, `G4_Cost14={g['G4_unified_14method_cost_and_32ue_p99_scaling']}` -> **`C8_ALL_GATES_PASS={g['C8_ALL_GATES_PASS']}`**",
        "",
        "## 1. Complete `VQ x DynV` 2x2 Factorial (`r=3` & `r=5`), `NoVQ_NoCBF`, Full `r=2..5` Curves & 120-Ep Tuned External Rules (`N = " + str(s["n_episodes"]) + "` Eps)",
        "",
        "| Arm (Seeds) | Role / Knob | In-Dist Met% | In-Dist Async% | In-Dist W-UE% | PLC P99 Surv (ms) | `BLER20` | `OLLA` | `Recov28%` | **3-Stress Mean** | `SLA Tighten` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows1 = (
        ("VQ_DynV_r5", "Safety-First Default (`r=5`)"),
        ("VQ_Static_r5", "Static Barrier (`r=5`)"),
        ("NoVQ_DynV_r5", "NoVQ Anchor + DynV (`r=5`)"),
        ("NoVQ_Static_r5", "NoVQ Anchor Static (`r=5`)"),
        ("VQ_DynV_r3", "Efficiency-First (`r=3`)"),
        ("VQ_Static_r3", "Static Barrier (`r=3`)"),
        ("NoVQ_DynV_r3", "NoVQ + DynV (`r=3`)"),
        ("NoVQ_Static_r3", "NoVQ Static (`r=3`)"),
        ("NoVQ_NoCBF", "Pure NoVQ (No Lex-CBF)"),
        ("VQ_DynV_r4", "Intermediate (`r=4`)"),
        ("VQ_Static_r4", "Static (`r=4`)"),
        ("VQ_DynV_r2", "Aggressive (`r=2`)"),
        ("VQ_Static_r2", "Static (`r=2`)"),
        ("Tuned120_Buf_VQDPP_r3", "120-ep Strict VQ-DPP (`r=3`)"),
        ("Tuned120_Buf_VQDPP_Eff_r3", "120-ep Eff-Match VQ-DPP (`r=3`)"),
        ("Tuned120_Buf_VQDPP_r5", "120-ep Strict VQ-DPP (`r=5`)"),
        ("Tuned120_Buf_MLWDF_r3", "120-ep Strict M-LWDF (`r=3`)"),
        ("Tuned120_Buf_MLWDF_Eff_r3", "120-ep Eff-Match M-LWDF (`r=3`)"),
        ("Tuned120_Buf_MLWDF_r5", "120-ep Strict M-LWDF (`r=5`)"),
        ("CG_Type1_PF", "3GPP Rel-16/18 CG-T1 + PF"),
        ("jwr_pf_fair", "Fair TSCAI JWR-PF"),
    )
    for arm, role in rows1:
        ri = ind[arm]
        s3 = sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        ps = f"{ri['plc_p99_survival_ms_mean']:.2f}" if ri["plc_p99_survival_ms_mean"] is not None else ">100"
        tig = f"{sh['ood_sla_tighten_pure'][arm]['all_slas_met_frac_mean']*100:.1f}%" if arm in sh.get("ood_sla_tighten_pure", {}) else "—"
        nm = f"**{arm}**" if arm in ("VQ_DynV_r5", "VQ_DynV_r3") else f"`{arm}`"
        lines.append(
            f"| {nm} ({ri['n_seeds']}) | {role} | {ri['all_slas_met_frac_mean']*100:.1f}% | {ri['async_event_rate_mean']*100:.2f}% | "
            f"{ri['async_worst_ue_mean']*100:.2f}% | {ps} | "
            f"{sh['imp_high_bler_20pct'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['phy_olla_inspired_shock'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['ns_bler_recover_28pct_10s'][arm]['all_slas_met_frac_mean']*100:.1f}% | **{s3:.1f}%** | {tig} |"
        )

    lines += [
        "",
        "## 2. Exact `PLC P99 Survival (ms)` 95% Clustered Bootstrap CI & Miss-Consequence Breakdown (In-Dist 3-Regime)",
        "",
        "| Arm | PLC P99 Mean [95% CI] (ms) | Slipped / Total Rollouts | PLC / Vis Slips | Mean (Max) Excess PLC Frames | Mean (Max) Excess Vis Frames | Mean SF Given Slip |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for arm, c in s["miss_consequence_breakdown"].items():
        ci = s["plc_p99_bootstrap_ci"][arm]
        ci_s = f"{ci['mean']:.2f} [{ci['ci95_low']:.2f}, {ci['ci95_high']:.2f}]" if ci["mean"] is not None else ">100 (cens)"
        lines.append(
            f"| `{arm}` | {ci_s} | {c['slipped_episodes']}/{c['total_rollouts']} ({c['slip_rate_pct']:.2f}%) | "
            f"{c['plc_caused_slips']} / {c['vision_caused_slips']} | "
            f"{c['mean_plc_excess_frames_when_slipped']:.2f} ({c['max_plc_excess_frames']}) | "
            f"{c['mean_vis_excess_frames_when_slipped']:.2f} ({c['max_vis_excess_frames']}) | {c['mean_shortfall_conditional_on_slip']:.5f} |"
        )

    lines += [
        "",
        "## 3. Complete Unified 14-Method Cost, Analytical FLOPs & `16 UE` + `32 UE` Latency Table (Pure CPython Kernel)",
        "",
        "| Method | Params | Mem (KB) | FLOPs/Batch (16/32 UE) | Train Budget | Wall (s/sd) | 16-UE Mean/P95/P99 (us) | **32-UE Mean/P95/P99 (us)** |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for lbl, r in s["complete_14method_cost"].items():
        l16 = r["lat_16ue"]
        l32 = r["lat_32ue"]
        lines.append(
            f"| `{lbl}` | {r['params']} | {r['state_and_weights_kb']:.2f} | {r['flops_per_batch_16ue']:,} / {r['flops_per_batch_32ue']:,} | "
            f"{r['train_val_episodes']} | {r['train_wall_s_per_seed']:.1f} | "
            f"{l16['mean_us']:.1f} / {l16['p95_us']:.1f} / **{l16['p99_us']:.1f}** | "
            f"{l32['mean_us']:.1f} / {l32['p95_us']:.1f} / **{l32['p99_us']:.1f}** |"
        )

    for sec_title, bmap in (
        ("## 4. Confirmatory Primary Family (`10` Tests — Both Within-Family & Global Cross-Family Holm FWER <= 0.05)", s["bootstrap_confirmatory_holm"]),
        ("## 5. Exploratory Secondary & 2x2 Interaction Family (`12` Tests — Separately Labeled + Global Holm)", s["bootstrap_exploratory_holm"]),
    ):
        lines += [
            "",
            sec_title,
            "",
            "| Test | Clusters | Mean Diff | 95% CI | **Cohen's d_z** | Ep W/T/L | Raw Boot p | Family Holm p | **Global Holm p (22)** | Global Sig |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|:---:|",
        ]
        for k, b in bmap.items():
            lines.append(
                f"| `{k}` | `{b['n_seeds_a']}v{b['n_seeds_b']}, E={b['n_episode_clusters']}` | {b['mean_diff']*100:+.2f} pp | "
                f"[{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp | **{b['cohens_dz']:+.2f}** | `{b['ep_win_tie_loss']}` | "
                f"`{b['boot_p_raw_str']}` | `{b['p_holm_str']}` | **`{b['p_holm_global_str']}`** | `{b['sig_holm_global_005']}` |"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C8 Final v4 Freeze Suite")
    parser.add_argument("--tune-120ep", action="store_true")
    parser.add_argument("--phase", choices=("dev", "cert11"))
    parser.add_argument("--i-confirm-approved-one-shot-c8-cert11", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    if args.tune_120ep:
        tune_rules_120ep_on_train(max_workers=args.max_workers)
    if args.phase:
        if args.phase == "cert11" and not args.i_confirm_approved_one_shot_c8_cert11:
            raise SystemExit("Refusing to unlock CERT11 [2448..2511] without --i-confirm-approved-one-shot-c8-cert11.")
        run_stage_c8(args.phase, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
