"""Stage `v4.5-StdRL` Official Standard Safe-RL Successor Suite (`CERT12 [2512..2575]`, Full `N = 64`).

Preserves ALL `63/63` frozen `v4` SHA-256 locks (`E4..C8`, `CERT1..CERT11 [2000..2511]`) 100% untouched.
Upgrades the primary policy learner from derivative-free `CEM-ES` to pure standard gradient Safe-RL
(`CPPO-PID-DualGAE`: Dual 16-Dim Critics + Dual GAE + Stooke ICML'20 PID-Lagrangian + Per-Pick PPO-Clip
+ Mini-Batch Adam + True Causal NW-TT Reward & Budget-Normalized Cost) at strictly equal `960`-episode budget.

Covers ALL 6 pillars in ONE unified, pre-registered `N = 64` confirmatory suite:
  1. Complete Standard Safe-RL `VQ x DynV` 2x2 Factorial (`r=5` & `r=3`) + `NoVQ_NoCBF` + Full `r=2..5` Pareto
     + Head-to-Head vs Frozen `v4` `CEM-BU4` (`10` seeds), `OffPol_4Step_TR` (`5` seeds), Native `120`-ep `r=5` & `r=3`
     External Rules (`Tuned120_Buf_VQDPP`, `Tuned120_Buf_MLWDF`), 3GPP `CG_Type1_PF`, and Fair `JWR-PF`;
  2. Exact `PLC P99 Survival (ms)` 95% Clustered Bootstrap CIs & Rollout Miss-Consequence Breakdown;
  3. `OARC-DynV` Hyperparameter Sensitivity Sweep (`gamma_v in {1,2,4,8}`, `v_min in {0.15,0.35,0.70,1.20}`);
  4. Bit-Exact Counterfactual Mechanism Activation Audit on Standard Safe-RL (`r=5` & `r=3`);
  5. Full `N = 64` External Validity (`mix_plc_heavy`, unaligned `+2.08 ms` `tsn_2hop_tandem_unaligned`, `multicell_ici_surge`)
     + Unified `16 UE / 32 UE` Latency, Analytical FLOPs & Training Cost Table;
  6. Confirmatory Primary (`12` tests) vs Exploratory (`12` tests) + Global 24-Test Cross-Family Holm-Bonferroni (`FWER <= 0.05`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import (
    BidirectionalBLERChannel,
    OLLAInspiredChannel,
    make_pure_sla_tighten_cfg,
    run_episode_c3_extended,
)
from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config, sha256_file, write_json
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline, CounterfactualAuditPolicy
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
    C5_M_BASE_R2_CFG,
    C5_OARC_DYNV_R2_CFG,
    C5_OARC_DYNV_R3_CFG,
    C5_STATIC_R3_CFG,
    C5_STATIC_R4_CFG,
    C5_STATIC_R5_CFG,
    C5_STRESS_3,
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
    _run_c7_regime_eps,
)
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import (
    C8_OUT_DIR,
    C8_SHIFTS,
    C8_TRAIN120_RULES,
    _c8_main_worker,
    clustered_2x2_interaction,
    clustered_mean_ci,
    compute_miss_consequence_breakdown,
    verify_all_prior_locks_incl_c7,
)
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.hetero_vq.verify_v4_final_freeze import _check_protocol_hashes
from r20_6g_tsn.std_rl.safe_rl_algos import (
    CPPOPIDConfig,
    OffPolNStepConfig,
    train_cppo_pid_dual_gae,
    train_offpol_nstep_dual_critic,
)


V45_OUT_DIR = Path("r20_6g_tsn/artifacts/v45_stdrl_successor_20261127")
V45_TRAINED_BUNDLE = V45_OUT_DIR / "v45_stdrl_trained_bundle.json"

# Fresh untouched 64-episode disjoint confirmatory slice (`v4` used [2000..2511])
CERT12_EPISODES: Tuple[int, ...] = tuple(range(2512, 2576))
V45_SEEDS_5: Tuple[int, ...] = (11, 22, 33, 44, 55)
V45_EXTVAL_REGIMES: Tuple[str, ...] = ("mix_plc_heavy", "tsn_2hop_tandem_unaligned", "multicell_ici_surge")

V45_CPPO_BAL_CFG = CPPOPIDConfig(
    iterations=148,
    n_val_evals=6,  # 148*6 + 6*12 = 960 eps exact (strictly matched to CEM-ES 968!)
    lam_init=0.45,
    kp=1.4,
    ki=0.65,
    kd=0.75,
    lam_min=0.08,
    lam_max=2.2,
    cost_tol=0.0035,
    miss_err_weight=0.014,
    actor_lr_init=0.014,
    actor_lr_final=0.003,
)

# Fair uncapped PID-Lagrangian for NoVQ (no VQ scaffold in actor score -> needs higher lam ceiling to learn protection!)
V45_CPPO_NOVQ_CFG = CPPOPIDConfig(
    iterations=148,
    n_val_evals=6,  # 960 eps exact
    lam_init=2.5,
    kp=5.0,
    ki=3.5,
    kd=2.0,
    lam_min=0.50,
    lam_max=18.0,
    cost_tol=0.0005,
    miss_err_weight=0.045,
    actor_lr_init=0.014,
    actor_lr_final=0.003,
)

V45_OFFPOL_TR_CFG = OffPolNStepConfig(
    iterations=148,
    n_val_evals=6,  # 960 eps exact
    actor_lr=0.0035,
    critic_lr=0.010,
    replay_updates_per_iter=5,
    lam_init=0.65,
    kp=1.6,
    ki=0.80,
    kd=0.80,
    lam_min=0.15,
    lam_max=3.2,
    cost_tol=0.0030,
    miss_err_weight=0.016,
    rho_min=0.50,
    rho_max=1.35,
)


def verify_all_v4_63_locks_untouched() -> int:
    locks = verify_all_prior_locks_incl_c7()
    c8_n = _check_protocol_hashes(C8_OUT_DIR / "PROTOCOL.md")
    tot = sum(locks.values()) + c8_n
    if tot != 63:
        raise RuntimeError(f"Expected 63 frozen v4 locks, got {tot}")
    return tot


# ---------------------------------------------------------------------------
# 1. Strictly `TRAIN [0..911]` Training & Native `r=5` 120-Ep Rule Grid Tuning
# ---------------------------------------------------------------------------

def _v45_train_worker(args):
    family, seed = args
    if family == "cppo_pid_bal_vq":
        th, meta = train_cppo_pid_dual_gae(seed, V45_CPPO_BAL_CFG, use_vq=True)
    elif family == "cppo_pid_bal_novq":
        th, meta = train_cppo_pid_dual_gae(seed, V45_CPPO_NOVQ_CFG, use_vq=False)
    elif family == "offpol_4step_tr_vq":
        th, meta = train_offpol_nstep_dual_critic(seed, V45_OFFPOL_TR_CFG, use_vq=True)
    else:
        raise ValueError(family)
    return family, seed, th, meta


def _eval_rule_120_r5_worker(args):
    family, idx, params = args
    cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    seed_cfg = SeedSplitConfig()
    pol = (
        BufferedVQDPPEDFLexBaseline(name=f"vq120r5_{idx}", r_min=5, enable_dyn_v=False, **params)
        if family == "vqdpp_r5"
        else BufferedMLWDFEDFLexBaseline(name=f"ml120r5_{idx}", r_min=5, **params)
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


def train_v45_bundle(out_path: Path = V45_TRAINED_BUNDLE, max_workers: int = 14) -> dict:
    """Train ALL `v4.5-StdRL` checkpoints (`10` VQ + `10` NoVQ + `5` OffPol) AND natively tune `120`-ep `r=5` rules
    strictly on `TRAIN [0..911]` / `TRAIN [0..39]` with ZERO `DEV`/`CERT` leakage."""
    verify_all_v4_63_locks_untouched()
    if out_path.exists():
        print(f"[v4.5 TRAIN] Loaded existing frozen bundle: {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    V45_OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = (
        [("cppo_pid_bal_vq", sd) for sd in E3_SEEDS_10]
        + [("cppo_pid_bal_novq", sd) for sd in E3_SEEDS_10]
        + [("offpol_4step_tr_vq", sd) for sd in V45_SEEDS_5]
    )
    ckpts: Dict[str, Dict[str, List[float]]] = {}
    metas: Dict[str, Dict[str, dict]] = {}
    print(f"[v4.5 TRAIN] Training {len(jobs)} standard gradient Safe-RL jobs on TRAIN [0..911]...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for fam, sd, th, meta in pool.map(_v45_train_worker, jobs):
            ckpts.setdefault(fam, {})[str(sd)] = th
            metas.setdefault(fam, {})[str(sd)] = meta
            print(
                f"  [TRAIN] {fam} sd={sd} ({meta['wall_seconds']}s) | "
                f"val={meta['train_val_all_met']*100:.1f}%/{meta['train_val_async']*100:.2f}% "
                f"w_vq={meta['learned_w_vq']} ({meta['selection_tier']})",
                flush=True,
            )

    # Native 120-ep `r_min = 5` rule grid tuning on `TRAIN [0..39]` (Closes P2-2!)
    t_r5 = time.perf_counter()
    rules120_r3 = json.loads(C8_TRAIN120_RULES.read_text(encoding="utf-8"))
    vq_grid = [rec["params"] for rec in rules120_r3["vqdpp_grid_16"]]
    ml_grid = [rec["params"] for rec in rules120_r3["mlwdf_grid_16"]]
    r5_jobs = [("vqdpp_r5", i, p) for i, p in enumerate(vq_grid)] + [("mlwdf_r5", i, p) for i, p in enumerate(ml_grid)]
    vq_r5_res, ml_r5_res = [], []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for fam, rec in pool.map(_eval_rule_120_r5_worker, r5_jobs):
            (vq_r5_res if fam == "vqdpp_r5" else ml_r5_res).append(rec)
    vq_r5_res.sort(key=lambda r: r["idx"])
    ml_r5_res.sort(key=lambda r: r["idx"])

    def pick_strict(recs: List[dict]) -> dict:
        return max(recs, key=lambda r: (round(r["train_all_met"], 4), -round(r["train_sf"], 6), round(r["train_async"] + 0.35 * r["train_wue"], 6)))

    r5_elapsed = round(time.perf_counter() - t_r5, 2)
    best_vq_r5 = pick_strict(vq_r5_res)
    best_ml_r5 = pick_strict(ml_r5_res)
    print(
        f"[v4.5 TRAIN] Native r=5 120-ep grid done in {r5_elapsed}s | "
        f"VQ_r5={best_vq_r5['train_all_met']*100:.1f}%/{best_vq_r5['train_async']*100:.2f}% "
        f"ML_r5={best_ml_r5['train_all_met']*100:.1f}%/{best_ml_r5['train_async']*100:.2f}%",
        flush=True,
    )

    bundle = {
        "train_split": "TRAIN[0..911]_RL_AND_TRAIN[0..39]_R5_RULES_ZERO_DEV_CERT_LEAKAGE",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "checkpoints": ckpts,
        "meta": metas,
        "native_r5_rules_120ep": {
            "elapsed_seconds": r5_elapsed,
            "best_vqdpp_r5_native": best_vq_r5,
            "best_mlwdf_r5_native": best_ml_r5,
            "vqdpp_r5_grid_16": vq_r5_res,
            "mlwdf_r5_grid_16": ml_r5_res,
        },
    }
    write_json(out_path, bundle)
    print(f"[v4.5 TRAIN] Saved frozen bundle to {out_path} ({bundle['elapsed_seconds']}s total).", flush=True)
    return bundle


# ---------------------------------------------------------------------------
# 2. Auxiliary Workers: Hyperparameter Sensitivity, Counterfactual Audit, ExtVal
# ---------------------------------------------------------------------------

def _sens_worker(args):
    lbl, sd, th, ocfg, split, episodes, allow_cert = args
    pol = OARCv3CleanPolicy(th, True, f"sens_{lbl}_{sd}", "full", ocfg)
    _, _, i3, _, sa, _ = _c8_main_worker((lbl, sd, pol, C5_STRESS_3, split, episodes, allow_cert))
    s3 = sum(sa[rg]["all_slas_met_frac"] for rg in C5_STRESS_3) / 3.0
    return lbl, sd, {
        "met": i3["all_slas_met_frac"],
        "async": i3["async_event_rate"],
        "stress3": round(s3, 5),
        "bler20": sa["imp_high_bler_20pct"]["all_slas_met_frac"],
        "olla": sa["phy_olla_inspired_shock"]["all_slas_met_frac"],
        "recov": sa["ns_bler_recover_28pct_10s"]["all_slas_met_frac"],
    }


def _cf_audit_worker(args):
    arm_lbl, sd, th, ocfg, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config()
    long_cfg = make_v4_cell_config(episode_duration_ns=10_000 * MS)
    seed_cfg = SeedSplitConfig()
    out_rg: Dict[str, dict] = {}
    for rg in ("nominal_inf", "imp_high_bler_20pct", "ns_bler_recover_28pct_10s", "ood_sla_tighten_pure"):
        rates_acc: Dict[str, List[float]] = {}
        for ep in episodes:
            pol = CounterfactualAuditPolicy(th, name=f"cf_{arm_lbl}_{sd}", oarc_cfg=ocfg)
            if rg == "nominal_inf":
                run_episode_c3_extended(split, ep, base_cfg, pol, seed_cfg, allow_cert)
            elif rg == "imp_high_bler_20pct":
                c_u, cc = make_impairment_cfg_and_channel(rg, split, ep)
                run_episode_c3_extended(split, ep, c_u, pol, seed_cfg, allow_cert, custom_channel=cc)
            elif rg == "ns_bler_recover_28pct_10s":
                cc = BidirectionalBLERChannel(split, ep, long_cfg.num_ues, long_cfg.total_batches, long_cfg.channel, 0.10, 0.28, 400, 1000)
                run_episode_c3_extended(split, ep, long_cfg, pol, seed_cfg, allow_cert, custom_channel=cc)
            elif rg == "ood_sla_tighten_pure":
                run_episode_c3_extended(split, ep, make_pure_sla_tighten_cfg(base_cfg), pol, seed_cfg, allow_cert)
            sr = pol.summary_rates()
            for k, v in sr.items():
                rates_acc.setdefault(k, []).append(float(v))
        out_rg[rg] = {k: round(sum(vs) / float(len(vs)), 5) for k, vs in rates_acc.items()}
    return arm_lbl, sd, out_rg


def _extval_worker(args):
    arm, sd, pol, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    agg_map, rows_map = {}, {}
    for rg in V45_EXTVAL_REGIMES:
        agg, rows = _run_c7_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg)
        agg_map[rg] = agg
        rows_map[rg] = rows
    return arm, sd, agg_map, rows_map


def _run_v45_cost_benchmark(bundle: dict, ckpts_e37: dict, rules120_r3: dict) -> dict:
    cfg16 = make_v4_cell_config()
    cfg32 = make_scaled_cell_config("bw40_32ue")
    th_cppo = bundle["checkpoints"]["cppo_pid_bal_vq"]["11"]
    th_nv = bundle["checkpoints"]["cppo_pid_bal_novq"]["11"]
    th_off = bundle["checkpoints"]["offpol_4step_tr_vq"]["11"]
    th_cem = ckpts_e37["bu4_hlg_buf_vq_rl"]["11"]

    cppo_wall = round(sum(v["wall_seconds"] for v in bundle["meta"]["cppo_pid_bal_vq"].values()) / 10.0, 1)
    off_wall = round(sum(v["wall_seconds"] for v in bundle["meta"]["offpol_4step_tr_vq"].values()) / 5.0, 1)
    r5_wall = round(bundle["native_r5_rules_120ep"]["elapsed_seconds"] / 2.0, 1)
    r3_wall = round(rules120_r3["elapsed_seconds"] / 2.0, 1)

    vq_r5 = bundle["native_r5_rules_120ep"]["best_vqdpp_r5_native"]["params"]
    ml_r5 = bundle["native_r5_rules_120ep"]["best_mlwdf_r5_native"]["params"]
    vq_r3 = rules120_r3["best_vqdpp_strict"]["params"]
    ml_r3 = rules120_r3["best_mlwdf_strict"]["params"]

    entries = [
        ("CPPO_DynV_r5 (StdRL Default)", OARCv3CleanPolicy(th_cppo, True, "v45_c5", "full", C7_OARC_DYNV_R5_CFG), 225, 192, 7040, "888+72=960", cppo_wall),
        ("CPPO_DynV_r3 (StdRL Eff)", OARCv3CleanPolicy(th_cppo, True, "v45_c3", "full", C5_OARC_DYNV_R3_CFG), 225, 192, 7040, "888+72=960", cppo_wall),
        ("CPPO_Static_r5 (StdRL)", OARCv3CleanPolicy(th_cppo, True, "v45_s5", "full", C5_STATIC_R5_CFG), 225, 192, 7040, "888+72=960", cppo_wall),
        ("CPPO_NoVQ_DynV_r5 (StdRL)", OARCv3CleanPolicy(th_nv, False, "v45_nv5", "no_vq", C7_OARC_DYNV_R5_CFG, allow_lex_cbf_when_novq=True), 225, 192, 7040, "888+72=960", cppo_wall),
        ("Exact_BnB_CPPO_DynV_r3 (Same Front)", ExactBnBOARCDynVPolicy(th_cppo, True, "v45_bnb", "full", C5_OARC_DYNV_R3_CFG), 225, 192, 7040, "888+72=960", cppo_wall),
        ("OffPol_4Step_TR_r5 (StdRL OffPol)", OARCv3CleanPolicy(th_off, True, "v45_off", "full", C7_OARC_DYNV_R5_CFG), 225, 192, 7040, "888+72=960", off_wall),
        ("CEM_Frozen_DynV_r5 (v4 ES Ref)", OARCv3CleanPolicy(th_cem, True, "v45_cem5", "full", C7_OARC_DYNV_R5_CFG), 225, 192, 7040, "896+72=968", 263.2),
        ("Tuned120_VQDPP_r5_native", BufferedVQDPPEDFLexBaseline("v45_vq5", r_min=5, enable_dyn_v=False, **vq_r5), 0, 48, 640, "16x120=1920", r5_wall),
        ("Tuned120_MLWDF_r5_native", BufferedMLWDFEDFLexBaseline("v45_ml5", r_min=5, **ml_r5), 0, 64, 640, "16x120=1920", r5_wall),
        ("Tuned120_VQDPP_r3", BufferedVQDPPEDFLexBaseline("v45_vq3", r_min=3, enable_dyn_v=False, **vq_r3), 0, 48, 640, "16x120=1920", r3_wall),
        ("Tuned120_MLWDF_r3", BufferedMLWDFEDFLexBaseline("v45_ml3", r_min=3, **ml_r3), 0, 64, 640, "16x120=1920", r3_wall),
        ("CG_Type1_PF (3GPP Rel-16/18)", CGType1PFBaseline("v45_cg"), 0, 16, 320, "0 (Rule)", 0.0),
        ("jwr_pf_fair (TSCAI Fair)", FairJointWindowReservationRule("v45_jwr"), 0, 16, 320, "0 (Rule)", 0.0),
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
# 3. Main `v4.5-StdRL` Orchestrator (`dev` & One-Shot Blind `cert12`)
# ---------------------------------------------------------------------------

def run_stage_v45(phase: str, out_dir: Path = V45_OUT_DIR, max_workers: int = 14) -> dict:
    t0 = time.perf_counter()
    v4_locks = verify_all_v4_63_locks_untouched()
    mod_sha = sha256_file(Path("r20_6g_tsn/std_rl/stage_v45_stdrl_successor.py"))
    if not V45_TRAINED_BUNDLE.exists():
        raise FileNotFoundError(f"Missing trained bundle {V45_TRAINED_BUNDLE}. Run --train-all first!")

    bundle = json.loads(V45_TRAINED_BUNDLE.read_text(encoding="utf-8"))
    ckpts_e37 = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    rules120_r3 = json.loads(C8_TRAIN120_RULES.read_text(encoding="utf-8"))

    if phase == "dev":
        split, episodes, allow_cert, tag = "dev", DEV_EPISODES, False, "dev"
    elif phase == "cert12":
        split, episodes, allow_cert, tag = "cert", CERT12_EPISODES, True, "cert12"
    else:
        raise ValueError(phase)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"v45_main_{tag}.json"
    if cache_path.exists():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        ind_raw, ind_ep, sh_raw, sh_ep = saved["ind_raw"], saved["ind_ep"], saved["sh_raw"], saved["sh_ep"]
        sens_raw, cf_raw, ext_raw, ext_ep, cost_13 = (
            saved["sens_raw"],
            saved["cf_raw"],
            saved["ext_raw"],
            saved["ext_ep"],
            saved["cost_13"],
        )
        print(f"[v4.5 {tag.upper()}] Loaded cached results from {cache_path}.", flush=True)
    else:
        vq_r3 = rules120_r3["best_vqdpp_strict"]["params"]
        ml_r3 = rules120_r3["best_mlwdf_strict"]["params"]
        vq_r5 = bundle["native_r5_rules_120ep"]["best_vqdpp_r5_native"]["params"]
        ml_r5 = bundle["native_r5_rules_120ep"]["best_mlwdf_r5_native"]["params"]

        jobs = [
            ("Tuned120_VQDPP_r5_native", -1, BufferedVQDPPEDFLexBaseline("v45_v5n", r_min=5, enable_dyn_v=False, **vq_r5), C8_SHIFTS, split, episodes, allow_cert),
            ("Tuned120_MLWDF_r5_native", -1, BufferedMLWDFEDFLexBaseline("v45_m5n", r_min=5, **ml_r5), C8_SHIFTS, split, episodes, allow_cert),
            ("Tuned120_VQDPP_r3", -1, BufferedVQDPPEDFLexBaseline("v45_v3", r_min=3, enable_dyn_v=False, **vq_r3), C8_SHIFTS, split, episodes, allow_cert),
            ("Tuned120_MLWDF_r3", -1, BufferedMLWDFEDFLexBaseline("v45_m3", r_min=3, **ml_r3), C8_SHIFTS, split, episodes, allow_cert),
            ("CG_Type1_PF", -1, CGType1PFBaseline("v45_cg"), C8_SHIFTS, split, episodes, allow_cert),
            ("jwr_pf_fair", -1, FairJointWindowReservationRule("v45_jwr"), C8_SHIFTS, split, episodes, allow_cert),
        ]

        # 10-seed Standard Safe-RL (`CPPO_PID_Bal`) complete VQ x DynV 2x2 + NoVQ_NoCBF + r=2,4 + Frozen CEM-BU4 reference
        for sd in E3_SEEDS_10:
            s = str(sd)
            th_vq = bundle["checkpoints"]["cppo_pid_bal_vq"][s]
            th_nv = bundle["checkpoints"]["cppo_pid_bal_novq"][s]
            th_cem = ckpts_e37["bu4_hlg_buf_vq_rl"][s]
            # Standard Safe-RL VQ x DynV 2x2 at r=5 & r=3 + NoVQ_NoCBF
            jobs.append(("CPPO_DynV_r5", sd, OARCv3CleanPolicy(th_vq, True, f"cd5_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("CPPO_Static_r5", sd, OARCv3CleanPolicy(th_vq, True, f"cs5_{sd}", "full", C5_STATIC_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("CPPO_NoVQ_DynV_r5", sd, OARCv3CleanPolicy(th_nv, False, f"cnd5_{sd}", "no_vq", C7_OARC_DYNV_R5_CFG, allow_lex_cbf_when_novq=True), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("CPPO_NoVQ_Static_r5", sd, OARCv3CleanPolicy(th_nv, False, f"cns5_{sd}", "no_vq", C5_STATIC_R5_CFG, allow_lex_cbf_when_novq=True), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("CPPO_DynV_r3", sd, OARCv3CleanPolicy(th_vq, True, f"cd3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("CPPO_Static_r3", sd, OARCv3CleanPolicy(th_vq, True, f"cs3_{sd}", "full", C5_STATIC_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("CPPO_NoVQ_DynV_r3", sd, OARCv3CleanPolicy(th_nv, False, f"cnd3_{sd}", "no_vq", C5_OARC_DYNV_R3_CFG, allow_lex_cbf_when_novq=True), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("CPPO_NoVQ_Static_r3", sd, OARCv3CleanPolicy(th_nv, False, f"cns3_{sd}", "no_vq", C5_STATIC_R3_CFG, allow_lex_cbf_when_novq=True), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("CPPO_NoVQ_NoCBF", sd, OARCv3CleanPolicy(th_nv, False, f"cnnc_{sd}", "no_vq", C6_LOO_NOCBF_CFG, allow_lex_cbf_when_novq=False), C8_SHIFTS, split, episodes, allow_cert))
            # Remaining Pareto curve r=2,4 (3-Stress only)
            jobs.append(("CPPO_DynV_r2", sd, OARCv3CleanPolicy(th_vq, True, f"cd2_{sd}", "full", C5_OARC_DYNV_R2_CFG), C5_STRESS_3, split, episodes, allow_cert))
            jobs.append(("CPPO_Static_r2", sd, OARCv3CleanPolicy(th_vq, True, f"cs2_{sd}", "full", C5_M_BASE_R2_CFG), C5_STRESS_3, split, episodes, allow_cert))
            jobs.append(("CPPO_DynV_r4", sd, OARCv3CleanPolicy(th_vq, True, f"cd4_{sd}", "full", C7_OARC_DYNV_R4_CFG), C5_STRESS_3, split, episodes, allow_cert))
            jobs.append(("CPPO_Static_r4", sd, OARCv3CleanPolicy(th_vq, True, f"cs4_{sd}", "full", C5_STATIC_R4_CFG), C5_STRESS_3, split, episodes, allow_cert))
            # Head-to-head Frozen v4 CEM-ES (10 seeds!)
            jobs.append(("CEM_Frozen_DynV_r5", sd, OARCv3CleanPolicy(th_cem, True, f"cem5_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("CEM_Frozen_DynV_r3", sd, OARCv3CleanPolicy(th_cem, True, f"cem3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))

        # 5-seed Off-Policy Standard Safe-RL (`OffPol_4Step_TR`)
        for sd in V45_SEEDS_5:
            th_off = bundle["checkpoints"]["offpol_4step_tr_vq"][str(sd)]
            jobs.append(("OffPol_4Step_TR_r5", sd, OARCv3CleanPolicy(th_off, True, f"off5_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append(("OffPol_4Step_TR_r3", sd, OARCv3CleanPolicy(th_off, True, f"off3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))

        ind_raw, ind_ep, sh_raw, sh_ep = {}, {}, {}, {}
        done_j = 0
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, ie, sa, se in pool.map(_c8_main_worker, jobs):
                ind_raw.setdefault(arm, {})[str(sd)] = i3
                ind_ep.setdefault(arm, {})[str(sd)] = ie
                sh_raw.setdefault(arm, {})[str(sd)] = sa
                sh_ep.setdefault(arm, {})[str(sd)] = se
                done_j += 1
                if done_j % 25 == 0 or done_j == len(jobs):
                    print(f"[v4.5 {tag.upper()}] Main {done_j}/{len(jobs)} jobs ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Suite V45-3: OARC-DynV Hyperparameter Sensitivity (`gamma_v` & `v_min` on 5 seeds at r=5!)
        t_s = time.perf_counter()
        sens_specs = [
            ("gv1.0_vm0.35", replace(C7_OARC_DYNV_R5_CFG, gamma_v=1.0, v_min=0.35)),
            ("gv2.0_vm0.35", replace(C7_OARC_DYNV_R5_CFG, gamma_v=2.0, v_min=0.35)),
            ("gv4.0_vm0.35_default", C7_OARC_DYNV_R5_CFG),
            ("gv8.0_vm0.35", replace(C7_OARC_DYNV_R5_CFG, gamma_v=8.0, v_min=0.35)),
            ("gv4.0_vm0.15", replace(C7_OARC_DYNV_R5_CFG, gamma_v=4.0, v_min=0.15)),
            ("gv4.0_vm0.70", replace(C7_OARC_DYNV_R5_CFG, gamma_v=4.0, v_min=0.70)),
            ("gv4.0_vm1.20", replace(C7_OARC_DYNV_R5_CFG, gamma_v=4.0, v_min=1.20)),
        ]
        sens_jobs = [
            (lbl, sd, bundle["checkpoints"]["cppo_pid_bal_vq"][str(sd)], ocfg, split, episodes, allow_cert)
            for lbl, ocfg in sens_specs
            for sd in V45_SEEDS_5
        ]
        sens_raw: Dict[str, Dict[str, dict]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for lbl, sd, rec in pool.map(_sens_worker, sens_jobs):
                sens_raw.setdefault(lbl, {})[str(sd)] = rec
        print(f"[v4.5 {tag.upper()}] Suite V45-3 Sensitivity ({len(sens_jobs)} jobs) done in {time.perf_counter()-t_s:.1f}s.", flush=True)

        # Suite V45-4: Bit-Exact Counterfactual Mechanism Audit (`5` seeds of CPPO_DynV_r5 & r3)
        t_cf = time.perf_counter()
        cf_jobs = [
            ("CPPO_DynV_r5", sd, bundle["checkpoints"]["cppo_pid_bal_vq"][str(sd)], C7_OARC_DYNV_R5_CFG, split, episodes, allow_cert)
            for sd in V45_SEEDS_5
        ] + [
            ("CPPO_DynV_r3", sd, bundle["checkpoints"]["cppo_pid_bal_vq"][str(sd)], C5_OARC_DYNV_R3_CFG, split, episodes, allow_cert)
            for sd in V45_SEEDS_5
        ]
        cf_raw: Dict[str, Dict[str, dict]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm_l, sd, rec in pool.map(_cf_audit_worker, cf_jobs):
                cf_raw.setdefault(arm_l, {})[str(sd)] = rec
        print(f"[v4.5 {tag.upper()}] Suite V45-4 Counterfactual Audit done in {time.perf_counter()-t_cf:.1f}s.", flush=True)

        # Suite V45-5: Full External Validity (`mix_plc_heavy`, unaligned `+2.08 ms` 2-Hop TSN, `multicell_ici_surge`)
        t_ev = time.perf_counter()
        ext_jobs = [
            ("Tuned120_VQDPP_r5_native", -1, BufferedVQDPPEDFLexBaseline("ev_vq5", r_min=5, enable_dyn_v=False, **vq_r5), split, episodes, allow_cert),
            ("Tuned120_MLWDF_r5_native", -1, BufferedMLWDFEDFLexBaseline("ev_ml5", r_min=5, **ml_r5), split, episodes, allow_cert),
            ("CG_Type1_PF", -1, CGType1PFBaseline("ev_cg"), split, episodes, allow_cert),
        ]
        for sd in V45_SEEDS_5:
            s = str(sd)
            th_c = bundle["checkpoints"]["cppo_pid_bal_vq"][s]
            th_e = ckpts_e37["bu4_hlg_buf_vq_rl"][s]
            ext_jobs.append(("CPPO_DynV_r5", sd, OARCv3CleanPolicy(th_c, True, f"ev_cd5_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, episodes, allow_cert))
            ext_jobs.append(("CPPO_Static_r5", sd, OARCv3CleanPolicy(th_c, True, f"ev_cs5_{sd}", "full", C5_STATIC_R5_CFG), split, episodes, allow_cert))
            ext_jobs.append(("CPPO_DynV_r3", sd, OARCv3CleanPolicy(th_c, True, f"ev_cd3_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, episodes, allow_cert))
            ext_jobs.append(("CEM_Frozen_DynV_r5", sd, OARCv3CleanPolicy(th_e, True, f"ev_cem5_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, episodes, allow_cert))
            ext_jobs.append(("CEM_Frozen_DynV_r3", sd, OARCv3CleanPolicy(th_e, True, f"ev_cem3_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, episodes, allow_cert))

        ext_raw, ext_ep = {}, {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, amap, rmap in pool.map(_extval_worker, ext_jobs):
                ext_raw.setdefault(arm, {})[str(sd)] = amap
                ext_ep.setdefault(arm, {})[str(sd)] = rmap
        print(f"[v4.5 {tag.upper()}] Suite V45-5 ExtVal ({len(ext_jobs)} jobs) done in {time.perf_counter()-t_ev:.1f}s.", flush=True)

        t_c = time.perf_counter()
        cost_13 = _run_v45_cost_benchmark(bundle, ckpts_e37, rules120_r3)
        print(f"[v4.5 {tag.upper()}] Cost/Latency benchmark done in {time.perf_counter()-t_c:.1f}s.", flush=True)

        write_json(
            cache_path,
            {
                "ind_raw": ind_raw,
                "ind_ep": ind_ep,
                "sh_raw": sh_raw,
                "sh_ep": sh_ep,
                "sens_raw": sens_raw,
                "cf_raw": cf_raw,
                "ext_raw": ext_raw,
                "ext_ep": ext_ep,
                "cost_13": cost_13,
            },
        )

    ind_sum = _agg_arms(ind_raw)
    sh_sum = _agg_shifts(sh_raw, C8_SHIFTS)
    ext_sum = _agg_shifts(ext_raw, V45_EXTVAL_REGIMES)

    # Aggregate Sensitivity & Counterfactual Audit
    sens_sum: Dict[str, dict] = {}
    for lbl, sd_map in sens_raw.items():
        vals = list(sd_map.values())
        n = float(len(vals))
        sens_sum[lbl] = {k: round(sum(v[k] for v in vals) / n, 5) for k in ("met", "async", "stress3", "bler20", "olla", "recov")}

    cf_sum: Dict[str, Dict[str, dict]] = {}
    for arm_l, sd_map in cf_raw.items():
        cf_sum[arm_l] = {}
        for rg in ("nominal_inf", "imp_high_bler_20pct", "ns_bler_recover_28pct_10s", "ood_sla_tighten_pure"):
            vals = [sd_map[str(sd)][rg] for sd in V45_SEEDS_5]
            n = float(len(vals))
            cf_sum[arm_l][rg] = {k: round(sum(v[k] for v in vals) / n, 5) for k in vals[0].keys()}

    # Suite V45-2: PLC P99 95% CI & Miss-Consequence Breakdown
    key_conseq_arms = (
        "CPPO_DynV_r5",
        "CPPO_Static_r5",
        "CPPO_NoVQ_DynV_r5",
        "CPPO_DynV_r3",
        "CPPO_Static_r3",
        "CPPO_NoVQ_DynV_r3",
        "CPPO_NoVQ_NoCBF",
        "CEM_Frozen_DynV_r5",
        "CEM_Frozen_DynV_r3",
        "OffPol_4Step_TR_r5",
        "Tuned120_VQDPP_r5_native",
        "Tuned120_MLWDF_r5_native",
        "Tuned120_VQDPP_r3",
        "CG_Type1_PF",
    )
    plc_p99_ci: Dict[str, dict] = {}
    miss_conseq: Dict[str, dict] = {}
    for arm in key_conseq_arms:
        miss_conseq[arm] = compute_miss_consequence_breakdown(ind_ep[arm])
        sds_use = ["-1"] if "-1" in ind_ep[arm] else sorted(ind_ep[arm].keys(), key=int)
        mat: List[List[float]] = []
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

    # Suite V45-6: Confirmatory (12) vs Exploratory (12) + Global 24-Test Cross-Family Holm FWER <= 0.05!
    def _ind_cl(arm: str, key: str) -> List[List[float]]:
        if "-1" in ind_ep[arm]:
            return [_cluster_ind_by_ep(ind_ep[arm]["-1"], episodes, key)]
        sds = sorted(ind_ep[arm].keys(), key=int)
        return [_cluster_ind_by_ep(ind_ep[arm][s], episodes, key) for s in sds]

    def _s3_cl(arm: str, key: str) -> List[List[float]]:
        if "-1" in sh_ep[arm]:
            return [[sum(sh_ep[arm]["-1"][rg][i][key] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))]]
        sds = sorted(sh_ep[arm].keys(), key=int)
        return [[sum(sh_ep[arm][s][rg][i][key] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))] for s in sds]

    def _ev_cl(arm: str, rg: str, key: str) -> List[List[float]]:
        if "-1" in ext_ep[arm]:
            return [[ext_ep[arm]["-1"][rg][i][key] for i in range(len(episodes))]]
        sds = sorted(ext_ep[arm].keys(), key=int)
        return [[ext_ep[arm][s][rg][i][key] for i in range(len(episodes))] for s in sds]

    conf_boots = {
        "CONF_CPPO_r5_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r5", "met"), _s3_cl("CPPO_Static_r5", "met")),
        "CONF_CPPO_r3_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r3", "met"), _s3_cl("CPPO_Static_r3", "met")),
        "CONF_CPPO_r2_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r2", "met"), _s3_cl("CPPO_Static_r2", "met")),
        "CONF_CPPO_r4_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r4", "met"), _s3_cl("CPPO_Static_r4", "met")),
        "CONF_CPPO_r5_vs_CEM_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPPO_DynV_r5", "async"), _ind_cl("CEM_Frozen_DynV_r5", "async")),
        "CONF_CPPO_r3_vs_CEM_r3_async": clustered_paired_bootstrap_es(_ind_cl("CPPO_DynV_r3", "async"), _ind_cl("CEM_Frozen_DynV_r3", "async")),
        "CONF_CPPO_VQ_r5_vs_NoVQ_async": clustered_paired_bootstrap_es(_ind_cl("CPPO_DynV_r5", "async"), _ind_cl("CPPO_NoVQ_DynV_r5", "async")),
        "CONF_CPPO_VQ_r3_vs_NoVQ_async": clustered_paired_bootstrap_es(_ind_cl("CPPO_DynV_r3", "async"), _ind_cl("CPPO_NoVQ_DynV_r3", "async")),
        "CONF_CPPO_r5_vs_Tuned120_VQDPP_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPPO_DynV_r5", "async"), _ind_cl("Tuned120_VQDPP_r5_native", "async")),
        "CONF_CPPO_r5_vs_Tuned120_MLWDF_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPPO_DynV_r5", "async"), _ind_cl("Tuned120_MLWDF_r5_native", "async")),
        "CONF_CPPO_r5_vs_CG_Type1_async": clustered_paired_bootstrap_es(_ind_cl("CPPO_DynV_r5", "async"), _ind_cl("CG_Type1_PF", "async")),
        "CONF_CPPO_r5_vs_Tuned120_MLWDF_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r5", "met"), _s3_cl("Tuned120_MLWDF_r5_native", "met")),
    }
    _apply_holm_inplace(conf_boots)

    expl_boots = {
        "EXPL_CPPO_r5_vs_CEM_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r5", "met"), _s3_cl("CEM_Frozen_DynV_r5", "met")),
        "EXPL_CPPO_r5_vs_Tuned120_VQDPP_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r5", "met"), _s3_cl("Tuned120_VQDPP_r5_native", "met")),
        "EXPL_CPPO_r5_vs_CG_Type1_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r5", "met"), _s3_cl("CG_Type1_PF", "met")),
        "EXPL_CPPO_r3_vs_Tuned120_VQDPP_r3_async": clustered_paired_bootstrap_es(_ind_cl("CPPO_DynV_r3", "async"), _ind_cl("Tuned120_VQDPP_r3", "async")),
        "EXPL_CPPO_r3_vs_Tuned120_VQDPP_r3_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r3", "met"), _s3_cl("Tuned120_VQDPP_r3", "met")),
        "EXPL_CPPO_r3_vs_Tuned120_MLWDF_r3_async": clustered_paired_bootstrap_es(_ind_cl("CPPO_DynV_r3", "async"), _ind_cl("Tuned120_MLWDF_r3", "async")),
        "EXPL_CPPO_r3_vs_Tuned120_MLWDF_r3_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r3", "met"), _s3_cl("Tuned120_MLWDF_r3", "met")),
        "EXPL_CPPO_r5_vs_OffPol_r5_async": clustered_paired_bootstrap_es(_ind_cl("CPPO_DynV_r5", "async")[:5], _ind_cl("OffPol_4Step_TR_r5", "async")),
        "EXPL_CPPO_r5_vs_OffPol_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_DynV_r5", "met")[:5], _s3_cl("OffPol_4Step_TR_r5", "met")),
        "EXPL_CPPO_NoVQ_r5_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("CPPO_NoVQ_DynV_r5", "met"), _s3_cl("CPPO_NoVQ_Static_r5", "met")),
        "EXPL_Interaction_CPPO_VQ_x_DynV_r5_stress3": clustered_2x2_interaction(_s3_cl("CPPO_DynV_r5", "met"), _s3_cl("CPPO_Static_r5", "met"), _s3_cl("CPPO_NoVQ_DynV_r5", "met"), _s3_cl("CPPO_NoVQ_Static_r5", "met")),
        "EXPL_ExtVal_2HopUnaligned_CPPO_r5_vs_CG_async": clustered_paired_bootstrap_es(_ev_cl("CPPO_DynV_r5", "tsn_2hop_tandem_unaligned", "async"), _ev_cl("CG_Type1_PF", "tsn_2hop_tandem_unaligned", "async")),
    }
    _apply_holm_inplace(expl_boots)

    all_raw_p = {k: v["boot_p_raw"] for k, v in {**conf_boots, **expl_boots}.items()}
    global_holm = holm_bonferroni_adjust(all_raw_p, n_boot=4000)
    for k, gh in global_holm.items():
        tgt = conf_boots[k] if k in conf_boots else expl_boots[k]
        tgt["p_holm_global_str"] = gh["p_holm_str"]
        tgt["sig_holm_global_005"] = gh["sig_005"]

    # Pre-Registered 5 Binary Gates (All Protected Under Global 24-Test FWER <= 0.05)
    g1 = (
        ind_sum["CPPO_DynV_r5"]["all_slas_met_frac_mean"] >= 0.995
        and (plc_p99_ci["CPPO_DynV_r5"]["ci95_high"] is not None and plc_p99_ci["CPPO_DynV_r5"]["ci95_high"] <= 11.0)
        and conf_boots["CONF_CPPO_r5_DynV_vs_Static_stress3"]["mean_diff"] > 0.0
        and conf_boots["CONF_CPPO_r5_DynV_vs_Static_stress3"]["sig_holm_global_005"]
    )
    cppo_r5_s3 = sum(sh_sum[rg]["CPPO_DynV_r5"]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0
    cem_r5_s3 = sum(sh_sum[rg]["CEM_Frozen_DynV_r5"]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0
    g2 = (
        conf_boots["CONF_CPPO_r5_vs_CEM_r5_async"]["mean_diff"] > 0.0
        and conf_boots["CONF_CPPO_r5_vs_CEM_r5_async"]["sig_holm_global_005"]
        and conf_boots["CONF_CPPO_r3_vs_CEM_r3_async"]["mean_diff"] > 0.0
        and conf_boots["CONF_CPPO_r3_vs_CEM_r3_async"]["sig_holm_global_005"]
        and (cppo_r5_s3 >= cem_r5_s3 - 0.015)
    )
    g3 = all(
        conf_boots[k]["mean_diff"] > 0.0 and conf_boots[k]["sig_holm_global_005"]
        for k in (
            "CONF_CPPO_r2_DynV_vs_Static_stress3",
            "CONF_CPPO_r3_DynV_vs_Static_stress3",
            "CONF_CPPO_r4_DynV_vs_Static_stress3",
            "CONF_CPPO_r5_DynV_vs_Static_stress3",
            "CONF_CPPO_VQ_r5_vs_NoVQ_async",
            "CONF_CPPO_VQ_r3_vs_NoVQ_async",
        )
    )
    g4 = all(
        conf_boots[k]["mean_diff"] > 0.0 and conf_boots[k]["sig_holm_global_005"]
        for k in (
            "CONF_CPPO_r5_vs_Tuned120_VQDPP_r5_async",
            "CONF_CPPO_r5_vs_Tuned120_MLWDF_r5_async",
            "CONF_CPPO_r5_vs_CG_Type1_async",
            "CONF_CPPO_r5_vs_Tuned120_MLWDF_r5_stress3",
        )
    )
    sens_ok = all(v["met"] >= 0.995 for v in sens_sum.values())
    cf_r3 = cf_sum["CPPO_DynV_r3"]
    cf_ok = (
        cf_r3["imp_high_bler_20pct"]["dynv_action_change_frac"] >= 10.0 * max(1e-4, cf_r3["nominal_inf"]["dynv_action_change_frac"])
        and cf_r3["ood_sla_tighten_pure"]["cbf_true_override_frac"] >= 3.0 * max(1e-4, cf_r3["nominal_inf"]["cbf_true_override_frac"])
    )
    lat_c5_16 = cost_13["CPPO_DynV_r5 (StdRL Default)"]["lat_16ue"]["p99_us"]
    lat_c3_32 = cost_13["CPPO_DynV_r3 (StdRL Eff)"]["lat_32ue"]["p99_us"]
    lat_bnb_32 = cost_13["Exact_BnB_CPPO_DynV_r3 (Same Front)"]["lat_32ue"]["p99_us"]
    g5 = sens_ok and cf_ok and (lat_c5_16 < 500.0) and (lat_c3_32 < lat_bnb_32)

    gates = {
        "G1_stdrl_r5_safety_default_global_fwer": bool(g1),
        "G2_stdrl_beats_frozen_cem_equal_budget": bool(g2),
        "G3_stdrl_complete_pareto_and_vq_global_fwer": bool(g3),
        "G4_stdrl_beats_native_120ep_rules_global_fwer": bool(g4),
        "G5_sensitivity_counterfactual_and_latency": bool(g5),
        "V45_ALL_GATES_PASS": bool(g1 and g2 and g3 and g4 and g5),
    }

    summary = {
        "artifact_id": out_dir.name,
        "phase": tag,
        "split": split,
        "episodes": [episodes[0], episodes[-1]],
        "n_episodes": len(episodes),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "frozen_v4_locks_verified": v4_locks,
        "v45_module_sha256": mod_sha,
        "v45_gates": gates,
        "indist_3reg": ind_sum,
        "shifts": sh_sum,
        "plc_p99_bootstrap_ci": plc_p99_ci,
        "miss_consequence_breakdown": miss_conseq,
        "oarc_dynv_sensitivity_r5": sens_sum,
        "counterfactual_audit": cf_sum,
        "external_validity": ext_sum,
        "complete_13method_cost": cost_13,
        "bootstrap_confirmatory_holm": conf_boots,
        "bootstrap_exploratory_holm": expl_boots,
    }
    write_json(out_dir / f"summary_{tag}.json", summary)
    _write_v45_report(out_dir / f"REPORT_{tag.upper()}.md", summary)
    print(
        f"[v4.5 {tag.upper()}] DONE in {summary['elapsed_seconds']}s | "
        + " ".join(f"{k.split('_')[0]}={v}" for k, v in gates.items() if k != "V45_ALL_GATES_PASS")
        + f" -> ALL_PASS={gates['V45_ALL_GATES_PASS']}",
        flush=True,
    )
    return summary


def _write_v45_report(path: Path, s: dict) -> None:
    g = s["v45_gates"]
    ind = s["indist_3reg"]
    sh = s["shifts"]
    lines = [
        f"# Stage `v4.5-StdRL` Standard Safe-RL Successor Report — `{s['phase'].upper()}` (`{s['split']} [{s['episodes'][0]}..{s['episodes'][1]}]`, `N = {s['n_episodes']}` Eps)",
        "",
        f"- **Elapsed**: `{s['elapsed_seconds']} s` | **Frozen `v4` Locks Verified**: `{s['frozen_v4_locks_verified']}/63` untouched",
        f"- **Pre-Registered Global-FWER (24-Test) Gates**: `G1_SafeDefault={g['G1_stdrl_r5_safety_default_global_fwer']}`, `G2_BeatCEM={g['G2_stdrl_beats_frozen_cem_equal_budget']}`, `G3_ParetoVQ={g['G3_stdrl_complete_pareto_and_vq_global_fwer']}`, `G4_NativeRules={g['G4_stdrl_beats_native_120ep_rules_global_fwer']}`, `G5_SensCFCost={g['G5_sensitivity_counterfactual_and_latency']}` -> **`V45_ALL_GATES_PASS={g['V45_ALL_GATES_PASS']}`**",
        "",
        f"## 1. Standard Safe-RL (`CPPO-PID-DualGAE`) Complete `VQ x DynV` 2x2 Factorial, Full `r=2..5` Pareto, Frozen `CEM-ES` & Native `120`-Ep Rules (`N = {s['n_episodes']}`)",
        "",
        "| Arm (Seeds) | Optimizer / Role | In-Dist Met% | In-Dist Async% | In-Dist W-UE% | PLC P99 (ms) | `BLER20` | `OLLA` | `Recov28%` | **3-Stress Mean** | `SLA Tighten` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows1 = (
        ("CPPO_DynV_r5", "**StdRL Safety-First Default (`r=5`)**"),
        ("CPPO_Static_r5", "StdRL Static Barrier (`r=5`)"),
        ("CPPO_NoVQ_DynV_r5", "StdRL NoVQ Anchor + DynV (`r=5`)"),
        ("CPPO_NoVQ_Static_r5", "StdRL NoVQ Anchor Static (`r=5`)"),
        ("CPPO_DynV_r3", "**StdRL Efficiency-First (`r=3`)**"),
        ("CPPO_Static_r3", "StdRL Static Barrier (`r=3`)"),
        ("CPPO_NoVQ_DynV_r3", "StdRL NoVQ + DynV (`r=3`)"),
        ("CPPO_NoVQ_Static_r3", "StdRL NoVQ Static (`r=3`)"),
        ("CPPO_NoVQ_NoCBF", "StdRL Pure NoVQ (No Lex-CBF)"),
        ("CPPO_DynV_r4", "StdRL Intermediate (`r=4`)"),
        ("CPPO_Static_r4", "StdRL Static (`r=4`)"),
        ("CPPO_DynV_r2", "StdRL Aggressive (`r=2`)"),
        ("CPPO_Static_r2", "StdRL Static (`r=2`)"),
        ("CEM_Frozen_DynV_r5", "Frozen `v4` CEM-ES (`r=5`, 968 eps)"),
        ("CEM_Frozen_DynV_r3", "Frozen `v4` CEM-ES (`r=3`, 968 eps)"),
        ("OffPol_4Step_TR_r5", "StdRL Off-Policy 4-Step DC (`r=5`)"),
        ("OffPol_4Step_TR_r3", "StdRL Off-Policy 4-Step DC (`r=3`)"),
        ("Tuned120_VQDPP_r5_native", "Native 120-ep VQ-DPP (`r=5`)"),
        ("Tuned120_MLWDF_r5_native", "Native 120-ep M-LWDF (`r=5`)"),
        ("Tuned120_VQDPP_r3", "120-ep VQ-DPP (`r=3`)"),
        ("Tuned120_MLWDF_r3", "120-ep M-LWDF (`r=3`)"),
        ("CG_Type1_PF", "3GPP Rel-16/18 CG-T1 + PF"),
        ("jwr_pf_fair", "Fair TSCAI JWR-PF"),
    )
    for arm, role in rows1:
        ri = ind[arm]
        s3 = sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        ps = f"{ri['plc_p99_survival_ms_mean']:.2f}" if ri["plc_p99_survival_ms_mean"] is not None else ">100"
        tig = f"{sh['ood_sla_tighten_pure'][arm]['all_slas_met_frac_mean']*100:.1f}%" if arm in sh.get("ood_sla_tighten_pure", {}) else "—"
        nm = f"**{arm}**" if arm in ("CPPO_DynV_r5", "CPPO_DynV_r3") else f"`{arm}`"
        lines.append(
            f"| {nm} ({ri['n_seeds']}) | {role} | {ri['all_slas_met_frac_mean']*100:.1f}% | {ri['async_event_rate_mean']*100:.2f}% | "
            f"{ri['async_worst_ue_mean']*100:.2f}% | {ps} | "
            f"{sh['imp_high_bler_20pct'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['phy_olla_inspired_shock'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['ns_bler_recover_28pct_10s'][arm]['all_slas_met_frac_mean']*100:.1f}% | **{s3:.1f}%** | {tig} |"
        )

    lines += [
        "",
        "## 2. Exact `PLC P99 Survival (ms)` 95% Clustered Bootstrap CI & Miss-Consequence Breakdown",
        "",
        "| Arm | PLC P99 Mean [95% CI] (ms) | Slipped / Total | PLC / Vis Slips | Mean (Max) Exc PLC | Mean (Max) Exc Vis | Mean SF |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for arm, c in s["miss_consequence_breakdown"].items():
        ci = s["plc_p99_bootstrap_ci"][arm]
        ci_s = f"{ci['mean']:.2f} [{ci['ci95_low']:.2f}, {ci['ci95_high']:.2f}]" if ci["mean"] is not None else ">100"
        lines.append(
            f"| `{arm}` | {ci_s} | {c['slipped_episodes']}/{c['total_rollouts']} ({c['slip_rate_pct']:.2f}%) | "
            f"{c['plc_caused_slips']} / {c['vision_caused_slips']} | "
            f"{c['mean_plc_excess_frames_when_slipped']:.2f} ({c['max_plc_excess_frames']}) | "
            f"{c['mean_vis_excess_frames_when_slipped']:.2f} ({c['max_vis_excess_frames']}) | {c['mean_shortfall_conditional_on_slip']:.5f} |"
        )

    lines += [
        "",
        "## 3. `OARC-DynV` Hyperparameter Sensitivity Sweep (`CPPO_DynV_r5`, `5` Seeds — Closes `P1-5`!)",
        "",
        "| Config (`gamma_v`, `v_min`) | In-Dist Met% | In-Dist Async% | `BLER20` | `OLLA` | `Recov28%` | **3-Stress Mean** |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl, v in s["oarc_dynv_sensitivity_r5"].items():
        lines.append(
            f"| `{lbl}` | {v['met']*100:.1f}% | {v['async']*100:.2f}% | {v['bler20']*100:.1f}% | {v['olla']*100:.1f}% | {v['recov']*100:.1f}% | **{v['stress3']*100:.1f}%** |"
        )

    lines += [
        "",
        "## 4. Bit-Exact Counterfactual Mechanism Activation Audit on Standard Safe-RL (`5` Seeds)",
        "",
        "| Arm | Regime | RL-Unchanged% | CBF True Override% | CBF UE-Set% | DynV Active% | DynV Action-Change% | Mean `V(t)` | Min `V(t)` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_l, rg_map in s["counterfactual_audit"].items():
        for rg, r in rg_map.items():
            lines.append(
                f"| `{arm_l}` | `{rg}` | {r['rl_unchanged_grant_frac']*100:.2f}% | {r['cbf_true_override_frac']*100:.2f}% | "
                f"{r['cbf_ue_set_override_frac']*100:.2f}% | {r['dynv_active_frac']*100:.2f}% | "
                f"**{r['dynv_action_change_frac']*100:.2f}%** | {r['mean_v_t']:.2f} | {r['min_v_t']:.2f} |"
            )

    lines += [
        "",
        f"## 5. External Validity (`N = {s['n_episodes']}`: `mix_plc_heavy`, Unaligned `+2.08 ms` 2-Hop TSN, `multicell_ici_surge`)",
        "",
        "| Arm | `mix_plc_heavy` (Met / Async) | `tsn_2hop_unaligned` (Met / Async) | `multicell_ici_surge` (Met / Async) |",
        "|---|---:|---:|---:|",
    ]
    ev = s["external_validity"]
    for arm in ("CPPO_DynV_r5", "CPPO_Static_r5", "CPPO_DynV_r3", "CEM_Frozen_DynV_r5", "CEM_Frozen_DynV_r3", "Tuned120_VQDPP_r5_native", "Tuned120_MLWDF_r5_native", "CG_Type1_PF"):
        cols = [f"{ev[rg][arm]['all_slas_met_frac_mean']*100:.1f}% / {ev[rg][arm]['async_event_rate_mean']*100:.2f}%" for rg in V45_EXTVAL_REGIMES]
        lines.append(f"| `{arm}` | {cols[0]} | {cols[1]} | {cols[2]} |")

    lines += [
        "",
        "## 6. Unified `13`-Method Cost, Analytical FLOPs & `16 UE / 32 UE` Latency Table (Pure CPython Kernel)",
        "",
        "| Method | Params | Mem (KB) | FLOPs (16/32 UE) | Budget | Wall (s/sd) | 16-UE Mean/P95/P99 (us) | **32-UE Mean/P95/P99 (us)** |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for m, r in s["complete_13method_cost"].items():
        l16, l32 = r["lat_16ue"], r["lat_32ue"]
        lines.append(
            f"| `{m}` | {r['params']} | {r['state_and_weights_kb']:.2f} | {r['flops_per_batch_16ue']:,} / {r['flops_per_batch_32ue']:,} | "
            f"{r['train_val_episodes']} | {r['train_wall_s_per_seed']:.1f} | "
            f"{l16['mean_us']:.1f} / {l16['p95_us']:.1f} / **{l16['p99_us']:.1f}** | "
            f"{l32['mean_us']:.1f} / {l32['p95_us']:.1f} / **{l32['p99_us']:.1f}** |"
        )

    for sec_title, bmap in (
        ("## 7. Confirmatory Primary Family (`12` Tests — Family Holm & **Global 24-Test Holm FWER <= 0.05**)", s["bootstrap_confirmatory_holm"]),
        ("## 8. Exploratory Secondary & 2x2 Interaction Family (`12` Tests — Separately Labeled + Global Holm)", s["bootstrap_exploratory_holm"]),
    ):
        lines += [
            "",
            sec_title,
            "",
            "| Test | Clusters | Mean Diff | 95% CI | **Cohen's d_z** | Ep W/T/L | Raw p | Family Holm | **Global Holm (24)** | Global Sig |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|:---:|",
        ]
        for k, b in bmap.items():
            lines.append(
                f"| `{k}` | `{b['n_seeds_a']}v{b['n_seeds_b']}, E={b['n_episode_clusters']}` | {b['mean_diff']*100:+.2f} pp | [{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp | "
                f"**{b['cohens_dz']:+.2f}** | `{b['ep_win_tie_loss']}` | `{b['boot_p_raw_str']}` | `{b['p_holm_str']}` | "
                f"**`{b['p_holm_global_str']}`** | `{b['sig_holm_global_005']}` |"
            )

    path.write_text("\n".join(lines), encoding="utf-8")


def retrain_v45_novq_only(out_path: Path = V45_TRAINED_BUNDLE, max_workers: int = 14) -> dict:
    """Fairly retrain ONLY `cppo_pid_bal_novq` (`10` seeds) with uncapped `V45_CPPO_NOVQ_CFG` strictly on `TRAIN [0..911]`."""
    verify_all_v4_63_locks_untouched()
    bundle = json.loads(out_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    jobs = [("cppo_pid_bal_novq", sd) for sd in E3_SEEDS_10]
    nv_ckpts, nv_metas = {}, {}
    print(f"[v4.5 TRAIN-NOVQ] Retraining 10 fair NoVQ seeds with uncapped PID-Lag (lam_max=18)...", flush=True)
    with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs))) as pool:
        for _, sd, th, meta in pool.map(_v45_train_worker, jobs):
            nv_ckpts[str(sd)] = th
            nv_metas[str(sd)] = meta
            print(
                f"  [TRAIN-NOVQ] sd={sd} ({meta['wall_seconds']}s) | "
                f"val={meta['train_val_all_met']*100:.1f}%/{meta['train_val_async']*100:.2f}% "
                f"lam={meta['final_pid_lam']} ({meta['selection_tier']})",
                flush=True,
            )
    bundle["checkpoints"]["cppo_pid_bal_novq"] = nv_ckpts
    bundle["meta"]["cppo_pid_bal_novq"] = nv_metas
    write_json(out_path, bundle)
    print(f"[v4.5 TRAIN-NOVQ] Updated {out_path} in {time.perf_counter()-t0:.1f}s.", flush=True)
    return bundle


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-all", action="store_true")
    ap.add_argument("--retrain-novq", action="store_true")
    ap.add_argument("--phase", choices=("dev", "cert12"), default=None)
    ap.add_argument("--i-confirm-approved-one-shot-v45-cert12", action="store_true")
    ap.add_argument("--max-workers", type=int, default=14)
    args = ap.parse_args()
    if args.train_all:
        train_v45_bundle(max_workers=args.max_workers)
    if args.retrain_novq:
        retrain_v45_novq_only(max_workers=args.max_workers)
    if args.phase == "dev":
        run_stage_v45("dev", max_workers=args.max_workers)
    elif args.phase == "cert12":
        if not args.i_confirm_approved_one_shot_v45_cert12:
            raise SystemExit("Refusing blind CERT12 without --i-confirm-approved-one-shot-v45-cert12!")
        run_stage_v45("cert12", max_workers=args.max_workers)


if __name__ == "__main__":
    main()
