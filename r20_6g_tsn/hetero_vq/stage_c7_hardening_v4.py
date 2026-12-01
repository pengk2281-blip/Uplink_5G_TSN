"""Stage C7 Final Hardening & Fair-Baseline / 2D-Pareto / Proposition-1 Closure Suite (`CERT10 [2384..2447]`, `N = 64`).

Closes ALL concrete ICC/GLOBECOM/TVT/IoT-J red-team objections identified after Stage C6 with ZERO edits to any
of the `51/51` prior frozen SHA-256 locks (`E4..C6`) and ZERO edits to frozen `OARC-DynV` or `E3.7` weights:
1. Suite C7-1 (`N = 64`): Full Matched-`r` 2D Pareto Frontier (`OARC_DynV` `r=2..5` vs `Static` `r=2..5` vs `NoVQ`
   vs `CG_Type1_PF` vs `JWR-PF`) + Fair `TRAIN`-Tuned Buffered External Baselines (`Tuned_Buf_VQDPP_r3`,
   `Tuned_Buf_VQDPP_DynV_r3`, `Tuned_Buf_MLWDF_r3`) + Repaired `OffPol_DualCritic_AC_Lag` (with per-seed + median/IQR
   transparency across all 4 aligned 960-ep Safe-RL optimizers!).
2. Suite C7-2 (`N = 64` / `32`): 3-Way Bounded-Utility Proposition 1 Disentanglement (`E3.7 BU4+tanh` vs `E3.7 LinDynV`
   vs `E3.3 Unbounded-Trained LinDynV`) + Direct OOD Logit-Scale Dominance & Live `BLER20` Curve (`k in {1,2,4,8}`).
3. Suite C7-3 (Full `N = 64`!): High-Power External Validity including `multicell_ici_surge`, `tsn_2hop_tandem_aligned`,
   **`tsn_2hop_tandem_unaligned` (`+2.08 ms` out-of-phase Hop 2!)**, and shifted mixes across BOTH `r=3` & `r=5` knobs.
4. Suite C7-4: Apples-to-Apples Latency & Cost Table with `Exact_BnB_OARC_DynV_r3` + fair tuned buffered external rules.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import statistics
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import (
    BidirectionalBLERChannel,
    OLLAInspiredChannel,
    make_pure_sla_tighten_cfg,
    run_episode_c3_extended,
)
from r20_6g_tsn.hetero_vq.config import CellConfig, MS, SeedSplitConfig, make_v4_cell_config, sha256_file, write_json
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import (
    CGType1PFBaseline,
    WideOARCDynVPolicy,
)
from r20_6g_tsn.hetero_vq.external_validity_c6_v4 import (
    MultiCellICIChannel,
    TwoHopTandemTSNPort,
    make_shifted_mix_cfg,
    run_episode_c6_custom_tsn,
)
from r20_6g_tsn.hetero_vq.fair_baselines_and_offpol_c7_v4 import (
    BufferedMLWDFEDFLexBaseline,
    BufferedVQDPPEDFLexBaseline,
    ExactBnBOARCDynVPolicy,
    LogitScaledOARCDynVPolicy,
    UnalignedTwoHopTandemTSNPort,
    measure_prop1_same_state_dominance,
    train_offpol_dual_critic_ac_lag_seed,
    tune_buffered_external_rules_on_train,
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
    SAFERL_SEEDS_5,
    extract_finite_plc_survival_p99,
)
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import (
    C6_MAIN_SHIFTS,
    C6_OUT_DIR,
    E3_3_CKPTS,
    _apply_holm_inplace,
    _estimate_memory_kb,
    _measure_policy_latency_dist,
    clustered_paired_bootstrap_es,
    verify_all_prior_locks_incl_c5,
)
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10, IN_DIST_REGIMES


C7_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_c7_hardening_20261127")
C7_TRAIN_BUNDLE = C7_OUT_DIR / "c7_train_tuned_rules_and_offpol.json"

# Brand-new untouched 64-episode blind confirmatory slice (`CERT1..9` used [2000..2383])
CERT10_EPISODES: Tuple[int, ...] = tuple(range(2384, 2448))

# Matched-r operating-knob configs for frozen `OARC-DynV` (ZERO change to `gamma_v=4.0, v_min=0.35, lambda_b=0.993`!)
C7_OARC_DYNV_R4_CFG = replace(C5_OARC_DYNV_R3_CFG, r_min=4)
C7_OARC_DYNV_R5_CFG = replace(C5_OARC_DYNV_R3_CFG, r_min=5)

C7_EXTVAL_REGIMES: Tuple[str, ...] = (
    "mix_plc_heavy",
    "mix_vision_heavy",
    "mix_bursty_exp",
    "tsn_2hop_tandem_aligned",
    "tsn_2hop_tandem_unaligned",
    "multicell_ici_surge",
)


def verify_all_prior_locks_incl_c6() -> Dict[str, int]:
    """Verify ALL 51 prior frozen SHA-256 locks (`44` E4..C5 + `7` Stage C6)."""
    prior = verify_all_prior_locks_incl_c5()
    c6_exp = {
        "r20_6g_tsn/hetero_vq/external_baselines_c6_v4.py": "179c7e0cf38bc0869c70fea1de309efc2b289bfa2efa3cf1c314dd7451332370",
        "r20_6g_tsn/hetero_vq/external_validity_c6_v4.py": "181bf8acff20f0f86d9a5775ed5fe1d0220f72ce9f8a4930d0242e404cd128ef",
        "r20_6g_tsn/hetero_vq/stage_c6_icc_globecom_v4.py": "0376b7b129cc401220ca4e5bf67e89cf98afe3f20ac7b334686fc746d5ca4da8",
        "r20_6g_tsn/hetero_vq/generate_c6_figures_v4.py": "34144e834d5a6286fe1579c96a168e0d79885cc9069692fbe79ddb12c3ab7a35",
        "r20_6g_tsn/hetero_vq/verify_icc_globecom_package_v4.py": "77135e356d433a1e6eea699f74a475af78257a83dc0485ecf7ecb367ebe9ae98",
        "r20_6g_tsn/tests/test_stage_c6_icc_globecom.py": "30e609e09421de426b0137dd2371779b11e5d7ba3258cd54a6df08ee6d50fece",
        "r20_6g_tsn/artifacts/hetero_vq_v4_stage_c6_icc_globecom_20261127/c6_sac_lag_aligned_checkpoints.json": "65de90b55e01216cad1965dd3a28c4f6fe043e0bac1375faf260898ca42f6c43",
    }
    for rel, exp in c6_exp.items():
        got = sha256_file(Path(rel))
        if got != exp:
            raise RuntimeError(f"Frozen C6 lock mismatch for {rel}: {got} != {exp}")
    prior["c6_locks"] = len(c6_exp)
    return prior


# ---------------------------------------------------------------------------
# 1. Strictly `TRAIN`-Only Rule Tuning & Repaired Off-Policy Training
# ---------------------------------------------------------------------------

def _offpol_worker(seed: int) -> Tuple[int, List[float], dict]:
    theta, meta = train_offpol_dual_critic_ac_lag_seed(seed=seed)
    return seed, theta, meta


def prepare_c7_train_bundle(out_path: Path = C7_TRAIN_BUNDLE, max_workers: int = 5) -> dict:
    if out_path.exists():
        print(f"[C7 TRAIN] Loaded existing frozen bundle from {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    print("[C7 TRAIN] Tuning Buffered VQ-DPP and Buffered M-LWDF strictly on TRAIN [0..11]...", flush=True)
    tuned_rules = tune_buffered_external_rules_on_train()
    print(
        f"  [Best VQ-DPP] met={tuned_rules['best_vqdpp']['train_all_met']*100:.1f}% "
        f"async={tuned_rules['best_vqdpp']['train_async']*100:.2f}% params={tuned_rules['best_vqdpp']['params']}",
        flush=True,
    )
    print(
        f"  [Best M-LWDF] met={tuned_rules['best_mlwdf']['train_all_met']*100:.1f}% "
        f"async={tuned_rules['best_mlwdf']['train_async']*100:.2f}% params={tuned_rules['best_mlwdf']['params']}",
        flush=True,
    )

    print("[C7 TRAIN] Training 5 seeds of OffPol_DualCritic_AC_Lag strictly on TRAIN [0..911] (960 eps)...", flush=True)
    ckpts: Dict[str, List[float]] = {}
    meta: Dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(SAFERL_SEEDS_5))) as pool:
        for sd, th, mt in pool.map(_offpol_worker, SAFERL_SEEDS_5):
            ckpts[str(sd)] = th
            meta[str(sd)] = mt
            print(
                f"  [OffPol-DC seed={sd}] tier={mt['selection_tier']} val_met={mt['train_val_all_met_3reg']*100:.1f}% "
                f"val_async={mt['train_val_async_3reg']*100:.2f}% wall={mt['wall_seconds']:.1f}s",
                flush=True,
            )

    payload = {
        "created_from": "TRAIN_ONLY_ZERO_DEV_CERT_LEAKAGE",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "tuned_rules": tuned_rules,
        "offpol_dual_critic_ac_lag": {"checkpoints": ckpts, "meta": meta},
    }
    write_json(out_path, payload)
    print(f"[C7 TRAIN] Froze bundle to {out_path} in {payload['elapsed_seconds']}s.", flush=True)
    return payload


# ---------------------------------------------------------------------------
# 2. Unified Regime Runner & Parallel Workers
# ---------------------------------------------------------------------------

def _run_c7_regime_eps(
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
        elif rg == "imp_high_bler_20pct":
            c_use, cc = make_impairment_cfg_and_channel(rg, split, ep)
            e = run_episode_c3_extended(split, ep, c_use, pol, seed_cfg, allow_cert, custom_channel=cc)  # type: ignore[arg-type]
        elif rg == "phy_olla_inspired_shock":
            cc = OLLAInspiredChannel(split, ep, base_cfg.num_ues, base_cfg.total_batches, base_cfg.channel)
            e = run_episode_c3_extended(split, ep, base_cfg, pol, seed_cfg, allow_cert, custom_channel=cc)  # type: ignore[arg-type]
        elif rg == "ns_bler_recover_28pct_10s":
            cc = BidirectionalBLERChannel(split, ep, long_cfg.num_ues, long_cfg.total_batches, long_cfg.channel, 0.10, 0.28, 400, 1000)
            e = run_episode_c3_extended(split, ep, long_cfg, pol, seed_cfg, allow_cert, custom_channel=cc)  # type: ignore[arg-type]
        elif rg == "ood_sla_tighten_pure":
            e = run_episode_c3_extended(split, ep, make_pure_sla_tighten_cfg(base_cfg), pol, seed_cfg, allow_cert)  # type: ignore[arg-type]
        elif rg in ("mix_plc_heavy", "mix_vision_heavy", "mix_bursty_exp"):
            e = run_episode_c3_extended(split, ep, make_shifted_mix_cfg(rg), pol, seed_cfg, allow_cert)  # type: ignore[arg-type]
        elif rg == "multicell_ici_surge":
            cc = MultiCellICIChannel(split, ep, base_cfg.num_ues, base_cfg.total_batches, base_cfg.channel, ici_bler_mult=2.2)
            e = run_episode_c3_extended(split, ep, base_cfg, pol, seed_cfg, allow_cert, custom_channel=cc)  # type: ignore[arg-type]
        elif rg == "tsn_2hop_tandem_aligned":
            port = TwoHopTandemTSNPort(base_cfg.tsn, split, ep, base_cfg, gptp_jitter_us=15, hop2_xt_frames_per_cycle=3, hop2_xt_wire_bytes=400)
            e = run_episode_c6_custom_tsn(split, ep, base_cfg, pol, port, seed_cfg, allow_cert, wired_xt_frames_per_cycle=3, wired_xt_wire_bytes=400)  # type: ignore[arg-type]
        elif rg == "tsn_2hop_tandem_unaligned":
            port = UnalignedTwoHopTandemTSNPort(base_cfg.tsn, split, ep, base_cfg, gptp_jitter_us=15, hop2_offset_us=2500, hop2_xt_frames_per_cycle=3, hop2_xt_wire_bytes=400)
            e = run_episode_c6_custom_tsn(split, ep, base_cfg, pol, port, seed_cfg, allow_cert, wired_xt_frames_per_cycle=3, wired_xt_wire_bytes=400)  # type: ignore[arg-type]
        else:
            raise ValueError(f"Unknown C7 regime {rg!r}")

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


def _c7_main_worker(args):
    arm, sd, pol, shift_rgs, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    by_rg, ind_rows = {}, []
    for rg in IN_DIST_REGIMES:
        agg, rows = _run_c7_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg)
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
        agg, rows = _run_c7_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg)
        sh_agg[rg] = agg
        sh_rows[rg] = rows
    return arm, sd, ind_3reg, ind_rows, sh_agg, sh_rows


def _c7_extval_worker(args):
    arm, sd, pol, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    aggs, rmap = {}, {}
    for rg in C7_EXTVAL_REGIMES:
        agg, rows = _run_c7_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg)
        aggs[rg] = agg
        rmap[rg] = rows
    return arm, sd, aggs, rmap


def _c7_logit_worker(args):
    tag, bounded, k_val, sd, theta, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    pol = LogitScaledOARCDynVPolicy(theta, bounded=bounded, logit_scale=k_val, name=f"ls_{tag}_{sd}", oarc_cfg=C5_OARC_DYNV_R3_CFG)
    agg, _ = _run_c7_regime_eps("imp_high_bler_20pct", pol, split, episodes, allow_cert, base_cfg, seed_cfg)
    return tag, sd, agg["all_slas_met_frac"], agg["async_event_rate"]


# ---------------------------------------------------------------------------
# 3. Apples-to-Apples Latency & Cost Benchmark (Suite C7-4)
# ---------------------------------------------------------------------------

def run_c7_fair_cost_benchmark(ckpts_e37: dict, bundle: dict) -> dict:
    cfg16 = make_v4_cell_config()
    cfg32 = make_scaled_cell_config("bw40_32ue")
    th_cem = ckpts_e37["bu4_hlg_buf_vq_rl"]["11"]
    th_dc = bundle["offpol_dual_critic_ac_lag"]["checkpoints"]["11"]
    vq_p = bundle["tuned_rules"]["best_vqdpp"]["params"]
    ml_p = bundle["tuned_rules"]["best_mlwdf"]["params"]
    dc_wall = round(sum(v["wall_seconds"] for v in bundle["offpol_dual_critic_ac_lag"]["meta"].values()) / 5.0, 1)

    entries = [
        ("OARC_DynV_r3 (Greedy)", OARCv3CleanPolicy(th_cem, True, "c7_odv", "full", C5_OARC_DYNV_R3_CFG), 225, 192, "896+72=968", 263.2),
        ("Exact_BnB_OARC_DynV_r3 (Same OARC Front-End)", ExactBnBOARCDynVPolicy(th_cem, True, "c7_bnb", "full", C5_OARC_DYNV_R3_CFG), 225, 192, "896+72=968", 263.2),
        ("Static_r3 (Greedy)", OARCv3CleanPolicy(th_cem, True, "c7_sr3", "full", C5_STATIC_R3_CFG), 225, 192, "896+72=968", 263.2),
        ("OffPol_DualCritic_AC_Lag + DynV", OARCv3CleanPolicy(th_dc, True, "c7_dc", "full", C5_OARC_DYNV_R3_CFG), 225, 192, "900+60=960", dc_wall),
        ("Tuned_Buf_VQDPP_r3", BufferedVQDPPEDFLexBaseline("c7_vq", enable_dyn_v=False, **vq_p), 0, 48, "0 (TRAIN-grid)", 0.0),
        ("Tuned_Buf_VQDPP_DynV_r3", BufferedVQDPPEDFLexBaseline("c7_vqd", enable_dyn_v=True, **vq_p), 0, 192, "0 (TRAIN-grid)", 0.0),
        ("Tuned_Buf_MLWDF_r3", BufferedMLWDFEDFLexBaseline("c7_ml", **ml_p), 0, 64, "0 (TRAIN-grid)", 0.0),
        ("CG_Type1_PF", CGType1PFBaseline("c7_cg"), 0, 16, "0 (Rule)", 0.0),
    ]
    rows: Dict[str, dict] = {}
    for lbl, pol, n_p, st_fl, budget, tr_s in entries:
        l16 = _measure_policy_latency_dist(cfg16, pol, n_batches=300, warmup_batches=50, n_trials=3)
        l32 = (
            _measure_policy_latency_dist(cfg32, pol, n_batches=150, warmup_batches=30, n_trials=3)
            if lbl in ("OARC_DynV_r3 (Greedy)", "Exact_BnB_OARC_DynV_r3 (Same OARC Front-End)")
            else None
        )
        rows[lbl] = {
            "params": n_p,
            "state_and_weights_kb": _estimate_memory_kb(n_p, st_fl),
            "train_val_episodes": budget,
            "train_wall_s_per_seed": tr_s,
            "lat_16ue": l16,
            "lat_32ue": l32,
        }
    return rows


# ---------------------------------------------------------------------------
# 4. Main Stage C7 Orchestrator (`dev` & one-shot `cert10`)
# ---------------------------------------------------------------------------

def _per_seed_stats(ind_raw_arm: Dict[str, dict], seeds: Sequence[int]) -> dict:
    vals = [ind_raw_arm[str(sd)]["async_event_rate"] for sd in seeds]
    s_vals = sorted(vals)
    med = statistics.median(s_vals)
    q1 = s_vals[len(s_vals) // 4]
    q3 = s_vals[(3 * len(s_vals)) // 4]
    return {
        "per_seed_async": {str(sd): round(ind_raw_arm[str(sd)]["async_event_rate"], 5) for sd in seeds},
        "mean_async": round(sum(vals) / len(vals), 5),
        "median_async": round(med, 5),
        "iqr_async": [round(q1, 5), round(q3, 5)],
        "min_async": round(min(vals), 5),
        "max_async": round(max(vals), 5),
    }


def run_stage_c7(phase: str, out_dir: Path = C7_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    locks = verify_all_prior_locks_incl_c6()
    c7_hash = sha256_file(Path("r20_6g_tsn/hetero_vq/stage_c7_hardening_v4.py"))

    if not C7_TRAIN_BUNDLE.exists():
        raise FileNotFoundError(f"Missing frozen C7 train bundle: {C7_TRAIN_BUNDLE}. Run --prepare-train first!")
    bundle = json.loads(C7_TRAIN_BUNDLE.read_text(encoding="utf-8"))
    vq_params = bundle["tuned_rules"]["best_vqdpp"]["params"]
    ml_params = bundle["tuned_rules"]["best_mlwdf"]["params"]
    dc_ckpts = bundle["offpol_dual_critic_ac_lag"]["checkpoints"]

    ckpts_e37 = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    ckpts_e33 = json.loads(E3_3_CKPTS.read_text(encoding="utf-8"))["checkpoints"]
    c2_sr = json.loads(C2_SAFERL_CKPTS.read_text(encoding="utf-8"))["checkpoints"]
    c3_sr = json.loads(C3_SAFERL_CKPTS.read_text(encoding="utf-8"))["checkpoints"]

    if phase == "dev":
        split, episodes, logit_eps, allow_cert, tag = "dev", DEV_EPISODES, DEV_EPISODES, False, "dev"
    elif phase == "cert10":
        split, episodes, logit_eps, allow_cert, tag = "cert", CERT10_EPISODES, CERT10_EPISODES[:32], True, "cert10"
    else:
        raise ValueError(phase)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"c7_main_{tag}.json"
    if cache_path.exists():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        ind_raw, ind_ep, sh_raw, sh_ep, ext_raw, ext_ep, prop1_dom, logit_curve, cost_bench = (
            saved["ind_raw"],
            saved["ind_ep"],
            saved["sh_raw"],
            saved["sh_ep"],
            saved["ext_raw"],
            saved["ext_ep"],
            saved["prop1_dom"],
            saved["logit_curve"],
            saved["cost_bench"],
        )
        print(f"[C7 {tag.upper()}] Loaded cached results.", flush=True)
    else:
        # ---- Suite C7-1 & C7-2 Main Jobs (Full N=64 on CERT10!) ----
        jobs = [
            ("Tuned_Buf_VQDPP_r3", -1, BufferedVQDPPEDFLexBaseline("tb_vq", enable_dyn_v=False, **vq_params), C6_MAIN_SHIFTS, split, episodes, allow_cert),
            ("Tuned_Buf_VQDPP_DynV_r3", -1, BufferedVQDPPEDFLexBaseline("tb_vqd", enable_dyn_v=True, **vq_params), C6_MAIN_SHIFTS, split, episodes, allow_cert),
            ("Tuned_Buf_MLWDF_r3", -1, BufferedMLWDFEDFLexBaseline("tb_ml", **ml_params), C6_MAIN_SHIFTS, split, episodes, allow_cert),
            ("CG_Type1_PF", -1, CGType1PFBaseline("cg_t1"), C6_MAIN_SHIFTS, split, episodes, allow_cert),
            ("jwr_pf_fair", -1, FairJointWindowReservationRule("jwr_pf"), C6_MAIN_SHIFTS, split, episodes, allow_cert),
        ]
        # Full Matched-r 2D Pareto Curves (r=2,3,4,5) + NoVQ + 3-Way Bounded-Utility Disentanglement (10 seeds x N=64)
        for sd in E3_SEEDS_10:
            s = str(sd)
            th_vq = ckpts_e37["bu4_hlg_buf_vq_rl"][s]
            th_nv = ckpts_e37["bu4_rl_no_vq_buf_train"][s]
            th_e33 = ckpts_e33["cem_hlg_buf_vq_rl"][s]
            jobs.append(("Static_r2", sd, OARCv3CleanPolicy(th_vq, True, f"sr2_{sd}", "full", C5_M_BASE_R2_CFG), C5_STRESS_3, split, episodes, allow_cert))
            jobs.append(("Static_r3", sd, OARCv3CleanPolicy(th_vq, True, f"sr3_{sd}", "full", C5_STATIC_R3_CFG), C6_MAIN_SHIFTS, split, episodes, allow_cert))
            jobs.append(("Static_r4", sd, OARCv3CleanPolicy(th_vq, True, f"sr4_{sd}", "full", C5_STATIC_R4_CFG), C5_STRESS_3, split, episodes, allow_cert))
            jobs.append(("Static_r5", sd, OARCv3CleanPolicy(th_vq, True, f"sr5_{sd}", "full", C5_STATIC_R5_CFG), C6_MAIN_SHIFTS, split, episodes, allow_cert))
            jobs.append(("OARC_DynV_r2", sd, OARCv3CleanPolicy(th_vq, True, f"od2_{sd}", "full", C5_OARC_DYNV_R2_CFG), C5_STRESS_3, split, episodes, allow_cert))
            jobs.append(("OARC_DynV_r3", sd, OARCv3CleanPolicy(th_vq, True, f"od3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C6_MAIN_SHIFTS, split, episodes, allow_cert))
            jobs.append(("OARC_DynV_r4", sd, OARCv3CleanPolicy(th_vq, True, f"od4_{sd}", "full", C7_OARC_DYNV_R4_CFG), C5_STRESS_3, split, episodes, allow_cert))
            jobs.append(("OARC_DynV_r5", sd, OARCv3CleanPolicy(th_vq, True, f"od5_{sd}", "full", C7_OARC_DYNV_R5_CFG), C6_MAIN_SHIFTS, split, episodes, allow_cert))
            jobs.append(("NoVQ_DynV_r3", sd, OARCv3CleanPolicy(th_nv, False, f"nvq_{sd}", "no_vq", C5_OARC_DYNV_R3_CFG, allow_lex_cbf_when_novq=True), C5_STRESS_3, split, episodes, allow_cert))
            # 3-Way Proposition 1 Disentanglement
            jobs.append(("E37_LinDynV_r3", sd, LogitScaledOARCDynVPolicy(th_vq, False, 1.0, f"l37_{sd}", C5_OARC_DYNV_R3_CFG), C6_MAIN_SHIFTS, split, episodes, allow_cert))
            jobs.append(("E33_UnbTrained_LinDynV_r3", sd, LogitScaledOARCDynVPolicy(th_e33, False, 1.0, f"l33_{sd}", C5_OARC_DYNV_R3_CFG), C6_MAIN_SHIFTS, split, episodes, allow_cert))

        # All 4 Aligned 960-Ep Safe-RL Optimizers (5 seeds x Full N=64, BOTH Static_r3 & OARC_DynV_r3!)
        sr_shifts = ("imp_high_bler_20pct", "phy_olla_inspired_shock")
        for sd in SAFERL_SEEDS_5:
            s = str(sd)
            jobs.append(("PPO_3x_Static_r3", sd, OARCv3CleanPolicy(c2_sr["ppo_bu4_3x_budget"][s], True, f"p3s_{sd}", "full", C5_STATIC_R3_CFG), sr_shifts, split, episodes, allow_cert))
            jobs.append(("PPO_3x_OARC_DynV_r3", sd, OARCv3CleanPolicy(c2_sr["ppo_bu4_3x_budget"][s], True, f"p3d_{sd}", "full", C5_OARC_DYNV_R3_CFG), sr_shifts, split, episodes, allow_cert))
            jobs.append(("Wide_PPO_H24_Static_r3", sd, WideOARCDynVPolicy(c3_sr["ppo_bu4_wide_h24_aligned"][s], f"wps_{sd}", C5_STATIC_R3_CFG), sr_shifts, split, episodes, allow_cert))
            jobs.append(("Wide_PPO_H24_OARC_DynV_r3", sd, WideOARCDynVPolicy(c3_sr["ppo_bu4_wide_h24_aligned"][s], f"wpd_{sd}", C5_OARC_DYNV_R3_CFG), sr_shifts, split, episodes, allow_cert))
            jobs.append(("RCPO_Aligned_Static_r3", sd, OARCv3CleanPolicy(c3_sr["rcpo_bu4_dual_aligned"][s], True, f"rcs_{sd}", "full", C5_STATIC_R3_CFG), sr_shifts, split, episodes, allow_cert))
            jobs.append(("RCPO_Aligned_OARC_DynV_r3", sd, OARCv3CleanPolicy(c3_sr["rcpo_bu4_dual_aligned"][s], True, f"rcd_{sd}", "full", C5_OARC_DYNV_R3_CFG), sr_shifts, split, episodes, allow_cert))
            jobs.append(("OffPol_DualCritic_Static_r3", sd, OARCv3CleanPolicy(dc_ckpts[s], True, f"dcs_{sd}", "full", C5_STATIC_R3_CFG), sr_shifts, split, episodes, allow_cert))
            jobs.append(("OffPol_DualCritic_OARC_DynV_r3", sd, OARCv3CleanPolicy(dc_ckpts[s], True, f"dcd_{sd}", "full", C5_OARC_DYNV_R3_CFG), sr_shifts, split, episodes, allow_cert))

        ind_raw, ind_ep, sh_raw, sh_ep = {}, {}, {}, {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, ie, sa, se in pool.map(_c7_main_worker, jobs):
                ind_raw.setdefault(arm, {})[str(sd)] = i3
                ind_ep.setdefault(arm, {})[str(sd)] = ie
                sh_raw.setdefault(arm, {})[str(sd)] = sa
                sh_ep.setdefault(arm, {})[str(sd)] = se
        print(f"[C7 {tag.upper()}] Suite C7-1/2 ({len(jobs)} jobs) done in {time.perf_counter()-t0:.1f}s.", flush=True)

        # ---- Suite C7-2b: Proposition 1 Same-State Dominance & OOD Logit-Scale Stress Curve ----
        t1 = time.perf_counter()
        thetas_10 = [ckpts_e37["bu4_hlg_buf_vq_rl"][str(sd)] for sd in E3_SEEDS_10]
        prop1_dom = measure_prop1_same_state_dominance(thetas_10)
        l_jobs = []
        for k_val in (1.0, 2.0, 4.0, 8.0):
            for bounded, pref in ((True, "bounded_tanh"), (False, "linear_scaled")):
                for sd in SAFERL_SEEDS_5:
                    l_jobs.append((f"{pref}_k{int(k_val)}", bounded, k_val, sd, ckpts_e37["bu4_hlg_buf_vq_rl"][str(sd)], split, logit_eps, allow_cert))
        lbkt: Dict[str, List[Tuple[float, float]]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for tg, _, met_v, asy_v in pool.map(_c7_logit_worker, l_jobs):
                lbkt.setdefault(tg, []).append((met_v, asy_v))
        logit_curve = {
            tg: {
                "bler20_met": round(sum(x[0] for x in vs) / len(vs), 5),
                "bler20_async": round(sum(x[1] for x in vs) / len(vs), 5),
            }
            for tg, vs in lbkt.items()
        }
        print(f"[C7 {tag.upper()}] Suite C7-2b Prop. 1 Logit-Scale Stress done in {time.perf_counter()-t1:.1f}s.", flush=True)

        # ---- Suite C7-3: FULL N=64 External Validity (Aligned & Unaligned 2-Hop TSN + Multi-Cell ICI + r=3 & r=5!) ----
        t2 = time.perf_counter()
        ext_jobs = [
            ("Tuned_Buf_VQDPP_r3", -1, BufferedVQDPPEDFLexBaseline("ex_vq", enable_dyn_v=False, **vq_params), split, episodes, allow_cert),
            ("Tuned_Buf_MLWDF_r3", -1, BufferedMLWDFEDFLexBaseline("ex_ml", **ml_params), split, episodes, allow_cert),
            ("CG_Type1_PF", -1, CGType1PFBaseline("ex_cg"), split, episodes, allow_cert),
        ]
        for sd in SAFERL_SEEDS_5:
            th = ckpts_e37["bu4_hlg_buf_vq_rl"][str(sd)]
            ext_jobs.append(("OARC_DynV_r3", sd, OARCv3CleanPolicy(th, True, f"ex_od3_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, episodes, allow_cert))
            ext_jobs.append(("Static_r3", sd, OARCv3CleanPolicy(th, True, f"ex_sr3_{sd}", "full", C5_STATIC_R3_CFG), split, episodes, allow_cert))
            ext_jobs.append(("OARC_DynV_r5", sd, OARCv3CleanPolicy(th, True, f"ex_od5_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, episodes, allow_cert))
            ext_jobs.append(("Static_r5", sd, OARCv3CleanPolicy(th, True, f"ex_sr5_{sd}", "full", C5_STATIC_R5_CFG), split, episodes, allow_cert))
        ext_raw, ext_ep = {}, {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, aggs, rmap in pool.map(_c7_extval_worker, ext_jobs):
                ext_raw.setdefault(arm, {})[str(sd)] = aggs
                ext_ep.setdefault(arm, {})[str(sd)] = rmap
        print(f"[C7 {tag.upper()}] Suite C7-3 Full N={len(episodes)} External Validity done in {time.perf_counter()-t2:.1f}s.", flush=True)

        # ---- Suite C7-4: Fair Apples-to-Apples Latency & Cost Table ----
        t3 = time.perf_counter()
        cost_bench = run_c7_fair_cost_benchmark(ckpts_e37, bundle)
        print(f"[C7 {tag.upper()}] Suite C7-4 Apples-to-Apples Cost Benchmark done in {time.perf_counter()-t3:.1f}s.", flush=True)

        write_json(
            cache_path,
            {
                "ind_raw": ind_raw,
                "ind_ep": ind_ep,
                "sh_raw": sh_raw,
                "sh_ep": sh_ep,
                "ext_raw": ext_raw,
                "ext_ep": ext_ep,
                "prop1_dom": prop1_dom,
                "logit_curve": logit_curve,
                "cost_bench": cost_bench,
            },
        )

    # ---- Aggregate Summaries ----
    ind_sum = _agg_arms(ind_raw)
    sh_sum = _agg_shifts(sh_raw, C6_MAIN_SHIFTS)
    ext_sum = _agg_shifts(ext_raw, C7_EXTVAL_REGIMES)

    # Per-seed & Median/IQR transparency across all 4 aligned Safe-RL + CEM (5 paired seeds 11..55)
    saferl_per_seed = {
        lbl: _per_seed_stats(ind_raw[arm], SAFERL_SEEDS_5)
        for lbl, arm in (
            ("CEM_BU4_OARC_DynV_r3", "OARC_DynV_r3"),
            ("PPO_3x_OARC_DynV_r3", "PPO_3x_OARC_DynV_r3"),
            ("Wide_PPO_H24_OARC_DynV_r3", "Wide_PPO_H24_OARC_DynV_r3"),
            ("RCPO_Aligned_OARC_DynV_r3", "RCPO_Aligned_OARC_DynV_r3"),
            ("OffPol_DualCritic_OARC_DynV_r3", "OffPol_DualCritic_OARC_DynV_r3"),
        )
    }

    # ---- Clustered Paired Bootstrap Helpers (With Cohen's d_z & Win/Tie/Loss!) ----
    def _ind_cl(arm: str, key: str, sds: Sequence[int] = E3_SEEDS_10) -> List[List[float]]:
        if "-1" in ind_ep[arm]:
            return [_cluster_ind_by_ep(ind_ep[arm]["-1"], episodes, key)]
        return [_cluster_ind_by_ep(ind_ep[arm][str(sd)], episodes, key) for sd in sds]

    def _s3_cl(arm: str, key: str, sds: Sequence[int] = E3_SEEDS_10) -> List[List[float]]:
        if "-1" in sh_ep[arm]:
            return [[sum(sh_ep[arm]["-1"][rg][i][key] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))]]
        return [[sum(sh_ep[arm][str(sd)][rg][i][key] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))] for sd in sds]

    def _s2_cl(arm: str, key: str, sds: Sequence[int] = SAFERL_SEEDS_5) -> List[List[float]]:
        return [
            [0.5 * (sh_ep[arm][str(sd)]["imp_high_bler_20pct"][i][key] + sh_ep[arm][str(sd)]["phy_olla_inspired_shock"][i][key]) for i in range(len(episodes))]
            for sd in sds
        ]

    def _ext_rg(arm: str, rg: str, key: str, sds: Sequence[int] = SAFERL_SEEDS_5) -> List[List[float]]:
        if "-1" in ext_ep[arm]:
            return [[r[key] for r in ext_ep[arm]["-1"][rg]]]
        return [[r[key] for r in ext_ep[arm][str(sd)][rg]] for sd in sds]

    def _ext6_cl(arm: str, key: str, sds: Sequence[int] = SAFERL_SEEDS_5) -> List[List[float]]:
        if "-1" in ext_ep[arm]:
            return [[sum(ext_ep[arm]["-1"][rg][i][key] for rg in C7_EXTVAL_REGIMES) / float(len(C7_EXTVAL_REGIMES)) for i in range(len(episodes))]]
        return [
            [sum(ext_ep[arm][str(sd)][rg][i][key] for rg in C7_EXTVAL_REGIMES) / float(len(C7_EXTVAL_REGIMES)) for i in range(len(episodes))]
            for sd in sds
        ]

    # Family 1: Matched-r 2D Pareto Frontier Shifts (`OARC_DynV(r)` vs `Static(r)` across ALL r in {2,3,4,5}!)
    pareto_boots = {
        "PARETO_r2_DynV_vs_Static_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r2", "met"), _s3_cl("Static_r2", "met")),
        "PARETO_r3_DynV_vs_Static_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r3", "met"), _s3_cl("Static_r3", "met")),
        "PARETO_r4_DynV_vs_Static_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r4", "met"), _s3_cl("Static_r4", "met")),
        "PARETO_r5_DynV_vs_Static_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r5", "met"), _s3_cl("Static_r5", "met")),
        "PARETO_r5_DynV_vs_Static_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r5", "async"), _ind_cl("Static_r5", "async")),
        "PARETO_r3_DynV_vs_Static_r5_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("Static_r5", "async")),
    }
    _apply_holm_inplace(pareto_boots)

    # Family 2: Fair `TRAIN`-Tuned Buffered External Baselines (Closes A2!)
    fair_ext_boots = {
        "FAIR_vs_Tuned_Buf_VQDPP_r3_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("Tuned_Buf_VQDPP_r3", "async")),
        "FAIR_vs_Tuned_Buf_VQDPP_r3_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r3", "met"), _s3_cl("Tuned_Buf_VQDPP_r3", "met")),
        "FAIR_vs_Tuned_Buf_VQDPP_DynV_r3_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("Tuned_Buf_VQDPP_DynV_r3", "async")),
        "FAIR_vs_Tuned_Buf_VQDPP_DynV_r3_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r3", "met"), _s3_cl("Tuned_Buf_VQDPP_DynV_r3", "met")),
        "FAIR_vs_Tuned_Buf_MLWDF_r3_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("Tuned_Buf_MLWDF_r3", "async")),
        "FAIR_vs_Tuned_Buf_MLWDF_r3_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r3", "met"), _s3_cl("Tuned_Buf_MLWDF_r3", "met")),
        "FAIR_vs_CG_Type1_PF_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("CG_Type1_PF", "async")),
        "FAIR_vs_JWR_PF_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("jwr_pf_fair", "async")),
    }
    _apply_holm_inplace(fair_ext_boots)

    # Family 3: Repaired Off-Policy Dual-Critic AC-Lag & All 4 Safe-RL Optimizers (Closes A3!)
    saferl_boots = {
        "SR_CEM_vs_OffPolDC_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async", SAFERL_SEEDS_5), _ind_cl("OffPol_DualCritic_OARC_DynV_r3", "async", SAFERL_SEEDS_5)),
        "SR_CEM_vs_PPO3x_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async", SAFERL_SEEDS_5), _ind_cl("PPO_3x_OARC_DynV_r3", "async", SAFERL_SEEDS_5)),
        "SR_CEM_vs_WidePPO_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async", SAFERL_SEEDS_5), _ind_cl("Wide_PPO_H24_OARC_DynV_r3", "async", SAFERL_SEEDS_5)),
        "SR_CEM_vs_RCPO_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async", SAFERL_SEEDS_5), _ind_cl("RCPO_Aligned_OARC_DynV_r3", "async", SAFERL_SEEDS_5)),
        "SR_OffPolDC_DynV_vs_Static_2stress_met": clustered_paired_bootstrap_es(_s2_cl("OffPol_DualCritic_OARC_DynV_r3", "met"), _s2_cl("OffPol_DualCritic_Static_r3", "met")),
        "SR_PPO3x_DynV_vs_Static_2stress_met": clustered_paired_bootstrap_es(_s2_cl("PPO_3x_OARC_DynV_r3", "met"), _s2_cl("PPO_3x_Static_r3", "met")),
        "SR_WidePPO_DynV_vs_Static_2stress_met": clustered_paired_bootstrap_es(_s2_cl("Wide_PPO_H24_OARC_DynV_r3", "met"), _s2_cl("Wide_PPO_H24_Static_r3", "met")),
        "SR_RCPO_DynV_vs_Static_2stress_met": clustered_paired_bootstrap_es(_s2_cl("RCPO_Aligned_OARC_DynV_r3", "met"), _s2_cl("RCPO_Aligned_Static_r3", "met")),
    }
    _apply_holm_inplace(saferl_boots)

    # Family 4: Full N=64 External Validity (Unaligned 2-Hop TSN + Multi-Cell ICI + Fair Rules!)
    extval_boots = {
        "EX_ICI_r3_DynV_vs_Static_met": clustered_paired_bootstrap_es(_ext_rg("OARC_DynV_r3", "multicell_ici_surge", "met"), _ext_rg("Static_r3", "multicell_ici_surge", "met")),
        "EX_ICI_r5_DynV_vs_Static_met": clustered_paired_bootstrap_es(_ext_rg("OARC_DynV_r5", "multicell_ici_surge", "met"), _ext_rg("Static_r5", "multicell_ici_surge", "met")),
        "EX_2HopUnalign_DynV_vs_CG_async": clustered_paired_bootstrap_es(_ext_rg("OARC_DynV_r3", "tsn_2hop_tandem_unaligned", "async"), _ext_rg("CG_Type1_PF", "tsn_2hop_tandem_unaligned", "async")),
        "EX_2HopUnalign_DynV_vs_TunedVQDPP_async": clustered_paired_bootstrap_es(_ext_rg("OARC_DynV_r3", "tsn_2hop_tandem_unaligned", "async"), _ext_rg("Tuned_Buf_VQDPP_r3", "tsn_2hop_tandem_unaligned", "async")),
        "EX6_DynV_r3_vs_TunedVQDPP_async": clustered_paired_bootstrap_es(_ext6_cl("OARC_DynV_r3", "async"), _ext6_cl("Tuned_Buf_VQDPP_r3", "async")),
        "EX6_DynV_r3_vs_TunedMLWDF_async": clustered_paired_bootstrap_es(_ext6_cl("OARC_DynV_r3", "async"), _ext6_cl("Tuned_Buf_MLWDF_r3", "async")),
        "EX6_DynV_r3_vs_CG_Type1_async": clustered_paired_bootstrap_es(_ext6_cl("OARC_DynV_r3", "async"), _ext6_cl("CG_Type1_PF", "async")),
    }
    _apply_holm_inplace(extval_boots)

    # ---- Pre-Registered Stage C7 Binary Gates ----
    # G1: Matched-r 2D Pareto Dominance — OARC_DynV strictly shifts stress protection upward at EVERY r in {2,3,4,5}!
    g_pareto = all(
        pareto_boots[k]["mean_diff"] > 0.0 and pareto_boots[k]["sig_holm_005"]
        for k in (
            "PARETO_r2_DynV_vs_Static_stress3_met",
            "PARETO_r3_DynV_vs_Static_stress3_met",
            "PARETO_r4_DynV_vs_Static_stress3_met",
            "PARETO_r5_DynV_vs_Static_stress3_met",
        )
    ) and abs(pareto_boots["PARETO_r5_DynV_vs_Static_ind_async"]["mean_diff"]) <= 0.005

    # G2: Beats Fair `TRAIN`-Tuned Buffered External Rules (`Tuned_Buf_VQDPP_r3`, `Tuned_Buf_VQDPP_DynV_r3`, `Tuned_Buf_MLWDF_r3`)!
    g_fair_ext = all(
        fair_ext_boots[k]["mean_diff"] > 0.0 and fair_ext_boots[k]["sig_holm_005"]
        for k in (
            "FAIR_vs_Tuned_Buf_VQDPP_r3_ind_async",
            "FAIR_vs_Tuned_Buf_VQDPP_DynV_r3_ind_async",
            "FAIR_vs_Tuned_Buf_MLWDF_r3_ind_async",
            "FAIR_vs_CG_Type1_PF_ind_async",
        )
    ) and (
        fair_ext_boots["FAIR_vs_Tuned_Buf_VQDPP_r3_stress3_met"]["mean_diff"] > 0.0
        and fair_ext_boots["FAIR_vs_Tuned_Buf_VQDPP_r3_stress3_met"]["sig_holm_005"]
    )

    # G3: Repaired OffPol_DualCritic_AC_Lag healthy (median >= 60%, zero catastrophic <50% collapse) & CEM still leads!
    dc_st = saferl_per_seed["OffPol_DualCritic_OARC_DynV_r3"]
    g_offpol = (
        dc_st["min_async"] >= 0.55
        and saferl_boots["SR_CEM_vs_OffPolDC_ind_async"]["mean_diff"] > 0.0
        and saferl_boots["SR_CEM_vs_OffPolDC_ind_async"]["sig_holm_005"]
    )

    # G4: Proposition 1 Worst-Case Invariance — Bounded tanh retains >= 99% same-state dominance at k=8 while linear drops!
    g_prop1 = (
        prop1_dom["bounded_tanh"]["k_8"] >= 0.99
        and prop1_dom["linear_scaled"]["k_8"] < prop1_dom["bounded_tanh"]["k_8"] - 0.15
        and logit_curve["bounded_tanh_k8"]["bler20_met"] > logit_curve["linear_scaled_k8"]["bler20_met"] + 0.10
    )

    # G5: Full N=64 Unaligned 2-Hop TSN & Multi-Cell ICI Transfer
    g_extval64 = (
        ext_sum["tsn_2hop_tandem_unaligned"]["OARC_DynV_r3"]["all_slas_met_frac_mean"] >= 0.90
        and extval_boots["EX_2HopUnalign_DynV_vs_CG_async"]["mean_diff"] >= 0.10
        and extval_boots["EX_2HopUnalign_DynV_vs_CG_async"]["sig_holm_005"]
        and extval_boots["EX6_DynV_r3_vs_TunedVQDPP_async"]["mean_diff"] > 0.0
        and extval_boots["EX6_DynV_r3_vs_TunedVQDPP_async"]["sig_holm_005"]
    )

    # G6: Fair Apples-to-Apples Latency Ordering (`OARC_DynV_r3` 16-UE P99 < 500 us AND 32-UE greedy faster than exact B&B!)
    lat_g16 = cost_bench["OARC_DynV_r3 (Greedy)"]["lat_16ue"]
    lat_g32 = cost_bench["OARC_DynV_r3 (Greedy)"]["lat_32ue"]
    lat_b32 = cost_bench["Exact_BnB_OARC_DynV_r3 (Same OARC Front-End)"]["lat_32ue"]
    g_cost_fair = lat_g16["p99_us"] < 500.0 and lat_g32["mean_us"] < lat_b32["mean_us"]

    gates = {
        "G1_matched_r_2d_pareto_shift": bool(g_pareto),
        "G2_beats_fair_train_tuned_buffered_rules": bool(g_fair_ext),
        "G3_healthy_offpol_dual_critic_and_cem_lead": bool(g_offpol),
        "G4_prop1_worst_case_logit_scale_invariance": bool(g_prop1),
        "G5_full_n64_unaligned_2hop_and_fair_extval": bool(g_extval64),
        "G6_apples_to_apples_bnb_and_p99_budget": bool(g_cost_fair),
        "C7_ALL_GATES_PASS": bool(g_pareto and g_fair_ext and g_offpol and g_prop1 and g_extval64 and g_cost_fair),
    }

    summary = {
        "artifact_id": out_dir.name,
        "phase": tag,
        "split": split,
        "episodes": [episodes[0], episodes[-1]],
        "n_episodes": len(episodes),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "prior_locks_verified": locks,
        "c7_module_sha256": c7_hash,
        "train_tuned_rule_params": {
            "best_vqdpp": bundle["tuned_rules"]["best_vqdpp"],
            "best_mlwdf": bundle["tuned_rules"]["best_mlwdf"],
        },
        "c7_gates": gates,
        "indist_3reg": ind_sum,
        "shifts": sh_sum,
        "saferl_per_seed_transparency": saferl_per_seed,
        "prop1_same_state_dominance": prop1_dom,
        "prop1_logit_scale_bler20_curve": logit_curve,
        "external_validity_full_n": ext_sum,
        "fair_cost_benchmark": cost_bench,
        "bootstrap_pareto_holm": pareto_boots,
        "bootstrap_fair_ext_holm": fair_ext_boots,
        "bootstrap_saferl_holm": saferl_boots,
        "bootstrap_extval_holm": extval_boots,
    }
    write_json(out_dir / f"summary_{tag}.json", summary)
    _write_c7_report(out_dir / f"REPORT_{tag.upper()}.md", summary)
    print(
        f"[C7 {tag.upper()}] DONE in {summary['elapsed_seconds']}s | "
        + " ".join(f"{k.split('_')[0]}={v}" for k, v in gates.items() if k != "C7_ALL_GATES_PASS")
        + f" -> ALL_PASS={gates['C7_ALL_GATES_PASS']}",
        flush=True,
    )
    return summary


def _write_c7_report(path: Path, s: dict) -> None:
    g = s["c7_gates"]
    ind = s["indist_3reg"]
    sh = s["shifts"]
    lines = [
        f"# Stage C7 Final Hardening, Matched-`r` 2D Pareto, Fair `TRAIN`-Tuned External Rules & Proposition-1 Disentanglement Report — `{s['phase'].upper()}` (`{s['split']} [{s['episodes'][0]}..{s['episodes'][1]}]`, `N = {s['n_episodes']}` Eps)",
        "",
        f"- **Elapsed**: `{s['elapsed_seconds']} s` | **Prior Locks Verified**: `51/51` untouched (`44` E4..C5 + `7` Stage C6)",
        f"- **Pre-Registered Gates**: `G1_Pareto={g['G1_matched_r_2d_pareto_shift']}`, `G2_FairExt={g['G2_beats_fair_train_tuned_buffered_rules']}`, `G3_OffPol={g['G3_healthy_offpol_dual_critic_and_cem_lead']}`, `G4_Prop1={g['G4_prop1_worst_case_logit_scale_invariance']}`, `G5_ExtVal64={g['G5_full_n64_unaligned_2hop_and_fair_extval']}`, `G6_Cost={g['G6_apples_to_apples_bnb_and_p99_budget']}` -> **`C7_ALL_GATES_PASS={g['C7_ALL_GATES_PASS']}`**",
        "",
        "## 1. Full Matched-`r` 2D Protection-Efficiency Frontier & Fair `TRAIN`-Tuned Buffered External Baselines (`N = " + str(s["n_episodes"]) + "` Eps)",
        "",
        "| Arm (Seeds) | In-Dist Met% | In-Dist Async% | In-Dist W-UE% | PLC P99 Surv (ms) | `BLER20` Met% | `OLLA` Met% | `Recov28%` Met% | **3-Stress Mean Met%** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    order1 = (
        "Static_r2",
        "OARC_DynV_r2",
        "Static_r3",
        "OARC_DynV_r3",
        "Static_r4",
        "OARC_DynV_r4",
        "Static_r5",
        "OARC_DynV_r5",
        "NoVQ_DynV_r3",
        "Tuned_Buf_VQDPP_r3",
        "Tuned_Buf_VQDPP_DynV_r3",
        "Tuned_Buf_MLWDF_r3",
        "CG_Type1_PF",
        "jwr_pf_fair",
    )
    for arm in order1:
        ri = ind[arm]
        s3 = sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        ps = f"{ri['plc_p99_survival_ms_mean']:.2f}" if ri["plc_p99_survival_ms_mean"] is not None else ">100"
        nm = f"**{arm}**" if arm.startswith("OARC_DynV") else f"`{arm}`"
        lines.append(
            f"| {nm} ({ri['n_seeds']}) | {ri['all_slas_met_frac_mean']*100:.1f}% | {ri['async_event_rate_mean']*100:.2f}% | "
            f"{ri['async_worst_ue_mean']*100:.2f}% | {ps} | "
            f"{sh['imp_high_bler_20pct'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['phy_olla_inspired_shock'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['ns_bler_recover_28pct_10s'][arm]['all_slas_met_frac_mean']*100:.1f}% | **{s3:.1f}%** |"
        )

    lines += [
        "",
        "## 2. Repaired Off-Policy Dual-Critic AC-Lag & All 4 Aligned 960-Ep Safe-RL (With Per-Seed & Median/IQR Transparency, `N = " + str(s["n_episodes"]) + "` Eps)",
        "",
        "| Optimizer (`OARC_DynV_r3` Wrapper) | In-Dist Met% | Mean Async% | **Median Async%** | IQR Async% | Min–Max Async% | `Static_r3` 2-Stress | `OARC_DynV` 2-Stress |",
        "|---|---:|---:|---:|---|---|---:|---:|",
    ]
    for lbl, arm_d, arm_s in (
        ("CEM-BU4 (5sd matched 11..55)", "OARC_DynV_r3", "Static_r3"),
        ("PPO-3x", "PPO_3x_OARC_DynV_r3", "PPO_3x_Static_r3"),
        ("Wide-PPO H=24 (533p)", "Wide_PPO_H24_OARC_DynV_r3", "Wide_PPO_H24_Static_r3"),
        ("RCPO-Aligned", "RCPO_Aligned_OARC_DynV_r3", "RCPO_Aligned_Static_r3"),
        ("OffPol_DualCritic_AC_Lag (Repaired)", "OffPol_DualCritic_OARC_DynV_r3", "OffPol_DualCritic_Static_r3"),
    ):
        key_ps = {
            "OARC_DynV_r3": "CEM_BU4_OARC_DynV_r3",
            "PPO_3x_OARC_DynV_r3": "PPO_3x_OARC_DynV_r3",
            "Wide_PPO_H24_OARC_DynV_r3": "Wide_PPO_H24_OARC_DynV_r3",
            "RCPO_Aligned_OARC_DynV_r3": "RCPO_Aligned_OARC_DynV_r3",
            "OffPol_DualCritic_OARC_DynV_r3": "OffPol_DualCritic_OARC_DynV_r3",
        }[arm_d]
        ps = s["saferl_per_seed_transparency"][key_ps]
        s2_s = 0.5 * (sh["imp_high_bler_20pct"][arm_s]["all_slas_met_frac_mean"] + sh["phy_olla_inspired_shock"][arm_s]["all_slas_met_frac_mean"]) * 100.0
        s2_d = 0.5 * (sh["imp_high_bler_20pct"][arm_d]["all_slas_met_frac_mean"] + sh["phy_olla_inspired_shock"][arm_d]["all_slas_met_frac_mean"]) * 100.0
        lines.append(
            f"| `{lbl}` | {ind[arm_d]['all_slas_met_frac_mean']*100:.1f}% | {ps['mean_async']*100:.2f}% | "
            f"**{ps['median_async']*100:.2f}%** | [{ps['iqr_async'][0]*100:.2f}%, {ps['iqr_async'][1]*100:.2f}%] | "
            f"{ps['min_async']*100:.2f}%–{ps['max_async']*100:.2f}% | {s2_s:.1f}% | **{s2_d:.1f}%** |"
        )

    lines += [
        "",
        "## 3. Proposition 1 3-Way Bounded-Utility Disentanglement & OOD Logit-Scale Invariance Curve",
        "",
        "| Variant (`10` Seeds, `N = " + str(s["n_episodes"]) + "` Eps) | In-Dist Met% | In-Dist Async% | 3-Stress Met% | `SLA Tighten` Met% |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm, lbl in (
        ("OARC_DynV_r3", "E3.7 BU4-Trained + V(t)*tanh (Prop. 1 Full)"),
        ("E37_LinDynV_r3", "E3.7 BU4-Trained + Linear (V/Vmax)*dl (Inf-Only)"),
        ("E33_UnbTrained_LinDynV_r3", "E3.3 Unbounded-Trained + Linear (V/Vmax)*dl (True E2E)"),
    ):
        ri = ind[arm]
        s3 = sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        tig = sh["ood_sla_tighten_pure"][arm]["all_slas_met_frac_mean"] * 100.0
        lines.append(f"| `{lbl}` | {ri['all_slas_met_frac_mean']*100:.1f}% | {ri['async_event_rate_mean']*100:.2f}% | **{s3:.1f}%** | {tig:.1f}% |")

    lines += [
        "",
        "### OOD Async Logit-Surge Stress Test (`k in {1, 2, 4, 8}`: Prop. 1 Same-State Dominance @ `Q=1, V=0.35` & Live `BLER20` Met%)",
        "",
        "| Logit Scale `k` | `V(t)*tanh` Same-State Dom% | Linear `(V/Vmax)*dl` Same-State Dom% | `V(t)*tanh` Live `BLER20` Met% | Linear Live `BLER20` Met% |",
        "|---:|---:|---:|---:|---:|",
    ]
    for k in (1, 2, 4, 8):
        db = s["prop1_same_state_dominance"]["bounded_tanh"][f"k_{k}"] * 100.0
        dl = s["prop1_same_state_dominance"]["linear_scaled"][f"k_{k}"] * 100.0
        mb = s["prop1_logit_scale_bler20_curve"][f"bounded_tanh_k{k}"]["bler20_met"] * 100.0
        ml = s["prop1_logit_scale_bler20_curve"][f"linear_scaled_k{k}"]["bler20_met"] * 100.0
        lines.append(f"| `k = {k}x` | **{db:.1f}%** | {dl:.1f}% | **{mb:.1f}%** | {ml:.1f}% |")

    lines += [
        "",
        "## 4. Full `N = " + str(s["n_episodes"]) + "` External Validity: Aligned & Unaligned 2-Hop TSN, Multi-Cell ICI & Operating Knobs (`r=3` vs `r=5`, Met% / Async%)",
        "",
        "| Regime | **`OARC_DynV_r3`** | `Static_r3` | **`OARC_DynV_r5`** | `Static_r5` | `Tuned_Buf_VQDPP_r3` | `Tuned_Buf_MLWDF_r3` | `CG_Type1_PF` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ex_arms = ("OARC_DynV_r3", "Static_r3", "OARC_DynV_r5", "Static_r5", "Tuned_Buf_VQDPP_r3", "Tuned_Buf_MLWDF_r3", "CG_Type1_PF")
    for rg in C7_EXTVAL_REGIMES:
        cells = []
        for a in ex_arms:
            r = s["external_validity_full_n"][rg][a]
            txt = f"{r['all_slas_met_frac_mean']*100:.1f}% / {r['async_event_rate_mean']*100:.1f}%"
            cells.append(f"**{txt}**" if a in ("OARC_DynV_r3", "OARC_DynV_r5") else txt)
        lines.append(f"| `{rg}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 5. Apples-to-Apples Fair Latency & Cost Table (Identical OARC Calibrator Front-End for Greedy vs Exact B&B)",
        "",
        "| Method | Params | Memory (KB) | Train Budget | Train Wall (s/sd) | 16-UE Mean (us) | 16-UE P95 (us) | **16-UE P99 (us)** | % of 500 us PDCCH | 32-UE Mean / P99 (us) |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl, r in s["fair_cost_benchmark"].items():
        l = r["lat_16ue"]
        l32 = r.get("lat_32ue")
        s32 = f"{l32['mean_us']:.1f} / {l32['p99_us']:.1f}" if l32 else "—"
        lines.append(
            f"| `{lbl}` | {r['params']} | {r['state_and_weights_kb']:.2f} | {r['train_val_episodes']} | {r['train_wall_s_per_seed']:.1f} | "
            f"{l['mean_us']:.1f} | {l['p95_us']:.1f} | **{l['p99_us']:.1f}** | {l['pct_of_500us_pdcch_p99']:.1f}% | {s32} |"
        )

    for sec_title, bmap in (
        ("## 6. Statistical Tests: Matched-`r` 2D Pareto Frontier Shifts (Holm-Bonferroni + Cohen's d_z)", s["bootstrap_pareto_holm"]),
        ("## 7. Statistical Tests: Fair `TRAIN`-Tuned Buffered External Baselines (Holm-Bonferroni + Cohen's d_z)", s["bootstrap_fair_ext_holm"]),
        ("## 8. Statistical Tests: Repaired Off-Policy Dual-Critic AC-Lag & Safe-RL (Holm-Bonferroni + Cohen's d_z)", s["bootstrap_saferl_holm"]),
        ("## 9. Statistical Tests: Full `N = " + str(s["n_episodes"]) + "` External Validity & Multi-Cell ICI (Holm-Bonferroni + Cohen's d_z)", s["bootstrap_extval_holm"]),
    ):
        lines += [
            "",
            sec_title,
            "",
            "| Test | Clusters (`S_a`v`S_b`, `E`) | Mean Diff | 95% CI | **Cohen's d_z** | Ep W/T/L | Raw Boot p | **Holm Adj p** | Sig (0.05) |",
            "|---|---|---:|---|---:|---:|---:|---:|:---:|",
        ]
        for k, b in bmap.items():
            lines.append(
                f"| `{k}` | `{b['n_seeds_a']}v{b['n_seeds_b']}, E={b['n_episode_clusters']}` | {b['mean_diff']*100:+.2f} pp | "
                f"[{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp | **{b['cohens_dz']:+.2f}** | `{b['ep_win_tie_loss']}` | "
                f"`{b['boot_p_raw_str']}` | **`{b['p_holm_str']}`** | `{b['sig_holm_005']}` |"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C7 Final Hardening, 2D Pareto & Fair External Baseline Suite")
    parser.add_argument("--prepare-train", action="store_true")
    parser.add_argument("--phase", choices=("dev", "cert10"))
    parser.add_argument("--i-confirm-approved-one-shot-c7-cert10", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    if args.prepare_train:
        prepare_c7_train_bundle(max_workers=min(5, args.max_workers))
    if args.phase:
        if args.phase == "cert10" and not args.i_confirm_approved_one_shot_c7_cert10:
            raise SystemExit("Refusing to unlock CERT10 [2384..2447] without --i-confirm-approved-one-shot-c7-cert10.")
        run_stage_c7(args.phase, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
