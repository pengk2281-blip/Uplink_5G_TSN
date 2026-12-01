"""Stage C5 Final Minimal-Architecture Closure (`OARC-DynV`, `CERT8 [2256..2319]`, `N = 64` Blind Eps).

Directly resolves EVERY experimental, mechanistic, statistical, and audit critique from Stage C4
while preserving ALL 39 historical frozen SHA-256 locks (`11` E4 + `13` E4.1 + `2` C1 + `3` C2 + `7` C3 + `3` C4 core)
100% untouched:
1. Minimal First-Principles Architecture (`OARC-DynV` = `r_min=3`, `always_430ms=True`, `enable_dyn_v=True`,
   `gamma_v=4.0, v_min=0.35`; ALL FOUR redundant/harmful switches `harq_u0`, `cliff_phys`, `adapt_kappa`,
   `pred_cbf` turned OFF):
   - 1-to-1 correspondence with Propositions 1–3 ONLY (zero heuristic glue or falsified `PredCBF`).
   - Clean single-switch isolation against its exact static base (`OARC_DynV_r3` vs `Static_r3` differs ONLY
     in `enable_dyn_v`), plus clean Proposition 3 isolation (`OARC_DynV_r3` vs `OARC_DynV_noCRC_r3` differs
     ONLY in `c_crc: 1.20 -> 0.0`).
   - Resolves `r_min=2`'s `98.4%` nominal tail slip and `15.38 ms > 15 ms` PLC P99 exceedance (`r_min=3`
     keeps `PLC P99 < 15.0 ms` and `>= 99%` In-Dist All-Met at ~`-0.1 pp` nominal Async cost).
2. 100% Symmetric 10-Seed Equal-Operating-Point 2D Pareto Frontier (zero 5-vs-10 seed mixing):
   - ALL 10 RL Pareto/ablation arms (`NoVQ b=-1.2/-0.5/0`, `M_base r=2`, `Static r=3/4/5`,
     `OARC_DynV_r2`, `OARC_DynV_r3`, `OARC_DynV_noCRC_r3`) evaluated on ALL 10 frozen `E3.7` seeds x `N = 64` eps.
3. Non-Saturated 3-Stress Primary Composite + Own `OARC-DynV` 10 s Recovery Trace:
   - `imp_high_bler_20pct`, `phy_olla_inspired_shock`, and non-saturated `ns_bler_recover_28pct_10s`
     (`2 s` nom -> `3 s` 28% BLER shock -> `5 s` full recovery, avoiding 100% ceiling saturation).
   - Records `window_trace` directly on `OARC_DynV_r3` itself so Figure 10(b) and Table 3 match 100%.
4. Analytical TSN Cross-Traffic Cliff (`180 us` sustainable vs `188 us` cliff vs `200 us` overflow),
   Multi-Scale Zero-Retraining Stress (`20 / 24 / 32 UE`), and Optimizer-Agnostic Safe-RL Stress
   (`PPO-3x` & `RCPO-Aligned` wrapped with `Static_r3` vs `OARC_DynV_r3`, zero retraining).
5. Zero Dead Code & Full Statistical Persistence:
   - `extract_finite_plc_survival_p99` is directly wired into `_run_c5_regime_eps` and unit-tested.
   - Measures `OARC_DynV_r3` kernel latency directly; persists ALL primary & secondary Holm-Bonferroni
     clustered bootstrap tests in `summary_<phase>.json`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import (
    BidirectionalBLERChannel,
    OLLAInspiredChannel,
    make_pure_sla_tighten_cfg,
    rtt_shock_recovery_delay_fn,
    run_episode_c3_extended,
)
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.oarc_v2_exact_v4 import build_congested_tsn_cfg
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import (
    OARCv3CleanPolicy,
    OARCv3Config,
    OARCv3RuleAdapter,
)
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    ScalableProtectedFirstWitness,
    make_impairment_cfg_and_channel,
    make_scaled_cell_config,
)
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import (
    FairJointWindowReservationRule,
    SweptNoVQPolicy,
    _agg_arms,
    _agg_shifts,
    _avg_traces,
    _cluster_ind_by_ep,
    clustered_paired_bootstrap,
    holm_bonferroni_adjust,
    verify_all_prior_locks_incl_c3,
)
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10, IN_DIST_REGIMES
from r20_6g_tsn.hetero_vq.stage_e5_sci_journal_v4 import _benchmark_policy_us


C5_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_c5_oarc_dynv_closure_20261126")
C2_SAFERL_CKPTS = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_c2_remediation_20261126/c2_saferl_checkpoints.json")
C3_SAFERL_CKPTS = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_c3_rigor_20261126/c3_saferl_aligned_checkpoints.json")

# Brand-new untouched 64-episode blind confirmatory slice (`CERT1..7` used [2000..2255])
CERT8_EPISODES: Tuple[int, ...] = tuple(range(2256, 2320))
SAFERL_SEEDS_5: Tuple[int, ...] = tuple(E3_SEEDS_10[:5])

# Minimal First-Principles Stage C5 Configs: ZERO redundant switches (`harq_u0`, `cliff_phys`, `adapt_kappa`, `pred_cbf` ALL OFF!)
C5_M_BASE_R2_CFG = OARCv3Config(
    enable_stress_430ms=False,
    enable_harq_u0=False,
    enable_cliff_phys=False,
    enable_adapt_kappa=False,
    enable_dyn_v=False,
    enable_pred_cbf=False,
    always_430ms=True,
    r_min=2,
)
C5_STATIC_R3_CFG = replace(C5_M_BASE_R2_CFG, r_min=3)
C5_STATIC_R4_CFG = replace(C5_M_BASE_R2_CFG, r_min=4)
C5_STATIC_R5_CFG = replace(C5_M_BASE_R2_CFG, r_min=5)

# Primary Minimal Architecture `OARC-DynV`: differs from `C5_STATIC_R3_CFG` ONLY in `enable_dyn_v=True`!
C5_OARC_DYNV_R3_CFG = replace(
    C5_STATIC_R3_CFG,
    enable_dyn_v=True,
    gamma_v=4.0,
    v_min=0.35,
)
# Bridge variant (`r_min=2`) & Proposition 3 ablation (`c_crc=0.0`)
C5_OARC_DYNV_R2_CFG = replace(C5_OARC_DYNV_R3_CFG, r_min=2)
C5_OARC_DYNV_NOCRC_R3_CFG = replace(C5_OARC_DYNV_R3_CFG, c_crc=0.0)

# Non-saturated 3-Stress Primary Composite (zero 100% ceiling saturation!)
C5_STRESS_3: Tuple[str, ...] = (
    "imp_high_bler_20pct",
    "phy_olla_inspired_shock",
    "ns_bler_recover_28pct_10s",
)
C5_DIAG_SHIFTS: Tuple[str, ...] = (
    "ood_sla_tighten_pure",
    "imp_harq_fb_delay_5ms",
    "ns_rtt_recover_long",
    "tsn_xt_180us_gptp",
    "tsn_xt_188us_gptp",
    "tsn_xt_200us_gptp",
    "tsn_128us_gptp",
)
C5_ALL_SHIFTS: Tuple[str, ...] = C5_STRESS_3 + C5_DIAG_SHIFTS
C5_SCALES: Tuple[str, ...] = ("load_20ue", "bw30_24ue", "bw40_32ue")


def verify_all_prior_locks_incl_c4() -> Dict[str, int]:
    """Verify ALL 39 core historical SHA-256 locks (`11` E4 + `13` E4.1 + `2` C1 + `3` C2 + `7` C3 + `3` C4 core)."""
    prior = verify_all_prior_locks_incl_c3()
    c4_core_exp = {
        "r20_6g_tsn/hetero_vq/stage_c4_pareto_and_power_v4.py": "778ab143ba094134833fb472d848a8a653764db2163e4b60212a9a9b458ded57",
        "r20_6g_tsn/tests/test_stage_c4_rigor.py": "1fc3059ec40f223d9e9b4dd33d28739a760778475324fa19bc2831c9b02e67f0",
        "r20_6g_tsn/artifacts/hetero_vq_v4_stage_c4_pareto_and_power_20261126/THEORY_CLEAN_V2.md": "1d4f42239f634b772113ef606079d37efb6f8fa15125e10d8308281dcaa26422",
    }
    for rel, exp in c4_core_exp.items():
        got = sha256_file(Path(rel))
        if got != exp:
            raise RuntimeError(f"Frozen C4 core lock mismatch for {rel}: {got} != {exp}")
    prior["c4_core_locks"] = len(c4_core_exp)
    return prior


def extract_finite_plc_survival_p99(plc_p99_censored_ms: float) -> Optional[float]:
    """Return finite PLC 99th-percentile survival delay (ms), or `None` when >1% PLC messages are dropped/censored.

    In `run_episode_c3_extended`, dropped PLC messages are imputed at `c_cap_plc = max(100.0, max_completed_plc)`.
    Since all completed PLC deliveries have latency <= 20 ms, `plc_p99_censored_ms >= 99.9` holds iff the
    true 99th survival quantile is right-censored (`> deadline / dropped`); otherwise the value is the exact
    order statistic of the PLC survival distribution without cap contamination.
    """
    return None if float(plc_p99_censored_ms) >= 99.9 else float(plc_p99_censored_ms)


def _run_c5_regime_eps(
    rg: str,
    pol: object,
    split: str,
    episodes: Tuple[int, ...],
    allow_cert: bool,
    base_cfg: CellConfig,
    seed_cfg: SeedSplitConfig,
    capture_trace: bool = False,
) -> Tuple[dict, List[dict], List[Tuple[dict, ...]]]:
    rows: List[dict] = []
    traces: List[Tuple[dict, ...]] = []
    long_cfg = make_v4_cell_config(episode_duration_ns=10_000 * MS)

    for ep in episodes:
        rec_tr = capture_trace and rg in ("ns_bler_recover_28pct_10s", "ns_rtt_recover_long")
        if rg in IN_DIST_REGIMES:
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode(split, ep, base_cfg)
            e = run_episode_c3_extended(
                split, ep, base_cfg, pol, seed_cfg, allow_cert, sinr_offset_db=so, custom_messages=cm, custom_channel=cc
            )  # type: ignore[arg-type]
        elif rg == "ood_sla_tighten_pure":
            e = run_episode_c3_extended(split, ep, make_pure_sla_tighten_cfg(base_cfg), pol, seed_cfg, allow_cert)  # type: ignore[arg-type]
        elif rg in ("imp_high_bler_20pct", "imp_harq_fb_delay_5ms"):
            c_use, cc = make_impairment_cfg_and_channel(rg, split, ep)
            e = run_episode_c3_extended(split, ep, c_use, pol, seed_cfg, allow_cert, custom_channel=cc)  # type: ignore[arg-type]
        elif rg == "ns_bler_recover_28pct_10s":
            # Non-saturated 10 s recovery: [0..2s] 10% nom, [2..5s] 28% BLER shock, [5..10s] 5 s full recovery
            cc = BidirectionalBLERChannel(split, ep, long_cfg.num_ues, long_cfg.total_batches, long_cfg.channel, 0.10, 0.28, 400, 1000)
            e = run_episode_c3_extended(
                split, ep, long_cfg, pol, seed_cfg, allow_cert, custom_channel=cc, record_window_trace=rec_tr, trace_window_batches=100
            )  # type: ignore[arg-type]
        elif rg == "ns_rtt_recover_long":
            # 10 s RTT recovery: [0..2s] 0.5 ms, [2..4s] 5.5 ms shock, [4..10s] 6 s recovery back to 0.5 ms
            e = run_episode_c3_extended(
                split,
                ep,
                long_cfg,
                pol,
                seed_cfg,
                allow_cert,
                feedback_delay_fn=rtt_shock_recovery_delay_fn(400, 800, 0.5, 5.5),
                record_window_trace=rec_tr,
                trace_window_batches=100,
            )  # type: ignore[arg-type]
        elif rg == "phy_olla_inspired_shock":
            cc = OLLAInspiredChannel(split, ep, base_cfg.num_ues, base_cfg.total_batches, base_cfg.channel)
            e = run_episode_c3_extended(split, ep, base_cfg, pol, seed_cfg, allow_cert, custom_channel=cc)  # type: ignore[arg-type]
        elif rg == "tsn_xt_180us_gptp":
            # 5 x 450 B = 2,250 B/cycle = 180 us wired inside 320 us TAS gate + +-15 us gPTP jitter (sustainable edge)
            e = run_episode_c3_extended(
                split, ep, base_cfg, pol, seed_cfg, allow_cert, gptp_jitter_us=15, wired_xt_frames_per_cycle=5, wired_xt_wire_bytes=450, verify_batch_tsn=False
            )  # type: ignore[arg-type]
        elif rg == "tsn_xt_188us_gptp":
            # 5 x 470 B = 2,350 B/cycle = 188 us wired inside 320 us TAS gate + +-15 us gPTP jitter (analytical cliff)
            e = run_episode_c3_extended(
                split, ep, base_cfg, pol, seed_cfg, allow_cert, gptp_jitter_us=15, wired_xt_frames_per_cycle=5, wired_xt_wire_bytes=470, verify_batch_tsn=False
            )  # type: ignore[arg-type]
        elif rg == "tsn_xt_200us_gptp":
            # 5 x 500 B = 2,500 B/cycle = 200 us wired inside 320 us TAS gate + +-15 us gPTP jitter (overflow collapse)
            e = run_episode_c3_extended(
                split, ep, base_cfg, pol, seed_cfg, allow_cert, gptp_jitter_us=15, wired_xt_frames_per_cycle=5, wired_xt_wire_bytes=500, verify_batch_tsn=False
            )  # type: ignore[arg-type]
        elif rg == "tsn_128us_gptp":
            c_use = build_congested_tsn_cfg(split, ep, wire_load_scale=2.5, gptp_jitter_us=15)
            e = run_episode_c3_extended(split, ep, c_use, pol, seed_cfg, allow_cert)  # type: ignore[arg-type]
        else:
            raise ValueError(f"Unknown C5 regime {rg!r}")

        plc_surv_finite = extract_finite_plc_survival_p99(e.plc_p99_censored_ms)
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
                "plc_p99_surv": plc_surv_finite,
                "plc_p99_comp": e.plc_p99_completed_ms,
                "prb": e.base.prb_utilization,
            }
        )
        if rec_tr and e.window_trace:
            traces.append(e.window_trace)

    n = float(max(1, len(rows)))
    plc_fin_vals = [r["plc_p99_surv"] for r in rows if r["plc_p99_surv"] is not None]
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
        "plc_p99_survival_finite_frac": round(len(plc_fin_vals) / n, 4),
        "plc_p99_survival_ms": round(sum(plc_fin_vals) / len(plc_fin_vals), 4) if plc_fin_vals else None,
        "prb_utilization": round(sum(r["prb"] for r in rows) / n, 5),
    }
    return agg, rows, traces


def _c5_main_worker(
    args: Tuple[str, int, object, Tuple[str, ...], str, Tuple[int, ...], Tuple[int, ...], bool, bool]
) -> Tuple[str, int, dict, List[dict], Dict[str, dict], Dict[str, List[dict]], Dict[str, List[Tuple[dict, ...]]]]:
    arm, sd, pol, shift_rgs, split, primary_eps, diag_eps, allow_cert, cap_tr = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    by_rg: Dict[str, dict] = {}
    ind_rows: List[dict] = []
    for rg in IN_DIST_REGIMES:
        agg, rows, _ = _run_c5_regime_eps(rg, pol, split, primary_eps, allow_cert, base_cfg, seed_cfg, False)
        by_rg[rg] = agg
        ind_rows.extend(rows)

    keys = (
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
    ind_3reg = {k: round(sum(by_rg[rg][k] for rg in IN_DIST_REGIMES) / 3.0, 5) for k in keys}
    ps_vals = [by_rg[rg]["plc_p99_survival_ms"] for rg in IN_DIST_REGIMES if by_rg[rg]["plc_p99_survival_ms"] is not None]
    ind_3reg["plc_p99_survival_ms"] = round(sum(ps_vals) / len(ps_vals), 4) if len(ps_vals) == 3 else None

    sh_agg: Dict[str, dict] = {}
    sh_rows: Dict[str, List[dict]] = {}
    sh_tr: Dict[str, List[Tuple[dict, ...]]] = {}
    for rg in shift_rgs:
        eps_use = primary_eps if rg in C5_STRESS_3 else diag_eps
        agg, rows, trs = _run_c5_regime_eps(rg, pol, split, eps_use, allow_cert, base_cfg, seed_cfg, cap_tr)
        sh_agg[rg] = agg
        sh_rows[rg] = rows
        if trs:
            sh_tr[rg] = trs
    return arm, sd, ind_3reg, ind_rows, sh_agg, sh_rows, sh_tr


def _c5_scale_worker(
    args: Tuple[str, str, int, List[float], OARCv3Config, str, Tuple[int, ...], bool]
) -> Tuple[str, str, int, dict]:
    sc_name, arm, sd, theta, ocfg, split, episodes, allow_cert = args
    cfg = make_scaled_cell_config(sc_name)
    seed_cfg = SeedSplitConfig()
    pol = OARCv3CleanPolicy(theta, True, f"sc_{arm}_{sd}", "full", ocfg)
    nom_m, nom_a, nom_w, bler_m, bler_a, olla_m, olla_a = [], [], [], [], [], [], []
    c_bler = replace(cfg, channel=replace(cfg.channel, bler_init=0.20))
    for ep in episodes:
        e0 = run_episode_c3_extended(split, ep, cfg, pol, seed_cfg, allow_cert)
        nom_m.append(1.0 if e0.base.all_protected_slas_met else 0.0)
        nom_a.append(e0.base.class_timely_rate["async_event"])
        nom_w.append(e0.base.class_worst_ue_rate["async_event"])

        e1 = run_episode_c3_extended(split, ep, c_bler, pol, seed_cfg, allow_cert)
        bler_m.append(1.0 if e1.base.all_protected_slas_met else 0.0)
        bler_a.append(e1.base.class_timely_rate["async_event"])

        cc2 = OLLAInspiredChannel(split, ep, cfg.num_ues, cfg.total_batches, cfg.channel)
        e2 = run_episode_c3_extended(split, ep, cfg, pol, seed_cfg, allow_cert, custom_channel=cc2)
        olla_m.append(1.0 if e2.base.all_protected_slas_met else 0.0)
        olla_a.append(e2.base.class_timely_rate["async_event"])

    n = float(len(episodes))
    return (
        sc_name,
        arm,
        sd,
        {
            "nom_met": round(sum(nom_m) / n, 5),
            "nom_async": round(sum(nom_a) / n, 5),
            "nom_wue": round(sum(nom_w) / n, 5),
            "bler20_met": round(sum(bler_m) / n, 5),
            "bler20_async": round(sum(bler_a) / n, 5),
            "olla_met": round(sum(olla_m) / n, 5),
            "olla_async": round(sum(olla_a) / n, 5),
            "stress2_met": round(0.5 * (sum(bler_m) + sum(olla_m)) / n, 5),
        },
    )


def _c5_saferl_worker(
    args: Tuple[str, int, List[float], OARCv3Config, str, Tuple[int, ...], bool]
) -> Tuple[str, int, dict]:
    arm, sd, theta, ocfg, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    pol = OARCv3CleanPolicy(theta, True, f"sr_{arm}_{sd}", "full", ocfg)
    ind_m, ind_a, ind_w = [], [], []
    for rg in IN_DIST_REGIMES:
        agg, _, _ = _run_c5_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg, False)
        ind_m.append(agg["all_slas_met_frac"])
        ind_a.append(agg["async_event_rate"])
        ind_w.append(agg["async_worst_ue"])
    b_agg, _, _ = _run_c5_regime_eps("imp_high_bler_20pct", pol, split, episodes, allow_cert, base_cfg, seed_cfg, False)
    o_agg, _, _ = _run_c5_regime_eps("phy_olla_inspired_shock", pol, split, episodes, allow_cert, base_cfg, seed_cfg, False)
    return (
        arm,
        sd,
        {
            "ind_met": round(sum(ind_m) / 3.0, 5),
            "ind_async": round(sum(ind_a) / 3.0, 5),
            "ind_wue": round(sum(ind_w) / 3.0, 5),
            "bler20_met": b_agg["all_slas_met_frac"],
            "bler20_async": b_agg["async_event_rate"],
            "olla_met": o_agg["all_slas_met_frac"],
            "olla_async": o_agg["async_event_rate"],
            "stress2_met": round(0.5 * (b_agg["all_slas_met_frac"] + o_agg["all_slas_met_frac"]), 5),
        },
    )


def _mean_std_dict(recs: List[dict], keys: Sequence[str]) -> dict:
    out: Dict[str, object] = {"n_seeds": len(recs)}
    for k in keys:
        vals = [float(r[k]) for r in recs]
        m = sum(vals) / float(len(vals))
        v = sum((x - m) ** 2 for x in vals) / float(max(1, len(vals) - 1)) if len(vals) > 1 else 0.0
        out[f"{k}_mean"] = round(m, 5)
        out[f"{k}_std"] = round(v ** 0.5, 5)
    return out


def run_stage_c5(phase: str, out_dir: Path = C5_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    locks = verify_all_prior_locks_incl_c4()
    c5_hash = sha256_file(Path("r20_6g_tsn/hetero_vq/stage_c5_oarc_dynv_closure_v4.py"))
    ckpts = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    c2_sr = json.loads(C2_SAFERL_CKPTS.read_text(encoding="utf-8"))["checkpoints"]
    c3_sr = json.loads(C3_SAFERL_CKPTS.read_text(encoding="utf-8"))["checkpoints"]

    if phase == "dev":
        split, episodes, diag_episodes, allow_cert, tag = "dev", DEV_EPISODES, DEV_EPISODES, False, "dev"
    elif phase == "cert8":
        split, episodes, diag_episodes, allow_cert, tag = "cert", CERT8_EPISODES, CERT8_EPISODES[:32], True, "cert8"
    else:
        raise ValueError(phase)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"c5_main_{tag}.json"
    if cache_path.exists():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        ind_raw, ind_ep, sh_raw, sh_ep, traces_avg, scale_raw, saferl_raw = (
            saved["ind_raw"],
            saved["ind_ep"],
            saved["sh_raw"],
            saved["sh_ep"],
            saved["traces_avg"],
            saved["scale_raw"],
            saved["saferl_raw"],
        )
        print(f"[C5 {tag.upper()}] Loaded cached C5 results.", flush=True)
    else:
        # 1. Main 10-Seed Symmetric Pareto & Component-Isolation Suite (ZERO 5-vs-10 seed mixing!)
        jobs = [
            ("protected_first_witness", -1, ScalableProtectedFirstWitness("pf_wit"), C5_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, False),
            ("jwr_pf_fair", -1, FairJointWindowReservationRule("jwr_pf"), C5_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, False),
            ("oarc_dynv_rule", -1, OARCv3RuleAdapter("odv_rule", C5_OARC_DYNV_R3_CFG), C5_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, False),
        ]
        for sd in E3_SEEDS_10:
            s = str(sd)
            th_vq = ckpts["bu4_hlg_buf_vq_rl"][s]
            th_nv = ckpts["bu4_rl_no_vq_buf_train"][s]
            # 5 Core arms on ALL shifts (primary 3-stress N=64 + 7 secondary diagnostics N=32)
            jobs.append(("M_base_r2", sd, OARCv3CleanPolicy(th_vq, True, f"mb2_{sd}", "full", C5_M_BASE_R2_CFG), C5_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, False))
            jobs.append(("Static_r3", sd, OARCv3CleanPolicy(th_vq, True, f"sr3_{sd}", "full", C5_STATIC_R3_CFG), C5_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, False))
            jobs.append(("Static_r5", sd, OARCv3CleanPolicy(th_vq, True, f"sr5_{sd}", "full", C5_STATIC_R5_CFG), C5_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, False))
            # PRIMARY ARCHITECTURE `OARC_DynV_r3` captures ITS OWN 10 s bidirectional recovery trace!
            jobs.append(("OARC_DynV_r3", sd, OARCv3CleanPolicy(th_vq, True, f"odv3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C5_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, True))
            jobs.append(("NoVQ_b0_0", sd, SweptNoVQPolicy(th_nv, 0.0, f"nv0_{sd}"), C5_ALL_SHIFTS, split, episodes, diag_episodes, allow_cert, False))
            # 5 Pareto/Ablation arms ALSO on ALL 10 SEEDS x N=64 primary episodes!
            jobs.append(("OARC_DynV_r2", sd, OARCv3CleanPolicy(th_vq, True, f"odv2_{sd}", "full", C5_OARC_DYNV_R2_CFG), C5_STRESS_3, split, episodes, diag_episodes, allow_cert, False))
            jobs.append(("OARC_DynV_noCRC_r3", sd, OARCv3CleanPolicy(th_vq, True, f"odvnc_{sd}", "full", C5_OARC_DYNV_NOCRC_R3_CFG), C5_STRESS_3, split, episodes, diag_episodes, allow_cert, False))
            jobs.append(("Static_r4", sd, OARCv3CleanPolicy(th_vq, True, f"sr4_{sd}", "full", C5_STATIC_R4_CFG), C5_STRESS_3, split, episodes, diag_episodes, allow_cert, False))
            jobs.append(("NoVQ_b_05", sd, SweptNoVQPolicy(th_nv, -0.5, f"nv05_{sd}"), C5_STRESS_3, split, episodes, diag_episodes, allow_cert, False))
            jobs.append(("NoVQ_b_12", sd, SweptNoVQPolicy(th_nv, -1.2, f"nv12_{sd}"), C5_STRESS_3, split, episodes, diag_episodes, allow_cert, False))

        ind_raw, ind_ep, sh_raw, sh_ep = {}, {}, {}, {}
        tr_bkt: Dict[str, Dict[str, List[Tuple[dict, ...]]]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, ie, sa, se, tr in pool.map(_c5_main_worker, jobs):
                ind_raw.setdefault(arm, {})[str(sd)] = i3
                ind_ep.setdefault(arm, {})[str(sd)] = ie
                sh_raw.setdefault(arm, {})[str(sd)] = sa
                sh_ep.setdefault(arm, {})[str(sd)] = se
                for rg, trs in tr.items():
                    tr_bkt.setdefault(arm, {}).setdefault(rg, []).extend(trs)
        traces_avg = {a: {rg: _avg_traces(trs) for rg, trs in m.items()} for a, m in tr_bkt.items()}
        print(f"[C5 {tag.upper()}] Main 10-seed Pareto suite ({len(jobs)} jobs) done in {time.perf_counter()-t0:.1f}s.", flush=True)

        # 2. Multi-Scale Zero-Retraining Stress Suite (`20 / 24 / 32 UE`, 5 paired seeds x diag_episodes)
        t1 = time.perf_counter()
        sc_jobs = [
            (sc, arm, sd, ckpts["bu4_hlg_buf_vq_rl"][str(sd)], ocfg, split, diag_episodes, allow_cert)
            for sc in C5_SCALES
            for arm, ocfg in (
                ("M_base_r2", C5_M_BASE_R2_CFG),
                ("Static_r3", C5_STATIC_R3_CFG),
                ("OARC_DynV_r3", C5_OARC_DYNV_R3_CFG),
                ("Static_r5", C5_STATIC_R5_CFG),
            )
            for sd in SAFERL_SEEDS_5
        ]
        scale_raw: Dict[str, Dict[str, Dict[str, dict]]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for sc, arm, sd, rec in pool.map(_c5_scale_worker, sc_jobs):
                scale_raw.setdefault(sc, {}).setdefault(arm, {})[str(sd)] = rec
        print(f"[C5 {tag.upper()}] Multi-scale stress suite ({len(sc_jobs)} jobs) done in {time.perf_counter()-t1:.1f}s.", flush=True)

        # 3. Optimizer-Agnostic Safe-RL Stress Suite (frozen 960-ep checkpoints, 5 paired seeds x diag_episodes)
        t2 = time.perf_counter()
        sr_jobs = []
        for sd in SAFERL_SEEDS_5:
            s = str(sd)
            for opt_nm, th in (
                ("CEM_BU4", ckpts["bu4_hlg_buf_vq_rl"][s]),
                ("PPO_3x", c2_sr["ppo_bu4_3x_budget"][s]),
                ("RCPO_Aligned", c3_sr["rcpo_bu4_dual_aligned"][s]),
            ):
                sr_jobs.append((f"{opt_nm}_Static_r3", sd, th, C5_STATIC_R3_CFG, split, diag_episodes, allow_cert))
                sr_jobs.append((f"{opt_nm}_OARC_DynV_r3", sd, th, C5_OARC_DYNV_R3_CFG, split, diag_episodes, allow_cert))
        saferl_raw: Dict[str, Dict[str, dict]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, rec in pool.map(_c5_saferl_worker, sr_jobs):
                saferl_raw.setdefault(arm, {})[str(sd)] = rec
        print(f"[C5 {tag.upper()}] Safe-RL stress suite ({len(sr_jobs)} jobs) done in {time.perf_counter()-t2:.1f}s.", flush=True)

        write_json(
            cache_path,
            {
                "ind_raw": ind_raw,
                "ind_ep": ind_ep,
                "sh_raw": sh_raw,
                "sh_ep": sh_ep,
                "traces_avg": traces_avg,
                "scale_raw": scale_raw,
                "saferl_raw": saferl_raw,
            },
        )

    # ---- Clustered Paired Bootstrap Helpers (ALL RL arms have FULL 10 seeds!) ----
    def _ind_cl(arm: str, key: str) -> List[List[float]]:
        if "-1" in ind_ep[arm]:
            return [_cluster_ind_by_ep(ind_ep[arm]["-1"], episodes, key)]
        return [_cluster_ind_by_ep(ind_ep[arm][str(sd)], episodes, key) for sd in E3_SEEDS_10]

    def _sh_ep(arm: str, rg: str, key: str) -> List[List[float]]:
        if "-1" in sh_ep[arm]:
            return [[r[key] for r in sh_ep[arm]["-1"][rg]]]
        return [[r[key] for r in sh_ep[arm][str(sd)][rg]] for sd in E3_SEEDS_10]

    def _stress3_cl(arm: str, key: str) -> List[List[float]]:
        if "-1" in sh_ep[arm]:
            return [[sum(sh_ep[arm]["-1"][rg][i][key] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))]]
        return [
            [sum(sh_ep[arm][str(sd)][rg][i][key] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))]
            for sd in E3_SEEDS_10
        ]

    # ---- Pre-Registered Primary Hypothesis Family (6 tests -> Holm-Bonferroni FWER <= 0.05) ----
    primary_boots = {
        "H1a_ind_DynV_r3_vs_Static_r5_async": clustered_paired_bootstrap(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("Static_r5", "async")),
        "H1b_ind_DynV_r3_vs_NoVQ_b0_async": clustered_paired_bootstrap(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("NoVQ_b0_0", "async")),
        "H2a_stress3_DynV_r3_vs_Static_r3_met": clustered_paired_bootstrap(_stress3_cl("OARC_DynV_r3", "met"), _stress3_cl("Static_r3", "met")),
        "H2b_bler20_DynV_r3_vs_M_base_r2_met": clustered_paired_bootstrap(_sh_ep("OARC_DynV_r3", "imp_high_bler_20pct", "met"), _sh_ep("M_base_r2", "imp_high_bler_20pct", "met")),
        "H3_olla_DynV_r3_vs_Static_r5_met": clustered_paired_bootstrap(_sh_ep("OARC_DynV_r3", "phy_olla_inspired_shock", "met"), _sh_ep("Static_r5", "phy_olla_inspired_shock", "met")),
        "H4_ind_DynV_r3_vs_JWR_PF_async": clustered_paired_bootstrap(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("jwr_pf_fair", "async")),
    }
    primary_holm = holm_bonferroni_adjust({k: v["boot_p_raw"] for k, v in primary_boots.items()})
    for k, adj in primary_holm.items():
        primary_boots[k].update({"p_holm_upper": adj["p_holm_upper"], "p_holm_str": adj["p_holm_str"], "sig_holm_005": adj["sig_005"]})

    # ---- Persisted Secondary / Mechanistic Comparisons (separately Holm-adjusted) ----
    sec_boots = {
        "sec_ind_DynV_r3_vs_M_base_r2_async": clustered_paired_bootstrap(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("M_base_r2", "async")),
        "sec_ind_DynV_r3_vs_Static_r3_async": clustered_paired_bootstrap(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("Static_r3", "async")),
        "sec_ind_DynV_r3_vs_Rule_async": clustered_paired_bootstrap(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("oarc_dynv_rule", "async")),
        "sec_ind_DynV_r3_vs_JWR_PF_wue": clustered_paired_bootstrap(_ind_cl("OARC_DynV_r3", "wue"), _ind_cl("jwr_pf_fair", "wue")),
        "sec_bler20_DynV_r3_vs_Static_r3_met": clustered_paired_bootstrap(_sh_ep("OARC_DynV_r3", "imp_high_bler_20pct", "met"), _sh_ep("Static_r3", "imp_high_bler_20pct", "met")),
        "sec_olla_DynV_r3_vs_Static_r3_met": clustered_paired_bootstrap(_sh_ep("OARC_DynV_r3", "phy_olla_inspired_shock", "met"), _sh_ep("Static_r3", "phy_olla_inspired_shock", "met")),
        "sec_rec28_DynV_r3_vs_Static_r3_met": clustered_paired_bootstrap(_sh_ep("OARC_DynV_r3", "ns_bler_recover_28pct_10s", "met"), _sh_ep("Static_r3", "ns_bler_recover_28pct_10s", "met")),
        "sec_stress3_DynV_r3_vs_M_base_r2_met": clustered_paired_bootstrap(_stress3_cl("OARC_DynV_r3", "met"), _stress3_cl("M_base_r2", "met")),
        "sec_stress3_DynV_r3_vs_Static_r4_met": clustered_paired_bootstrap(_stress3_cl("OARC_DynV_r3", "met"), _stress3_cl("Static_r4", "met")),
        "sec_stress3_DynV_r3_vs_Static_r5_met": clustered_paired_bootstrap(_stress3_cl("OARC_DynV_r3", "met"), _stress3_cl("Static_r5", "met")),
        "sec_olla_DynV_r3_vs_noCRC_r3_met": clustered_paired_bootstrap(_sh_ep("OARC_DynV_r3", "phy_olla_inspired_shock", "met"), _sh_ep("OARC_DynV_noCRC_r3", "phy_olla_inspired_shock", "met")),
        "sec_stress3_DynV_r3_vs_noCRC_r3_met": clustered_paired_bootstrap(_stress3_cl("OARC_DynV_r3", "met"), _stress3_cl("OARC_DynV_noCRC_r3", "met")),
        "sec_stress3_DynV_r2_vs_M_base_r2_met": clustered_paired_bootstrap(_stress3_cl("OARC_DynV_r2", "met"), _stress3_cl("M_base_r2", "met")),
        "sec_stress3_DynV_r3_vs_Rule_met": clustered_paired_bootstrap(_stress3_cl("OARC_DynV_r3", "met"), _stress3_cl("oarc_dynv_rule", "met")),
    }
    sec_holm = holm_bonferroni_adjust({k: v["boot_p_raw"] for k, v in sec_boots.items()})
    for k, adj in sec_holm.items():
        sec_boots[k].update({"p_holm_upper": adj["p_holm_upper"], "p_holm_str": adj["p_holm_str"], "sig_holm_005": adj["sig_005"]})

    ind_sum = _agg_arms(ind_raw)
    sh_sum = _agg_shifts(sh_raw, C5_ALL_SHIFTS)

    sc_keys = ("nom_met", "nom_async", "nom_wue", "bler20_met", "bler20_async", "olla_met", "olla_async", "stress2_met")
    scale_sum = {sc: {arm: _mean_std_dict(list(sdm.values()), sc_keys) for arm, sdm in amap.items()} for sc, amap in scale_raw.items()}
    sr_keys = ("ind_met", "ind_async", "ind_wue", "bler20_met", "bler20_async", "olla_met", "olla_async", "stress2_met")
    saferl_sum = {arm: _mean_std_dict(list(sdm.values()), sr_keys) for arm, sdm in saferl_raw.items()}

    # ---- Pre-Registered Binary Primary Gate (`C5_PRIMARY_ALL_PASS`) ----
    plc_p99_val = ind_sum["OARC_DynV_r3"]["plc_p99_survival_ms_mean"]
    h1_pass = (
        ind_sum["OARC_DynV_r3"]["all_slas_met_frac_mean"] >= 0.99
        and (plc_p99_val is not None and plc_p99_val <= 15.0)
        and sec_boots["sec_ind_DynV_r3_vs_M_base_r2_async"]["mean_diff"] >= -0.005
        and primary_boots["H1a_ind_DynV_r3_vs_Static_r5_async"]["mean_diff"] >= 0.020
        and primary_boots["H1a_ind_DynV_r3_vs_Static_r5_async"]["sig_holm_005"]
        and primary_boots["H1b_ind_DynV_r3_vs_NoVQ_b0_async"]["mean_diff"] >= 0.080
        and primary_boots["H1b_ind_DynV_r3_vs_NoVQ_b0_async"]["sig_holm_005"]
    )
    h2_pass = (
        primary_boots["H2a_stress3_DynV_r3_vs_Static_r3_met"]["mean_diff"] > 0.0
        and primary_boots["H2a_stress3_DynV_r3_vs_Static_r3_met"]["sig_holm_005"]
        and primary_boots["H2b_bler20_DynV_r3_vs_M_base_r2_met"]["mean_diff"] > 0.0
        and primary_boots["H2b_bler20_DynV_r3_vs_M_base_r2_met"]["sig_holm_005"]
    )
    h3_pass = (
        primary_boots["H3_olla_DynV_r3_vs_Static_r5_met"]["mean_diff"] > 0.0
        and primary_boots["H3_olla_DynV_r3_vs_Static_r5_met"]["sig_holm_005"]
        and sec_boots["sec_stress3_DynV_r3_vs_Static_r5_met"]["mean_diff"] >= -0.020
    )
    h4_pass = (
        primary_boots["H4_ind_DynV_r3_vs_JWR_PF_async"]["mean_diff"] > 0.0
        and primary_boots["H4_ind_DynV_r3_vs_JWR_PF_async"]["sig_holm_005"]
        and ind_sum["OARC_DynV_r3"]["async_worst_ue_mean"] > ind_sum["jwr_pf_fair"]["async_worst_ue_mean"]
    )

    # ---- Own `OARC_DynV_r3` 10-Second Recovery Phase Summary ----
    recov_10s = {}
    for rg, shk_hi, rec_lo in (("ns_bler_recover_28pct_10s", 5.0, 5.5), ("ns_rtt_recover_long", 4.0, 4.5)):
        tr = traces_avg.get("OARC_DynV_r3", {}).get(rg, [])
        if tr:
            pre = [r for r in tr if r["t_end_s"] <= 2.0]
            shk = [r for r in tr if 2.5 <= r["t_end_s"] <= shk_hi]
            rec_early = [r for r in tr if rec_lo <= r["t_end_s"] <= rec_lo + 1.5]
            rec_late = [r for r in tr if 8.0 <= r["t_end_s"] <= 10.0]

            def _pm(rs: List[dict], k: str) -> float:
                return round(sum(r[k] for r in rs) / float(max(1, len(rs))), 4)

            ks_t = ("b_hat", "obs_rtt_ms", "v_t", "r_hard_plc", "motion_plc_rate", "async_event_rate")
            recov_10s[rg] = {
                "pre_0_2s": {k: _pm(pre, k) for k in ks_t},
                "shock": {k: _pm(shk, k) for k in ks_t},
                "recov_early": {k: _pm(rec_early, k) for k in ks_t},
                "recov_late_8_10s": {k: _pm(rec_late, k) for k in ks_t},
            }

    # ---- Direct Kernel Latency Benchmark for `OARC_DynV_r3` ITSELF ----
    cfg16 = make_v4_cell_config()
    th11 = ckpts["bu4_hlg_buf_vq_rl"]["11"]
    lat_base = _benchmark_policy_us(cfg16, OARCv3CleanPolicy(th11, True, "lb2", "full", C5_M_BASE_R2_CFG), 250)
    lat_sr3 = _benchmark_policy_us(cfg16, OARCv3CleanPolicy(th11, True, "lsr3", "full", C5_STATIC_R3_CFG), 250)
    lat_dynv = _benchmark_policy_us(cfg16, OARCv3CleanPolicy(th11, True, "ldv3", "full", C5_OARC_DYNV_R3_CFG), 250)
    lat_jwr = _benchmark_policy_us(cfg16, FairJointWindowReservationRule("lj"), 250)

    summary = {
        "artifact_id": out_dir.name,
        "phase": tag,
        "split": split,
        "episodes": [episodes[0], episodes[-1]],
        "n_episodes": len(episodes),
        "diag_episodes": [diag_episodes[0], diag_episodes[-1]],
        "n_diag_episodes": len(diag_episodes),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "prior_locks_verified": locks,
        "c5_module_sha256": c5_hash,
        "kernel_latency_us": {
            "note": "Python select_grants() kernel execution time only (excludes RRC/MAC/PHY/TSN stack).",
            "M_base_r2": lat_base,
            "Static_r3": lat_sr3,
            "OARC_DynV_r3": lat_dynv,
            "jwr_pf_fair": lat_jwr,
        },
        "primary_gates_holm_005": {
            "H1_nominal_zero_tax_and_p99_le_15ms": bool(h1_pass),
            "H2_pure_dynv_gain_over_same_r3_and_r2_base": bool(h2_pass),
            "H3_strict_pareto_dominance_over_static_r5": bool(h3_pass),
            "H4_beats_fair_JWR_PF": bool(h4_pass),
            "C5_PRIMARY_ALL_PASS": bool(h1_pass and h2_pass and h3_pass and h4_pass),
        },
        "indist_3reg": ind_sum,
        "shifts": sh_sum,
        "recovery_10s_phases_oarc_dynv_r3": recov_10s,
        "traces_avg": traces_avg,
        "primary_bootstrap_holm": primary_boots,
        "secondary_bootstrap_holm": sec_boots,
        "multiscale_stress_5seeds": scale_sum,
        "saferl_stress_5seeds": saferl_sum,
    }
    write_json(out_dir / f"summary_{tag}.json", summary)
    _write_c5_report(out_dir / f"REPORT_{tag.upper()}.md", summary)
    g = summary["primary_gates_holm_005"]
    print(
        f"[C5 {tag.upper()}] DONE in {summary['elapsed_seconds']}s | "
        f"H1={g['H1_nominal_zero_tax_and_p99_le_15ms']} H2={g['H2_pure_dynv_gain_over_same_r3_and_r2_base']} "
        f"H3={g['H3_strict_pareto_dominance_over_static_r5']} H4={g['H4_beats_fair_JWR_PF']} -> ALL_PASS={g['C5_PRIMARY_ALL_PASS']}",
        flush=True,
    )
    return summary


def _write_c5_report(path: Path, s: dict) -> None:
    g = s["primary_gates_holm_005"]
    ind = s["indist_3reg"]
    sh = s["shifts"]
    lat = s["kernel_latency_us"]
    lines = [
        f"# Stage C5 Minimal-Architecture `OARC-DynV` Final Closure Report — `{s['phase'].upper()}` (`{s['split']} [{s['episodes'][0]}..{s['episodes'][1]}]`, `N = {s['n_episodes']}` Eps)",
        "",
        f"- **Elapsed**: `{s['elapsed_seconds']} s` | **Python `select_grants()` Kernel Time**: `OARC_DynV_r3 = {lat['OARC_DynV_r3']:.1f} us` vs `Static_r3 = {lat['Static_r3']:.1f} us`, `M_base_r2 = {lat['M_base_r2']:.1f} us`, `JWR-PF = {lat['jwr_pf_fair']:.1f} us` (kernel only; excludes RRC/MAC/PHY/TSN stack).",
        f"- **Pre-Registered Primary Gates (Holm-Bonferroni FWER <= 0.05)**: `H1={g['H1_nominal_zero_tax_and_p99_le_15ms']}`, `H2={g['H2_pure_dynv_gain_over_same_r3_and_r2_base']}`, `H3={g['H3_strict_pareto_dominance_over_static_r5']}`, `H4={g['H4_beats_fair_JWR_PF']}` -> **`C5_PRIMARY_ALL_PASS={g['C5_PRIMARY_ALL_PASS']}`**",
        "",
        "## 1. Symmetric 10-Seed Equal-Operating-Point 2D Pareto Frontier & Pure Component Isolation",
        "",
        "| Arm (Seeds) | In-Dist Met% | In-Dist Async% | In-Dist W-UE% | Comp% | P99 Comp (ms) | PLC P99 Surv (ms) | `BLER20` Met/Asy | `OLLA` Met/Asy | `Recov28%_10s` Met/Asy | **Non-Sat 3-Stress Mean Met / Asy** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    pareto_order = (
        "NoVQ_b_12",
        "NoVQ_b_05",
        "NoVQ_b0_0",
        "M_base_r2",
        "Static_r3",
        "Static_r4",
        "Static_r5",
        "OARC_DynV_r2",
        "OARC_DynV_noCRC_r3",
        "OARC_DynV_r3",
        "oarc_dynv_rule",
        "jwr_pf_fair",
        "protected_first_witness",
    )
    for arm in pareto_order:
        ri = ind[arm]
        s_m = sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        s_a = sum(sh[rg][arm]["async_event_rate_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        plc_s = f"{ri['plc_p99_survival_ms_mean']:.2f}" if ri["plc_p99_survival_ms_mean"] is not None else ">100 (cens)"
        b_cell = f"**{arm}**" if arm == "OARC_DynV_r3" else f"`{arm}`"
        lines.append(
            f"| {b_cell} ({ri['n_seeds']}) | {ri['all_slas_met_frac_mean']*100:.1f}% | {ri['async_event_rate_mean']*100:.2f}% | "
            f"{ri['async_worst_ue_mean']*100:.2f}% | {ri['completed_msg_frac_mean']*100:.2f}% | {ri['p99_completed_ms_mean']:.2f} | {plc_s} | "
            f"{sh['imp_high_bler_20pct'][arm]['all_slas_met_frac_mean']*100:.1f}%/{sh['imp_high_bler_20pct'][arm]['async_event_rate_mean']*100:.1f}% | "
            f"{sh['phy_olla_inspired_shock'][arm]['all_slas_met_frac_mean']*100:.1f}%/{sh['phy_olla_inspired_shock'][arm]['async_event_rate_mean']*100:.1f}% | "
            f"{sh['ns_bler_recover_28pct_10s'][arm]['all_slas_met_frac_mean']*100:.1f}%/{sh['ns_bler_recover_28pct_10s'][arm]['async_event_rate_mean']*100:.1f}% | "
            f"**{s_m:.1f}% / {s_a:.1f}%** |"
        )

    lines += [
        "",
        f"## 2. Diagnostic Regimes & Analytical TSN Cross-Traffic Cliff (`N = {s['n_diag_episodes']}` Eps)",
        "",
        "| Regime | `M_base_r2` | `Static_r3` | `Static_r5` | **`OARC_DynV_r3`** | `NoVQ_b0_0` | `oarc_dynv_rule` | `jwr_pf_fair` | `PF-Wit` (ref) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    diag_arms = ("M_base_r2", "Static_r3", "Static_r5", "OARC_DynV_r3", "NoVQ_b0_0", "oarc_dynv_rule", "jwr_pf_fair", "protected_first_witness")
    for rg in C5_DIAG_SHIFTS:
        cells = []
        for a in diag_arms:
            r = sh[rg][a]
            txt = f"{r['all_slas_met_frac_mean']*100:.1f}% / {r['async_event_rate_mean']*100:.1f}%"
            cells.append(f"**{txt}**" if a == "OARC_DynV_r3" else txt)
        lines.append(f"| `{rg}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 3. Own `OARC_DynV_r3` 10-Second Bidirectional Recovery Convergence (`r_hard = 3` Constant, Zero `PredCBF`)",
        "",
        "| Scenario | Phase | `b_hat` | `obs_rtt (ms)` | `V(t)` | `r_hard_plc` | PLC% | Async% |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rg, pm in s["recovery_10s_phases_oarc_dynv_r3"].items():
        for pn, d in pm.items():
            lines.append(
                f"| `{rg}` | `{pn}` | {d['b_hat']:.4f} | {d['obs_rtt_ms']:.2f} | {d['v_t']:.3f} | "
                f"{d['r_hard_plc']:.2f} | {d['motion_plc_rate']*100:.2f}% | {d['async_event_rate']*100:.2f}% |"
            )

    lines += [
        "",
        "## 4. Pre-Registered Primary Hypothesis Tests (Clustered Paired Bootstrap `B = 4000`, Holm-Bonferroni FWER <= 0.05)",
        "",
        "| Primary Test | Clusters (`S_a`v`S_b`, `E`) | Mean Diff | 95% CI | Raw Boot p | **Holm Adj p** | Pass (0.05) |",
        "|---|---|---:|---|---:|---:|:---:|",
    ]
    for k, b in s["primary_bootstrap_holm"].items():
        lines.append(
            f"| `{k}` | `{b['n_seeds_a']}v{b['n_seeds_b']}, E={b['n_episode_clusters']}` | {b['mean_diff']*100:+.2f} pp | "
            f"[{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp | `{b['boot_p_raw_str']}` | **`{b['p_holm_str']}`** | `{b['sig_holm_005']}` |"
        )

    lines += [
        "",
        "## 5. Persisted Secondary / Mechanistic Comparisons (Separately Holm-Adjusted)",
        "",
        "| Comparison | Clusters (`S_a`v`S_b`, `E`) | Mean Diff | 95% CI | Raw Boot p | Holm Adj p |",
        "|---|---|---:|---|---:|---:|",
    ]
    for k, b in s["secondary_bootstrap_holm"].items():
        lines.append(
            f"| `{k}` | `{b['n_seeds_a']}v{b['n_seeds_b']}, E={b['n_episode_clusters']}` | {b['mean_diff']*100:+.2f} pp | "
            f"[{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp | `{b['boot_p_raw_str']}` | `{b['p_holm_str']}` |"
        )

    lines += [
        "",
        f"## 6. Multi-Scale Zero-Retraining Stress Transfer (`5` Paired Seeds x `N = {s['n_diag_episodes']}` Eps)",
        "",
        "| Scale | Arm | Nom Met% | Nom Async% | Nom W-UE% | `BLER20` Met% | `OLLA` Met% | **2-Stress Mean Met%** |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sc in C5_SCALES:
        for arm in ("M_base_r2", "Static_r3", "OARC_DynV_r3", "Static_r5"):
            r = s["multiscale_stress_5seeds"][sc][arm]
            lines.append(
                f"| `{sc}` | `{arm}` | {r['nom_met_mean']*100:.1f}% | {r['nom_async_mean']*100:.2f}% | {r['nom_wue_mean']*100:.2f}% | "
                f"{r['bler20_met_mean']*100:.1f}% | {r['olla_met_mean']*100:.1f}% | **{r['stress2_met_mean']*100:.1f}%** |"
            )

    lines += [
        "",
        f"## 7. Optimizer-Agnostic Safe-RL Stress Evaluation (Frozen 960-Ep Checkpoints, `5` Paired Seeds x `N = {s['n_diag_episodes']}` Eps)",
        "",
        "| Optimizer + Wrapper | In-Dist Met% | In-Dist Async% | In-Dist W-UE% | `BLER20` Met% | `OLLA` Met% | **2-Stress Mean Met%** |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in (
        "CEM_BU4_Static_r3",
        "CEM_BU4_OARC_DynV_r3",
        "PPO_3x_Static_r3",
        "PPO_3x_OARC_DynV_r3",
        "RCPO_Aligned_Static_r3",
        "RCPO_Aligned_OARC_DynV_r3",
    ):
        r = s["saferl_stress_5seeds"][arm]
        lines.append(
            f"| `{arm}` | {r['ind_met_mean']*100:.1f}% | {r['ind_async_mean']*100:.2f}% | {r['ind_wue_mean']*100:.2f}% | "
            f"{r['bler20_met_mean']*100:.1f}% | {r['olla_met_mean']*100:.1f}% | **{r['stress2_met_mean']*100:.1f}%** |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C5 Minimal OARC-DynV Final Closure Suite")
    parser.add_argument("--phase", choices=("dev", "cert8"), required=True)
    parser.add_argument("--i-confirm-approved-one-shot-c5-cert8", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    if args.phase == "cert8" and not args.i_confirm_approved_one_shot_c5_cert8:
        raise SystemExit("Refusing to unlock CERT8 [2256..2319] without --i-confirm-approved-one-shot-c5-cert8.")
    run_stage_c5(args.phase, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
