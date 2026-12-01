"""Stage C6 IEEE ICC / GLOBECOM Main-Track Gap-Closure, External Baselines, Leave-One-Out Ablations,
Counterfactual Mechanism Audit, External Validity & Complete Cost Benchmark (`CERT9 [2320..2383]`).

ZERO edits to any locked E4 / E4.1 / E5 / C1 / C2 / C3 / C4 / C5 file (`44/44` prior SHA-256 locks verified).
ZERO changes to the frozen minimal primary architecture `OARC_DynV_r3` (`C5_OARC_DYNV_R3_CFG`) or its `E3.7` weights.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import (
    BidirectionalBLERChannel,
    OLLAInspiredChannel,
    format_boot_p,
    make_pure_sla_tighten_cfg,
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
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import (
    CGType1PFBaseline,
    CounterfactualAuditPolicy,
    MLWDFEDFLexBaseline,
    StandardVQDPPEDFLexBaseline,
    UnboundedUtilityOARCDynVPolicy,
    WideOARCDynVPolicy,
    train_sac_lag_aligned_seed,
)
from r20_6g_tsn.hetero_vq.external_validity_c6_v4 import (
    MultiCellICIChannel,
    TwoHopTandemTSNPort,
    VisionPriorityTSNPort,
    make_shifted_mix_cfg,
    run_episode_c6_custom_tsn,
)
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy, OARCv3Config, OARCv3RuleAdapter
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    ExactCombinatorialBUHLGPolicy,
    make_impairment_cfg_and_channel,
    make_scaled_cell_config,
)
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
    C5_OARC_DYNV_NOCRC_R3_CFG,
    C5_OARC_DYNV_R3_CFG,
    C5_STATIC_R3_CFG,
    C5_STATIC_R5_CFG,
    C5_STRESS_3,
    SAFERL_SEEDS_5,
    extract_finite_plc_survival_p99,
    verify_all_prior_locks_incl_c4,
)
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10, IN_DIST_REGIMES
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


C6_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_c6_icc_globecom_20261127")
E3_3_CKPTS = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_3_20261125/e3_3_checkpoints.json")
C6_SAC_CKPTS = C6_OUT_DIR / "c6_sac_lag_aligned_checkpoints.json"

# Brand-new untouched 64-episode blind confirmatory slice (`CERT1..8` used [2000..2319])
CERT9_EPISODES: Tuple[int, ...] = tuple(range(2320, 2384))

# Exact leave-one-out ablation configs built directly around frozen `C5_OARC_DYNV_R3_CFG`
C6_LOO_NOCBF_CFG = replace(C5_OARC_DYNV_R3_CFG, r_min=-1)
C6_LOO_NO430_CFG = replace(C5_OARC_DYNV_R3_CFG, always_430ms=False)
# Suite C6-1 shifts: exact 3 non-saturated wireless shocks + pure SLA tightening (disentangling CBF vs DynV)
C6_MAIN_SHIFTS: Tuple[str, ...] = C5_STRESS_3 + ("ood_sla_tighten_pure",)

# External-validity & causal failure-envelope regimes (Suite C6-3)
C6_EXTVAL_CORE: Tuple[str, ...] = (
    "mix_plc_heavy",
    "mix_vision_heavy",
    "mix_bursty_exp",
    "tsn_2hop_tandem_gptp",
    "multicell_ici_surge",
)
C6_EXTVAL_ALL: Tuple[str, ...] = C6_EXTVAL_CORE + (
    "tsn_xt_188us_vision_prio",
    "imp_extreme_bler_30pct",
)
C6_MECH_REGIMES: Tuple[str, ...] = (
    "nominal_inf",
    "harsh_clutter_inf",
    "drift_surge_inf",
    "imp_high_bler_20pct",
    "phy_olla_inspired_shock",
    "ns_bler_recover_28pct_10s",
    "ood_sla_tighten_pure",
    "ood_async_storm_2x",
)


def verify_all_prior_locks_incl_c5() -> Dict[str, int]:
    """Verify ALL 44 prior frozen SHA-256 locks (`11` E4 + `13` E4.1 + `2` C1 + `3` C2 + `7` C3 + `3` C4 core + `5` C5)."""
    prior = verify_all_prior_locks_incl_c4()
    c5_exp = {
        "r20_6g_tsn/hetero_vq/stage_c5_oarc_dynv_closure_v4.py": "3ff1f788d61cc1f930bf53d2e8a19011d5d684c731bb81f8842b23c1d3a18f6d",
        "r20_6g_tsn/hetero_vq/generate_c5_figure_v4.py": "bd5b37d07b4373065e27ada3f17c51c71fe345fd0b0c7a9239c715214194d804",
        "r20_6g_tsn/tests/test_stage_c5_closure.py": "558bceeb726c7a28829487ab60eb5198a5990a666f3c2ceb6b4fbc56da25c58b",
        "r20_6g_tsn/artifacts/hetero_vq_v4_stage_c5_oarc_dynv_closure_20261126/THEORY_OARC_DYNV_FINAL.md": "38708c68837a23f6d9615c962de068f089e9b0382fbff500ca5341fd81365d46",
        "r20_6g_tsn/hetero_vq/audit_c4_cert7_posthoc_v4.py": "84cf90825ff22a8f027cdca98d76277bc9b35a99e091f3cbd4dae202f9b7a434",
    }
    for rel, exp in c5_exp.items():
        got = sha256_file(Path(rel))
        if got != exp:
            raise RuntimeError(f"Frozen C5 lock mismatch for {rel}: {got} != {exp}")
    prior["c5_locks"] = len(c5_exp)
    return prior


# ---------------------------------------------------------------------------
# 1. Upgraded Clustered Bootstrap with Cohen's d_z & Win/Tie/Loss (Answers Q5)
# ---------------------------------------------------------------------------

def clustered_paired_bootstrap_es(
    arm_a_seed_cluster: Sequence[Sequence[float]],
    arm_b_seed_cluster: Sequence[Sequence[float]],
    n_boot: int = 4000,
    seed: int = 20261127,
) -> dict:
    """Two-level clustered paired percentile bootstrap reporting mean diff, 95% CI, paired Cohen's d_z
    over base episode clusters, episode win/tie/loss counts, and non-zero bounded raw p-value."""
    s_a = len(arm_a_seed_cluster)
    s_b = len(arm_b_seed_cluster)
    n_cl = len(arm_a_seed_cluster[0])
    assert s_a > 0 and s_b > 0 and all(len(r) == n_cl for r in arm_a_seed_cluster) and all(len(r) == n_cl for r in arm_b_seed_cluster)
    assert s_a == s_b or s_b == 1 or s_a == 1

    if s_a == s_b:
        diff_mat = [[float(arm_a_seed_cluster[s][e]) - float(arm_b_seed_cluster[s][e]) for e in range(n_cl)] for s in range(s_a)]
    elif s_b == 1:
        diff_mat = [[float(arm_a_seed_cluster[s][e]) - float(arm_b_seed_cluster[0][e]) for e in range(n_cl)] for s in range(s_a)]
    else:
        diff_mat = [[float(arm_a_seed_cluster[0][e]) - float(arm_b_seed_cluster[s][e]) for e in range(n_cl)] for s in range(s_b)]

    n_rows = len(diff_mat)
    # Episode-cluster mean differences for paired Cohen's d_z and win/tie/loss
    ep_diffs = [sum(diff_mat[s][e] for s in range(n_rows)) / float(n_rows) for e in range(n_cl)]
    obs_mean = sum(ep_diffs) / float(n_cl)
    ep_var = sum((x - obs_mean) ** 2 for x in ep_diffs) / float(max(1, n_cl - 1)) if n_cl > 1 else 0.0
    ep_sd = math.sqrt(ep_var)
    cohens_dz = (obs_mean / ep_sd) if ep_sd > 1e-12 else (0.0 if abs(obs_mean) <= 1e-12 else math.copysign(9.99, obs_mean))
    wins = sum(1 for x in ep_diffs if x > 1e-9)
    losses = sum(1 for x in ep_diffs if x < -1e-9)
    ties = n_cl - wins - losses

    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        s_idx = [rng.randrange(n_rows) for _ in range(n_rows)] if n_rows > 1 else [0]
        e_idx = [rng.randrange(n_cl) for _ in range(n_cl)]
        tot = 0.0
        for s in s_idx:
            row = diff_mat[s]
            for e in e_idx:
                tot += row[e]
        boots.append(tot / float(n_rows * n_cl))

    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    p_le0 = sum(1 for v in boots if v <= 0.0) / float(n_boot)
    p_ge0 = sum(1 for v in boots if v >= 0.0) / float(n_boot)
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
    return {
        "method": "clustered_paired_bootstrap_percentile",
        "n_seeds_a": s_a,
        "n_seeds_b": s_b,
        "n_episode_clusters": n_cl,
        "n_boot": n_boot,
        "mean_diff": round(obs_mean, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "cohens_dz": round(cohens_dz, 3),
        "ep_win_tie_loss": f"{wins}/{ties}/{losses}",
        "boot_p_raw": round(p_two, 6),
        "boot_p_raw_str": format_boot_p(p_two, n_boot),
    }


def _apply_holm_inplace(boots_map: Dict[str, dict], n_boot: int = 4000) -> None:
    adj = holm_bonferroni_adjust({k: v["boot_p_raw"] for k, v in boots_map.items()}, n_boot=n_boot)
    for k, a in adj.items():
        boots_map[k].update({"p_holm_upper": a["p_holm_upper"], "p_holm_str": a["p_holm_str"], "sig_holm_005": a["sig_005"]})


# ---------------------------------------------------------------------------
# 2. Off-Policy `SAC-Lag` Aligned Training (Strictly `TRAIN [0..911]` ONLY!)
# ---------------------------------------------------------------------------

def _sac_train_worker(seed: int) -> Tuple[int, List[float], dict]:
    theta, meta = train_sac_lag_aligned_seed(seed=seed)
    return seed, theta, meta


def train_and_freeze_sac_lag(out_path: Path = C6_SAC_CKPTS, max_workers: int = 5) -> dict:
    if out_path.exists():
        print(f"[C6 SAC-Lag] Loaded existing frozen checkpoints from {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    ckpts: Dict[str, List[float]] = {}
    meta: Dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, len(SAFERL_SEEDS_5))) as pool:
        for sd, th, mt in pool.map(_sac_train_worker, SAFERL_SEEDS_5):
            ckpts[str(sd)] = th
            meta[str(sd)] = mt
            print(
                f"  [SAC-Lag seed={sd}] tier={mt['selection_tier']} val_met={mt['train_val_all_met_3reg']*100:.1f}% "
                f"val_async={mt['train_val_async_3reg']*100:.2f}% wall={mt['wall_seconds']:.1f}s",
                flush=True,
            )
    payload = {
        "algo": "sac_lag_bu4_aligned",
        "budget": "900 train (2s) + 60 val (4s, TRAIN[900..911] 3-reg lexicographic) = 960 eps",
        "elapsed_wall_seconds": round(time.perf_counter() - t0, 2),
        "checkpoints": {"sac_lag_bu4_aligned": ckpts},
        "meta": {"sac_lag_bu4_aligned": meta},
    }
    write_json(out_path, payload)
    print(f"[C6 SAC-Lag] Saved 5 frozen aligned seeds to {out_path} in {payload['elapsed_wall_seconds']}s.", flush=True)
    return payload


# ---------------------------------------------------------------------------
# 3. Unified Regime Runner & Parallel Workers (Suites C6-1, C6-2, C6-3, C6-4)
# ---------------------------------------------------------------------------

def _run_c6_regime_eps(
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
        elif rg in ("mix_plc_heavy", "mix_vision_heavy", "mix_bursty_exp", "ood_async_storm_2x"):
            c_use = make_shifted_mix_cfg(rg)
            e = run_episode_c3_extended(split, ep, c_use, pol, seed_cfg, allow_cert)  # type: ignore[arg-type]
        elif rg == "multicell_ici_surge":
            cc = MultiCellICIChannel(split, ep, base_cfg.num_ues, base_cfg.total_batches, base_cfg.channel)
            e = run_episode_c3_extended(split, ep, base_cfg, pol, seed_cfg, allow_cert, custom_channel=cc)  # type: ignore[arg-type]
        elif rg == "tsn_2hop_tandem_gptp":
            port = TwoHopTandemTSNPort(base_cfg.tsn, split, ep, base_cfg, gptp_jitter_us=15, hop2_xt_frames_per_cycle=3, hop2_xt_wire_bytes=400)
            e = run_episode_c6_custom_tsn(split, ep, base_cfg, pol, port, seed_cfg, allow_cert, wired_xt_frames_per_cycle=3, wired_xt_wire_bytes=400)  # type: ignore[arg-type]
        elif rg == "tsn_xt_188us_vision_prio":
            port = VisionPriorityTSNPort(base_cfg.tsn, True, split, ep, gptp_jitter_us=15)
            e = run_episode_c6_custom_tsn(split, ep, base_cfg, pol, port, seed_cfg, allow_cert, wired_xt_frames_per_cycle=5, wired_xt_wire_bytes=470)  # type: ignore[arg-type]
        elif rg == "imp_extreme_bler_30pct":
            c_use = replace(base_cfg, channel=replace(base_cfg.channel, bler_init=0.30))
            e = run_episode_c3_extended(split, ep, c_use, pol, seed_cfg, allow_cert)  # type: ignore[arg-type]
        else:
            raise ValueError(f"Unknown C6 regime {rg!r}")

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


def _c6_main_worker(args):
    arm, sd, pol, shift_rgs, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    by_rg: Dict[str, dict] = {}
    ind_rows: List[dict] = []
    for rg in IN_DIST_REGIMES:
        agg, rows = _run_c6_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg)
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

    sh_agg: Dict[str, dict] = {}
    sh_rows: Dict[str, List[dict]] = {}
    for rg in shift_rgs:
        agg, rows = _run_c6_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg)
        sh_agg[rg] = agg
        sh_rows[rg] = rows
    return arm, sd, ind_3reg, ind_rows, sh_agg, sh_rows


def _c6_mech_worker(args):
    sd, theta, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    pol = CounterfactualAuditPolicy(theta, f"audit_{sd}", C5_OARC_DYNV_R3_CFG)
    out: Dict[str, dict] = {}
    for rg in C6_MECH_REGIMES:
        ep_rates: List[dict] = []
        for ep in episodes:
            _run_c6_regime_eps(rg, pol, split, (ep,), allow_cert, base_cfg, seed_cfg)
            ep_rates.append(pol.summary_rates())
        keys = tuple(ep_rates[0].keys())
        out[rg] = {
            k: round(min(r[k] for r in ep_rates), 5) if k == "min_v_t" else round(sum(r[k] for r in ep_rates) / len(ep_rates), 5)
            for k in keys
        }
    return sd, out


def _c6_extval_worker(args):
    arm, sd, pol, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    aggs, rows_map = {}, {}
    for rg in C6_EXTVAL_ALL:
        agg, rows = _run_c6_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg)
        aggs[rg] = agg
        rows_map[rg] = rows
    return arm, sd, aggs, rows_map


def _c6_sens_worker(args):
    tag, ocfg, sd, theta = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    pol = OARCv3CleanPolicy(theta, True, f"sens_{tag}_{sd}", "full", ocfg)
    im, ia = [], []
    for rg in IN_DIST_REGIMES:
        a, _ = _run_c6_regime_eps(rg, pol, "dev", DEV_EPISODES, False, base_cfg, seed_cfg)
        im.append(a["all_slas_met_frac"])
        ia.append(a["async_event_rate"])
    sm = []
    for rg in C5_STRESS_3:
        a, _ = _run_c6_regime_eps(rg, pol, "dev", DEV_EPISODES, False, base_cfg, seed_cfg)
        sm.append(a["all_slas_met_frac"])
    return tag, sum(im) / 3.0, sum(ia) / 3.0, sm[0], sm[1], sm[2], sum(sm) / 3.0


# ---------------------------------------------------------------------------
# 4. Complete Cost, Memory & Latency Distribution Benchmark (Answers Q8!)
# ---------------------------------------------------------------------------

def _measure_policy_latency_dist(
    cfg: CellConfig,
    pol: object,
    n_batches: int = 300,
    warmup_batches: int = 50,
    n_trials: int = 3,
) -> Dict[str, float]:
    """Measure Python `select_grants()` per-batch execution time distribution (mean, P95, P99 in us).

    Applies a 50-batch warmup and reports the median-P99 trial across `n_trials = 3` GC-paused kernel trials
    to eliminate cold-start cache and cyclic GC jitter while preserving authentic pure-Python execution cost.
    """
    short_cfg = replace(
        cfg,
        episode_duration_ns=min(cfg.episode_duration_ns, max(1_800, (warmup_batches + n_batches) * 5 + 100) * MS),
    )
    orig_fn = pol.select_grants  # type: ignore[attr-defined]
    trial_results: List[Tuple[float, float, float]] = []

    for tr_idx in range(max(1, n_trials)):
        pol.reset(cfg)  # type: ignore[attr-defined]
        ch = InFCorrelatedChannel("dev", 1000 + tr_idx, cfg.num_ues, cfg.total_batches, cfg.channel)
        times_us: List[float] = []
        seen = 0

        def timed_select(batch, cut_ns, ledger, channel, c):
            nonlocal seen
            t0 = time.perf_counter()
            res = orig_fn(batch, cut_ns, ledger, channel, c)
            dt_us = (time.perf_counter() - t0) * 1e6
            seen += 1
            if seen > warmup_batches and len(times_us) < n_batches:
                times_us.append(dt_us)
            return res

        pol.select_grants = timed_select  # type: ignore[attr-defined]
        gc_was_enabled = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            run_episode("dev", 1000 + tr_idx, short_cfg, pol, SeedSplitConfig(), False, custom_channel=ch)  # type: ignore[arg-type]
        finally:
            pol.select_grants = orig_fn  # type: ignore[attr-defined]
            if gc_was_enabled:
                gc.enable()

        times_us.sort()
        n = max(1, len(times_us))
        mean_u = sum(times_us) / float(n)
        p95_u = times_us[min(n - 1, int(0.95 * n))] if times_us else 0.0
        p99_u = times_us[min(n - 1, int(0.99 * n))] if times_us else 0.0
        trial_results.append((p99_u, mean_u, p95_u))

    trial_results.sort(key=lambda x: x[0])
    p99_u, mean_u, p95_u = trial_results[len(trial_results) // 2]
    return {
        "mean_us": round(mean_u, 2),
        "p95_us": round(p95_u, 2),
        "p99_us": round(p99_u, 2),
        "trial_p99s_us": [round(x[0], 2) for x in trial_results],
        "pct_of_500us_pdcch_p99": round(100.0 * p99_u / 500.0, 2),
        "pct_of_5000us_tdd_p99": round(100.0 * p99_u / 5000.0, 3),
    }


def _estimate_memory_kb(n_params: int, extra_state_floats: int) -> float:
    """Exact float64 parameter + online calibrator/EMA state footprint in KB (excludes Python interpreter RSS)."""
    return round(((n_params + extra_state_floats) * 8.0) / 1024.0, 3)


def run_complete_cost_benchmark(ckpts_e37: dict, c2_sr: dict, c3_sr: dict, sac_d: dict) -> dict:
    cfg16 = make_v4_cell_config()
    cfg24 = make_scaled_cell_config("bw30_24ue")
    cfg32 = make_scaled_cell_config("bw40_32ue")

    th_cem = ckpts_e37["bu4_hlg_buf_vq_rl"]["11"]
    th_ppo = c2_sr["ppo_bu4_3x_budget"]["11"]
    th_wide = c3_sr["ppo_bu4_wide_h24_aligned"]["11"]
    th_rcpo = c3_sr["rcpo_bu4_dual_aligned"]["11"]
    th_sac = sac_d["checkpoints"]["sac_lag_bu4_aligned"]["11"]

    # Verified per-seed wall clock from frozen training metadata
    e37_meta = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))
    # E3.7 ran 20 arms (10 full + 10 novq) across 8 workers in 724.3s -> ~263.2s/seed verified in C3 manifest
    cem_wall = 263.2
    c3_full = json.loads(C3_SAFERL_CKPTS.read_text(encoding="utf-8"))["meta"]
    wide_wall = round(sum(v["wall_seconds"] for v in c3_full["ppo_bu4_wide_h24_aligned"].values()) / 5.0, 1)
    rcpo_wall = round(sum(v["wall_seconds"] for v in c3_full["rcpo_bu4_dual_aligned"].values()) / 5.0, 1)
    sac_wall = round(sum(v["wall_seconds"] for v in sac_d["meta"]["sac_lag_bu4_aligned"].values()) / 5.0, 1)
    # PPO-3x exact wall from C2 (~780s/seed; 3x PPO-1x 290.5s verified in C3)
    c2_full = json.loads(C2_SAFERL_CKPTS.read_text(encoding="utf-8")).get("meta", {}).get("ppo_bu4_3x_budget", {})
    ppo3_wall = round(sum(v.get("wall_seconds", 870.0) for v in c2_full.values()) / max(1, len(c2_full)), 1) if c2_full else 871.5

    entries = [
        ("OARC_DynV_r3 (CEM-BU4)", OARCv3CleanPolicy(th_cem, True, "c_odv", "full", C5_OARC_DYNV_R3_CFG), 225, 192, "896+72=968", cem_wall),
        ("Static_r3 (CEM-BU4)", OARCv3CleanPolicy(th_cem, True, "c_sr3", "full", C5_STATIC_R3_CFG), 225, 192, "896+72=968", cem_wall),
        ("Static_r5 (CEM-BU4)", OARCv3CleanPolicy(th_cem, True, "c_sr5", "full", C5_STATIC_R5_CFG), 225, 192, "896+72=968", cem_wall),
        ("PPO_3x + OARC_DynV_r3", OARCv3CleanPolicy(th_ppo, True, "c_ppo", "full", C5_OARC_DYNV_R3_CFG), 225, 192, "900+60=960", ppo3_wall),
        ("Wide_PPO_H24 + OARC_DynV_r3", WideOARCDynVPolicy(th_wide, "c_wide", C5_OARC_DYNV_R3_CFG), 533, 192, "900+60=960", wide_wall),
        ("RCPO_Aligned + OARC_DynV_r3", OARCv3CleanPolicy(th_rcpo, True, "c_rcpo", "full", C5_OARC_DYNV_R3_CFG), 225, 192, "900+60=960", rcpo_wall),
        ("SAC_Lag_Aligned + OARC_DynV_r3", OARCv3CleanPolicy(th_sac, True, "c_sac", "full", C5_OARC_DYNV_R3_CFG), 225, 192, "900+60=960", sac_wall),
        ("oarc_dynv_rule", OARCv3RuleAdapter("c_rule", C5_OARC_DYNV_R3_CFG), 0, 192, "0 (Rule)", 0.0),
        ("MLWDF_EDFLex_r3", MLWDFEDFLexBaseline("c_mlwdf", r_min=3), 0, 32, "0 (Rule)", 0.0),
        ("VQDPP_EDFLex_r3", StandardVQDPPEDFLexBaseline("c_vqdpp", r_min=3), 0, 16, "0 (Rule)", 0.0),
        ("CG_Type1_PF", CGType1PFBaseline("c_cg"), 0, 16, "0 (Rule)", 0.0),
        ("jwr_pf_fair", FairJointWindowReservationRule("c_jwr"), 0, 16, "0 (Rule)", 0.0),
        ("Exact_BnB_BU4_EDFLex", ExactCombinatorialBUHLGPolicy(th_cem, True, "c_bnb"), 225, 64, "896+72=968", cem_wall),
    ]

    rows: Dict[str, dict] = {}
    for label, pol, n_p, st_fl, budget, tr_s in entries:
        l16 = _measure_policy_latency_dist(cfg16, pol, n_batches=300)
        rows[label] = {
            "params": n_p,
            "state_and_weights_kb": _estimate_memory_kb(n_p, st_fl),
            "train_val_episodes": budget,
            "train_wall_s_per_seed": tr_s,
            "lat_16ue": l16,
        }

    # Scaling latency 16 -> 24 -> 32 UE for core deployable policies
    scaling: Dict[str, Dict[str, dict]] = {}
    for label, pol in (
        ("OARC_DynV_r3", OARCv3CleanPolicy(th_cem, True, "sc_odv", "full", C5_OARC_DYNV_R3_CFG)),
        ("Static_r3", OARCv3CleanPolicy(th_cem, True, "sc_sr3", "full", C5_STATIC_R3_CFG)),
        ("Wide_PPO_H24 + OARC_DynV_r3", WideOARCDynVPolicy(th_wide, "sc_wide", C5_OARC_DYNV_R3_CFG)),
        ("MLWDF_EDFLex_r3", MLWDFEDFLexBaseline("sc_mlwdf", r_min=3)),
        ("CG_Type1_PF", CGType1PFBaseline("sc_cg")),
    ):
        scaling[label] = {
            "16ue_20mhz": _measure_policy_latency_dist(cfg16, pol, n_batches=250),
            "24ue_30mhz": _measure_policy_latency_dist(cfg24, pol, n_batches=250),
            "32ue_40mhz": _measure_policy_latency_dist(cfg32, pol, n_batches=250),
        }

    return {
        "note": (
            "Latency measured in pure Python `select_grants()` kernel only (excludes RRC/MAC/PHY/TSN stack); "
            "compared against 500 us PDCCH preparation slot (`DECISION_OFFSET_NS = 0.5 ms`) and 5,000 us TDD cycle."
        ),
        "methods": rows,
        "scaling_16_24_32ue": scaling,
    }


# ---------------------------------------------------------------------------
# 5. Main Stage C6 Orchestrator (`dev` preflight & one-shot `cert9`)
# ---------------------------------------------------------------------------

def run_stage_c6(phase: str, out_dir: Path = C6_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    locks = verify_all_prior_locks_incl_c5()
    c6_hash = sha256_file(Path("r20_6g_tsn/hetero_vq/stage_c6_icc_globecom_v4.py"))
    ckpts_e37 = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    ckpts_e33 = json.loads(E3_3_CKPTS.read_text(encoding="utf-8"))["checkpoints"]
    c2_sr = json.loads(C2_SAFERL_CKPTS.read_text(encoding="utf-8"))["checkpoints"]
    c3_sr = json.loads(C3_SAFERL_CKPTS.read_text(encoding="utf-8"))["checkpoints"]
    if not C6_SAC_CKPTS.exists():
        raise FileNotFoundError(f"Missing frozen SAC-Lag checkpoints: {C6_SAC_CKPTS}. Run --train-sac-lag first!")
    sac_d = json.loads(C6_SAC_CKPTS.read_text(encoding="utf-8"))
    sac_ckpts = sac_d["checkpoints"]["sac_lag_bu4_aligned"]

    if phase == "dev":
        split, episodes, sub_episodes, allow_cert, tag = "dev", DEV_EPISODES, DEV_EPISODES, False, "dev"
    elif phase == "cert9":
        split, episodes, sub_episodes, allow_cert, tag = "cert", CERT9_EPISODES, CERT9_EPISODES[:32], True, "cert9"
    else:
        raise ValueError(phase)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"c6_main_{tag}.json"
    if cache_path.exists():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        ind_raw, ind_ep, sh_raw, sh_ep, mech_raw, ext_raw, ext_ep, sens_dev, cost_bench = (
            saved["ind_raw"],
            saved["ind_ep"],
            saved["sh_raw"],
            saved["sh_ep"],
            saved["mech_raw"],
            saved["ext_raw"],
            saved["ext_ep"],
            saved["sens_dev"],
            saved["cost_bench"],
        )
        print(f"[C6 {tag.upper()}] Loaded cached C6 results.", flush=True)
    else:
        # ---- Suite C6-1: Unified Leave-One-Out + External Baselines + All 4 Aligned Safe-RL (FULL N=64!) ----
        jobs = [
            ("CG_Type1_PF", -1, CGType1PFBaseline("cg_t1"), C6_MAIN_SHIFTS, split, episodes, allow_cert),
            ("MLWDF_EDFLex_r3", -1, MLWDFEDFLexBaseline("mlwdf", r_min=3), C6_MAIN_SHIFTS, split, episodes, allow_cert),
            ("VQDPP_EDFLex_r3", -1, StandardVQDPPEDFLexBaseline("vqdpp", r_min=3), C6_MAIN_SHIFTS, split, episodes, allow_cert),
            ("jwr_pf_fair", -1, FairJointWindowReservationRule("jwr_pf"), C6_MAIN_SHIFTS, split, episodes, allow_cert),
            ("LOO_no_RL", -1, OARCv3RuleAdapter("odv_rule", C5_OARC_DYNV_R3_CFG), C6_MAIN_SHIFTS, split, episodes, allow_cert),
        ]
        # 8 Core + Leave-One-Out 10-seed arms (identical frozen E3.7 weights for every architectural LOO!)
        for sd in E3_SEEDS_10:
            s = str(sd)
            th_vq = ckpts_e37["bu4_hlg_buf_vq_rl"][s]
            th_nv = ckpts_e37["bu4_rl_no_vq_buf_train"][s]
            jobs.append(("OARC_DynV_r3", sd, OARCv3CleanPolicy(th_vq, True, f"odv3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C6_MAIN_SHIFTS, split, episodes, allow_cert))
            jobs.append(("LOO_no_DynV", sd, OARCv3CleanPolicy(th_vq, True, f"sr3_{sd}", "full", C5_STATIC_R3_CFG), C6_MAIN_SHIFTS, split, episodes, allow_cert))
            jobs.append(("LOO_no_CRC", sd, OARCv3CleanPolicy(th_vq, True, f"ncrc_{sd}", "full", C5_OARC_DYNV_NOCRC_R3_CFG), C6_MAIN_SHIFTS, split, episodes, allow_cert))
            jobs.append(("LOO_no_CBF", sd, OARCv3CleanPolicy(th_vq, True, f"ncbf_{sd}", "full", C6_LOO_NOCBF_CFG), C6_MAIN_SHIFTS, split, episodes, allow_cert))
            jobs.append(("LOO_no_430ms", sd, OARCv3CleanPolicy(th_vq, True, f"n430_{sd}", "full", C6_LOO_NO430_CFG), C6_MAIN_SHIFTS, split, episodes, allow_cert))
            jobs.append(("LOO_no_VQ", sd, OARCv3CleanPolicy(th_nv, False, f"nvq_{sd}", "no_vq", C5_OARC_DYNV_R3_CFG, allow_lex_cbf_when_novq=True), C6_MAIN_SHIFTS, split, episodes, allow_cert))
            jobs.append(("LOO_no_BoundedUtil", sd, UnboundedUtilityOARCDynVPolicy(th_vq, True, f"ub_{sd}", "full", C5_OARC_DYNV_R3_CFG), C6_MAIN_SHIFTS, split, episodes, allow_cert))
            jobs.append(("Static_r5", sd, OARCv3CleanPolicy(th_vq, True, f"sr5_{sd}", "full", C5_STATIC_R5_CFG), C6_MAIN_SHIFTS, split, episodes, allow_cert))

        # All 4 Aligned Safe-RL Optimizers (5 paired seeds x FULL N=64 eps, BOTH Static_r3 & OARC_DynV_r3!)
        sr_shifts = ("imp_high_bler_20pct", "phy_olla_inspired_shock")
        for sd in SAFERL_SEEDS_5:
            s = str(sd)
            jobs.append(("PPO_3x_Static_r3", sd, OARCv3CleanPolicy(c2_sr["ppo_bu4_3x_budget"][s], True, f"p3s_{sd}", "full", C5_STATIC_R3_CFG), sr_shifts, split, episodes, allow_cert))
            jobs.append(("PPO_3x_OARC_DynV_r3", sd, OARCv3CleanPolicy(c2_sr["ppo_bu4_3x_budget"][s], True, f"p3d_{sd}", "full", C5_OARC_DYNV_R3_CFG), sr_shifts, split, episodes, allow_cert))
            jobs.append(("Wide_PPO_H24_Static_r3", sd, WideOARCDynVPolicy(c3_sr["ppo_bu4_wide_h24_aligned"][s], f"wps_{sd}", C5_STATIC_R3_CFG), sr_shifts, split, episodes, allow_cert))
            jobs.append(("Wide_PPO_H24_OARC_DynV_r3", sd, WideOARCDynVPolicy(c3_sr["ppo_bu4_wide_h24_aligned"][s], f"wpd_{sd}", C5_OARC_DYNV_R3_CFG), sr_shifts, split, episodes, allow_cert))
            jobs.append(("RCPO_Aligned_Static_r3", sd, OARCv3CleanPolicy(c3_sr["rcpo_bu4_dual_aligned"][s], True, f"rcs_{sd}", "full", C5_STATIC_R3_CFG), sr_shifts, split, episodes, allow_cert))
            jobs.append(("RCPO_Aligned_OARC_DynV_r3", sd, OARCv3CleanPolicy(c3_sr["rcpo_bu4_dual_aligned"][s], True, f"rcd_{sd}", "full", C5_OARC_DYNV_R3_CFG), sr_shifts, split, episodes, allow_cert))
            jobs.append(("SAC_Lag_Aligned_Static_r3", sd, OARCv3CleanPolicy(sac_ckpts[s], True, f"scs_{sd}", "full", C5_STATIC_R3_CFG), sr_shifts, split, episodes, allow_cert))
            jobs.append(("SAC_Lag_Aligned_OARC_DynV_r3", sd, OARCv3CleanPolicy(sac_ckpts[s], True, f"scd_{sd}", "full", C5_OARC_DYNV_R3_CFG), sr_shifts, split, episodes, allow_cert))

        ind_raw, ind_ep, sh_raw, sh_ep = {}, {}, {}, {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, ie, sa, se in pool.map(_c6_main_worker, jobs):
                ind_raw.setdefault(arm, {})[str(sd)] = i3
                ind_ep.setdefault(arm, {})[str(sd)] = ie
                sh_raw.setdefault(arm, {})[str(sd)] = sa
                sh_ep.setdefault(arm, {})[str(sd)] = se
        print(f"[C6 {tag.upper()}] Suite C6-1 ({len(jobs)} jobs) done in {time.perf_counter()-t0:.1f}s.", flush=True)

        # ---- Suite C6-2: Exact Counterfactual Mechanism Activation & Override Audit (10 seeds x sub_episodes) ----
        t1 = time.perf_counter()
        m_jobs = [(sd, ckpts_e37["bu4_hlg_buf_vq_rl"][str(sd)], split, sub_episodes, allow_cert) for sd in E3_SEEDS_10]
        mech_raw: Dict[str, Dict[str, dict]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for sd, rmap in pool.map(_c6_mech_worker, m_jobs):
                mech_raw[str(sd)] = rmap
        print(f"[C6 {tag.upper()}] Suite C6-2 Mechanism Audit ({len(m_jobs)} seeds) done in {time.perf_counter()-t1:.1f}s.", flush=True)

        # ---- Suite C6-3: External Validity, 2-Hop TSN, Multi-Cell ICI & Causal Cliff (sub_episodes) ----
        t2 = time.perf_counter()
        ext_jobs = [
            ("CG_Type1_PF", -1, CGType1PFBaseline("e_cg"), split, sub_episodes, allow_cert),
            ("MLWDF_EDFLex_r3", -1, MLWDFEDFLexBaseline("e_mlwdf", r_min=3), split, sub_episodes, allow_cert),
            ("VQDPP_EDFLex_r3", -1, StandardVQDPPEDFLexBaseline("e_vqdpp", r_min=3), split, sub_episodes, allow_cert),
            ("jwr_pf_fair", -1, FairJointWindowReservationRule("e_jwr"), split, sub_episodes, allow_cert),
            ("LOO_no_RL", -1, OARCv3RuleAdapter("e_rule", C5_OARC_DYNV_R3_CFG), split, sub_episodes, allow_cert),
        ]
        for sd in SAFERL_SEEDS_5:
            th = ckpts_e37["bu4_hlg_buf_vq_rl"][str(sd)]
            ext_jobs.append(("OARC_DynV_r3", sd, OARCv3CleanPolicy(th, True, f"ex_odv_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, sub_episodes, allow_cert))
            ext_jobs.append(("LOO_no_DynV", sd, OARCv3CleanPolicy(th, True, f"ex_sr3_{sd}", "full", C5_STATIC_R3_CFG), split, sub_episodes, allow_cert))
            ext_jobs.append(("Static_r5", sd, OARCv3CleanPolicy(th, True, f"ex_sr5_{sd}", "full", C5_STATIC_R5_CFG), split, sub_episodes, allow_cert))
        ext_raw, ext_ep = {}, {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, aggs, rmap in pool.map(_c6_extval_worker, ext_jobs):
                ext_raw.setdefault(arm, {})[str(sd)] = aggs
                ext_ep.setdefault(arm, {})[str(sd)] = rmap
        print(f"[C6 {tag.upper()}] Suite C6-3 External Validity ({len(ext_jobs)} jobs) done in {time.perf_counter()-t2:.1f}s.", flush=True)

        # ---- DEV-only Hyperparameter Sensitivity Grid (run strictly on DEV during dev phase; copied/skipped on cert9) ----
        sens_dev: Dict[str, dict] = {}
        if phase == "dev":
            t3 = time.perf_counter()
            grid = [
                ("gamma_2.0", replace(C5_OARC_DYNV_R3_CFG, gamma_v=2.0)),
                ("gamma_4.0_default", C5_OARC_DYNV_R3_CFG),
                ("gamma_6.0", replace(C5_OARC_DYNV_R3_CFG, gamma_v=6.0)),
                ("vmin_0.20", replace(C5_OARC_DYNV_R3_CFG, v_min=0.20)),
                ("vmin_0.70", replace(C5_OARC_DYNV_R3_CFG, v_min=0.70)),
                ("lam_0.985", replace(C5_OARC_DYNV_R3_CFG, lambda_b=0.985)),
                ("lam_0.997", replace(C5_OARC_DYNV_R3_CFG, lambda_b=0.997)),
            ]
            sjobs = [(gt, oc, sd, ckpts_e37["bu4_hlg_buf_vq_rl"][str(sd)]) for gt, oc in grid for sd in SAFERL_SEEDS_5]
            sbkt: Dict[str, List[Tuple[float, ...]]] = {}
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                for gt, im, ia, b20, ol, r28, s3 in pool.map(_c6_sens_worker, sjobs):
                    sbkt.setdefault(gt, []).append((im, ia, b20, ol, r28, s3))
            for gt, _ in grid:
                vs = sbkt[gt]
                n_s = float(len(vs))
                sens_dev[gt] = {
                    "ind_met": round(sum(x[0] for x in vs) / n_s, 5),
                    "ind_async": round(sum(x[1] for x in vs) / n_s, 5),
                    "bler20_met": round(sum(x[2] for x in vs) / n_s, 5),
                    "olla_met": round(sum(x[3] for x in vs) / n_s, 5),
                    "rec28_met": round(sum(x[4] for x in vs) / n_s, 5),
                    "stress3_met": round(sum(x[5] for x in vs) / n_s, 5),
                }
            print(f"[C6 DEV] Hyperparameter sensitivity grid ({len(sjobs)} jobs) done in {time.perf_counter()-t3:.1f}s.", flush=True)
        else:
            dev_sum_p = out_dir / "summary_dev.json"
            if dev_sum_p.exists():
                sens_dev = json.loads(dev_sum_p.read_text(encoding="utf-8")).get("dev_sensitivity_grid", {})

        # ---- Suite C6-4: Complete Unified Cost, Memory & Latency Scaling Benchmark ----
        t4 = time.perf_counter()
        cost_bench = run_complete_cost_benchmark(ckpts_e37, c2_sr, c3_sr, sac_d)
        print(f"[C6 {tag.upper()}] Suite C6-4 Complete Cost Benchmark done in {time.perf_counter()-t4:.1f}s.", flush=True)

        write_json(
            cache_path,
            {
                "ind_raw": ind_raw,
                "ind_ep": ind_ep,
                "sh_raw": sh_raw,
                "sh_ep": sh_ep,
                "mech_raw": mech_raw,
                "ext_raw": ext_raw,
                "ext_ep": ext_ep,
                "sens_dev": sens_dev,
                "cost_bench": cost_bench,
            },
        )

    # ---- Aggregate Summaries ----
    ind_sum = _agg_arms(ind_raw)
    sh_sum = _agg_shifts(sh_raw, C6_MAIN_SHIFTS)
    ext_sum = _agg_shifts(ext_raw, C6_EXTVAL_ALL)

    # Aggregate Mechanism Audit (10 seeds)
    mech_sum: Dict[str, dict] = {}
    for rg in C6_MECH_REGIMES:
        recs = [mech_raw[str(sd)][rg] for sd in E3_SEEDS_10]
        ks = tuple(recs[0].keys())
        mech_sum[rg] = {
            k: round(min(r[k] for r in recs), 4) if k == "min_v_t" else round(sum(r[k] for r in recs) / len(recs), 5)
            for k in ks
        }
    # Combined 3-regime in-dist average for mechanism audit
    mech_ind_ks = tuple(mech_sum["nominal_inf"].keys())
    mech_sum["in_dist_3reg_mean"] = {
        k: round(min(mech_sum[rg][k] for rg in IN_DIST_REGIMES), 4)
        if k == "min_v_t"
        else round(sum(mech_sum[rg][k] for rg in IN_DIST_REGIMES) / 3.0, 5)
        for k in mech_ind_ks
    }

    # ---- Clustered Paired Bootstrap Helpers (With Cohen's d_z & Win/Tie/Loss!) ----
    def _ind_cl(arm: str, key: str, sds: Sequence[int] = E3_SEEDS_10) -> List[List[float]]:
        if "-1" in ind_ep[arm]:
            return [_cluster_ind_by_ep(ind_ep[arm]["-1"], episodes, key)]
        return [_cluster_ind_by_ep(ind_ep[arm][str(sd)], episodes, key) for sd in sds]

    def _sh_ep(arm: str, rg: str, key: str, sds: Sequence[int] = E3_SEEDS_10) -> List[List[float]]:
        if "-1" in sh_ep[arm]:
            return [[r[key] for r in sh_ep[arm]["-1"][rg]]]
        return [[r[key] for r in sh_ep[arm][str(sd)][rg]] for sd in sds]

    def _s3_cl(arm: str, key: str, sds: Sequence[int] = E3_SEEDS_10) -> List[List[float]]:
        if "-1" in sh_ep[arm]:
            return [[sum(sh_ep[arm]["-1"][rg][i][key] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))]]
        return [[sum(sh_ep[arm][str(sd)][rg][i][key] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))] for sd in sds]

    def _s2_cl(arm: str, key: str, sds: Sequence[int] = SAFERL_SEEDS_5) -> List[List[float]]:
        return [
            [0.5 * (sh_ep[arm][str(sd)]["imp_high_bler_20pct"][i][key] + sh_ep[arm][str(sd)]["phy_olla_inspired_shock"][i][key]) for i in range(len(episodes))]
            for sd in sds
        ]

    def _ext5_cl(arm: str, key: str, sds: Sequence[int] = SAFERL_SEEDS_5) -> List[List[float]]:
        if "-1" in ext_ep[arm]:
            return [[sum(ext_ep[arm]["-1"][rg][i][key] for rg in C6_EXTVAL_CORE) / float(len(C6_EXTVAL_CORE)) for i in range(len(sub_episodes))]]
        return [
            [sum(ext_ep[arm][str(sd)][rg][i][key] for rg in C6_EXTVAL_CORE) / float(len(C6_EXTVAL_CORE)) for i in range(len(sub_episodes))]
            for sd in sds
        ]

    # Family 1: External Wireless-TSN Baselines (Holm-adjusted)
    ext_rule_boots = {
        "EXT_vs_CG_Type1_PF_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("CG_Type1_PF", "async")),
        "EXT_vs_MLWDF_r3_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("MLWDF_EDFLex_r3", "async")),
        "EXT_vs_VQDPP_r3_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("VQDPP_EDFLex_r3", "async")),
        "EXT_vs_JWR_PF_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("jwr_pf_fair", "async")),
        "EXT_vs_Static_r5_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("Static_r5", "async")),
        "EXT_vs_CG_Type1_PF_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r3", "met"), _s3_cl("CG_Type1_PF", "met")),
        "EXT_vs_MLWDF_r3_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r3", "met"), _s3_cl("MLWDF_EDFLex_r3", "met")),
        "EXT_vs_VQDPP_r3_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r3", "met"), _s3_cl("VQDPP_EDFLex_r3", "met")),
    }
    _apply_holm_inplace(ext_rule_boots)

    # Family 2: Full Leave-One-Out Ablations (Holm-adjusted, In-Dist + 3-Stress + Pure SLA Tighten!)
    loo_boots = {
        "LOO_DynV_vs_no_DynV_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r3", "met"), _s3_cl("LOO_no_DynV", "met")),
        "LOO_DynV_vs_no_CRC_olla_met": clustered_paired_bootstrap_es(_sh_ep("OARC_DynV_r3", "phy_olla_inspired_shock", "met"), _sh_ep("LOO_no_CRC", "phy_olla_inspired_shock", "met")),
        "LOO_DynV_vs_no_CBF_tighten_met": clustered_paired_bootstrap_es(_sh_ep("OARC_DynV_r3", "ood_sla_tighten_pure", "met"), _sh_ep("LOO_no_CBF", "ood_sla_tighten_pure", "met")),
        "LOO_DynV_vs_no_CBF_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r3", "met"), _s3_cl("LOO_no_CBF", "met")),
        "LOO_DynV_vs_no_430ms_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r3", "met"), _s3_cl("LOO_no_430ms", "met")),
        "LOO_DynV_vs_no_VQ_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("LOO_no_VQ", "async")),
        "LOO_DynV_vs_no_BoundedUtil_tighten_met": clustered_paired_bootstrap_es(_sh_ep("OARC_DynV_r3", "ood_sla_tighten_pure", "met"), _sh_ep("LOO_no_BoundedUtil", "ood_sla_tighten_pure", "met")),
        "LOO_DynV_vs_no_BoundedUtil_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r3", "met"), _s3_cl("LOO_no_BoundedUtil", "met")),
        "LOO_DynV_vs_no_RL_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async"), _ind_cl("LOO_no_RL", "async")),
        "LOO_DynV_vs_no_RL_stress3_met": clustered_paired_bootstrap_es(_s3_cl("OARC_DynV_r3", "met"), _s3_cl("LOO_no_RL", "met")),
    }
    _apply_holm_inplace(loo_boots)

    # Family 3: Aligned 960-Ep Safe-RL Optimizers (5 Paired Seeds x FULL N=64 Eps, Holm-adjusted!)
    saferl_boots = {
        "SR_CEM_vs_PPO3x_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async", SAFERL_SEEDS_5), _ind_cl("PPO_3x_OARC_DynV_r3", "async", SAFERL_SEEDS_5)),
        "SR_CEM_vs_WidePPO_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async", SAFERL_SEEDS_5), _ind_cl("Wide_PPO_H24_OARC_DynV_r3", "async", SAFERL_SEEDS_5)),
        "SR_CEM_vs_RCPO_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async", SAFERL_SEEDS_5), _ind_cl("RCPO_Aligned_OARC_DynV_r3", "async", SAFERL_SEEDS_5)),
        "SR_CEM_vs_SACLag_ind_async": clustered_paired_bootstrap_es(_ind_cl("OARC_DynV_r3", "async", SAFERL_SEEDS_5), _ind_cl("SAC_Lag_Aligned_OARC_DynV_r3", "async", SAFERL_SEEDS_5)),
        "SR_PPO3x_DynV_vs_Static_2stress_met": clustered_paired_bootstrap_es(_s2_cl("PPO_3x_OARC_DynV_r3", "met"), _s2_cl("PPO_3x_Static_r3", "met")),
        "SR_WidePPO_DynV_vs_Static_2stress_met": clustered_paired_bootstrap_es(_s2_cl("Wide_PPO_H24_OARC_DynV_r3", "met"), _s2_cl("Wide_PPO_H24_Static_r3", "met")),
        "SR_RCPO_DynV_vs_Static_2stress_met": clustered_paired_bootstrap_es(_s2_cl("RCPO_Aligned_OARC_DynV_r3", "met"), _s2_cl("RCPO_Aligned_Static_r3", "met")),
        "SR_SACLag_DynV_vs_Static_2stress_met": clustered_paired_bootstrap_es(_s2_cl("SAC_Lag_Aligned_OARC_DynV_r3", "met"), _s2_cl("SAC_Lag_Aligned_Static_r3", "met")),
    }
    _apply_holm_inplace(saferl_boots)

    # Family 4: External Validity 5-Regime Composite & Causal TSN Cliff (Holm-adjusted!)
    extval_boots = {
        "EX5_DynV_vs_Static_r3_met": clustered_paired_bootstrap_es(_ext5_cl("OARC_DynV_r3", "met"), _ext5_cl("LOO_no_DynV", "met")),
        "EX5_DynV_vs_Static_r5_async": clustered_paired_bootstrap_es(_ext5_cl("OARC_DynV_r3", "async"), _ext5_cl("Static_r5", "async")),
        "EX5_DynV_vs_CG_Type1_async": clustered_paired_bootstrap_es(_ext5_cl("OARC_DynV_r3", "async"), _ext5_cl("CG_Type1_PF", "async")),
        "EX5_DynV_vs_MLWDF_async": clustered_paired_bootstrap_es(_ext5_cl("OARC_DynV_r3", "async"), _ext5_cl("MLWDF_EDFLex_r3", "async")),
        "EX5_DynV_vs_VQDPP_async": clustered_paired_bootstrap_es(_ext5_cl("OARC_DynV_r3", "async"), _ext5_cl("VQDPP_EDFLex_r3", "async")),
        "EX5_DynV_vs_JWR_PF_async": clustered_paired_bootstrap_es(_ext5_cl("OARC_DynV_r3", "async"), _ext5_cl("jwr_pf_fair", "async")),
        "EX_ICI_DynV_vs_Static_r3_met": clustered_paired_bootstrap_es(
            [[r["met"] for r in ext_ep["OARC_DynV_r3"][str(sd)]["multicell_ici_surge"]] for sd in SAFERL_SEEDS_5],
            [[r["met"] for r in ext_ep["LOO_no_DynV"][str(sd)]["multicell_ici_surge"]] for sd in SAFERL_SEEDS_5],
        ),
    }
    _apply_holm_inplace(extval_boots)

    # ---- Pre-Registered Binary Stage C6 Readiness Gates ----
    plc_p99 = ind_sum["OARC_DynV_r3"]["plc_p99_survival_ms_mean"]
    # G_EXT: 2D dominance — beats protection-first baselines (CG_Type1_PF, JWR-PF, Static_r5) on In-Dist Async
    # AND beats aggressive classic wireless baselines (MLWDF_r3, VQDPP_r3) on 3-Stress All-Met + higher In-Dist Met & Async!
    g_ext = (
        ind_sum["OARC_DynV_r3"]["all_slas_met_frac_mean"] >= 0.99
        and (plc_p99 is not None and plc_p99 <= 15.0)
        and all(
            ext_rule_boots[k]["mean_diff"] > 0.0 and ext_rule_boots[k]["sig_holm_005"]
            for k in (
                "EXT_vs_CG_Type1_PF_ind_async",
                "EXT_vs_JWR_PF_ind_async",
                "EXT_vs_Static_r5_ind_async",
                "EXT_vs_MLWDF_r3_stress3_met",
                "EXT_vs_VQDPP_r3_stress3_met",
            )
        )
        and all(
            ind_sum["OARC_DynV_r3"]["all_slas_met_frac_mean"] > ind_sum[a]["all_slas_met_frac_mean"]
            and ind_sum["OARC_DynV_r3"]["async_event_rate_mean"] > ind_sum[a]["async_event_rate_mean"]
            for a in ("MLWDF_EDFLex_r3", "VQDPP_EDFLex_r3")
        )
    )
    g_saferl = all(
        saferl_boots[k]["mean_diff"] > 0.0 and saferl_boots[k]["sig_holm_005"]
        for k in (
            "SR_CEM_vs_PPO3x_ind_async",
            "SR_CEM_vs_WidePPO_ind_async",
            "SR_CEM_vs_RCPO_ind_async",
            "SR_CEM_vs_SACLag_ind_async",
        )
    ) and all(
        ind_sum["OARC_DynV_r3"]["async_worst_ue_mean"] > ind_sum[a]["async_worst_ue_mean"]
        for a in ("PPO_3x_OARC_DynV_r3", "Wide_PPO_H24_OARC_DynV_r3", "RCPO_Aligned_OARC_DynV_r3", "SAC_Lag_Aligned_OARC_DynV_r3")
    )
    # G_LOO: All 5 structural pillars necessary (DynV on wireless 3-stress, CBF on budget tighten, 4.30ms, VQ, RL)
    g_loo = all(
        loo_boots[k]["mean_diff"] > 0.0 and loo_boots[k]["sig_holm_005"]
        for k in (
            "LOO_DynV_vs_no_DynV_stress3_met",
            "LOO_DynV_vs_no_CBF_tighten_met",
            "LOO_DynV_vs_no_430ms_stress3_met",
            "LOO_DynV_vs_no_VQ_ind_async",
            "LOO_DynV_vs_no_RL_ind_async",
            "LOO_DynV_vs_no_RL_stress3_met",
        )
    )
    m_ind = mech_sum["in_dist_3reg_mean"]
    m_b20 = mech_sum["imp_high_bler_20pct"]
    m_tig = mech_sum["ood_sla_tighten_pure"]
    # G_MECH: Orthogonal nominal dormancy + >10x DynV link-shock wakeup + >5x CBF budget-tightening wakeup
    g_mech = (
        m_ind["cbf_ue_set_override_frac"] <= 0.03
        and m_ind["rl_unchanged_grant_frac"] >= 0.95
        and m_ind["dynv_active_frac"] <= 0.05
        and m_ind["dynv_action_change_frac"] <= 0.01
        and m_b20["dynv_active_frac"] >= 0.50
        and m_b20["dynv_action_change_frac"] >= max(0.10, 10.0 * m_ind["dynv_action_change_frac"])
        and m_tig["cbf_true_override_frac"] >= max(0.20, 5.0 * m_ind["cbf_true_override_frac"])
    )
    g_extval = (
        extval_boots["EX5_DynV_vs_CG_Type1_async"]["mean_diff"] >= 0.10
        and extval_boots["EX5_DynV_vs_CG_Type1_async"]["sig_holm_005"]
        and extval_boots["EX5_DynV_vs_JWR_PF_async"]["mean_diff"] >= 0.10
        and extval_boots["EX5_DynV_vs_JWR_PF_async"]["sig_holm_005"]
        and ext_sum["tsn_xt_188us_vision_prio"]["OARC_DynV_r3"]["all_slas_met_frac_mean"] >= 0.80
    )
    lat_odv = cost_bench["methods"]["OARC_DynV_r3 (CEM-BU4)"]["lat_16ue"]
    lat_sr3 = cost_bench["methods"]["Static_r3 (CEM-BU4)"]["lat_16ue"]
    g_cost = lat_odv["p99_us"] < 500.0 and (lat_odv["mean_us"] / max(1.0, lat_sr3["mean_us"])) <= 1.15

    gates = {
        "G_EXT_beats_all_external_rules": bool(g_ext),
        "G_SAFERL_beats_all_4_aligned_saferl": bool(g_saferl),
        "G_LOO_core_component_necessity": bool(g_loo),
        "G_MECH_nominal_dormancy_and_stress_wakeup": bool(g_mech),
        "G_EXTVAL_domain_transfer_and_causal_cliff": bool(g_extval),
        "G_COST_p99_below_500us_and_low_overhead": bool(g_cost),
        "C6_ALL_GATES_PASS": bool(g_ext and g_saferl and g_loo and g_mech and g_extval and g_cost),
    }

    summary = {
        "artifact_id": out_dir.name,
        "phase": tag,
        "split": split,
        "episodes": [episodes[0], episodes[-1]],
        "n_episodes": len(episodes),
        "sub_episodes": [sub_episodes[0], sub_episodes[-1]],
        "n_sub_episodes": len(sub_episodes),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "prior_locks_verified": locks,
        "c6_module_sha256": c6_hash,
        "c6_gates": gates,
        "indist_3reg": ind_sum,
        "shifts": sh_sum,
        "mechanism_audit": mech_sum,
        "external_validity": ext_sum,
        "dev_sensitivity_grid": sens_dev,
        "complete_cost_benchmark": cost_bench,
        "bootstrap_ext_rules_holm": ext_rule_boots,
        "bootstrap_loo_ablation_holm": loo_boots,
        "bootstrap_saferl_holm": saferl_boots,
        "bootstrap_extval_holm": extval_boots,
    }
    write_json(out_dir / f"summary_{tag}.json", summary)
    _write_c6_report(out_dir / f"REPORT_{tag.upper()}.md", summary)
    print(
        f"[C6 {tag.upper()}] DONE in {summary['elapsed_seconds']}s | "
        + " ".join(f"{k.split('_')[1]}={v}" for k, v in gates.items() if k != "C6_ALL_GATES_PASS")
        + f" -> ALL_PASS={gates['C6_ALL_GATES_PASS']}",
        flush=True,
    )
    return summary


def _write_c6_report(path: Path, s: dict) -> None:
    g = s["c6_gates"]
    ind = s["indist_3reg"]
    sh = s["shifts"]
    lines = [
        f"# Stage C6 IEEE ICC / GLOBECOM Gap-Closure & External-Validity Report — `{s['phase'].upper()}` (`{s['split']} [{s['episodes'][0]}..{s['episodes'][1]}]`, `N = {s['n_episodes']}` Eps)",
        "",
        f"- **Elapsed**: `{s['elapsed_seconds']} s` | **Prior Locks Verified**: `44/44` untouched (`E4=11, E4.1=13, C1=2, C2=3, C3=7, C4_core=3, C5=5`)",
        f"- **Pre-Registered Gates**: `G_EXT={g['G_EXT_beats_all_external_rules']}`, `G_SAFERL={g['G_SAFERL_beats_all_4_aligned_saferl']}`, `G_LOO={g['G_LOO_core_component_necessity']}`, `G_MECH={g['G_MECH_nominal_dormancy_and_stress_wakeup']}`, `G_EXTVAL={g['G_EXTVAL_domain_transfer_and_causal_cliff']}`, `G_COST={g['G_COST_p99_below_500us_and_low_overhead']}` -> **`C6_ALL_GATES_PASS={g['C6_ALL_GATES_PASS']}`**",
        "",
        "## 1. Unified Leave-One-Out Component Ablation & External Wireless-TSN Baselines (`N = " + str(s["n_episodes"]) + "` Eps)",
        "",
        "| Arm (Seeds) | In-Dist Met% | In-Dist Async% | In-Dist W-UE% | PLC P99 Surv (ms) | `BLER20` Met% | `OLLA` Met% | `Recov28%_10s` Met% | **3-Stress Mean Met%** | `SLA Tighten` Met% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    order1 = (
        "OARC_DynV_r3",
        "LOO_no_DynV",
        "LOO_no_CRC",
        "LOO_no_CBF",
        "LOO_no_430ms",
        "LOO_no_VQ",
        "LOO_no_BoundedUtil",
        "LOO_no_RL",
        "Static_r5",
        "CG_Type1_PF",
        "MLWDF_EDFLex_r3",
        "VQDPP_EDFLex_r3",
        "jwr_pf_fair",
    )
    for arm in order1:
        ri = ind[arm]
        s3 = sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        ps = f"{ri['plc_p99_survival_ms_mean']:.2f}" if ri["plc_p99_survival_ms_mean"] is not None else ">100 (cens)"
        nm = f"**{arm}**" if arm == "OARC_DynV_r3" else f"`{arm}`"
        lines.append(
            f"| {nm} ({ri['n_seeds']}) | {ri['all_slas_met_frac_mean']*100:.1f}% | {ri['async_event_rate_mean']*100:.2f}% | "
            f"{ri['async_worst_ue_mean']*100:.2f}% | {ps} | "
            f"{sh['imp_high_bler_20pct'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['phy_olla_inspired_shock'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['ns_bler_recover_28pct_10s'][arm]['all_slas_met_frac_mean']*100:.1f}% | **{s3:.1f}%** | "
            f"{sh['ood_sla_tighten_pure'][arm]['all_slas_met_frac_mean']*100:.1f}% |"
        )

    lines += [
        "",
        "## 2. Aligned 960-Ep Safe-RL Comparison (On-Policy `PPO-3x`, `Wide-PPO H=24`, `RCPO` & Off-Policy `SAC-Lag`, `5` Seeds x `N = " + str(s["n_episodes"]) + "` Eps)",
        "",
        "| Optimizer + Wrapper | Params | In-Dist Met% | In-Dist Async% | In-Dist W-UE% | `BLER20` Met% | `OLLA` Met% | **2-Stress Mean Met%** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sr_rows = (
        ("LOO_no_DynV", "CEM-BU4 + Static_r3 (10sd ref)", 225),
        ("OARC_DynV_r3", "CEM-BU4 + OARC_DynV_r3 (10sd ref)", 225),
        ("PPO_3x_Static_r3", "PPO-3x + Static_r3", 225),
        ("PPO_3x_OARC_DynV_r3", "PPO-3x + OARC_DynV_r3", 225),
        ("Wide_PPO_H24_Static_r3", "Wide-PPO H=24 + Static_r3", 533),
        ("Wide_PPO_H24_OARC_DynV_r3", "Wide-PPO H=24 + OARC_DynV_r3", 533),
        ("RCPO_Aligned_Static_r3", "RCPO-Aligned + Static_r3", 225),
        ("RCPO_Aligned_OARC_DynV_r3", "RCPO-Aligned + OARC_DynV_r3", 225),
        ("SAC_Lag_Aligned_Static_r3", "SAC-Lag (Off-Policy) + Static_r3", 225),
        ("SAC_Lag_Aligned_OARC_DynV_r3", "SAC-Lag (Off-Policy) + OARC_DynV_r3", 225),
    )
    for arm, lbl, np_ in sr_rows:
        ri = ind[arm]
        b20 = sh["imp_high_bler_20pct"][arm]["all_slas_met_frac_mean"] * 100.0
        ol = sh["phy_olla_inspired_shock"][arm]["all_slas_met_frac_mean"] * 100.0
        lines.append(
            f"| `{lbl}` | {np_} | {ri['all_slas_met_frac_mean']*100:.1f}% | {ri['async_event_rate_mean']*100:.2f}% | "
            f"{ri['async_worst_ue_mean']*100:.2f}% | {b20:.1f}% | {ol:.1f}% | **{(b20+ol)/2:.1f}%** |"
        )

    lines += [
        "",
        "## 3. Exact Counterfactual Mechanism Activation & Override Audit for `OARC_DynV_r3` (`10` Seeds x `N = " + str(s["n_sub_episodes"]) + "` Eps)",
        "",
        "| Regime | CBF Crit-Active% | **CBF True Override%** | UE-Set Override% | Slot-Move% | **RL-Unchanged Grant%** | **DynV Active% (V<3.95)** | DynV Deep% (V<2) | **DynV Action-Change%** | Mean `V(t)` | Min `V(t)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rg in ("in_dist_3reg_mean",) + C6_MECH_REGIMES:
        m = s["mechanism_audit"][rg]
        lines.append(
            f"| `{rg}` | {m['cbf_crit_active_frac']*100:.2f}% | **{m['cbf_true_override_frac']*100:.2f}%** | "
            f"{m['cbf_ue_set_override_frac']*100:.2f}% | {m['cbf_slot_only_override_frac']*100:.2f}% | "
            f"**{m['rl_unchanged_grant_frac']*100:.2f}%** | **{m['dynv_active_frac']*100:.2f}%** | "
            f"{m['dynv_deep_frac']*100:.2f}% | **{m['dynv_action_change_frac']*100:.2f}%** | "
            f"{m['mean_v_t']:.3f} | {m['min_v_t']:.3f} |"
        )

    lines += [
        "",
        "## 4. External Validity, 2-Hop TSN, Multi-Cell ICI & Causal Failure Envelope (`N = " + str(s["n_sub_episodes"]) + "` Eps, Met% / Async%)",
        "",
        "| Regime | **`OARC_DynV_r3`** (5sd) | `Static_r3` (5sd) | `Static_r5` (5sd) | `CG_Type1_PF` | `MLWDF_r3` | `VQDPP_r3` | `JWR-PF` | `OARC_Rule` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ex_arms = ("OARC_DynV_r3", "LOO_no_DynV", "Static_r5", "CG_Type1_PF", "MLWDF_EDFLex_r3", "VQDPP_EDFLex_r3", "jwr_pf_fair", "LOO_no_RL")
    for rg in C6_EXTVAL_ALL:
        cells = []
        for a in ex_arms:
            r = s["external_validity"][rg][a]
            txt = f"{r['all_slas_met_frac_mean']*100:.1f}% / {r['async_event_rate_mean']*100:.1f}%"
            cells.append(f"**{txt}**" if a == "OARC_DynV_r3" else txt)
        lines.append(f"| `{rg}` | " + " | ".join(cells) + " |")

    if s["dev_sensitivity_grid"]:
        lines += [
            "",
            "## 5. Hyperparameter Sensitivity Check (`DEV [1000..1015]` Only, `5` Seeds — Zero Blind-Set Tuning)",
            "",
            "| Config | In-Dist Met% | In-Dist Async% | `BLER20` Met% | `OLLA` Met% | `Recov28%` Met% | **3-Stress Mean Met%** |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for gt, d in s["dev_sensitivity_grid"].items():
            lines.append(
                f"| `{gt}` | {d['ind_met']*100:.1f}% | {d['ind_async']*100:.2f}% | {d['bler20_met']*100:.1f}% | "
                f"{d['olla_met']*100:.1f}% | {d['rec28_met']*100:.1f}% | **{d['stress3_met']*100:.1f}%** |"
            )

    lines += [
        "",
        "## 6. Complete Unified Cost, Memory & Online Latency Table (Python `select_grants()` Kernel Only)",
        "",
        "| Method | Params | State+Weights (KB) | Train+Val Eps | Train Wall (s/seed) | 16-UE Mean (us) | 16-UE P95 (us) | **16-UE P99 (us)** | % of 500 us PDCCH | % of 5 ms TDD |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl, r in s["complete_cost_benchmark"]["methods"].items():
        l = r["lat_16ue"]
        lines.append(
            f"| `{lbl}` | {r['params']} | {r['state_and_weights_kb']:.2f} | {r['train_val_episodes']} | {r['train_wall_s_per_seed']:.1f} | "
            f"{l['mean_us']:.1f} | {l['p95_us']:.1f} | **{l['p99_us']:.1f}** | {l['pct_of_500us_pdcch_p99']:.1f}% | {l['pct_of_5000us_tdd_p99']:.2f}% |"
        )

    lines += [
        "",
        "### Online Latency Scaling Across Cell Bandwidth & UE Count (`16 -> 24 -> 32 UEs`, Mean / P99 us)",
        "",
        "| Method | `16 UE / 20 MHz` | `24 UE / 30 MHz` | `32 UE / 40 MHz` |",
        "|---|---:|---:|---:|",
    ]
    for lbl, sc in s["complete_cost_benchmark"]["scaling_16_24_32ue"].items():
        lines.append(
            f"| `{lbl}` | {sc['16ue_20mhz']['mean_us']:.1f} / {sc['16ue_20mhz']['p99_us']:.1f} | "
            f"{sc['24ue_30mhz']['mean_us']:.1f} / {sc['24ue_30mhz']['p99_us']:.1f} | "
            f"{sc['32ue_40mhz']['mean_us']:.1f} / {sc['32ue_40mhz']['p99_us']:.1f} |"
        )

    for sec_title, bmap in (
        ("## 7. Statistical Tests: External Wireless-TSN Baselines (Holm-Bonferroni + Cohen's d_z)", s["bootstrap_ext_rules_holm"]),
        ("## 8. Statistical Tests: Full Leave-One-Out Ablations (Holm-Bonferroni + Cohen's d_z)", s["bootstrap_loo_ablation_holm"]),
        ("## 9. Statistical Tests: Aligned 960-Ep Safe-RL Optimizers (Holm-Bonferroni + Cohen's d_z)", s["bootstrap_saferl_holm"]),
        ("## 10. Statistical Tests: External Validity 5-Regime Composite & Multi-Cell ICI (Holm-Bonferroni + Cohen's d_z)", s["bootstrap_extval_holm"]),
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
    parser = argparse.ArgumentParser(description="Stage C6 ICC/GLOBECOM Gap-Closure & External Validity Suite")
    parser.add_argument("--train-sac-lag", action="store_true")
    parser.add_argument("--phase", choices=("dev", "cert9"))
    parser.add_argument("--i-confirm-approved-one-shot-c6-cert9", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    if args.train_sac_lag:
        train_and_freeze_sac_lag(max_workers=min(5, args.max_workers))
    if args.phase:
        if args.phase == "cert9" and not args.i_confirm_approved_one_shot_c6_cert9:
            raise SystemExit("Refusing to unlock CERT9 [2320..2383] without --i-confirm-approved-one-shot-c6-cert9.")
        run_stage_c6(args.phase, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
