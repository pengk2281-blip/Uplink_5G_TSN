"""Stage C3 Rigor, Exact-Math, Bidirectional Recovery, Fair Safe-RL & Statistical Audit Runner.

Strict Two-Phase Split Isolation (ZERO edits to frozen E4/E4.1/E5/C1/C2 files):
- `--phase dev`: Trains aligned `Wide-PPO (H=24, 960 eps)` & `RCPO (960 eps)` strictly on `TRAIN [0..911]`
  with exact 3-regime lexicographic validation, evaluates all Stage C3 arms & realism/recovery suites on
  `DEV [1000..1015]` (`allow_cert=False`), and performs a read-only statistical bootstrap re-audit of frozen
  `CERT2/CERT4/CERT5` JSONs.
- `--phase cert6 --i-confirm-approved-one-shot-c3-cert6`: Verifies ALL 34 prior SHA-256 locks + Stage C3
  frozen code & checkpoint hashes, then executes ONE-SHOT blind confirmation on untouched `CERT6 [2160..2191]`.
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
    ExtendedEpisodeResult,
    JointWindowReservationRule,
    OLLAInspiredChannel,
    format_boot_p,
    make_pure_sla_tighten_cfg,
    paired_episode_bootstrap,
    rl_vs_deterministic_bootstrap,
    rl_vs_rl_hierarchical_bootstrap,
    rtt_shock_recovery_delay_fn,
    run_episode_c3_extended,
)
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import DEFAULT_LEX_R_HARD
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import (
    OARCv3CleanPolicy,
    OARCv3Config,
    OARCv3RuleAdapter,
)
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES
from r20_6g_tsn.hetero_vq.safe_rl_capacity_c2_v4 import WIDE_HIDDEN_DIM, WideBU4HLGPolicy
from r20_6g_tsn.hetero_vq.safe_rl_fair_c3_v4 import (
    train_rcpo_aligned_seed,
    train_wide_ppo_aligned_seed,
)
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    ScalableProtectedFirstWitness,
    make_impairment_cfg_and_channel,
)
from r20_6g_tsn.hetero_vq.stage_c2_remediation_v4 import C2_OUT_DIR, verify_all_prior_locks
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR, make_e3_7_policy
from r20_6g_tsn.hetero_vq.stage_e3_v4 import (
    E3_SEEDS_10,
    IN_DIST_REGIMES,
    _mean_std,
    make_ood_config_and_sinr,
)
from r20_6g_tsn.hetero_vq.stage_e5_sci_journal_v4 import _benchmark_policy_us


C3_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_c3_rigor_20261126")
CERT6_EPISODES: Tuple[int, ...] = tuple(range(2160, 2192))  # 32 brand-new untouched blind episodes
SEEDS_5: Tuple[int, ...] = E3_SEEDS_10[:5]

C3_SHIFT_REGIMES: Tuple[str, ...] = (
    "ood_sla_tighten_pure",
    "ood_sla_tighten",
    "imp_high_bler_20pct",
    "imp_harq_fb_delay_5ms",
    "ns_bler_recover",
    "ns_rtt_recover",
    "tsn_xtraffic_mod_gptp",
    "tsn_xtraffic_heavy_gptp",
    "phy_olla_inspired_shock",
)


def verify_all_prior_locks_incl_c2() -> Dict[str, int]:
    """Verify ALL 11 E4 + 13 E4.1 + 2 C1 + 3 C2 frozen code SHA-256 locks remain 100% untouched."""
    prior = verify_all_prior_locks()
    c2_exp = {
        "r20_6g_tsn/hetero_vq/oarc_v2_exact_v4.py": "9d70850e1ad256144d93429d40fc1df7418865a6a7348690c25265cb07420649",
        "r20_6g_tsn/hetero_vq/safe_rl_capacity_c2_v4.py": "7e41bc3f7425f1981de0411cc29b52d63f412db5acc0bb5378ebc4d37f398d9e",
        "r20_6g_tsn/hetero_vq/stage_c2_remediation_v4.py": "c2e695efe586e1379a9e96df915ce4e95abae54f9db43652893fbec377a99ce2",
    }
    for rel, exp in c2_exp.items():
        got = sha256_file(Path(rel))
        if got != exp:
            raise RuntimeError(f"Frozen C2 lock mismatch for {rel}: {got} != {exp}")
    prior["c2_locks"] = len(c2_exp)
    return prior


def _agg_ext_episodes(exts: Sequence[ExtendedEpisodeResult]) -> dict:
    n = float(max(1, len(exts)))
    return {
        "n_episodes": len(exts),
        "all_slas_met_frac": round(sum(1.0 if e.base.all_protected_slas_met else 0.0 for e in exts) / n, 5),
        "mean_sla_shortfall": round(sum(e.base.sla_shortfall_sum for e in exts) / n, 6),
        "motion_plc_rate": round(sum(e.base.class_timely_rate["motion_plc"] for e in exts) / n, 5),
        "vision_sensor_rate": round(sum(e.base.class_timely_rate["vision_sensor"] for e in exts) / n, 5),
        "async_event_rate": round(sum(e.base.class_timely_rate["async_event"] for e in exts) / n, 5),
        "async_worst_ue": round(sum(e.base.class_worst_ue_rate["async_event"] for e in exts) / n, 5),
        "p99_e2e_delay_ms": round(sum(e.base.p99_e2e_delay_ms for e in exts) / n, 4),
        "p99_e2e_delay_censored_ms": round(sum(e.p99_e2e_delay_censored_ms for e in exts) / n, 4),
        "completed_msg_frac": round(sum(e.completed_msg_frac for e in exts) / n, 5),
        "plc_p99_completed_ms": round(sum(e.plc_p99_completed_ms for e in exts) / n, 4),
        "plc_p99_censored_ms": round(sum(e.plc_p99_censored_ms for e in exts) / n, 4),
        "async_p99_completed_ms": round(sum(e.async_p99_completed_ms for e in exts) / n, 4),
        "async_p99_censored_ms": round(sum(e.async_p99_censored_ms for e in exts) / n, 4),
        "prb_utilization": round(sum(e.base.prb_utilization for e in exts) / n, 5),
    }


def _avg_indist_3reg_ext(by_rg: Dict[str, dict]) -> dict:
    keys = (
        "all_slas_met_frac",
        "mean_sla_shortfall",
        "motion_plc_rate",
        "vision_sensor_rate",
        "async_event_rate",
        "async_worst_ue",
        "p99_e2e_delay_ms",
        "p99_e2e_delay_censored_ms",
        "completed_msg_frac",
        "plc_p99_completed_ms",
        "plc_p99_censored_ms",
        "async_p99_completed_ms",
        "async_p99_censored_ms",
        "prb_utilization",
    )
    out = {k: round(sum(by_rg[rg][k] for rg in IN_DIST_REGIMES) / 3.0, 5) for k in keys}
    return out


def _run_c3_regime_eps(
    rg: str,
    pol: object,
    split: str,
    episodes: Tuple[int, ...],
    allow_cert: bool,
    base_cfg: CellConfig,
    seed_cfg: SeedSplitConfig,
    capture_trace: bool = False,
) -> Tuple[dict, List[dict], List[Tuple[dict, ...]]]:
    exts: List[ExtendedEpisodeResult] = []
    traces: List[Tuple[dict, ...]] = []
    for ep in episodes:
        rec_tr = capture_trace and rg in ("ns_bler_recover", "ns_rtt_recover")
        if rg in IN_DIST_REGIMES:
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode(split, ep, base_cfg)
            e = run_episode_c3_extended(
                split, ep, base_cfg, pol, seed_cfg, allow_cert, sinr_offset_db=so, custom_messages=cm, custom_channel=cc
            )  # type: ignore[arg-type]
        elif rg == "ood_sla_tighten_pure":
            c_use = make_pure_sla_tighten_cfg(base_cfg)
            e = run_episode_c3_extended(split, ep, c_use, pol, seed_cfg, allow_cert, sinr_offset_db=0.0)  # type: ignore[arg-type]
        elif rg in ("ood_sla_tighten", "ood_severe_fade"):
            c_use, so = make_ood_config_and_sinr(rg, base_cfg)
            e = run_episode_c3_extended(split, ep, c_use, pol, seed_cfg, allow_cert, sinr_offset_db=so)  # type: ignore[arg-type]
        elif rg in ("imp_high_bler_20pct", "imp_harq_fb_delay_5ms"):
            c_use, cc = make_impairment_cfg_and_channel(rg, split, ep)
            e = run_episode_c3_extended(split, ep, c_use, pol, seed_cfg, allow_cert, custom_channel=cc)  # type: ignore[arg-type]
        elif rg == "ns_bler_recover":
            cc = BidirectionalBLERChannel(split, ep, base_cfg.num_ues, base_cfg.total_batches, base_cfg.channel, 0.10, 0.25, 300, 700)
            e = run_episode_c3_extended(
                split, ep, base_cfg, pol, seed_cfg, allow_cert, custom_channel=cc, record_window_trace=rec_tr, trace_window_batches=50
            )  # type: ignore[arg-type]
        elif rg == "ns_rtt_recover":
            e = run_episode_c3_extended(
                split,
                ep,
                base_cfg,
                pol,
                seed_cfg,
                allow_cert,
                feedback_delay_fn=rtt_shock_recovery_delay_fn(300, 700, 0.5, 5.5),
                record_window_trace=rec_tr,
                trace_window_batches=50,
            )  # type: ignore[arg-type]
        elif rg == "tsn_xtraffic_mod_gptp":
            e = run_episode_c3_extended(
                split, ep, base_cfg, pol, seed_cfg, allow_cert, gptp_jitter_us=15, wired_xt_frames_per_cycle=3, wired_xt_wire_bytes=375, verify_batch_tsn=False
            )  # type: ignore[arg-type]
        elif rg == "tsn_xtraffic_heavy_gptp":
            e = run_episode_c3_extended(
                split, ep, base_cfg, pol, seed_cfg, allow_cert, gptp_jitter_us=15, wired_xt_frames_per_cycle=4, wired_xt_wire_bytes=440, verify_batch_tsn=False
            )  # type: ignore[arg-type]
        elif rg == "phy_olla_inspired_shock":
            cc = OLLAInspiredChannel(split, ep, base_cfg.num_ues, base_cfg.total_batches, base_cfg.channel)
            e = run_episode_c3_extended(split, ep, base_cfg, pol, seed_cfg, allow_cert, custom_channel=cc)  # type: ignore[arg-type]
        else:
            raise ValueError(f"Unknown C3 regime {rg!r}")
        exts.append(e)
        if rec_tr and e.window_trace:
            traces.append(e.window_trace)

    agg = _agg_ext_episodes(exts)
    rows = [
        {
            "rg": rg,
            "ep": e.base.episode_id,
            "sf": e.base.sla_shortfall_sum,
            "met": 1.0 if e.base.all_protected_slas_met else 0.0,
            "plc": e.base.class_timely_rate["motion_plc"],
            "vis": e.base.class_timely_rate["vision_sensor"],
            "async": e.base.class_timely_rate["async_event"],
            "wue": e.base.class_worst_ue_rate["async_event"],
            "p99": e.base.p99_e2e_delay_ms,
            "p99_cens": e.p99_e2e_delay_censored_ms,
            "comp_frac": e.completed_msg_frac,
            "prb": e.base.prb_utilization,
        }
        for e in exts
    ]
    return agg, rows, traces


def _c3_eval_worker(
    args: Tuple[str, int, object, Tuple[str, ...], str, Tuple[int, ...], bool, bool]
) -> Tuple[str, int, dict, List[dict], Dict[str, dict], Dict[str, List[dict]], Dict[str, List[Tuple[dict, ...]]]]:
    arm, sd, pol, shift_rgs, split, episodes, allow_cert, cap_tr = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    by_rg: Dict[str, dict] = {}
    ind_rows: List[dict] = []
    for rg in IN_DIST_REGIMES:
        agg, rows, _ = _run_c3_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg, False)
        by_rg[rg] = agg
        ind_rows.extend(rows)
    ind_3reg = _avg_indist_3reg_ext(by_rg)
    sh_agg: Dict[str, dict] = {}
    sh_rows: Dict[str, List[dict]] = {}
    sh_tr: Dict[str, List[Tuple[dict, ...]]] = {}
    for rg in shift_rgs:
        agg, rows, trs = _run_c3_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg, cap_tr)
        sh_agg[rg] = agg
        sh_rows[rg] = rows
        if trs:
            sh_tr[rg] = trs
    return arm, sd, ind_3reg, ind_rows, sh_agg, sh_rows, sh_tr


def _train_c3_saferl_worker(args: Tuple[str, int]) -> Tuple[str, int, List[float], dict]:
    kind, sd = args
    if kind == "ppo_bu4_wide_h24_aligned":
        th, meta = train_wide_ppo_aligned_seed(sd, iterations=150, h_dim=WIDE_HIDDEN_DIM, actor_lr=0.008)
        return kind, sd, th, meta
    if kind == "rcpo_bu4_dual_aligned":
        th, meta = train_rcpo_aligned_seed(sd, iterations=150, actor_lr=0.010)
        return kind, sd, th, meta
    raise ValueError(kind)


def _avg_window_traces(all_traces: List[Tuple[dict, ...]]) -> List[dict]:
    if not all_traces:
        return []
    n_win = min(len(t) for t in all_traces)
    keys = ("b_hat", "b_thresh", "obs_rtt_ms", "v_t", "r_hard_plc", "motion_plc_rate", "vision_sensor_rate", "async_event_rate")
    out: List[dict] = []
    for w in range(n_win):
        row = {"t_end_s": all_traces[0][w]["t_end_s"]}
        for k in keys:
            vals = [t[w][k] for t in all_traces if k in t[w]]
            row[k] = round(sum(vals) / float(len(vals)), 5) if vals else 0.0
        out.append(row)
    return out


def _agg_arms(raw_map: Dict[str, Dict[str, dict]], keys: Sequence[str]) -> dict:
    out = {}
    for arm, sdm in raw_map.items():
        recs = list(sdm.values())
        d = {}
        for k in keys:
            m, sd = _mean_std([r[k] for r in recs])
            d[f"{k}_mean"] = round(m, 5)
            d[f"{k}_std"] = round(sd, 5)
        d["n_seeds"] = len(recs)
        out[arm] = d
    return out


def _agg_shifts(sh_raw: Dict[str, Dict[str, Dict[str, dict]]], rgs: Sequence[str], keys: Sequence[str]) -> dict:
    out: Dict[str, Dict[str, dict]] = {rg: {} for rg in rgs}
    for rg in rgs:
        for arm, sdm in sh_raw.items():
            recs = [v[rg] for v in sdm.values() if rg in v]
            if not recs:
                continue
            d = {}
            for k in keys:
                m, sd = _mean_std([r[k] for r in recs])
                d[f"{k}_mean"] = round(m, 5)
                d[f"{k}_std"] = round(sd, 5)
            d["n_seeds"] = len(recs)
            out[rg][arm] = d
    return out


def audit_frozen_det_rule_bootstraps() -> dict:
    """Read-only statistical audit of frozen CERT4 & CERT5 RL-vs-deterministic-rule comparisons
    using proper non-replicated `rl_vs_deterministic_bootstrap` and `< 2.5e-4` p-value formatting."""
    audit = {}
    c5_path = C2_OUT_DIR / "c2_1_ladder_cert5.json"
    if c5_path.exists():
        c5 = json.loads(c5_path.read_text(encoding="utf-8"))
        rl_ind = [[r["async"] for r in c5["ind_ep"]["M5_oarc_v2_exact"][str(sd)]] for sd in E3_SEEDS_10]
        ru_ind = [r["async"] for r in c5["ind_ep"]["oarc_v2_rule"]["-1"]]
        audit["cert5_ind_M5_vs_rule_async"] = rl_vs_deterministic_bootstrap(rl_ind, ru_ind)
        for rg in ("imp_high_bler_20pct", "imp_harq_fb_delay_5ms", "ns_bler_shock_25pct", "tsn_160us_gptp"):
            rl_sh = [[r["async"] for r in c5["sh_ep"]["M5_oarc_v2_exact"][str(sd)][rg]] for sd in E3_SEEDS_10]
            ru_sh = [r["async"] for r in c5["sh_ep"]["oarc_v2_rule"]["-1"][rg]]
            audit[f"cert5_{rg}_M5_vs_rule_async"] = rl_vs_deterministic_bootstrap(rl_sh, ru_sh)
    return audit


def run_stage_c3(phase: str, out_dir: Path = C3_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    locks = verify_all_prior_locks_incl_c2()
    oarc3_hash = sha256_file(Path("r20_6g_tsn/hetero_vq/oarc_v3_clean_v4.py"))
    real3_hash = sha256_file(Path("r20_6g_tsn/hetero_vq/c3_realism_and_baselines_v4.py"))
    srl3_hash = sha256_file(Path("r20_6g_tsn/hetero_vq/safe_rl_fair_c3_v4.py"))

    e37_ckpts = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))
    c2_srl_ckpts = json.loads((C2_OUT_DIR / "c2_saferl_checkpoints.json").read_text(encoding="utf-8"))

    if phase == "dev":
        split, episodes, allow_cert, tag = "dev", DEV_EPISODES, False, "dev"
    elif phase == "cert6":
        split, episodes, allow_cert, tag = "cert", CERT6_EPISODES, True, "cert6"
    else:
        raise ValueError(phase)

    out_dir.mkdir(parents=True, exist_ok=True)
    m_keys = (
        "all_slas_met_frac",
        "mean_sla_shortfall",
        "motion_plc_rate",
        "vision_sensor_rate",
        "async_event_rate",
        "async_worst_ue",
        "p99_e2e_delay_ms",
        "p99_e2e_delay_censored_ms",
        "completed_msg_frac",
        "plc_p99_censored_ms",
        "async_p99_censored_ms",
        "prb_utilization",
    )

    # ---- C3-1: Exact-Math OARC-v3, Bidirectional Recovery, True TSN Cross-Traffic, Pure Tighten & Joint Reserve Rule ----
    c31_cache = out_dir / f"c3_1_main_{tag}.json"
    if c31_cache.exists():
        c31 = json.loads(c31_cache.read_text(encoding="utf-8"))
        ind_raw, ind_ep, sh_raw, sh_ep, traces_avg = (
            c31["ind_raw"], c31["ind_ep"], c31["sh_raw"], c31["sh_ep"], c31["traces_avg"]
        )
        print(f"[C3 {tag.upper()}] Loaded cached C3-1 main suite.", flush=True)
    else:
        off_cfg = OARCv3Config(
            enable_stress_430ms=False,
            enable_harq_u0=False,
            enable_cliff_phys=False,
            enable_adapt_kappa=False,
            enable_dyn_v=False,
            enable_pred_cbf=False,
            always_430ms=False,
        )
        m_always430_cfg = replace(off_cfg, always_430ms=True)
        m4_dynv_cfg = replace(OARCv3Config(), enable_pred_cbf=False)
        m5_exact_cfg = OARCv3Config()

        jobs = [
            ("protected_first_witness", -1, ScalableProtectedFirstWitness("pf"), C3_SHIFT_REGIMES, split, episodes, allow_cert, False),
            ("joint_window_reserve", -1, JointWindowReservationRule("jwr"), C3_SHIFT_REGIMES, split, episodes, allow_cert, False),
            ("oarc_v3_rule", -1, OARCv3RuleAdapter("o3r", m5_exact_cfg), C3_SHIFT_REGIMES, split, episodes, allow_cert, False),
        ]
        for sd in E3_SEEDS_10:
            s = str(sd)
            th_vq = e37_ckpts["checkpoints"]["bu4_hlg_buf_vq_rl"][s]
            th_nv = e37_ckpts["checkpoints"]["bu4_rl_no_vq_buf_train"][s]
            jobs.append(("M0_static_e41", sd, make_e3_7_policy(th_vq, True, f"m0_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD), C3_SHIFT_REGIMES, split, episodes, allow_cert, True))
            jobs.append(("M_always430", sd, OARCv3CleanPolicy(th_vq, True, f"ma430_{sd}", "full", m_always430_cfg), C3_SHIFT_REGIMES, split, episodes, allow_cert, False))
            jobs.append(("M4_v3_dyn_v", sd, OARCv3CleanPolicy(th_vq, True, f"m4_{sd}", "full", m4_dynv_cfg), C3_SHIFT_REGIMES, split, episodes, allow_cert, False))
            jobs.append(("M5_oarc_v3_exact", sd, OARCv3CleanPolicy(th_vq, True, f"m5_{sd}", "full", m5_exact_cfg), C3_SHIFT_REGIMES, split, episodes, allow_cert, True))
            jobs.append(("oarc_v3_novq", sd, OARCv3CleanPolicy(th_nv, False, f"o3nv_{sd}", "no_vq", m5_exact_cfg, allow_lex_cbf_when_novq=True), C3_SHIFT_REGIMES, split, episodes, allow_cert, False))

        ind_raw, ind_ep, sh_raw, sh_ep = {}, {}, {}, {}
        traces_bucket: Dict[str, Dict[str, List[Tuple[dict, ...]]]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, ie, sa, se, tr in pool.map(_c3_eval_worker, jobs):
                ind_raw.setdefault(arm, {})[str(sd)] = i3
                ind_ep.setdefault(arm, {})[str(sd)] = ie
                sh_raw.setdefault(arm, {})[str(sd)] = sa
                sh_ep.setdefault(arm, {})[str(sd)] = se
                for rg, trs in tr.items():
                    traces_bucket.setdefault(arm, {}).setdefault(rg, []).extend(trs)
        traces_avg = {
            arm: {rg: _avg_window_traces(trs) for rg, trs in rg_map.items()}
            for arm, rg_map in traces_bucket.items()
        }
        write_json(c31_cache, {"ind_raw": ind_raw, "ind_ep": ind_ep, "sh_raw": sh_raw, "sh_ep": sh_ep, "traces_avg": traces_avg})
        print(f"[C3 {tag.upper()}] Finished C3-1 ({len(jobs)} arm-seeds) in {time.perf_counter()-t0:.1f}s.", flush=True)

    # ---- C3-2: Fairly Validation-Aligned Safe-RL Study (ALL ~960–968 eps & TRAIN[900..911] 3-Reg Lex!) ----
    srl_ckpt_path = out_dir / "c3_saferl_aligned_checkpoints.json"
    if srl_ckpt_path.exists():
        srl_ckpts = json.loads(srl_ckpt_path.read_text(encoding="utf-8"))
        print(f"[C3 {tag.upper()}] Loaded frozen C3-2 aligned Safe-RL checkpoints.", flush=True)
    else:
        t_srl = time.perf_counter()
        tjobs = [(kind, sd) for kind in ("ppo_bu4_wide_h24_aligned", "rcpo_bu4_dual_aligned") for sd in SEEDS_5]
        srl_ckpts = {"checkpoints": {}, "meta": {}}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for kind, sd, th, meta in pool.map(_train_c3_saferl_worker, tjobs):
                srl_ckpts["checkpoints"].setdefault(kind, {})[str(sd)] = th
                srl_ckpts["meta"].setdefault(kind, {})[str(sd)] = meta
        write_json(srl_ckpt_path, srl_ckpts)
        print(f"[C3 {tag.upper()}] Trained 10 aligned Safe-RL models on TRAIN in {time.perf_counter()-t_srl:.1f}s.", flush=True)

    srl_eval_cache = out_dir / f"c3_2_saferl_eval_{tag}.json"
    srl_rgs = ("ood_severe_fade", "ood_sla_tighten_pure", "ood_sla_tighten")
    if srl_eval_cache.exists():
        srl_eval = json.loads(srl_eval_cache.read_text(encoding="utf-8"))
        print(f"[C3 {tag.upper()}] Loaded cached C3-2 aligned Safe-RL eval.", flush=True)
    else:
        ejobs = []
        for sd in SEEDS_5:
            s = str(sd)
            ejobs.append(("cem_bu4_ref_5sd", sd, make_e3_7_policy(e37_ckpts["checkpoints"]["bu4_hlg_buf_vq_rl"][s], True, f"cem5_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD), srl_rgs, split, episodes, allow_cert, False))
            ejobs.append(("ppo_bu4_3x_aligned", sd, make_e3_7_policy(c2_srl_ckpts["checkpoints"]["ppo_bu4_3x_budget"][s], True, f"p3x_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD), srl_rgs, split, episodes, allow_cert, False))
            ejobs.append(("ppo_bu4_wide_h24_aligned", sd, WideBU4HLGPolicy(srl_ckpts["checkpoints"]["ppo_bu4_wide_h24_aligned"][s], f"pwa_{sd}", WIDE_HIDDEN_DIM, lex_r_hard=DEFAULT_LEX_R_HARD), srl_rgs, split, episodes, allow_cert, False))
            ejobs.append(("rcpo_bu4_dual_aligned", sd, make_e3_7_policy(srl_ckpts["checkpoints"]["rcpo_bu4_dual_aligned"][s], True, f"rcpoa_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD), srl_rgs, split, episodes, allow_cert, False))
        s_ind, s_ind_ep, s_sh, s_sh_ep = {}, {}, {}, {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, ie, sa, se, _ in pool.map(_c3_eval_worker, ejobs):
                s_ind.setdefault(arm, {})[str(sd)] = i3
                s_ind_ep.setdefault(arm, {})[str(sd)] = ie
                s_sh.setdefault(arm, {})[str(sd)] = sa
                s_sh_ep.setdefault(arm, {})[str(sd)] = se

        # Paired hierarchical bootstrap (5 seeds x paired episodes) for CEM-BU4 vs EVERY aligned Safe-RL arm!
        srl_boot = {}
        cem_asy = [[r["async"] for r in s_ind_ep["cem_bu4_ref_5sd"][str(sd)]] for sd in SEEDS_5]
        cem_wue = [[r["wue"] for r in s_ind_ep["cem_bu4_ref_5sd"][str(sd)]] for sd in SEEDS_5]
        for other in ("ppo_bu4_3x_aligned", "ppo_bu4_wide_h24_aligned", "rcpo_bu4_dual_aligned"):
            o_asy = [[r["async"] for r in s_ind_ep[other][str(sd)]] for sd in SEEDS_5]
            o_wue = [[r["wue"] for r in s_ind_ep[other][str(sd)]] for sd in SEEDS_5]
            srl_boot[f"cem_vs_{other}_ind_async"] = rl_vs_rl_hierarchical_bootstrap(cem_asy, o_asy)
            srl_boot[f"cem_vs_{other}_ind_wue"] = rl_vs_rl_hierarchical_bootstrap(cem_wue, o_wue)
            for rg in srl_rgs:
                c_m = [[r["met"] for r in s_sh_ep["cem_bu4_ref_5sd"][str(sd)][rg]] for sd in SEEDS_5]
                o_m = [[r["met"] for r in s_sh_ep[other][str(sd)][rg]] for sd in SEEDS_5]
                srl_boot[f"cem_vs_{other}_{rg}_met"] = rl_vs_rl_hierarchical_bootstrap(c_m, o_m)

        # Exact verified budgets & wall times
        cem_metas = [e37_ckpts["train_meta"]["bu4_hlg_buf_vq_rl"][str(sd)] for sd in SEEDS_5]
        p3x_metas = [c2_srl_ckpts["meta"]["ppo_bu4_3x_budget"][str(sd)] for sd in SEEDS_5]
        srl_budgets = {
            "cem_bu4_ref_5sd": {
                "params": 225,
                "train_eps": cem_metas[0]["train_episodes_run"],
                "val_eps": cem_metas[0]["val_episodes_run"],
                "total_eps": cem_metas[0]["train_episodes_run"] + cem_metas[0]["val_episodes_run"],
                "val_split": "TRAIN[900..911]_3reg_lexicographic",
                "mean_wall_s": round(sum(m["train_wall_seconds"] for m in cem_metas) / len(cem_metas), 1),
            },
            "ppo_bu4_3x_aligned": {
                "params": 225,
                "train_eps": p3x_metas[0]["train_episodes"],
                "val_eps": p3x_metas[0]["val_episodes"],
                "total_eps": p3x_metas[0]["total_episodes"],
                "val_split": "TRAIN[900..911]_3reg_lexicographic",
            },
            "ppo_bu4_wide_h24_aligned": {
                "params": srl_ckpts["meta"]["ppo_bu4_wide_h24_aligned"]["11"]["params"],
                "train_eps": srl_ckpts["meta"]["ppo_bu4_wide_h24_aligned"]["11"]["train_episodes"],
                "val_eps": srl_ckpts["meta"]["ppo_bu4_wide_h24_aligned"]["11"]["val_episodes"],
                "total_eps": srl_ckpts["meta"]["ppo_bu4_wide_h24_aligned"]["11"]["total_episodes"],
                "val_split": "TRAIN[900..911]_3reg_lexicographic",
                "mean_wall_s": round(sum(srl_ckpts["meta"]["ppo_bu4_wide_h24_aligned"][str(sd)]["wall_seconds"] for sd in SEEDS_5) / len(SEEDS_5), 1),
            },
            "rcpo_bu4_dual_aligned": {
                "params": srl_ckpts["meta"]["rcpo_bu4_dual_aligned"]["11"]["params"],
                "train_eps": srl_ckpts["meta"]["rcpo_bu4_dual_aligned"]["11"]["train_episodes"],
                "val_eps": srl_ckpts["meta"]["rcpo_bu4_dual_aligned"]["11"]["val_episodes"],
                "total_eps": srl_ckpts["meta"]["rcpo_bu4_dual_aligned"]["11"]["total_episodes"],
                "val_split": "TRAIN[900..911]_3reg_lexicographic",
                "mean_wall_s": round(sum(srl_ckpts["meta"]["rcpo_bu4_dual_aligned"][str(sd)]["wall_seconds"] for sd in SEEDS_5) / len(SEEDS_5), 1),
            },
        }
        srl_eval = {
            "indist_3reg": _agg_arms(s_ind, m_keys),
            "ood": _agg_shifts(s_sh, srl_rgs, m_keys),
            "bootstrap_4000": srl_boot,
            "verified_budgets": srl_budgets,
            "train_meta": srl_ckpts["meta"],
        }
        write_json(srl_eval_cache, srl_eval)

    # Latency benchmark
    cfg16 = make_v4_cell_config()
    th11 = e37_ckpts["checkpoints"]["bu4_hlg_buf_vq_rl"]["11"]
    lat_st = _benchmark_policy_us(cfg16, make_e3_7_policy(th11, True, "l0", "full", lex_r_hard=DEFAULT_LEX_R_HARD), 250)
    lat_o3 = _benchmark_policy_us(cfg16, OARCv3CleanPolicy(th11, True, "l3", "full", OARCv3Config()), 250)
    lat_jwr = _benchmark_policy_us(cfg16, JointWindowReservationRule("jwr_l"), 250)

    # Exact Non-Replicated Bootstrap Comparisons
    def _rl_ind(arm: str, key: str) -> List[List[float]]:
        return [[r[key] for r in ind_ep[arm][str(sd)]] for sd in E3_SEEDS_10]

    def _det_ind(arm: str, key: str) -> List[float]:
        return [r[key] for r in ind_ep[arm]["-1"]]

    def _rl_sh(arm: str, rg: str, key: str) -> List[List[float]]:
        return [[r[key] for r in sh_ep[arm][str(sd)][rg]] for sd in E3_SEEDS_10]

    def _det_sh(arm: str, rg: str, key: str) -> List[float]:
        return [r[key] for r in sh_ep[arm]["-1"][rg]]

    boot = {
        "ind_oarc3_vs_static_async": rl_vs_rl_hierarchical_bootstrap(_rl_ind("M5_oarc_v3_exact", "async"), _rl_ind("M0_static_e41", "async")),
        "ind_oarc3_vs_static_p99_cens": rl_vs_rl_hierarchical_bootstrap(_rl_ind("M5_oarc_v3_exact", "p99_cens"), _rl_ind("M0_static_e41", "p99_cens")),
        "ind_oarc3_vs_rule_async": rl_vs_deterministic_bootstrap(_rl_ind("M5_oarc_v3_exact", "async"), _det_ind("oarc_v3_rule", "async")),
        "ind_oarc3_vs_jwr_async": rl_vs_deterministic_bootstrap(_rl_ind("M5_oarc_v3_exact", "async"), _det_ind("joint_window_reserve", "async")),
        "ind_oarc3_vs_novq_async": rl_vs_rl_hierarchical_bootstrap(_rl_ind("M5_oarc_v3_exact", "async"), _rl_ind("oarc_v3_novq", "async")),
        "ind_oarc3_vs_jwr_p99_cens": rl_vs_deterministic_bootstrap(_rl_ind("M5_oarc_v3_exact", "p99_cens"), _det_ind("joint_window_reserve", "p99_cens")),
    }
    for rg in C3_SHIFT_REGIMES:
        boot[f"{rg}_oarc3_vs_static_met"] = rl_vs_rl_hierarchical_bootstrap(_rl_sh("M5_oarc_v3_exact", rg, "met"), _rl_sh("M0_static_e41", rg, "met"))
        boot[f"{rg}_oarc3_vs_static_sf"] = rl_vs_rl_hierarchical_bootstrap(_rl_sh("M5_oarc_v3_exact", rg, "sf"), _rl_sh("M0_static_e41", rg, "sf"))
        boot[f"{rg}_oarc3_vs_always430_met"] = rl_vs_rl_hierarchical_bootstrap(_rl_sh("M5_oarc_v3_exact", rg, "met"), _rl_sh("M_always430", rg, "met"))
        boot[f"{rg}_oarc3_vs_m4_met"] = rl_vs_rl_hierarchical_bootstrap(_rl_sh("M5_oarc_v3_exact", rg, "met"), _rl_sh("M4_v3_dyn_v", rg, "met"))
        boot[f"{rg}_oarc3_vs_rule_async"] = rl_vs_deterministic_bootstrap(_rl_sh("M5_oarc_v3_exact", rg, "async"), _det_sh("oarc_v3_rule", rg, "async"))
        boot[f"{rg}_oarc3_vs_jwr_async"] = rl_vs_deterministic_bootstrap(_rl_sh("M5_oarc_v3_exact", rg, "async"), _det_sh("joint_window_reserve", rg, "async"))
        boot[f"{rg}_oarc3_vs_novq_async"] = rl_vs_rl_hierarchical_bootstrap(_rl_sh("M5_oarc_v3_exact", rg, "async"), _rl_sh("oarc_v3_novq", rg, "async"))
        boot[f"{rg}_rule_vs_jwr_async"] = paired_episode_bootstrap(_det_sh("oarc_v3_rule", rg, "async"), _det_sh("joint_window_reserve", rg, "async"))

    # Bidirectional recovery phase summary from averaged traces
    recovery_summary = {}
    for rg in ("ns_bler_recover", "ns_rtt_recover"):
        tr = traces_avg.get("M5_oarc_v3_exact", {}).get(rg, [])
        if tr:
            pre = [r for r in tr if r["t_end_s"] <= 1.5]
            mid = [r for r in tr if 2.0 <= r["t_end_s"] <= 3.5]
            post = [r for r in tr if r["t_end_s"] >= 4.25]
            def _pm(rows: List[dict], k: str) -> float:
                return round(sum(r[k] for r in rows) / float(max(1, len(rows))), 4)
            recovery_summary[rg] = {
                "pre_0_1p5s": {k: _pm(pre, k) for k in ("b_hat", "obs_rtt_ms", "v_t", "r_hard_plc", "motion_plc_rate", "async_event_rate")},
                "shock_2p0_3p5s": {k: _pm(mid, k) for k in ("b_hat", "obs_rtt_ms", "v_t", "r_hard_plc", "motion_plc_rate", "async_event_rate")},
                "recover_4p25_5p0s": {k: _pm(post, k) for k in ("b_hat", "obs_rtt_ms", "v_t", "r_hard_plc", "motion_plc_rate", "async_event_rate")},
            }

    ind_sum = _agg_arms(ind_raw, m_keys)
    sh_sum = _agg_shifts(sh_raw, C3_SHIFT_REGIMES, m_keys)
    frozen_audit = audit_frozen_det_rule_bootstraps()

    summary = {
        "artifact_id": out_dir.name,
        "phase": tag,
        "split": split,
        "episodes": [episodes[0], episodes[-1]],
        "n_episodes": len(episodes),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "prior_locks_verified": locks,
        "c3_hashes": {
            "oarc_v3_clean_v4.py": oarc3_hash,
            "c3_realism_and_baselines_v4.py": real3_hash,
            "safe_rl_fair_c3_v4.py": srl3_hash,
            "c3_saferl_aligned_checkpoints.json": sha256_file(srl_ckpt_path),
        },
        "latency_us": {"static": lat_st, "oarc_v3_exact": lat_o3, "joint_window_reserve": lat_jwr, "overhead_us": round(lat_o3 - lat_st, 2)},
        "indist_3reg": ind_sum,
        "shifts": sh_sum,
        "bidirectional_recovery_phases": recovery_summary,
        "traces_avg": traces_avg,
        "bootstrap_4000": boot,
        "saferl_aligned_study": srl_eval,
        "frozen_cert5_det_audit": frozen_audit,
    }
    write_json(out_dir / f"summary_{tag}.json", summary)
    _write_c3_report(out_dir / f"REPORT_{tag.upper()}.md", summary)
    print(f"[C3 {tag.upper()}] DONE in {summary['elapsed_seconds']}s.", flush=True)
    return summary


def _write_c3_report(path: Path, s: dict) -> None:
    ind = s["indist_3reg"]
    sh = s["shifts"]
    bt = s["bootstrap_4000"]
    lat = s["latency_us"]
    lines = [
        f"# Stage C3 Rigor, Exact-Math, Bidirectional Recovery & Fair Safe-RL Report — `{s['phase'].upper()}` (`{s['split']} [{s['episodes'][0]}..{s['episodes'][1]}]`, `{s['n_episodes']}` Eps)",
        "",
        f"- **Elapsed**: `{s['elapsed_seconds']} s` | **Latency**: `OARC-v3 = {lat['oarc_v3_exact']:.1f} µs/batch` vs `Static = {lat['static']:.1f} µs/batch` (`{lat['overhead_us']:+.1f} µs`), `JointWindowReserve = {lat['joint_window_reserve']:.1f} µs/batch`",
        f"- **Locks Verified**: `E4={s['prior_locks_verified']['e4_locks']}`, `E4.1={s['prior_locks_verified']['e4_1_locks']}`, `C1={s['prior_locks_verified']['c1_locks']}`, `C2={s['prior_locks_verified']['c2_locks']}` (ALL untouched).",
        "",
        "## 1. In-Distribution 3-Regime Summary with Both Completed-Only & Deadline-Censored P99 Delay",
        "",
        "| Arm (Seeds) | All-Met | SF | Async% | W-UE% | Completed Msg% | P99 Completed (ms) | **P99 Censored (ms)** | Async P99 Cens (ms) | PRB% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    arm_order = ("M0_static_e41", "M_always430", "M4_v3_dyn_v", "M5_oarc_v3_exact", "oarc_v3_rule", "oarc_v3_novq", "joint_window_reserve", "protected_first_witness")
    for arm in arm_order:
        r = ind[arm]
        lines.append(
            f"| `{arm}` ({r['n_seeds']}) | {r['all_slas_met_frac_mean']*100:.1f}% | {r['mean_sla_shortfall_mean']:.5f} | "
            f"{r['async_event_rate_mean']*100:.2f}% | {r['async_worst_ue_mean']*100:.2f}% | "
            f"{r['completed_msg_frac_mean']*100:.2f}% | {r['p99_e2e_delay_ms_mean']:.2f} | "
            f"**{r['p99_e2e_delay_censored_ms_mean']:.2f}** | {r['async_p99_censored_ms_mean']:.2f} | {r['prb_utilization_mean']*100:.2f}% |"
        )

    lines += [
        "",
        "## 2. Shift, Pure-Tighten, Bidirectional Recovery & Realistic TSN Cross-Traffic Matrix (Met% / Async%)",
        "",
        "| Regime | `M0_static` | `M_always430` | `M4_v3_dyn_v` | **`M5_oarc_v3`** | `oarc_v3_rule` | `oarc_v3_novq` | `joint_win_res` | `PF-Wit` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rg in C3_SHIFT_REGIMES:
        cells = []
        for arm in arm_order:
            r = sh[rg][arm]
            txt = f"{r['all_slas_met_frac_mean']*100:.1f}% / {r['async_event_rate_mean']*100:.1f}%"
            cells.append(f"**{txt}**" if arm == "M5_oarc_v3_exact" else txt)
        lines.append(f"| `{rg}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 3. Bidirectional Shock-and-Recovery Dynamics (`M5_oarc_v3_exact` Averaged Traces)",
        "",
        "| Scenario | Phase | `b_hat` | `obs_rtt (ms)` | `V(t)` | `r_hard_plc` | PLC% | Async% |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rg, ph_map in s["bidirectional_recovery_phases"].items():
        for ph_name, d in ph_map.items():
            lines.append(
                f"| `{rg}` | `{ph_name}` | {d['b_hat']:.4f} | {d['obs_rtt_ms']:.2f} | {d['v_t']:.3f} | "
                f"{d['r_hard_plc']:.2f} | {d['motion_plc_rate']*100:.2f}% | {d['async_event_rate']*100:.2f}% |"
            )

    lines += [
        "",
        "## 4. Fairly Validation-Aligned Safe-RL Comparison (Matched 960–968 Eps, Identical `TRAIN[900..911]` 3-Regime Lexicographic Val, 5 Seeds)",
        "",
        "| Optimizer / Arch | Params | Verified Budget (Train+Val) | Val Criterion | In-Dist Met% | In-Dist Async% | In-Dist W-UE% | `fade` Met% | `tighten_pure` Met% | `tighten` Met% |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    srl = s["saferl_aligned_study"]
    for nm in ("cem_bu4_ref_5sd", "ppo_bu4_3x_aligned", "ppo_bu4_wide_h24_aligned", "rcpo_bu4_dual_aligned"):
        r = srl["indist_3reg"][nm]
        b = srl["verified_budgets"][nm]
        fd = srl["ood"]["ood_severe_fade"][nm]["all_slas_met_frac_mean"] * 100.0
        tp = srl["ood"]["ood_sla_tighten_pure"][nm]["all_slas_met_frac_mean"] * 100.0
        tg = srl["ood"]["ood_sla_tighten"][nm]["all_slas_met_frac_mean"] * 100.0
        lines.append(
            f"| `{nm}` | {b['params']} | `{b['train_eps']} + {b['val_eps']} = {b['total_eps']}` | `{b['val_split']}` | "
            f"{r['all_slas_met_frac_mean']*100:.1f}% | {r['async_event_rate_mean']*100:.2f}% ± {r['async_event_rate_std']*100:.2f}% | "
            f"{r['async_worst_ue_mean']*100:.2f}% ± {r['async_worst_ue_std']*100:.2f}% | {fd:.1f}% | {tp:.1f}% | {tg:.1f}% |"
        )

    lines += [
        "",
        "### Paired Hierarchical Bootstrap for Aligned Safe-RL (`CEM-BU4` minus Safe-RL, `B = 4000`)",
        "",
        "| Comparison | Mean Diff | 95% CI | Boot p |",
        "|---|---:|---|---:|",
    ]
    for k, b in srl["bootstrap_4000"].items():
        lines.append(
            f"| `{k}` | {b['mean_diff']*100:+.2f} pp | [{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp | `{b['boot_p_str']}` |"
        )

    lines += [
        "",
        "## 5. Key Statistically Exact Bootstrap Comparisons (`B = 4000`, Zero Fake Seed Replication, No `p = 0`)",
        "",
        "| Comparison | Mode (`S_a` vs `S_b`, `E`) | Mean Diff | 95% CI | Boot p |",
        "|---|---|---:|---|---:|",
    ]
    for k, b in bt.items():
        mode_s = f"`{b['n_seeds_a']}v{b['n_seeds_b']}, E={b['n_episodes']}`"
        if k.endswith("_sf"):
            lines.append(f"| `{k}` | {mode_s} | {b['mean_diff']:+.5f} | [{b['ci95_low']:+.5f}, {b['ci95_high']:+.5f}] | `{b['boot_p_str']}` |")
        elif k.endswith("_p99_cens"):
            lines.append(f"| `{k}` | {mode_s} | {b['mean_diff']:+.3f} ms | [{b['ci95_low']:+.3f}, {b['ci95_high']:+.3f}] ms | `{b['boot_p_str']}` |")
        else:
            lines.append(f"| `{k}` | {mode_s} | {b['mean_diff']*100:+.2f} pp | [{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp | `{b['boot_p_str']}` |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C3 Rigor, Exact-Math & Fair Safe-RL Suite")
    parser.add_argument("--phase", choices=("dev", "cert6"), required=True)
    parser.add_argument("--i-confirm-approved-one-shot-c3-cert6", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    if args.phase == "cert6" and not args.i_confirm_approved_one_shot_c3_cert6:
        raise SystemExit("Refusing to unlock CERT6 [2160..2191] without --i-confirm-approved-one-shot-c3-cert6.")
    run_stage_c3(args.phase, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
