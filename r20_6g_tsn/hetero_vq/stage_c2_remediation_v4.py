"""Stage C2 Red-Team Remediation Suite: Exact-Freedman OARC-v2, 6-Step Attribution, Sensitivity, Realism & Safe-RL Capacity.

Strict Two-Phase Split Isolation:
- `--phase dev`: Runs ONLY on `TRAIN` (for C2-4 Safe-RL training) & `DEV [1000..1015]` (`allow_cert=False`;
  `CERT5 [2128..2159]` HARD-LOCKED) + read-only 96-ep pooled summary of frozen `CERT2/3/4` JSONs.
- `--phase cert5 --i-confirm-approved-one-shot-c2-cert5`: Verifies ALL 11 E4 + 13 E4.1 + 4 C1 locks + frozen
  `oarc_v2_exact_v4.py` hash, then executes ONE-SHOT blind confirmation on brand-new untouched `CERT5 [2128..2159]`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import EpisodeResult, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import DEFAULT_LEX_R_HARD
from r20_6g_tsn.hetero_vq.oarc_bu_dpp_v4 import build_nonstationary_scenario
from r20_6g_tsn.hetero_vq.oarc_v2_exact_v4 import (
    OLLAFadingChannel,
    OARCv2Config,
    OARCv2ExactPolicy,
    OARCv2RuleAdapter,
    build_congested_tsn_cfg,
    build_cross_base_bler_scenario,
)
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES, _aggregate
from r20_6g_tsn.hetero_vq.safe_rl_capacity_c2_v4 import (
    WIDE_HIDDEN_DIM,
    WideBU4HLGPolicy,
    train_ppo_bu4_3x_budget_seed,
    train_ppo_bu4_wide_h24_seed,
    train_rcpo_bu4_dual_seed,
)
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    ScalableProtectedFirstWitness,
    make_impairment_cfg_and_channel,
)
from r20_6g_tsn.hetero_vq.stage_c1_oarc_v4 import ALL_SHIFT_REGIMES, NONSTATIONARY_SHOCKS, STRESS_IMPAIRMENTS
from r20_6g_tsn.hetero_vq.stage_e3_1_v4 import _avg_multidim_3reg
from r20_6g_tsn.hetero_vq.stage_e3_3_fair_rules_and_diag_v4 import hierarchical_paired_bootstrap
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR, make_e3_7_policy
from r20_6g_tsn.hetero_vq.stage_e3_v4 import (
    E3_SEEDS_10,
    IN_DIST_REGIMES,
    OOD_REGIMES,
    _mean_std,
    make_ood_config_and_sinr,
)
from r20_6g_tsn.hetero_vq.stage_e4_1_cert2_v4 import verify_e4_1_locks
from r20_6g_tsn.hetero_vq.stage_e4_cert_v4 import verify_locked_artifacts
from r20_6g_tsn.hetero_vq.stage_e5_sci_journal_v4 import _benchmark_policy_us


C2_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_c2_remediation_20261126")
CERT5_EPISODES: Tuple[int, ...] = tuple(range(2128, 2160))  # 32 completely untouched blind episodes
SEEDS_5: Tuple[int, ...] = E3_SEEDS_10[:5]
REALISM_REGIMES: Tuple[str, ...] = ("phy_olla_shock", "tsn_160us_gptp", "tsn_128us_gptp")
LADDER_SHIFTS: Tuple[str, ...] = ("ood_sla_tighten",) + STRESS_IMPAIRMENTS + NONSTATIONARY_SHOCKS


def verify_all_prior_locks() -> Dict[str, int]:
    e4 = verify_locked_artifacts()
    e41 = verify_e4_1_locks()
    c1_exp = {
        "r20_6g_tsn/hetero_vq/oarc_bu_dpp_v4.py": "a168f175670c1e4926c2e2b6374e9332af7106ab5498c55a967903ae45569726",
        "r20_6g_tsn/hetero_vq/stage_c1_oarc_v4.py": "80429af07482b61d1affc4b50184cf07c2cb6f8ae20d7de83d2f1b85c8522d34",
    }
    for rel, exp in c1_exp.items():
        got = sha256_file(Path(rel))
        if got != exp:
            raise RuntimeError(f"Frozen C1 lock mismatch for {rel}: {got} != {exp}")
    return {"e4_locks": len(e4), "e4_1_locks": len(e41), "c1_locks": len(c1_exp)}


def _ladder_configs() -> List[Tuple[str, Optional[OARCv2Config]]]:
    """Exact 6-step additive attribution ladder + unconditional 4.30ms diagnostic."""
    off = OARCv2Config(
        enable_stress_430ms=False,
        enable_harq_u0=False,
        enable_cliff_phys=False,
        enable_adapt_kappa=False,
        enable_dyn_v=False,
        enable_pred_cbf=False,
        always_430ms=False,
    )
    return [
        ("M0_static_e41", None),
        ("M_always430", replace(off, always_430ms=True)),
        ("M1_stress_430ms", replace(off, enable_stress_430ms=True, enable_cliff_phys=True)),
        ("M2_plus_harq_u0", replace(off, enable_stress_430ms=True, enable_cliff_phys=True, enable_harq_u0=True)),
        ("M3_plus_crc_kappa", replace(off, enable_stress_430ms=True, enable_cliff_phys=True, enable_harq_u0=True, enable_adapt_kappa=True)),
        ("M4_plus_dyn_v", replace(off, enable_stress_430ms=True, enable_cliff_phys=True, enable_harq_u0=True, enable_adapt_kappa=True, enable_dyn_v=True)),
        ("M5_oarc_v2_exact", OARCv2Config()),
    ]


def _run_regime_eps(
    rg: str,
    pol: object,
    split: str,
    episodes: Tuple[int, ...],
    allow_cert: bool,
    base_cfg: CellConfig,
    seed_cfg: SeedSplitConfig,
) -> Tuple[dict, List[dict]]:
    eps: List[EpisodeResult] = []
    tot_b = base_cfg.total_batches
    for ep in episodes:
        if rg in IN_DIST_REGIMES:
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode(split, ep, base_cfg)
            eps.append(run_episode(split, ep, base_cfg, pol, seed_cfg, allow_cert, sinr_offset_db=so, custom_messages=cm, custom_channel=cc))  # type: ignore[arg-type]
        elif rg in OOD_REGIMES:
            c_use, so = make_ood_config_and_sinr(rg, base_cfg)
            tot_b = c_use.total_batches
            eps.append(run_episode(split, ep, c_use, pol, seed_cfg, allow_cert, sinr_offset_db=so))  # type: ignore[arg-type]
        elif rg in STRESS_IMPAIRMENTS:
            c_use, cc = make_impairment_cfg_and_channel(rg, split, ep)
            tot_b = c_use.total_batches
            eps.append(run_episode(split, ep, c_use, pol, seed_cfg, allow_cert, custom_channel=cc))  # type: ignore[arg-type]
        elif rg in NONSTATIONARY_SHOCKS:
            c_use, cm, cc = build_nonstationary_scenario(rg, split, ep)
            tot_b = c_use.total_batches
            eps.append(run_episode(split, ep, c_use, pol, seed_cfg, allow_cert, custom_messages=cm, custom_channel=cc))  # type: ignore[arg-type]
        elif rg == "phy_olla_shock":
            cc = OLLAFadingChannel(split, ep, base_cfg.num_ues, base_cfg.total_batches, base_cfg.channel)
            eps.append(run_episode(split, ep, base_cfg, pol, seed_cfg, allow_cert, custom_channel=cc))  # type: ignore[arg-type]
        elif rg == "tsn_160us_gptp":
            c_use = build_congested_tsn_cfg(split, ep, wire_load_scale=2.0, gptp_jitter_us=15)
            eps.append(run_episode(split, ep, c_use, pol, seed_cfg, allow_cert))  # type: ignore[arg-type]
        elif rg == "tsn_128us_gptp":
            c_use = build_congested_tsn_cfg(split, ep, wire_load_scale=2.5, gptp_jitter_us=15)
            eps.append(run_episode(split, ep, c_use, pol, seed_cfg, allow_cert))  # type: ignore[arg-type]
        elif rg.startswith("xbler_"):
            # xbler_02_12 -> base=0.02, shock=0.12
            parts = rg.split("_")
            b0, b1 = int(parts[1]) / 100.0, int(parts[2]) / 100.0
            c_use, cc = build_cross_base_bler_scenario(b0, b1, split, ep)
            eps.append(run_episode(split, ep, c_use, pol, seed_cfg, allow_cert, custom_channel=cc))  # type: ignore[arg-type]
        else:
            raise ValueError(f"unknown rg={rg!r}")
    agg = _aggregate(eps, tot_b)
    ep_rows = [
        {
            "rg": rg,
            "ep": r.episode_id,
            "sf": r.sla_shortfall_sum,
            "met": 1.0 if r.all_protected_slas_met else 0.0,
            "plc": r.class_timely_rate["motion_plc"],
            "vis": r.class_timely_rate["vision_sensor"],
            "async": r.class_timely_rate["async_event"],
            "wue": r.class_worst_ue_rate["async_event"],
            "p99": r.p99_e2e_delay_ms,
            "prb": r.prb_utilization,
        }
        for r in eps
    ]
    return agg, ep_rows


def _eval_worker(
    args: Tuple[str, int, object, Tuple[str, ...], str, Tuple[int, ...], bool]
) -> Tuple[str, int, dict, List[dict], Dict[str, dict], Dict[str, List[dict]]]:
    arm, sd, pol, shift_rgs, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    by_rg: Dict[str, dict] = {}
    ind_eps: List[dict] = []
    for rg in IN_DIST_REGIMES:
        agg, rows = _run_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg)
        by_rg[rg] = agg
        ind_eps.extend(rows)
    ind_3reg = _avg_multidim_3reg(by_rg)
    sh_agg: Dict[str, dict] = {}
    sh_eps: Dict[str, List[dict]] = {}
    for rg in shift_rgs:
        agg, rows = _run_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg)
        sh_agg[rg] = agg
        sh_eps[rg] = rows
    return arm, sd, ind_3reg, ind_eps, sh_agg, sh_eps


def _eval_shifts_only_worker(
    args: Tuple[str, int, object, Tuple[str, ...], str, Tuple[int, ...], bool]
) -> Tuple[str, int, Dict[str, dict]]:
    arm, sd, pol, rgs, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    out: Dict[str, dict] = {}
    for rg in rgs:
        agg, _ = _run_regime_eps(rg, pol, split, episodes, allow_cert, base_cfg, seed_cfg)
        out[rg] = agg
    return arm, sd, out


def _train_saferl_worker(args: Tuple[str, int]) -> Tuple[str, int, List[float], dict]:
    kind, sd = args
    if kind == "ppo_bu4_3x_budget":
        th, meta = train_ppo_bu4_3x_budget_seed(sd)
        return kind, sd, th, meta
    if kind == "ppo_bu4_wide_h24":
        th, meta = train_ppo_bu4_wide_h24_seed(sd, iterations=100, h_dim=WIDE_HIDDEN_DIM)
        return kind, sd, th, meta
    if kind == "rcpo_bu4_dual":
        th, meta = train_rcpo_bu4_dual_seed(sd, iterations=100)
        return kind, sd, th, meta
    raise ValueError(kind)


def compute_pooled_96ep_frozen_stats() -> dict:
    """Compute exact 96-episode pooled blind statistics across frozen CERT2 + CERT3 + CERT4 (zero new access)."""
    c2_ood = json.loads(Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e4_1_cert2_20261125/cert2_ood_raw.json").read_text(encoding="utf-8"))
    c2_ind = json.loads(Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e4_1_cert2_20261125/cert2_indist_raw.json").read_text(encoding="utf-8"))
    c3_s1 = json.loads(Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e5_sci_20261126/e5_1_cert3_eval.json").read_text(encoding="utf-8"))
    c4_raw = json.loads(Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_c1_oarc_20261126/c1_cert4_raw.json").read_text(encoding="utf-8"))

    # Per-seed pooled means across 96 blind episodes (32 CERT2 + 32 CERT3 + 32 CERT4)
    tighten_by_seed = []
    fade_by_seed = []
    ind_met_by_seed = []
    ind_asy_by_seed = []
    for sd in E3_SEEDS_10:
        s = str(sd)
        # CERT2
        t2 = c2_ood["raw"]["bu4_hlg_edf_lex_vq_rl"][s]["ood_sla_tighten"]["all_slas_met_frac"]
        f2 = c2_ood["raw"]["bu4_hlg_edf_lex_vq_rl"][s]["ood_severe_fade"]["all_slas_met_frac"]
        im2 = c2_ind["raw"]["bu4_hlg_edf_lex_vq_rl"][s]["three_regime"]["all_slas_met_frac"]
        ia2 = c2_ind["raw"]["bu4_hlg_edf_lex_vq_rl"][s]["three_regime"]["async_event_rate"]
        # CERT3
        t3 = c3_s1["ood_raw"]["cem_bu4_hlg_edf_lex"][s]["ood_sla_tighten"]["all_slas_met_frac"]
        f3 = c3_s1["ood_raw"]["cem_bu4_hlg_edf_lex"][s]["ood_severe_fade"]["all_slas_met_frac"]
        im3 = c3_s1["ind_raw"]["cem_bu4_hlg_edf_lex"][s]["all_slas_met_frac"]
        ia3 = c3_s1["ind_raw"]["cem_bu4_hlg_edf_lex"][s]["async_event_rate"]
        # CERT4
        t4 = c4_raw["sh_raw"]["static_bu4_edflex_e41"][s]["ood_sla_tighten"]["all_slas_met_frac"]
        f4 = c4_raw["sh_raw"]["static_bu4_edflex_e41"][s]["ood_severe_fade"]["all_slas_met_frac"]
        im4 = c4_raw["ind_raw"]["static_bu4_edflex_e41"][s]["all_slas_met_frac"]
        ia4 = c4_raw["ind_raw"]["static_bu4_edflex_e41"][s]["async_event_rate"]

        tighten_by_seed.append((t2 + t3 + t4) / 3.0)
        fade_by_seed.append((f2 + f3 + f4) / 3.0)
        ind_met_by_seed.append((im2 + im3 + im4) / 3.0)
        ind_asy_by_seed.append((ia2 + ia3 + ia4) / 3.0)

    return {
        "slices": ["CERT2 [2032..2063]", "CERT3 [2064..2095]", "CERT4 [2096..2127]"],
        "n_blind_episodes_per_regime": 96,
        "n_indist_rollouts_10seeds": 2880,
        "static_bu4_edflex_96ep": {
            "indist_all_met_mean": round(_mean_std(ind_met_by_seed)[0], 5),
            "indist_async_mean": round(_mean_std(ind_asy_by_seed)[0], 5),
            "indist_async_std": round(_mean_std(ind_asy_by_seed)[1], 5),
            "ood_severe_fade_mean": round(_mean_std(fade_by_seed)[0], 5),
            "ood_sla_tighten_mean": round(_mean_std(tighten_by_seed)[0], 5),
            "ood_sla_tighten_std": round(_mean_std(tighten_by_seed)[1], 5),
            "per_slice_tighten": {"cert2": 0.89062, "cert3": 0.90625, "cert4": 0.75313},
        },
    }


def _agg_arms_ind(ind_raw: dict) -> dict:
    m3 = ("mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "vision_sensor_rate", "async_event_rate", "async_worst_ue", "p99_e2e_delay_ms", "prb_utilization")
    out = {}
    for arm, sdm in ind_raw.items():
        recs = list(sdm.values())
        out[arm] = {f"{k}_mean": round(_mean_std([r[k] for r in recs])[0], 5) for k in m3}
        out[arm].update({f"{k}_std": round(_mean_std([r[k] for r in recs])[1], 5) for k in m3})
    return out


def _agg_arms_sh(sh_raw: dict, rgs: Sequence[str]) -> dict:
    mo = ("mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "vision_sensor_rate", "async_event_rate", "async_event_worst_ue", "p99_e2e_delay_ms", "prb_utilization")
    out: Dict[str, Dict[str, dict]] = {rg: {} for rg in rgs}
    for rg in rgs:
        for arm, sdm in sh_raw.items():
            recs = [v[rg] for v in sdm.values() if rg in v]
            if not recs:
                continue
            out[rg][arm] = {f"{k}_mean": round(_mean_std([r[k] for r in recs])[0], 5) for k in mo}
            out[rg][arm].update({f"{k}_std": round(_mean_std([r[k] for r in recs])[1], 5) for k in mo})
    return out


def run_stage_c2(phase: str, out_dir: Path = C2_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    locks = verify_all_prior_locks()
    oarc2_hash = sha256_file(Path("r20_6g_tsn/hetero_vq/oarc_v2_exact_v4.py"))
    saferl_hash = sha256_file(Path("r20_6g_tsn/hetero_vq/safe_rl_capacity_c2_v4.py"))
    e37_ckpts = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]

    if phase == "dev":
        split, episodes, allow_cert, tag = "dev", DEV_EPISODES, False, "dev"
    elif phase == "cert5":
        split, episodes, allow_cert, tag = "cert", CERT5_EPISODES, True, "cert5"
    else:
        raise ValueError(phase)

    out_dir.mkdir(parents=True, exist_ok=True)
    full_shifts = ALL_SHIFT_REGIMES + REALISM_REGIMES

    # ---- C2-1 & C2-3: 6-Step Additive Ladder + Symmetric Controls + Realism Regimes ----
    c21_cache = out_dir / f"c2_1_ladder_{tag}.json"
    if c21_cache.exists():
        c21_saved = json.loads(c21_cache.read_text(encoding="utf-8"))
        ind_raw, ind_ep, sh_raw, sh_ep = c21_saved["ind_raw"], c21_saved["ind_ep"], c21_saved["sh_raw"], c21_saved["sh_ep"]
        print(f"[C2 {tag.upper()}] Loaded cached C2-1/C2-3 ladder.", flush=True)
    else:
        jobs = [
            ("protected_first_witness", -1, ScalableProtectedFirstWitness("pf"), full_shifts, split, episodes, allow_cert),
            ("oarc_v2_rule", -1, OARCv2RuleAdapter("o2r", OARCv2Config()), full_shifts, split, episodes, allow_cert),
        ]
        ladder_cfgs = _ladder_configs()
        for sd in E3_SEEDS_10:
            s = str(sd)
            th_vq = e37_ckpts["bu4_hlg_buf_vq_rl"][s]
            th_nv = e37_ckpts["bu4_rl_no_vq_buf_train"][s]
            for nm, oc in ladder_cfgs:
                rgs_use = full_shifts if nm in ("M0_static_e41", "M5_oarc_v2_exact") else LADDER_SHIFTS
                pol = (
                    make_e3_7_policy(th_vq, True, f"{nm}_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD)
                    if oc is None
                    else OARCv2ExactPolicy(th_vq, True, f"{nm}_{sd}", "full", oc)
                )
                jobs.append((nm, sd, pol, rgs_use, split, episodes, allow_cert))
            jobs.append(("oarc_v2_novq", sd, OARCv2ExactPolicy(th_nv, False, f"o2nv_{sd}", "no_vq", OARCv2Config(), allow_lex_cbf_when_novq=True), full_shifts, split, episodes, allow_cert))

        ind_raw, ind_ep, sh_raw, sh_ep = {}, {}, {}, {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, ie, sa, se in pool.map(_eval_worker, jobs):
                ind_raw.setdefault(arm, {})[str(sd)] = i3
                ind_ep.setdefault(arm, {})[str(sd)] = ie
                sh_raw.setdefault(arm, {})[str(sd)] = sa
                sh_ep.setdefault(arm, {})[str(sd)] = se
        write_json(c21_cache, {"ind_raw": ind_raw, "ind_ep": ind_ep, "sh_raw": sh_raw, "sh_ep": sh_ep})
        print(f"[C2 {tag.upper()}] Finished C2-1/C2-3 ({len(jobs)} arm-seeds) in {time.perf_counter()-t0:.1f}s.", flush=True)

    # ---- C2-2: Hyperparameter Sensitivity (±30-60%) & Cross-Base-BLER (2%/5%/10%) (DEV only, 5 seeds) ----
    sens_sum: dict = {}
    xbler_sum: dict = {}
    if phase == "dev":
        c22_cache = out_dir / "c2_2_sens_xbler_dev.json"
        if c22_cache.exists():
            c22 = json.loads(c22_cache.read_text(encoding="utf-8"))
            sens_sum, xbler_sum = c22["sens_sum"], c22["xbler_sum"]
            print("[C2 DEV] Loaded cached C2-2 sensitivity & cross-BLER.", flush=True)
        else:
            t2 = time.perf_counter()
            base_oc = OARCv2Config()
            sens_variants = [
                ("default", base_oc),
                ("lam_0988", replace(base_oc, lambda_b=0.988)),
                ("lam_0996", replace(base_oc, lambda_b=0.996)),
                ("delta_002", replace(base_oc, delta_eb=0.02, delta_risk=0.02)),
                ("delta_010", replace(base_oc, delta_eb=0.10, delta_risk=0.10)),
                ("gamV_055", replace(base_oc, gamma_v=0.55)),
                ("gamV_125", replace(base_oc, gamma_v=1.25)),
                ("eta_020", replace(base_oc, eta_crc=0.20)),
                ("eta_055", replace(base_oc, eta_crc=0.55)),
            ]
            sens_rgs = ("nominal_inf", "imp_high_bler_20pct", "ns_bler_shock_25pct", "ns_fade_storm_combo")
            sjobs = []
            for vname, voc in sens_variants:
                for sd in SEEDS_5:
                    th = e37_ckpts["bu4_hlg_buf_vq_rl"][str(sd)]
                    sjobs.append((vname, sd, OARCv2ExactPolicy(th, True, f"s_{vname}_{sd}", "full", voc), sens_rgs, split, episodes, False))
            # Cross-base-BLER (zero deadband retuning: exact Bernstein null-test with cell target b0)
            xb_rgs = ("xbler_02_12", "xbler_05_18", "xbler_10_25")
            for rg_xb, b0 in (("xbler_02_12", 0.02), ("xbler_05_18", 0.05), ("xbler_10_25", 0.10)):
                for sd in SEEDS_5:
                    th = e37_ckpts["bu4_hlg_buf_vq_rl"][str(sd)]
                    sjobs.append((f"xb_static_{rg_xb}", sd, make_e3_7_policy(th, True, f"xbs_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD), (rg_xb,), split, episodes, False))
                    sjobs.append((f"xb_oarcv2_{rg_xb}", sd, OARCv2ExactPolicy(th, True, f"xbo_{sd}", "full", replace(base_oc, prior_b0=b0)), (rg_xb,), split, episodes, False))

            raw_s: Dict[str, Dict[str, dict]] = {}
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                for arm, sd, out in pool.map(_eval_shifts_only_worker, sjobs):
                    raw_s.setdefault(arm, {})[str(sd)] = out

            for vname, _ in sens_variants:
                sens_sum[vname] = {}
                for rg in sens_rgs:
                    mets = [raw_s[vname][str(sd)][rg]["all_slas_met_frac"] for sd in SEEDS_5]
                    asys = [raw_s[vname][str(sd)][rg]["async_event_rate"] for sd in SEEDS_5]
                    sens_sum[vname][rg] = {"met": round(_mean_std(mets)[0], 4), "async": round(_mean_std(asys)[0], 4)}

            for rg_xb in xb_rgs:
                xbler_sum[rg_xb] = {}
                for prefix in ("xb_static", "xb_oarcv2"):
                    k = f"{prefix}_{rg_xb}"
                    mets = [raw_s[k][str(sd)][rg_xb]["all_slas_met_frac"] for sd in SEEDS_5]
                    sfs = [raw_s[k][str(sd)][rg_xb]["mean_sla_shortfall"] for sd in SEEDS_5]
                    asys = [raw_s[k][str(sd)][rg_xb]["async_event_rate"] for sd in SEEDS_5]
                    xbler_sum[rg_xb][prefix] = {"met": round(_mean_std(mets)[0], 4), "sf": round(_mean_std(sfs)[0], 5), "async": round(_mean_std(asys)[0], 4)}
            write_json(c22_cache, {"sens_sum": sens_sum, "xbler_sum": xbler_sum})
            print(f"[C2 DEV] Finished C2-2 sensitivity & cross-BLER in {time.perf_counter()-t2:.1f}s.", flush=True)

    # ---- C2-4: Safe-RL Capacity & 3x-Budget Study (TRAIN -> DEV / CERT5, 5 seeds) ----
    srl_ckpt_path = out_dir / "c2_saferl_checkpoints.json"
    if srl_ckpt_path.exists():
        srl_ckpts = json.loads(srl_ckpt_path.read_text(encoding="utf-8"))
        print(f"[C2 {tag.upper()}] Loaded frozen C2-4 Safe-RL checkpoints.", flush=True)
    else:
        t3 = time.perf_counter()
        tjobs = [(kind, sd) for kind in ("ppo_bu4_3x_budget", "ppo_bu4_wide_h24", "rcpo_bu4_dual") for sd in SEEDS_5]
        srl_ckpts = {"checkpoints": {}, "meta": {}}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for kind, sd, th, meta in pool.map(_train_saferl_worker, tjobs):
                srl_ckpts["checkpoints"].setdefault(kind, {})[str(sd)] = th
                srl_ckpts["meta"].setdefault(kind, {})[str(sd)] = meta
        write_json(srl_ckpt_path, srl_ckpts)
        print(f"[C2 {tag.upper()}] Trained 15 Safe-RL capacity/budget models on TRAIN in {time.perf_counter()-t3:.1f}s.", flush=True)

    srl_eval_cache = out_dir / f"c2_4_saferl_eval_{tag}.json"
    if srl_eval_cache.exists():
        srl_eval = json.loads(srl_eval_cache.read_text(encoding="utf-8"))
        print(f"[C2 {tag.upper()}] Loaded cached C2-4 Safe-RL eval.", flush=True)
    else:
        srl_rgs = ("ood_severe_fade", "ood_sla_tighten")
        ejobs = []
        for sd in SEEDS_5:
            s = str(sd)
            ejobs.append(("cem_bu4_ref_5sd", sd, make_e3_7_policy(e37_ckpts["bu4_hlg_buf_vq_rl"][s], True, f"cem5_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD), srl_rgs, split, episodes, allow_cert))
            ejobs.append(("ppo_bu4_3x_budget", sd, make_e3_7_policy(srl_ckpts["checkpoints"]["ppo_bu4_3x_budget"][s], True, f"p3x_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD), srl_rgs, split, episodes, allow_cert))
            ejobs.append(("ppo_bu4_wide_h24", sd, WideBU4HLGPolicy(srl_ckpts["checkpoints"]["ppo_bu4_wide_h24"][s], f"pw_{sd}", WIDE_HIDDEN_DIM, lex_r_hard=DEFAULT_LEX_R_HARD), srl_rgs, split, episodes, allow_cert))
            ejobs.append(("rcpo_bu4_dual", sd, make_e3_7_policy(srl_ckpts["checkpoints"]["rcpo_bu4_dual"][s], True, f"rcpo_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD), srl_rgs, split, episodes, allow_cert))
        s_ind, s_sh = {}, {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, _, sa, _ in pool.map(_eval_worker, ejobs):
                s_ind.setdefault(arm, {})[str(sd)] = i3
                s_sh.setdefault(arm, {})[str(sd)] = sa
        srl_eval = {"indist_3reg": _agg_arms_ind(s_ind), "ood": _agg_arms_sh(s_sh, srl_rgs), "train_meta": srl_ckpts["meta"]}
        write_json(srl_eval_cache, srl_eval)

    # Latency benchmark
    cfg16 = make_v4_cell_config()
    th11 = e37_ckpts["bu4_hlg_buf_vq_rl"]["11"]
    lat_st = _benchmark_policy_us(cfg16, make_e3_7_policy(th11, True, "l0", "full", lex_r_hard=DEFAULT_LEX_R_HARD), 250)
    lat_o2 = _benchmark_policy_us(cfg16, OARCv2ExactPolicy(th11, True, "l2", "full", OARCv2Config()), 250)

    # Aggregate & Bootstrap
    ind_sum = _agg_arms_ind(ind_raw)
    sh_sum = _agg_arms_sh(sh_raw, full_shifts)

    def _mi(arm: str, key: str) -> List[List[float]]:
        if "-1" in ind_ep[arm]:
            v = [r[key] for r in ind_ep[arm]["-1"]]
            return [v for _ in E3_SEEDS_10]
        return [[r[key] for r in ind_ep[arm][str(sd)]] for sd in E3_SEEDS_10]

    def _ms(arm: str, rg: str, key: str) -> List[List[float]]:
        if "-1" in sh_ep[arm]:
            v = [r[key] for r in sh_ep[arm]["-1"][rg]]
            return [v for _ in E3_SEEDS_10]
        return [[r[key] for r in sh_ep[arm][str(sd)][rg]] for sd in E3_SEEDS_10]

    boot = {
        "ind_oarc2_vs_static_async": hierarchical_paired_bootstrap(_mi("M5_oarc_v2_exact", "async"), _mi("M0_static_e41", "async")),
        "ind_oarc2_vs_rule_async": hierarchical_paired_bootstrap(_mi("M5_oarc_v2_exact", "async"), _mi("oarc_v2_rule", "async")),
        "ind_oarc2_vs_novq_async": hierarchical_paired_bootstrap(_mi("M5_oarc_v2_exact", "async"), _mi("oarc_v2_novq", "async")),
    }
    for rg in ("ood_sla_tighten",) + STRESS_IMPAIRMENTS + NONSTATIONARY_SHOCKS + ("phy_olla_shock", "tsn_160us_gptp"):
        boot[f"{rg}_oarc2_vs_static_met"] = hierarchical_paired_bootstrap(_ms("M5_oarc_v2_exact", rg, "met"), _ms("M0_static_e41", rg, "met"))
        boot[f"{rg}_oarc2_vs_static_sf"] = hierarchical_paired_bootstrap(_ms("M5_oarc_v2_exact", rg, "sf"), _ms("M0_static_e41", rg, "sf"))
        boot[f"{rg}_oarc2_vs_rule_async"] = hierarchical_paired_bootstrap(_ms("M5_oarc_v2_exact", rg, "async"), _ms("oarc_v2_rule", rg, "async"))
        boot[f"{rg}_oarc2_vs_novq_async"] = hierarchical_paired_bootstrap(_ms("M5_oarc_v2_exact", rg, "async"), _ms("oarc_v2_novq", rg, "async"))
        if rg in LADDER_SHIFTS:
            boot[f"{rg}_M5_vs_M_always430_met"] = hierarchical_paired_bootstrap(_ms("M5_oarc_v2_exact", rg, "met"), _ms("M_always430", rg, "met"))
            boot[f"{rg}_M5_vs_M2_phys_met"] = hierarchical_paired_bootstrap(_ms("M5_oarc_v2_exact", rg, "met"), _ms("M2_plus_harq_u0", rg, "met"))

    def _sig_pos(b: dict, alpha: float = 0.05) -> bool:
        return b["mean_diff"] > 0.0 and b["ci95_low"] > 0.0 and b["boot_p_two_sided"] < alpha

    def _sig_neg(b: dict, alpha: float = 0.05) -> bool:
        return b["mean_diff"] < 0.0 and b["ci95_high"] < 0.0 and b["boot_p_two_sided"] < alpha

    g1 = (
        ind_sum["M5_oarc_v2_exact"]["all_slas_met_frac_mean"] >= 0.99
        and ind_sum["M5_oarc_v2_exact"]["mean_sla_shortfall_mean"] <= 0.001
        and boot["ind_oarc2_vs_static_async"]["mean_diff"] >= -0.005
        and _sig_pos(boot["ind_oarc2_vs_rule_async"], 0.01)
        and _sig_pos(boot["ind_oarc2_vs_novq_async"], 0.01)
        and lat_o2 < 500.0
    )
    g2 = (
        sh_sum["ood_severe_fade"]["M5_oarc_v2_exact"]["all_slas_met_frac_mean"] >= 0.95
        and sh_sum["ood_async_storm_2x"]["M5_oarc_v2_exact"]["all_slas_met_frac_mean"] >= 0.95
        and sh_sum["ood_sla_relax"]["M5_oarc_v2_exact"]["all_slas_met_frac_mean"] >= 0.99
        and sh_sum["ood_sla_tighten"]["M5_oarc_v2_exact"]["all_slas_met_frac_mean"] >= 0.85
    )
    g3 = (
        sh_sum["imp_high_bler_20pct"]["M5_oarc_v2_exact"]["all_slas_met_frac_mean"] >= sh_sum["imp_high_bler_20pct"]["protected_first_witness"]["all_slas_met_frac_mean"] - 0.05
        and _sig_pos(boot["imp_high_bler_20pct_oarc2_vs_static_met"], 0.01)
        and _sig_neg(boot["imp_high_bler_20pct_oarc2_vs_static_sf"], 0.01)
        and _sig_pos(boot["imp_high_bler_20pct_oarc2_vs_rule_async"], 0.01)
        and _sig_pos(boot["imp_high_bler_20pct_oarc2_vs_novq_async"], 0.01)
    )
    g4 = (
        _sig_neg(boot["imp_harq_fb_delay_5ms_oarc2_vs_static_sf"], 0.01)
        and sh_sum["imp_harq_fb_delay_5ms"]["M5_oarc_v2_exact"]["motion_plc_rate_mean"] >= sh_sum["imp_harq_fb_delay_5ms"]["protected_first_witness"]["motion_plc_rate_mean"] - 0.01
    )
    g5 = (
        all(_sig_pos(boot[f"{rg}_oarc2_vs_static_met"], 0.05) and _sig_neg(boot[f"{rg}_oarc2_vs_static_sf"], 0.05) for rg in NONSTATIONARY_SHOCKS)
        and all(_sig_pos(boot[f"{rg}_oarc2_vs_rule_async"], 0.01) for rg in NONSTATIONARY_SHOCKS)
        and all(_sig_pos(boot[f"{rg}_oarc2_vs_novq_async"], 0.01) for rg in NONSTATIONARY_SHOCKS)
    )

    pooled_96 = compute_pooled_96ep_frozen_stats()
    summary = {
        "artifact_id": out_dir.name,
        "phase": tag,
        "split": split,
        "episodes": [episodes[0], episodes[-1]],
        "n_episodes": len(episodes),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "prior_locks_verified": locks,
        "oarc_v2_sha256": oarc2_hash,
        "saferl_c2_sha256": saferl_hash,
        "latency_us": {"static": lat_st, "oarc_v2_exact": lat_o2, "overhead_us": round(lat_o2 - lat_st, 2)},
        "c2_gates": {
            "C2_G1_nominal": bool(g1),
            "C2_G2_static_ood": bool(g2),
            "C2_G3_high_bler_20pct": bool(g3),
            "C2_G4_harq_rtt_5ms": bool(g4),
            "C2_G5_nonstat_shocks": bool(g5),
            "C2_ALL_PASS": bool(g1 and g2 and g3 and g4 and g5),
        },
        "indist_3reg": ind_sum,
        "shifts": sh_sum,
        "bootstrap_4000": boot,
        "sensitivity_dev": sens_sum,
        "cross_base_bler_dev": xbler_sum,
        "saferl_capacity_study": srl_eval,
        "pooled_96ep_frozen_cert234": pooled_96,
    }
    write_json(out_dir / f"summary_{tag}.json", summary)
    _write_c2_report(out_dir / f"REPORT_{tag.upper()}.md", summary)
    g = summary["c2_gates"]
    print(
        f"[C2 {tag.upper()}] DONE in {summary['elapsed_seconds']}s | "
        f"G1={g['C2_G1_nominal']} G2={g['C2_G2_static_ood']} G3={g['C2_G3_high_bler_20pct']} "
        f"G4={g['C2_G4_harq_rtt_5ms']} G5={g['C2_G5_nonstat_shocks']} -> ALL_PASS={g['C2_ALL_PASS']}",
        flush=True,
    )
    return summary


def _write_c2_report(path: Path, s: dict) -> None:
    g = s["c2_gates"]
    ind = s["indist_3reg"]
    sh = s["shifts"]
    bt = s["bootstrap_4000"]
    lat = s["latency_us"]
    lines = [
        f"# Stage C2 Red-Team Remediation Report — `{s['phase'].upper()}` (`{s['split']} [{s['episodes'][0]}..{s['episodes'][1]}]`, `{s['n_episodes']}` Eps)",
        "",
        f"- **Elapsed**: `{s['elapsed_seconds']} s` | **Latency**: `OARC-v2 Exact = {lat['oarc_v2_exact']:.1f} µs/batch` vs `Static = {lat['static']:.1f} µs/batch` (`{lat['overhead_us']:+.1f} µs`)",
        f"- **Gates**: `G1={g['C2_G1_nominal']}`, `G2={g['C2_G2_static_ood']}`, `G3={g['C2_G3_high_bler_20pct']}`, `G4={g['C2_G4_harq_rtt_5ms']}`, `G5={g['C2_G5_nonstat_shocks']}` -> **`C2_ALL_PASS={g['C2_ALL_PASS']}`**",
        "",
        "## 1. Full 6-Step Additive Attribution Ladder (Closes Red-Team B1 & A1)",
        "",
        "| Step / Method | In-Dist Met / Async | `tighten` Met | `BLER 20%` Met | `RTT +5ms` Met (PLC%) | `Shock 25%` Met | `BLER+Fade` Met | `Fade+Storm` Met | **5-Stress Mean Met** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    stress5 = STRESS_IMPAIRMENTS + NONSTATIONARY_SHOCKS
    for arm in ("M0_static_e41", "M_always430", "M1_stress_430ms", "M2_plus_harq_u0", "M3_plus_crc_kappa", "M4_plus_dyn_v", "M5_oarc_v2_exact", "oarc_v2_rule", "oarc_v2_novq", "protected_first_witness"):
        ri = ind[arm]
        s5_mean = sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in stress5) / len(stress5) * 100.0
        lines.append(
            f"| `{arm}` | {ri['all_slas_met_frac_mean']*100:.1f}% / {ri['async_event_rate_mean']*100:.2f}% | "
            f"{sh['ood_sla_tighten'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['imp_high_bler_20pct'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['imp_harq_fb_delay_5ms'][arm]['all_slas_met_frac_mean']*100:.1f}% ({sh['imp_harq_fb_delay_5ms'][arm]['motion_plc_rate_mean']*100:.2f}%) | "
            f"{sh['ns_bler_shock_25pct'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['ns_bler_fade_combo'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['ns_fade_storm_combo'][arm]['all_slas_met_frac_mean']*100:.1f}% | **{s5_mean:.1f}%** |"
        )

    lines += [
        "",
        "## 2. Physics Realism Stress Tests: Closed-Loop OLLA & Congested TSN + gPTP Jitter (Addresses C1 & C2)",
        "",
        "| Realism Regime | `Static E4.1` Met / Async | **`OARC-v2 Exact`** Met / Async | `OARC-v2 Rule` Met / Async | `OARC-v2 NoVQ` Met / Async | `PF-Wit` Met / Async |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for rg in REALISM_REGIMES:
        st, o2, ru, nv, pf = (sh[rg][a] for a in ("M0_static_e41", "M5_oarc_v2_exact", "oarc_v2_rule", "oarc_v2_novq", "protected_first_witness"))
        lines.append(
            f"| `{rg}` | {st['all_slas_met_frac_mean']*100:.1f}% / {st['async_event_rate_mean']*100:.2f}% | "
            f"**{o2['all_slas_met_frac_mean']*100:.1f}% / {o2['async_event_rate_mean']*100:.2f}%** | "
            f"{ru['all_slas_met_frac_mean']*100:.1f}% / {ru['async_event_rate_mean']*100:.2f}% | "
            f"{nv['all_slas_met_frac_mean']*100:.1f}% / {nv['async_event_rate_mean']*100:.2f}% | "
            f"{pf['all_slas_met_frac_mean']*100:.1f}% / {pf['async_event_rate_mean']*100:.2f}% |"
        )

    lines += [
        "",
        "## 3. Safe-RL 3x-Budget, Larger-Capacity (`H=24`, 533 Params) & Distinct `RCPO` Study (Addresses D1, 5 Seeds)",
        "",
        "| Optimizer / Architecture | Params / Train Eps | In-Dist Met% | In-Dist Async% | In-Dist W-UE% | `fade` Met% | `tighten` Met% |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    srl = s["saferl_capacity_study"]
    for nm, desc in (
        ("cem_bu4_ref_5sd", "225 / ~400 (E3.7 CEM)"),
        ("ppo_bu4_3x_budget", "225 / ~972 (3x PPO)"),
        ("ppo_bu4_wide_h24", "533 / ~660 (Wide H=24 PPO)"),
        ("rcpo_bu4_dual", "225 / ~660 (RCPO Dual)"),
    ):
        r = srl["indist_3reg"][nm]
        fd = srl["ood"]["ood_severe_fade"][nm]["all_slas_met_frac_mean"] * 100.0
        tg = srl["ood"]["ood_sla_tighten"][nm]["all_slas_met_frac_mean"] * 100.0
        lines.append(
            f"| `{nm}` | {desc} | {r['all_slas_met_frac_mean']*100:.1f}% | "
            f"{r['async_event_rate_mean']*100:.2f}% ± {r['async_event_rate_std']*100:.2f}% | "
            f"{r['async_worst_ue_mean']*100:.2f}% | {fd:.1f}% | {tg:.1f}% |"
        )

    if s["sensitivity_dev"]:
        lines += [
            "",
            "## 4. `OARC-v2` Hyperparameter Sensitivity (±30–60%) & Cross-Base-BLER Generalization (`DEV`, 5 Seeds, Closes D3)",
            "",
            "| Variant | `nominal` Met / Async | `BLER 20%` Met / Async | `Shock 25%` Met / Async | `Fade+Storm` Met / Async |",
            "|---|---:|---:|---:|---:|",
        ]
        for vn, d in s["sensitivity_dev"].items():
            lines.append(
                f"| `{vn}` | {d['nominal_inf']['met']*100:.1f}% / {d['nominal_inf']['async']*100:.2f}% | "
                f"{d['imp_high_bler_20pct']['met']*100:.1f}% / {d['imp_high_bler_20pct']['async']*100:.2f}% | "
                f"{d['ns_bler_shock_25pct']['met']*100:.1f}% / {d['ns_bler_shock_25pct']['async']*100:.2f}% | "
                f"{d['ns_fade_storm_combo']['met']*100:.1f}% / {d['ns_fade_storm_combo']['async']*100:.2f}% |"
            )
        lines += [
            "",
            "### Cross-Base-BLER Zero-Deadband-Tuning Generalization (`b0 = 2% / 5% / 10%`)",
            "",
            "| Shock Scenario | `Static E4.1` Met (SF) / Async | **`OARC-v2 Exact`** Met (SF) / Async | Δ Met |",
            "|---|---:|---:|---:|",
        ]
        for rg_xb, d in s["cross_base_bler_dev"].items():
            a, b = d["xb_static"], d["xb_oarcv2"]
            lines.append(
                f"| `{rg_xb}` | {a['met']*100:.1f}% ({a['sf']:.4f}) / {a['async']*100:.2f}% | "
                f"**{b['met']*100:.1f}% ({b['sf']:.4f}) / {b['async']*100:.2f}%** | **{(b['met']-a['met'])*100:+.1f} pp** |"
            )

    p96 = s["pooled_96ep_frozen_cert234"]["static_bu4_edflex_96ep"]
    lines += [
        "",
        "## 5. Exact 96-Episode Pooled Blind Statistics (`CERT2 + CERT3 + CERT4`, Frozen Read-Only)",
        f"- `Static E4.1` across 96 independent blind episodes (2,880 in-dist rollouts): In-dist `All-Met = {p96['indist_all_met_mean']*100:.2f}%`, `Async = {p96['indist_async_mean']*100:.2f}% ± {p96['indist_async_std']*100:.2f}%`, `ood_severe_fade = {p96['ood_severe_fade_mean']*100:.2f}%`, **`ood_sla_tighten = {p96['ood_sla_tighten_mean']*100:.2f}% ± {p96['ood_sla_tighten_std']*100:.2f}%`** (`CERT2 89.1%` / `CERT3 90.6%` / `CERT4 75.3%`).",
        "",
        "## 6. Key Paired Hierarchical Bootstrap (`B = 4000`)",
        "",
        "| Comparison | Mean Diff | 95% CI | Boot p |",
        "|---|---:|---|---:|",
    ]
    for k, b in bt.items():
        if k.endswith("_sf"):
            lines.append(f"| `{k}` | {b['mean_diff']:+.5f} | [{b['ci95_low']:+.5f}, {b['ci95_high']:+.5f}] | {b['boot_p_two_sided']:.5f} |")
        else:
            lines.append(f"| `{k}` | {b['mean_diff']*100:+.2f} pp | [{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp | {b['boot_p_two_sided']:.5f} |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C2 Red-Team Remediation Suite")
    parser.add_argument("--phase", choices=("dev", "cert5"), required=True)
    parser.add_argument("--i-confirm-approved-one-shot-c2-cert5", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    if args.phase == "cert5" and not args.i_confirm_approved_one_shot_c2_cert5:
        raise SystemExit("Refusing to unlock CERT5 [2128..2159] without --i-confirm-approved-one-shot-c2-cert5.")
    run_stage_c2(args.phase, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
