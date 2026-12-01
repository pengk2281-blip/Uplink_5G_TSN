"""Stage C1 Runner: Online Adaptive Risk-Calibrated BU-DPP (OARC-BU-DPP) DEV & One-Shot Blind CERT4.

Strict Two-Phase Split Isolation:
- `--phase dev`: Evaluates ONLY on `DEV [1000..1015]` (`allow_cert=False`; `CERT4 [2096..2127]` HARD-LOCKED).
- `--phase cert4 --i-confirm-approved-one-shot-c1-cert4`: Verifies all 11 Stage E4 locks + 13 Stage E4.1
  locks + frozen `oarc_bu_dpp_v4.py` hash, then executes ONE-SHOT blind confirmation on brand-new untouched
  `CERT4 [2096..2127]` (`32` episodes = `2× DEV`, zero overlap with E4 `[2000..2031]`, E4.1 `[2032..2063]`,
  or E5 `[2064..2095]`).

Zero retraining of neural weights! Uses the EXACT frozen 10-seed `E3.7` checkpoints (`bu4_hlg_buf_vq_rl`
and `bu4_rl_no_vq_buf_train`) and `TRAIN`-selected `edflex_gvq_g1_h` symmetrically with `OARC`.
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
from r20_6g_tsn.hetero_vq.oarc_bu_dpp_v4 import (
    OARCBUHLGPolicy,
    OARCConfig,
    OARCRuleAdapter,
    build_nonstationary_scenario,
)
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES, _aggregate
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    ScalableEDFLexRuleAdapter,
    ScalableProtectedFirstWitness,
    make_impairment_cfg_and_channel,
)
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


C1_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_c1_oarc_20261126")
CERT4_EPISODES: Tuple[int, ...] = tuple(range(2096, 2128))  # 32 completely untouched blind episodes

STRESS_IMPAIRMENTS: Tuple[str, ...] = ("imp_high_bler_20pct", "imp_harq_fb_delay_5ms")
NONSTATIONARY_SHOCKS: Tuple[str, ...] = ("ns_bler_shock_25pct", "ns_bler_fade_combo", "ns_fade_storm_combo")
ALL_SHIFT_REGIMES: Tuple[str, ...] = OOD_REGIMES + STRESS_IMPAIRMENTS + NONSTATIONARY_SHOCKS


def _build_c1_arms(e37_ckpts: dict, ocfg: OARCConfig) -> List[Tuple[str, int, object]]:
    """Build 100% symmetric Stage C1 comparison & ablation arms (ZERO retraining)."""
    arms: List[Tuple[str, int, object]] = [
        ("protected_first_witness", -1, ScalableProtectedFirstWitness("protected_first_witness")),
        ("static_edflex_rule", -1, ScalableEDFLexRuleAdapter("static_edflex_rule")),
        ("oarc_edflex_rule", -1, OARCRuleAdapter("oarc_edflex_rule", ocfg)),
    ]
    ocfg_no_dynv = replace(ocfg, enable_dyn_v=False)
    ocfg_no_predcbf = replace(ocfg, enable_pred_cbf=False)
    for sd in E3_SEEDS_10:
        s = str(sd)
        th_vq = e37_ckpts["bu4_hlg_buf_vq_rl"][s]
        th_nv = e37_ckpts["bu4_rl_no_vq_buf_train"][s]
        arms.append(("static_bu4_edflex_e41", sd, make_e3_7_policy(th_vq, True, f"st_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD)))
        arms.append(("oarc_bu_dpp", sd, OARCBUHLGPolicy(th_vq, True, f"oarc_{sd}", "full", ocfg)))
        arms.append(("oarc_novq_rl", sd, OARCBUHLGPolicy(th_nv, False, f"onv_{sd}", "no_vq", ocfg, allow_lex_cbf_when_novq=True)))
        arms.append(("oarc_ab_no_dynv", sd, OARCBUHLGPolicy(th_vq, True, f"ondv_{sd}", "full", ocfg_no_dynv)))
        arms.append(("oarc_ab_no_predcbf", sd, OARCBUHLGPolicy(th_vq, True, f"onpc_{sd}", "full", ocfg_no_predcbf)))
    return arms


def _eval_c1_worker(
    args: Tuple[str, int, object, str, Tuple[int, ...], bool]
) -> Tuple[str, int, dict, List[dict], Dict[str, dict], Dict[str, List[dict]]]:
    arm, sd, pol, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()

    # 1. In-distribution 3 regimes
    by_rg: Dict[str, dict] = {}
    ind_eps: List[dict] = []
    for rg in IN_DIST_REGIMES:
        eps: List[EpisodeResult] = []
        for ep in episodes:
            cm = None
            cc = None
            so = -2.0 if rg == "harsh_clutter_inf" else 0.0
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode(split, ep, base_cfg)
            eps.append(run_episode(split, ep, base_cfg, pol, seed_cfg=seed_cfg, allow_cert=allow_cert, sinr_offset_db=so, custom_messages=cm, custom_channel=cc))  # type: ignore[arg-type]
        by_rg[rg] = _aggregate(eps, base_cfg.total_batches)
        for r in eps:
            ind_eps.append({
                "rg": rg, "ep": r.episode_id, "sf": r.sla_shortfall_sum,
                "met": 1.0 if r.all_protected_slas_met else 0.0,
                "async": r.class_timely_rate["async_event"],
                "wue": r.class_worst_ue_rate["async_event"],
                "p99": r.p99_e2e_delay_ms,
                "prb": r.prb_utilization,
            })
    ind_3reg = _avg_multidim_3reg(by_rg)

    # 2. All 9 Shift Regimes: 4 Static OOD + 2 Physical Impairments + 3 Non-Stationary Mid-Episode Shocks
    shift_agg: Dict[str, dict] = {}
    shift_eps: Dict[str, List[dict]] = {}
    for rg in ALL_SHIFT_REGIMES:
        eps = []
        tot_b = base_cfg.total_batches
        for ep in episodes:
            if rg in OOD_REGIMES:
                c_use, so = make_ood_config_and_sinr(rg, base_cfg)
                tot_b = c_use.total_batches
                eps.append(run_episode(split, ep, c_use, pol, seed_cfg=seed_cfg, allow_cert=allow_cert, sinr_offset_db=so))  # type: ignore[arg-type]
            elif rg in STRESS_IMPAIRMENTS:
                c_use, ch_use = make_impairment_cfg_and_channel(rg, split, ep)
                tot_b = c_use.total_batches
                eps.append(run_episode(split, ep, c_use, pol, seed_cfg=seed_cfg, allow_cert=allow_cert, custom_channel=ch_use))  # type: ignore[arg-type]
            else:
                c_use, m_use, ch_use = build_nonstationary_scenario(rg, split, ep)
                tot_b = c_use.total_batches
                eps.append(run_episode(split, ep, c_use, pol, seed_cfg=seed_cfg, allow_cert=allow_cert, custom_messages=m_use, custom_channel=ch_use))  # type: ignore[arg-type]
        shift_agg[rg] = _aggregate(eps, tot_b)
        shift_eps[rg] = [
            {
                "ep": r.episode_id, "sf": r.sla_shortfall_sum,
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

    return arm, sd, ind_3reg, ind_eps, shift_agg, shift_eps


def run_stage_c1_phase(
    phase: str,
    out_dir: Path = C1_OUT_DIR,
    max_workers: int = 8,
    ocfg: OARCConfig = OARCConfig(),
) -> dict:
    t0 = time.perf_counter()
    verify_locked_artifacts()
    e41_hashes = verify_e4_1_locks()
    oarc_hash = sha256_file(Path("r20_6g_tsn/hetero_vq/oarc_bu_dpp_v4.py"))
    e37_ckpts = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]

    if phase == "dev":
        split, episodes, allow_cert = "dev", DEV_EPISODES, False
        tag = "dev"
    elif phase == "cert4":
        split, episodes, allow_cert = "cert", CERT4_EPISODES, True
        tag = "cert4"
    else:
        raise ValueError(f"unknown phase={phase!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"c1_{tag}_raw.json"
    if cache_path.exists():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        ind_raw, ind_ep, sh_raw, sh_ep = saved["ind_raw"], saved["ind_ep"], saved["sh_raw"], saved["sh_ep"]
        print(f"[C1 {tag.upper()}] Loaded cached raw results.", flush=True)
    else:
        arms = _build_c1_arms(e37_ckpts, ocfg)
        jobs = [(arm, sd, pol, split, episodes, allow_cert) for arm, sd, pol in arms]
        ind_raw, ind_ep, sh_raw, sh_ep = {}, {}, {}, {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, i3, ie, sa, se in pool.map(_eval_c1_worker, jobs):
                ind_raw.setdefault(arm, {})[str(sd)] = i3
                ind_ep.setdefault(arm, {})[str(sd)] = ie
                sh_raw.setdefault(arm, {})[str(sd)] = sa
                sh_ep.setdefault(arm, {})[str(sd)] = se
        write_json(cache_path, {"ind_raw": ind_raw, "ind_ep": ind_ep, "sh_raw": sh_raw, "sh_ep": sh_ep})
        print(f"[C1 {tag.upper()}] Evaluated {len(jobs)} arm-seeds across 12 regimes ({len(episodes)} eps each) in {time.perf_counter() - t0:.1f}s.", flush=True)

    # Pure latency overhead benchmark of OARC vs Static
    cfg16 = make_v4_cell_config()
    th11 = e37_ckpts["bu4_hlg_buf_vq_rl"]["11"]
    lat_static = _benchmark_policy_us(cfg16, make_e3_7_policy(th11, True, "l_st", "full", lex_r_hard=DEFAULT_LEX_R_HARD), 250)
    lat_oarc = _benchmark_policy_us(cfg16, OARCBUHLGPolicy(th11, True, "l_oa", "full", ocfg), 250)

    # Aggregate summary & paired hierarchical bootstrap (B = 4000)
    m3_keys = ("mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "vision_sensor_rate", "async_event_rate", "async_worst_ue", "p99_e2e_delay_ms", "prb_utilization")
    mo_keys = ("mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "vision_sensor_rate", "async_event_rate", "async_event_worst_ue", "p99_e2e_delay_ms", "prb_utilization")

    ind_sum = {}
    for arm, sdm in ind_raw.items():
        recs = list(sdm.values())
        ind_sum[arm] = {f"{k}_mean": round(_mean_std([r[k] for r in recs])[0], 5) for k in m3_keys}
        ind_sum[arm].update({f"{k}_std": round(_mean_std([r[k] for r in recs])[1], 5) for k in m3_keys})

    sh_sum: Dict[str, Dict[str, dict]] = {rg: {} for rg in ALL_SHIFT_REGIMES}
    for rg in ALL_SHIFT_REGIMES:
        for arm, sdm in sh_raw.items():
            recs = [v[rg] for v in sdm.values()]
            sh_sum[rg][arm] = {f"{k}_mean": round(_mean_std([r[k] for r in recs])[0], 5) for k in mo_keys}
            sh_sum[rg][arm].update({f"{k}_std": round(_mean_std([r[k] for r in recs])[1], 5) for k in mo_keys})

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
        "ind_oarc_vs_static_async": hierarchical_paired_bootstrap(_mi("oarc_bu_dpp", "async"), _mi("static_bu4_edflex_e41", "async")),
        "ind_oarc_vs_static_met": hierarchical_paired_bootstrap(_mi("oarc_bu_dpp", "met"), _mi("static_bu4_edflex_e41", "met")),
        "ind_oarc_vs_oarc_rule_async": hierarchical_paired_bootstrap(_mi("oarc_bu_dpp", "async"), _mi("oarc_edflex_rule", "async")),
        "ind_oarc_vs_oarc_novq_async": hierarchical_paired_bootstrap(_mi("oarc_bu_dpp", "async"), _mi("oarc_novq_rl", "async")),
    }
    for rg in ("ood_sla_tighten", "imp_high_bler_20pct", "imp_harq_fb_delay_5ms", "ns_bler_shock_25pct", "ns_bler_fade_combo", "ns_fade_storm_combo"):
        boot[f"{rg}_oarc_vs_static_met"] = hierarchical_paired_bootstrap(_ms("oarc_bu_dpp", rg, "met"), _ms("static_bu4_edflex_e41", rg, "met"))
        boot[f"{rg}_oarc_vs_static_sf"] = hierarchical_paired_bootstrap(_ms("oarc_bu_dpp", rg, "sf"), _ms("static_bu4_edflex_e41", rg, "sf"))
        boot[f"{rg}_oarc_vs_oarc_rule_async"] = hierarchical_paired_bootstrap(_ms("oarc_bu_dpp", rg, "async"), _ms("oarc_edflex_rule", rg, "async"))
        boot[f"{rg}_oarc_vs_oarc_novq_async"] = hierarchical_paired_bootstrap(_ms("oarc_bu_dpp", rg, "async"), _ms("oarc_novq_rl", rg, "async"))

    # Pre-registered Stage C1 Verification Gates (Zero nominal degradation + decisive non-stationary rescue + beats OARC-Rule & OARC-NoVQ)
    def _sig_pos(b: dict, alpha: float = 0.05) -> bool:
        return b["mean_diff"] > 0.0 and b["ci95_low"] > 0.0 and b["boot_p_two_sided"] < alpha

    def _sig_neg(b: dict, alpha: float = 0.05) -> bool:
        return b["mean_diff"] < 0.0 and b["ci95_high"] < 0.0 and b["boot_p_two_sided"] < alpha

    c1_g1_nom = (
        ind_sum["oarc_bu_dpp"]["all_slas_met_frac_mean"] >= 0.99
        and ind_sum["oarc_bu_dpp"]["mean_sla_shortfall_mean"] <= 0.001
        and boot["ind_oarc_vs_static_async"]["mean_diff"] >= -0.005  # <= 0.5 pp nominal cost
        and _sig_pos(boot["ind_oarc_vs_oarc_rule_async"], 0.01)
        and _sig_pos(boot["ind_oarc_vs_oarc_novq_async"], 0.01)
        and lat_oarc < 500.0
    )
    c1_g2_static_ood = (
        sh_sum["ood_severe_fade"]["oarc_bu_dpp"]["all_slas_met_frac_mean"] >= 0.95
        and sh_sum["ood_async_storm_2x"]["oarc_bu_dpp"]["all_slas_met_frac_mean"] >= 0.95
        and sh_sum["ood_sla_relax"]["oarc_bu_dpp"]["all_slas_met_frac_mean"] >= 0.99
        and sh_sum["ood_sla_tighten"]["oarc_bu_dpp"]["all_slas_met_frac_mean"] >= 0.85
    )
    c1_g3_bler_rescue = (
        sh_sum["imp_high_bler_20pct"]["oarc_bu_dpp"]["all_slas_met_frac_mean"] >= sh_sum["imp_high_bler_20pct"]["protected_first_witness"]["all_slas_met_frac_mean"] - 0.05
        and _sig_pos(boot["imp_high_bler_20pct_oarc_vs_static_met"], 0.01)
        and _sig_neg(boot["imp_high_bler_20pct_oarc_vs_static_sf"], 0.01)
        and _sig_pos(boot["imp_high_bler_20pct_oarc_vs_oarc_rule_async"], 0.01)
        and _sig_pos(boot["imp_high_bler_20pct_oarc_vs_oarc_novq_async"], 0.01)
    )
    c1_g4_rtt_cap = (
        _sig_neg(boot["imp_harq_fb_delay_5ms_oarc_vs_static_sf"], 0.01)
        and sh_sum["imp_harq_fb_delay_5ms"]["oarc_bu_dpp"]["motion_plc_rate_mean"] >= sh_sum["imp_harq_fb_delay_5ms"]["protected_first_witness"]["motion_plc_rate_mean"] - 0.01
    )
    c1_g5_nonstat = (
        all(_sig_pos(boot[f"{rg}_oarc_vs_static_met"], 0.05) and _sig_neg(boot[f"{rg}_oarc_vs_static_sf"], 0.05) for rg in NONSTATIONARY_SHOCKS)
        and all(_sig_pos(boot[f"{rg}_oarc_vs_oarc_rule_async"], 0.01) for rg in NONSTATIONARY_SHOCKS)
        and all(_sig_pos(boot[f"{rg}_oarc_vs_oarc_novq_async"], 0.01) for rg in NONSTATIONARY_SHOCKS)
    )

    summary = {
        "artifact_id": out_dir.name,
        "phase": tag,
        "split": split,
        "episodes": [episodes[0], episodes[-1]],
        "n_episodes": len(episodes),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "oarc_module_sha256": oarc_hash,
        "verified_e4_1_locks_count": len(e41_hashes),
        "latency_us": {"static_bu4_edflex": lat_static, "oarc_bu_dpp": lat_oarc, "overhead_us": round(lat_oarc - lat_static, 2)},
        "c1_gates": {
            "C1_G1_nominal_zero_degrad_and_beats_oarc_baselines": bool(c1_g1_nom),
            "C1_G2_static_ood_preserved": bool(c1_g2_static_ood),
            "C1_G3_high_bler_20pct_rescue_and_async_dominance": bool(c1_g3_bler_rescue),
            "C1_G4_harq_rtt_5ms_reaches_physical_ceiling": bool(c1_g4_rtt_cap),
            "C1_G5_nonstationary_mid_episode_shocks": bool(c1_g5_nonstat),
            "C1_ALL_PASS": bool(c1_g1_nom and c1_g2_static_ood and c1_g3_bler_rescue and c1_g4_rtt_cap and c1_g5_nonstat),
        },
        "indist_3reg": ind_sum,
        "shifts": sh_sum,
        "bootstrap_4000": boot,
    }
    write_json(out_dir / f"summary_{tag}.json", summary)
    _write_c1_report(out_dir / f"REPORT_{tag.upper()}.md", summary)
    g = summary["c1_gates"]
    print(
        f"[C1 {tag.upper()}] DONE in {summary['elapsed_seconds']}s | "
        f"G1={g['C1_G1_nominal_zero_degrad_and_beats_oarc_baselines']} G2={g['C1_G2_static_ood_preserved']} "
        f"G3={g['C1_G3_high_bler_20pct_rescue_and_async_dominance']} G4={g['C1_G4_harq_rtt_5ms_reaches_physical_ceiling']} "
        f"G5={g['C1_G5_nonstationary_mid_episode_shocks']} -> ALL_PASS={g['C1_ALL_PASS']}",
        flush=True,
    )
    return summary


def _write_c1_report(path: Path, s: dict) -> None:
    g = s["c1_gates"]
    ind = s["indist_3reg"]
    sh = s["shifts"]
    bt = s["bootstrap_4000"]
    lat = s["latency_us"]
    lines = [
        f"# Stage C1 `OARC-BU-DPP` Validation Report — `{s['phase'].upper()}` (`{s['split']} [{s['episodes'][0]}..{s['episodes'][1]}]`, `{s['n_episodes']}` Eps)",
        "",
        f"- **Elapsed**: `{s['elapsed_seconds']} s` | **Zero Retraining** (exact frozen 10-seed `E3.7` checkpoints) | **Latency**: `OARC-BU-DPP = {lat['oarc_bu_dpp']:.1f} µs/batch` vs `Static E4.1 = {lat['static_bu4_edflex']:.1f} µs/batch` (`{lat['overhead_us']:+.1f} µs` overhead)",
        f"- **C1 Gates**: `G1(Nom)={g['C1_G1_nominal_zero_degrad_and_beats_oarc_baselines']}`, `G2(StaticOOD)={g['C1_G2_static_ood_preserved']}`, `G3(BLER20%)={g['C1_G3_high_bler_20pct_rescue_and_async_dominance']}`, `G4(RTT+5ms)={g['C1_G4_harq_rtt_5ms_reaches_physical_ceiling']}`, `G5(NonStatShocks)={g['C1_G5_nonstationary_mid_episode_shocks']}` -> **`C1_ALL_PASS={g['C1_ALL_PASS']}`**",
        "",
        "## 1. In-Distribution 3-Regime Summary (Verify Zero Nominal Sacrifice)",
        "",
        "| Method | All-Met% | SF | PLC% | Vision% | Async% | W-UE% | P99 (ms) | PRB% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm in ("protected_first_witness", "static_edflex_rule", "oarc_edflex_rule", "oarc_novq_rl", "static_bu4_edflex_e41", "oarc_ab_no_dynv", "oarc_ab_no_predcbf", "oarc_bu_dpp"):
        r = ind[nm]
        lines.append(
            f"| `{nm}` | {r['all_slas_met_frac_mean']*100:.1f}% | {r['mean_sla_shortfall_mean']:.4f} | "
            f"{r['motion_plc_rate_mean']*100:.2f}% | {r['vision_sensor_rate_mean']*100:.2f}% | "
            f"{r['async_event_rate_mean']*100:.2f}% ± {r['async_event_rate_std']*100:.2f}% | "
            f"{r['async_worst_ue_mean']*100:.2f}% | {r['p99_e2e_delay_ms_mean']:.2f} | {r['prb_utilization_mean']*100:.1f}% |"
        )

    lines += [
        "",
        "## 2. All 9 Shift Regimes: Static OOD (4) + Physical Impairments (2) + Non-Stationary Mid-Episode Shocks (3)",
        "",
        "| Regime | `Static E4.1` Met (SF) / Async | **`OARC-BU-DPP`** Met (SF) / Async | `OARC-NoDynV` Met | `OARC-NoPredCBF` Met | `OARC-Rule` Met / Async | `OARC-NoVQ` Met / Async | `PF-Wit` Met / Async | Δ Met (OARC-Static) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rg in ALL_SHIFT_REGIMES:
        st = sh[rg]["static_bu4_edflex_e41"]
        oa = sh[rg]["oarc_bu_dpp"]
        nd = sh[rg]["oarc_ab_no_dynv"]
        np_ = sh[rg]["oarc_ab_no_predcbf"]
        ru = sh[rg]["oarc_edflex_rule"]
        nv = sh[rg]["oarc_novq_rl"]
        pf = sh[rg]["protected_first_witness"]
        dm = (oa["all_slas_met_frac_mean"] - st["all_slas_met_frac_mean"]) * 100.0
        lines.append(
            f"| `{rg}` | {st['all_slas_met_frac_mean']*100:.1f}% ({st['mean_sla_shortfall_mean']:.4f}) / {st['async_event_rate_mean']*100:.2f}% | "
            f"**{oa['all_slas_met_frac_mean']*100:.1f}%** ({oa['mean_sla_shortfall_mean']:.4f}) / **{oa['async_event_rate_mean']*100:.2f}%** | "
            f"{nd['all_slas_met_frac_mean']*100:.1f}% | {np_['all_slas_met_frac_mean']*100:.1f}% | "
            f"{ru['all_slas_met_frac_mean']*100:.1f}% / {ru['async_event_rate_mean']*100:.2f}% | "
            f"{nv['all_slas_met_frac_mean']*100:.1f}% / {nv['async_event_rate_mean']*100:.2f}% | "
            f"{pf['all_slas_met_frac_mean']*100:.1f}% / {pf['async_event_rate_mean']*100:.2f}% | "
            f"**{dm:+.1f} pp** |"
        )

    lines += ["", "## 3. Paired Hierarchical Bootstrap (`B = 4000`)", "", "| Comparison | Mean Diff | 95% CI | Boot p |", "|---|---:|---|---:|"]
    for k, b in bt.items():
        if k.endswith("_sf"):
            lines.append(f"| `{k}` | {b['mean_diff']:+.5f} | [{b['ci95_low']:+.5f}, {b['ci95_high']:+.5f}] | {b['boot_p_two_sided']:.5f} |")
        else:
            lines.append(f"| `{k}` | {b['mean_diff']*100:+.2f} pp | [{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp | {b['boot_p_two_sided']:.5f} |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C1 OARC-BU-DPP Validation & Blind CERT4 Confirmation")
    parser.add_argument("--phase", choices=("dev", "cert4"), required=True)
    parser.add_argument("--i-confirm-approved-one-shot-c1-cert4", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    if args.phase == "cert4" and not args.i_confirm_approved_one_shot_c1_cert4:
        raise SystemExit("Refusing to unlock CERT4 [2096..2127] without --i-confirm-approved-one-shot-c1-cert4.")
    run_stage_c1_phase(args.phase, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
