"""P2 Final Blind Confirmation Suite — Mainline B (`CERT14 [2640..2703]`, Full `N = 64`).

Strictly executes locked `PROTOCOL_P2.md` (approved by user `2026-11-30 10:33:58+08:00`):
  - Fresh disjoint blind slice `CERT14 [2640..2703]` (`N = 64`; CF sub-slice `[2640..2671]`, `N = 32`);
  - ZERO retraining; verifies SHA-256 of all 3 pre-trained checkpoint bundles and all `83/83` prior
    frozen SHA-256 locks before running a single `CERT14` episode;
  - Uses bit-exact `FastOARCv3Scheduler` for MLP `OARC-DynV` arms;
  - Persists 4 incremental JSON caches so zero completed work can ever be lost;
  - Evaluates 4 Primary Confirmatory Tests (`Gate_P2_Primary`) and 6 Secondary Mechanism/Credibility
    Tests (`Gate_P2_Secondary_Mechanism`) with within-family Holm-Bonferroni (`FWER <= 0.05`);
  - Generates `summary_p2_cert14.json`, `REPORT_P2_CERT14.md`, 4 layout-verified SVG figures,
    and `P2_CERT14_SHA256_LOCK.json`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.c3_realism_and_baselines_v4 import make_pure_sla_tighten_cfg
from r20_6g_tsn.hetero_vq.config import (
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
)
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_impairment_cfg_and_channel
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import (
    _agg_arms,
    _agg_shifts,
    _cluster_ind_by_ep,
)
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import (
    C5_OARC_DYNV_R2_CFG,
    C5_OARC_DYNV_R3_CFG,
    C5_STATIC_R5_CFG,
    C5_STRESS_3,
)
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import (
    _apply_holm_inplace,
    clustered_paired_bootstrap_es,
)
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import (
    C7_OARC_DYNV_R4_CFG,
    C7_OARC_DYNV_R5_CFG,
)
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import (
    C8_SHIFTS,
    _c8_main_worker,
    compute_miss_consequence_breakdown,
)
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.std_rl.fast_oarc_kernel import FastOARCv3Scheduler
from r20_6g_tsn.std_rl.p1_3_4_credibility_and_generalization import (
    AsyncOnlyEDFCeilingPolicy,
    _agg_scenario_dict,
    _eval_single_scenario_worker,
    compute_exogenous_grant_capacity_bound,
    make_load_scaled_cfg,
)
from r20_6g_tsn.std_rl.p1_linear_and_hybrid import (
    HybridCGSlackAwareTunedEDFPolicy,
    HybridCGStrictTunedEDFPolicy,
    HybridSlackCounterfactualAuditPolicy,
    LinearCounterfactualAuditPolicy,
    LinearIndexOARCPolicy,
)
from r20_6g_tsn.std_rl.p1_mainline_b_backbone import P1B1_BUNDLE
from r20_6g_tsn.std_rl.run_p1_1_2_study import (
    NO_BBF_RAW_CFG,
    P1_TRAIN_BUNDLE,
    verify_all_83_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.stage_v45_stdrl_successor import V45_SEEDS_5


P2_OUT_DIR = Path("r20_6g_tsn/artifacts/p2_mainline_b_final_cert14_20261130")
E37_CKPT_PATH = E3_7_OUT_DIR / "e3_7_checkpoints.json"

# Strictly disjoint blind confirmation slice (`CERT1..13` used [2000..2639])
CERT14_EPISODES: Tuple[int, ...] = tuple(range(2640, 2704))
CERT14_CF32_EPISODES: Tuple[int, ...] = tuple(range(2640, 2672))

LOCKED_CHECKPOINT_SHA256: Dict[Path, str] = {
    P1B1_BUNDLE: "2636c619e2eaae0942f3977edb4cc6945a013c484b7f99d25a9381c5f1ad69c5",
    P1_TRAIN_BUNDLE: "d04fe28189a623b70e5fbe54b91731ed0896819d7e04abcb1d7cc4364cc98c0a",
    E37_CKPT_PATH: "a3bb3a663662d800b66e3412025118560106f8d0bf779cc9797b3cbc81c51dac",
}


def verify_p2_checkpoint_hashes() -> Dict[str, str]:
    """Verify exact SHA-256 hashes of all 3 frozen pre-trained checkpoint bundles."""
    verified: Dict[str, str] = {}
    for path, expected in LOCKED_CHECKPOINT_SHA256.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing locked checkpoint bundle: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"Checkpoint SHA-256 mismatch for {path}: got {actual}, expected {expected}")
        verified[path.as_posix()] = actual
    return verified


# ---------------------------------------------------------------------------
# 1. Explicit-`allow_cert` Panel 2 Workers (Raw No-BBF & Counterfactual Audit)
# ---------------------------------------------------------------------------

def _p2_raw_indist_worker(args):
    """Evaluate raw barrier-free (`No-BBF`, `r_min=-1, DynV=False`) In-Distribution performance."""
    arm, sd, pol, split, episodes, allow_cert = args
    cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    seed_cfg = SeedSplitConfig()
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    ep_rows: Dict[str, dict] = {}
    mets, sfs, asys, wues = [], [], [], []
    for ep in episodes:
        r_mets, r_sfs, r_asys, r_wues = [], [], [], []
        for rg in regimes:
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode(split, ep, cfg)
            res = run_episode(split, ep, cfg, pol, seed_cfg, allow_cert, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            m = 1.0 if res.all_protected_slas_met else 0.0
            r_mets.append(m)
            r_sfs.append(res.sla_shortfall_sum)
            r_asys.append(res.class_timely_rate["async_event"])
            r_wues.append(res.class_worst_ue_rate["async_event"])
            mets.append(m)
            sfs.append(res.sla_shortfall_sum)
            asys.append(res.class_timely_rate["async_event"])
            wues.append(res.class_worst_ue_rate["async_event"])
        ep_rows[str(ep)] = {
            "all_met": sum(r_mets) / 3.0,
            "sf": sum(r_sfs) / 3.0,
            "async": sum(r_asys) / 3.0,
            "wue": sum(r_wues) / 3.0,
        }
    n = float(len(mets))
    return arm, sd, {
        "all_met": sum(mets) / n,
        "sf": sum(sfs) / n,
        "async": sum(asys) / n,
        "wue": sum(wues) / n,
    }, ep_rows


def _p2_cf_audit_worker(args):
    """Bit-exact counterfactual barrier/DynV override audit with explicit `allow_cert`."""
    arm, sd, pol, regime, split, episodes, allow_cert = args
    base_cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    seed_cfg = SeedSplitConfig()
    acc: Dict[str, float] = {}
    for ep in episodes:
        if regime == "nominal_inf":
            cfg, cc = base_cfg, None
        elif regime == "imp_high_bler_20pct":
            cfg, cc = make_impairment_cfg_and_channel("imp_high_bler_20pct", split, ep)
        elif regime == "ood_sla_tighten_pure":
            cfg, cc = make_pure_sla_tighten_cfg(base_cfg), None
        else:
            raise ValueError(f"unknown cf regime={regime!r}")
        run_episode(split, ep, cfg, pol, seed_cfg, allow_cert, custom_channel=cc)
        rates = pol.summary_rates()
        for k, v in rates.items():
            acc[k] = acc.get(k, 0.0) + float(v)
    n = float(len(episodes))
    return arm, regime, sd, {k: v / n for k, v in acc.items()}


# ---------------------------------------------------------------------------
# 2. Panel Policy & Job Builders (Bit-Exact `FastOARCv3Scheduler`)
# ---------------------------------------------------------------------------

def _build_panel1_jobs(
    b1_bundle: dict,
    p1_bundle: dict,
    ckpts_e37: dict,
    seeds: Sequence[int],
    split: str,
    episodes: Tuple[int, ...],
    allow_cert: bool,
) -> List[tuple]:
    """Panel 1: Main Table I & Fig. 2 4-knob Pareto suite (171 jobs on 10 seeds)."""
    jobs: List[tuple] = [
        ("CG_Type1_PF", -1, CGType1PFBaseline("cg_type1_pf"), C8_SHIFTS, split, episodes, allow_cert),
    ]
    asym_ck = b1_bundle["checkpoints"]["asym_credit"]
    sh_ck = b1_bundle["checkpoints"]["shield_in_loop_r5"]
    rd_ck = p1_bundle["checkpoints"]["learned_rd"]
    cem_ck = ckpts_e37["bu4_hlg_buf_vq_rl"]
    lin_ck = p1_bundle["checkpoints"]["linear_idx_cem"]
    hsl_ck = p1_bundle["checkpoints"]["hybrid_cg_slack_edf"]
    hst_ck = p1_bundle["checkpoints"]["hybrid_cg_strict_edf"]

    for sd in seeds:
        s = str(sd)
        # 4-knob curves for Mainline B Proposed, Learned_RD, and ShieldInLoop_r5
        for pref, ck in (("AsymCredit", asym_ck), ("Learned_RD", rd_ck), ("ShieldInLoop_r5", sh_ck)):
            th = ck[s]
            jobs.append((f"{pref}_r5", sd, FastOARCv3Scheduler(th, True, f"{pref}_r5_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append((f"{pref}_r3", sd, FastOARCv3Scheduler(th, True, f"{pref}_r3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))
            jobs.append((f"{pref}_r4", sd, FastOARCv3Scheduler(th, True, f"{pref}_r4_{sd}", "full", C7_OARC_DYNV_R4_CFG), C5_STRESS_3, split, episodes, allow_cert))
            jobs.append((f"{pref}_r2", sd, FastOARCv3Scheduler(th, True, f"{pref}_r2_{sd}", "full", C5_OARC_DYNV_R2_CFG), C5_STRESS_3, split, episodes, allow_cert))

        # Static-Utility Ablation (`w/o DynV`) at r=5
        jobs.append(("AsymCredit_Static_r5", sd, FastOARCv3Scheduler(asym_ck[s], True, f"asym_st5_{sd}", "full", C5_STATIC_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
        # Equal-budget Baselines at r=5
        jobs.append(("CEM_MLP_r5", sd, FastOARCv3Scheduler(cem_ck[s], True, f"cem_r5_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
        jobs.append(("LinearIdx_CEM_r5", sd, LinearIndexOARCPolicy(lin_ck[s], f"lin_r5_{sd}", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
        jobs.append(("Hybrid_CG_Slack_EDF_r5", sd, HybridCGSlackAwareTunedEDFPolicy(hsl_ck[s], f"hsl_r5_{sd}", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
        jobs.append(("Hybrid_CG_Strict_EDF", sd, HybridCGStrictTunedEDFPolicy(hst_ck[s], f"hst_{sd}"), C8_SHIFTS, split, episodes, allow_cert))
    return jobs


def _build_panel2_jobs(
    b1_bundle: dict,
    p1_bundle: dict,
    ckpts_e37: dict,
    seeds: Sequence[int],
    cf_seeds: Sequence[int],
    split: str,
    episodes: Tuple[int, ...],
    cf_episodes: Tuple[int, ...],
    allow_cert: bool,
) -> Tuple[List[tuple], List[tuple]]:
    """Panel 2: Barrier-free Raw No-BBF (60 jobs) + Counterfactual Override Audit (120 jobs)."""
    asym_ck = b1_bundle["checkpoints"]["asym_credit"]
    sh_ck = b1_bundle["checkpoints"]["shield_in_loop_r5"]
    rd_ck = p1_bundle["checkpoints"]["learned_rd"]
    cem_ck = ckpts_e37["bu4_hlg_buf_vq_rl"]
    lin_ck = p1_bundle["checkpoints"]["linear_idx_cem"]
    hsl_ck = p1_bundle["checkpoints"]["hybrid_cg_slack_edf"]

    raw_jobs: List[tuple] = []
    for sd in seeds:
        s = str(sd)
        for pref, ck in (("AsymCredit", asym_ck), ("Learned_RD", rd_ck), ("ShieldInLoop_r5", sh_ck), ("CEM_MLP", cem_ck)):
            raw_jobs.append((f"{pref}_Raw", sd, FastOARCv3Scheduler(ck[s], True, f"raw_{pref}_{sd}", "full", NO_BBF_RAW_CFG), split, episodes, allow_cert))
        raw_jobs.append(("LinearIdx_CEM_Raw", sd, LinearIndexOARCPolicy(lin_ck[s], f"raw_lin_{sd}", NO_BBF_RAW_CFG), split, episodes, allow_cert))
        raw_jobs.append(("Hybrid_CG_Slack_EDF_Raw", sd, HybridCGSlackAwareTunedEDFPolicy(hsl_ck[s], f"raw_hsl_{sd}", NO_BBF_RAW_CFG), split, episodes, allow_cert))

    cf_regs = ("nominal_inf", "imp_high_bler_20pct", "ood_sla_tighten_pure")
    cf_jobs: List[tuple] = []
    for sd in cf_seeds:
        s = str(sd)
        for rg in cf_regs:
            cf_jobs.append(("AsymCredit_r5", sd, CounterfactualAuditPolicy(asym_ck[s], f"cf5_asym_{sd}", C7_OARC_DYNV_R5_CFG), rg, split, cf_episodes, allow_cert))
            cf_jobs.append(("AsymCredit_r3", sd, CounterfactualAuditPolicy(asym_ck[s], f"cf3_asym_{sd}", C5_OARC_DYNV_R3_CFG), rg, split, cf_episodes, allow_cert))
            cf_jobs.append(("Learned_RD_r5", sd, CounterfactualAuditPolicy(rd_ck[s], f"cf5_rd_{sd}", C7_OARC_DYNV_R5_CFG), rg, split, cf_episodes, allow_cert))
            cf_jobs.append(("ShieldInLoop_r5_r5", sd, CounterfactualAuditPolicy(sh_ck[s], f"cf5_sh_{sd}", C7_OARC_DYNV_R5_CFG), rg, split, cf_episodes, allow_cert))
            cf_jobs.append(("ShieldInLoop_r5_r3", sd, CounterfactualAuditPolicy(sh_ck[s], f"cf3_sh_{sd}", C5_OARC_DYNV_R3_CFG), rg, split, cf_episodes, allow_cert))
            cf_jobs.append(("CEM_MLP_r5", sd, CounterfactualAuditPolicy(cem_ck[s], f"cf5_cem_{sd}", C7_OARC_DYNV_R5_CFG), rg, split, cf_episodes, allow_cert))
            cf_jobs.append(("LinearIdx_CEM_r5", sd, LinearCounterfactualAuditPolicy(lin_ck[s], f"cf5_lin_{sd}", C7_OARC_DYNV_R5_CFG), rg, split, cf_episodes, allow_cert))
            cf_jobs.append(("Hybrid_CG_Slack_EDF_r5", sd, HybridSlackCounterfactualAuditPolicy(hsl_ck[s], f"cf5_hsl_{sd}", C7_OARC_DYNV_R5_CFG), rg, split, cf_episodes, allow_cert))
    return raw_jobs, cf_jobs


def _build_p34_arm_policies(b1_bundle: dict, p1_bundle: dict, seeds: Sequence[int]) -> List[Tuple[str, int, object]]:
    """Build the 9-arm credibility/generalization suite using bit-exact `FastOARCv3Scheduler`."""
    out: List[Tuple[str, int, object]] = []
    asym_ck = b1_bundle["checkpoints"]["asym_credit"]
    sh_ck = b1_bundle["checkpoints"]["shield_in_loop_r5"]
    rd_ck = p1_bundle["checkpoints"]["learned_rd"]
    lin_ck = p1_bundle["checkpoints"]["linear_idx_cem"]
    hsl_ck = p1_bundle["checkpoints"]["hybrid_cg_slack_edf"]
    hst_ck = p1_bundle["checkpoints"]["hybrid_cg_strict_edf"]

    for sd in seeds:
        s = str(sd)
        out.append(("AsymCredit_r5", sd, FastOARCv3Scheduler(asym_ck[s], True, f"asym_r5_{sd}", "full", C7_OARC_DYNV_R5_CFG)))
        out.append(("AsymCredit_Static_r5", sd, FastOARCv3Scheduler(asym_ck[s], True, f"asym_st5_{sd}", "full", C5_STATIC_R5_CFG)))
        out.append(("AsymCredit_r3", sd, FastOARCv3Scheduler(asym_ck[s], True, f"asym_r3_{sd}", "full", C5_OARC_DYNV_R3_CFG)))
        out.append(("Learned_RD_r5", sd, FastOARCv3Scheduler(rd_ck[s], True, f"rd_r5_{sd}", "full", C7_OARC_DYNV_R5_CFG)))
        out.append(("ShieldInLoop_r5_r5", sd, FastOARCv3Scheduler(sh_ck[s], True, f"sh_r5_{sd}", "full", C7_OARC_DYNV_R5_CFG)))
        out.append(("LinearIdx_CEM_r5", sd, LinearIndexOARCPolicy(lin_ck[s], f"lin_r5_{sd}", C7_OARC_DYNV_R5_CFG)))
        out.append(("Hybrid_CG_Slack_EDF_r5", sd, HybridCGSlackAwareTunedEDFPolicy(hsl_ck[s], f"hsl_r5_{sd}", C7_OARC_DYNV_R5_CFG)))
        out.append(("Hybrid_CG_Strict_EDF", sd, HybridCGStrictTunedEDFPolicy(hst_ck[s], f"hst_{sd}")))
    out.append(("CG_Type1_PF", -1, CGType1PFBaseline("cg_type1_pf")))
    return out


# ---------------------------------------------------------------------------
# 3. End-to-End Unified `CERT14` (or Smoke `TRAIN`) Runner, Stats & Report
# ---------------------------------------------------------------------------

def run_p2_confirmation(
    out_dir: Path = P2_OUT_DIR,
    split: str = "cert",
    episodes: Tuple[int, ...] = CERT14_EPISODES,
    cf_episodes: Tuple[int, ...] = CERT14_CF32_EPISODES,
    seeds: Tuple[int, ...] = E3_SEEDS_10,
    cf_seeds: Tuple[int, ...] = V45_SEEDS_5,
    allow_cert: bool = False,
    n_boot: int = 4000,
    max_workers: int = 16,
    generate_figures: bool = True,
    write_freeze_lock: bool = True,
) -> dict:
    t0 = time.perf_counter()
    if split == "cert" and not allow_cert:
        raise PermissionError("Refusing blind CERT14 execution with allow_cert=False!")

    out_dir.mkdir(parents=True, exist_ok=True)
    n_prior_locks = verify_all_83_prior_locks_untouched()
    ckpt_hashes = verify_p2_checkpoint_hashes()

    b1_bundle = json.loads(P1B1_BUNDLE.read_text(encoding="utf-8"))
    p1_bundle = json.loads(P1_TRAIN_BUNDLE.read_text(encoding="utf-8"))
    ckpts_e37 = json.loads(E37_CKPT_PATH.read_text(encoding="utf-8"))["checkpoints"]

    tag = "cert14" if split == "cert" else f"{split}_smoke"
    p1_cache = out_dir / f"p2_panel1_main_{tag}.json"
    p2_cache = out_dir / f"p2_panel2_raw_cf_{tag}.json"
    p3_cache = out_dir / f"p2_panel3_phy_pdcch_{tag}.json"
    p4_cache = out_dir / f"p2_panel4_load_nonbler_{tag}.json"

    # ---------------- PANEL 1: Main Table I & 4-Knob Pareto ----------------
    if p1_cache.exists():
        d1 = json.loads(p1_cache.read_text(encoding="utf-8"))
        print(f"[P2 Panel 1] Loaded cached {p1_cache.name}.", flush=True)
    else:
        t1 = time.perf_counter()
        jobs1 = _build_panel1_jobs(b1_bundle, p1_bundle, ckpts_e37, seeds, split, episodes, allow_cert)
        ind_raw: Dict[str, dict] = {}
        ind_ep: Dict[str, dict] = {}
        sh_raw: Dict[str, dict] = {}
        sh_ep: Dict[str, dict] = {}
        print(f"[P2 Panel 1] Running Main + 4-Knob Pareto ({split}, N={len(episodes)}): {len(jobs1)} jobs...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs1))) as pool:
            for arm, sd, i3, ie, sa, se in pool.map(_c8_main_worker, jobs1):
                ind_raw.setdefault(arm, {})[str(sd)] = i3
                ind_ep.setdefault(arm, {})[str(sd)] = ie
                sh_raw.setdefault(arm, {})[str(sd)] = sa
                sh_ep.setdefault(arm, {})[str(sd)] = se
                done += 1
                if done % 20 == 0 or done == len(jobs1):
                    print(f"  [P2 Panel 1] {done}/{len(jobs1)} done ({time.perf_counter() - t1:.1f}s)", flush=True)
        d1 = {
            "ind_raw": ind_raw,
            "ind_ep": ind_ep,
            "sh_raw": sh_raw,
            "sh_ep": sh_ep,
            "elapsed_seconds": round(time.perf_counter() - t1, 2),
        }
        write_json(p1_cache, d1)
        print(f"[P2 Panel 1] Cached in {d1['elapsed_seconds']:.1f}s.", flush=True)

    # ---------------- PANEL 2: Raw No-BBF & Counterfactual Audit ----------------
    if p2_cache.exists():
        d2 = json.loads(p2_cache.read_text(encoding="utf-8"))
        print(f"[P2 Panel 2] Loaded cached {p2_cache.name}.", flush=True)
    else:
        t2 = time.perf_counter()
        raw_jobs, cf_jobs = _build_panel2_jobs(
            b1_bundle, p1_bundle, ckpts_e37, seeds, cf_seeds, split, episodes, cf_episodes, allow_cert
        )
        raw_ep: Dict[str, Dict[str, dict]] = {}
        raw_bkt: Dict[str, List[dict]] = {}
        print(f"[P2 Panel 2] Running Raw No-BBF ({len(raw_jobs)} jobs) + CF Override Audit ({len(cf_jobs)} jobs)...", flush=True)
        with ProcessPoolExecutor(max_workers=min(max_workers, max(len(raw_jobs), 1))) as pool:
            for arm, sd, agg_d, ep_rows in pool.map(_p2_raw_indist_worker, raw_jobs):
                raw_bkt.setdefault(arm, []).append(agg_d)
                raw_ep.setdefault(arm, {})[str(sd)] = ep_rows
        raw_agg = {
            arm: {
                "n_seeds": len(rows),
                "all_met": round(sum(v["all_met"] for v in rows) / float(len(rows)), 5),
                "sf": round(sum(v["sf"] for v in rows) / float(len(rows)), 6),
                "async": round(sum(v["async"] for v in rows) / float(len(rows)), 5),
                "wue": round(sum(v["wue"] for v in rows) / float(len(rows)), 5),
            }
            for arm, rows in raw_bkt.items()
        }
        print(f"  [P2 Panel 2] Raw No-BBF done ({time.perf_counter() - t2:.1f}s); running CF Audit...", flush=True)
        cf_bkt: Dict[str, Dict[str, List[dict]]] = {}
        with ProcessPoolExecutor(max_workers=min(max_workers, max(len(cf_jobs), 1))) as pool:
            for arm, rg, _, rates in pool.map(_p2_cf_audit_worker, cf_jobs):
                cf_bkt.setdefault(arm, {}).setdefault(rg, []).append(rates)
        cf_agg = {
            arm: {
                rg: {k: round(sum(r[k] for r in rows) / float(len(rows)), 5) for k in rows[0]}
                for rg, rows in rg_map.items()
            }
            for arm, rg_map in cf_bkt.items()
        }
        d2 = {
            "raw_agg": raw_agg,
            "raw_ep": raw_ep,
            "cf_agg": cf_agg,
            "elapsed_seconds": round(time.perf_counter() - t2, 2),
        }
        write_json(p2_cache, d2)
        print(f"[P2 Panel 2] Cached in {d2['elapsed_seconds']:.1f}s.", flush=True)

    # ---------------- PANEL 3: Continuous SINR-BLER + Real OLLA + PDCCH 4/6/8 ----------------
    p3_scenarios = ("phy_sinr_bler_nominal", "phy_sinr_bler_olla_shock", "pdcch_4dci", "pdcch_6dci", "pdcch_8dci")
    if p3_cache.exists():
        d3 = json.loads(p3_cache.read_text(encoding="utf-8"))
        print(f"[P2 Panel 3] Loaded cached {p3_cache.name}.", flush=True)
    else:
        t3 = time.perf_counter()
        jobs3 = []
        for scen in p3_scenarios:
            for arm_name, sd, pol in _build_p34_arm_policies(b1_bundle, p1_bundle, seeds):
                jobs3.append((scen, arm_name, sd, pol, split, episodes, allow_cert))
        raw3: Dict[str, Dict[str, Dict[str, dict]]] = {}
        ep3: Dict[str, Dict[str, Dict[str, List[dict]]]] = {}
        print(f"[P2 Panel 3] Running Continuous SINR-BLER + Real OLLA + PDCCH 4/6/8: {len(jobs3)} jobs...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs3))) as pool:
            for scen, arm, sd, agg, rows in pool.map(_eval_single_scenario_worker, jobs3):
                raw3.setdefault(scen, {}).setdefault(arm, {})[str(sd)] = agg
                ep3.setdefault(scen, {}).setdefault(arm, {})[str(sd)] = rows
                done += 1
                if done % 45 == 0 or done == len(jobs3):
                    print(f"  [P2 Panel 3] {done}/{len(jobs3)} done ({time.perf_counter() - t3:.1f}s)", flush=True)
        d3 = {"raw": raw3, "ep": ep3, "elapsed_seconds": round(time.perf_counter() - t3, 2)}
        write_json(p3_cache, d3)
        print(f"[P2 Panel 3] Cached in {d3['elapsed_seconds']:.1f}s.", flush=True)

    # ---------------- PANEL 4: 5-Level Load Sweep + Capacity Ceiling + Non-BLER ----------------
    p4_scenarios = ("load_0.50x", "load_0.75x", "load_1.25x", "load_1.50x", "nonbler_async_burst", "nonbler_periodic_tscai_drift")
    if p4_cache.exists():
        d4 = json.loads(p4_cache.read_text(encoding="utf-8"))
        print(f"[P2 Panel 4] Loaded cached {p4_cache.name}.", flush=True)
    else:
        t4 = time.perf_counter()
        jobs4 = []
        for scen in p4_scenarios:
            for arm_name, sd, pol in _build_p34_arm_policies(b1_bundle, p1_bundle, seeds):
                jobs4.append((scen, arm_name, sd, pol, split, episodes, allow_cert))
        for lm in (0.50, 0.75, 1.00, 1.25, 1.50):
            jobs4.append((f"load_{lm:.2f}x", "AsyncOnly_EDF_Ceiling", -1, AsyncOnlyEDFCeilingPolicy(), split, episodes, allow_cert))
        raw4: Dict[str, Dict[str, Dict[str, dict]]] = {}
        ep4: Dict[str, Dict[str, Dict[str, List[dict]]]] = {}
        print(f"[P2 Panel 4] Running 5-Level Load Sweep + Non-BLER Shocks: {len(jobs4)} jobs...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs4))) as pool:
            for scen, arm, sd, agg, rows in pool.map(_eval_single_scenario_worker, jobs4):
                raw4.setdefault(scen, {}).setdefault(arm, {})[str(sd)] = agg
                ep4.setdefault(scen, {}).setdefault(arm, {})[str(sd)] = rows
                done += 1
                if done % 50 == 0 or done == len(jobs4):
                    print(f"  [P2 Panel 4] {done}/{len(jobs4)} done ({time.perf_counter() - t4:.1f}s)", flush=True)
        cap_bounds = {
            f"load_{lm:.2f}x": compute_exogenous_grant_capacity_bound(split, episodes, make_load_scaled_cfg(lm))
            for lm in (0.50, 0.75, 1.00, 1.25, 1.50)
        }
        d4 = {
            "raw": raw4,
            "ep": ep4,
            "cap_bounds": cap_bounds,
            "elapsed_seconds": round(time.perf_counter() - t4, 2),
        }
        write_json(p4_cache, d4)
        print(f"[P2 Panel 4] Cached in {d4['elapsed_seconds']:.1f}s.", flush=True)

    # ---------------- MERGE & STATISTICAL ANALYSIS ----------------
    ind_raw, ind_ep, sh_raw, sh_ep = d1["ind_raw"], d1["ind_ep"], d1["sh_raw"], d1["sh_ep"]
    raw_agg, raw_ep, cf_agg = d2["raw_agg"], d2["raw_ep"], d2["cf_agg"]

    ind_agg = _agg_arms(ind_raw)
    sh_agg_3 = _agg_shifts(sh_raw, C5_STRESS_3)
    sh_agg_tig = _agg_shifts(
        {k: v for k, v in sh_raw.items() if "ood_sla_tighten_pure" in next(iter(v.values()))},
        ("ood_sla_tighten_pure",),
    )
    miss_break = {arm: compute_miss_consequence_breakdown(ind_ep[arm]) for arm in ind_ep}

    all_sc_raw = {**d3["raw"], **d4["raw"]}
    all_sc_ep = {**d3["ep"], **d4["ep"]}
    all_sc_raw["load_1.00x"] = {**d3["raw"]["pdcch_4dci"], **d4["raw"]["load_1.00x"]}
    all_sc_ep["load_1.00x"] = {**d3["ep"]["pdcch_4dci"], **d4["ep"]["load_1.00x"]}
    agg_by_scen = {sc: _agg_scenario_dict(amap) for sc, amap in all_sc_raw.items()}

    def _ind_cl(arm: str, key: str) -> List[List[float]]:
        if "-1" in ind_ep[arm]:
            return [_cluster_ind_by_ep(ind_ep[arm]["-1"], episodes, key)]
        return [_cluster_ind_by_ep(ind_ep[arm][str(sd)], episodes, key) for sd in seeds]

    def _s3_cl(arm: str) -> List[List[float]]:
        if "-1" in sh_ep[arm]:
            return [[sum(sh_ep[arm]["-1"][rg][i]["met"] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))]]
        return [[sum(sh_ep[arm][str(sd)][rg][i]["met"] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))] for sd in seeds]

    def _sh_single_cl(arm: str, rg: str, key: str = "met") -> List[List[float]]:
        if "-1" in sh_ep[arm]:
            return [[float(sh_ep[arm]["-1"][rg][i][key]) for i in range(len(episodes))]]
        return [[float(sh_ep[arm][str(sd)][rg][i][key]) for i in range(len(episodes))] for sd in seeds]

    def _raw_cl(arm: str, key: str) -> List[List[float]]:
        return [[float(raw_ep[arm][str(sd)][str(ep)][key]) for ep in episodes] for sd in seeds]

    def _sc_cl(scen: str, arm: str, key: str) -> List[List[float]]:
        sd_map = all_sc_ep[scen][arm]
        if "-1" in sd_map:
            return [[float(r[key]) for r in sd_map["-1"]]]
        return [[float(r[key]) for r in sd_map[str(sd)]] for sd in seeds]

    # === 1. PRIMARY CONFIRMATORY FAMILY (4 Tests, Holm FWER <= 0.05) ===
    tests_primary = {
        "P2_C1_Asym_vs_LinearCEM_r5_AET": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("LinearIdx_CEM_r5", "async"), n_boot, 5101),
        "P2_C2_Asym_vs_HybridSlack_r5_AET": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("Hybrid_CG_Slack_EDF_r5", "async"), n_boot, 5102),
        "P2_C3_Asym_vs_CG_r5_AET": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("CG_Type1_PF", "async"), n_boot, 5103),
        "P2_C4_DynV_vs_Static_r5_Stress3": clustered_paired_bootstrap_es(_s3_cl("AsymCredit_r5"), _s3_cl("AsymCredit_Static_r5"), n_boot, 5104),
    }
    _apply_holm_inplace(tests_primary)

    # === 2. SECONDARY CONFIRMATORY FAMILY (6 Tests, Holm FWER <= 0.05) ===
    tests_secondary = {
        "P2_S1_Decoupling_Raw_Autonomy": clustered_paired_bootstrap_es(_raw_cl("AsymCredit_Raw", "all_met"), _raw_cl("ShieldInLoop_r5_Raw", "all_met"), n_boot, 5201),
        "P2_S2_Decoupling_r3_Stress3": clustered_paired_bootstrap_es(_s3_cl("AsymCredit_r3"), _s3_cl("ShieldInLoop_r5_r3"), n_boot, 5202),
        "P2_S3_SINRNom_Asym_vs_LinearCEM_AET": clustered_paired_bootstrap_es(_sc_cl("phy_sinr_bler_nominal", "AsymCredit_r5", "async"), _sc_cl("phy_sinr_bler_nominal", "LinearIdx_CEM_r5", "async"), n_boot, 5203),
        "P2_S4_SINRNom_Asym_vs_HybridSlack_AET": clustered_paired_bootstrap_es(_sc_cl("phy_sinr_bler_nominal", "AsymCredit_r5", "async"), _sc_cl("phy_sinr_bler_nominal", "Hybrid_CG_Slack_EDF_r5", "async"), n_boot, 5204),
        "P2_S5_SINROLLA_DynV_vs_Static_Met": clustered_paired_bootstrap_es(_sc_cl("phy_sinr_bler_olla_shock", "AsymCredit_r5", "met"), _sc_cl("phy_sinr_bler_olla_shock", "AsymCredit_Static_r5", "met"), n_boot, 5205),
        "P2_S6_NonBLER_Burst_Asym_vs_LinearCEM_AET": clustered_paired_bootstrap_es(_sc_cl("nonbler_async_burst", "AsymCredit_r5", "async"), _sc_cl("nonbler_async_burst", "LinearIdx_CEM_r5", "async"), n_boot, 5206),
    }
    _apply_holm_inplace(tests_secondary)

    # === 3. EXPLORATORY DIAGNOSTICS FAMILY (Within-Family Holm) ===
    tests_exploratory = {
        "E_Asym_vs_CEMMLP_r5_AET": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("CEM_MLP_r5", "async"), n_boot, 5301),
        "E_Asym_vs_HybridStrict_r5_AET": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("Hybrid_CG_Strict_EDF", "async"), n_boot, 5302),
        "E_Asym_vs_LearnedRD_r5_AET": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("Learned_RD_r5", "async"), n_boot, 5303),
        "E_Asym_vs_Shield_r5_AET": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("ShieldInLoop_r5_r5", "async"), n_boot, 5304),
        "E_Asym_vs_Static_r5_AET": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "async"), _ind_cl("AsymCredit_Static_r5", "async"), n_boot, 5305),
        "E_Asym_vs_LinearCEM_r5_WUE": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "wue"), _ind_cl("LinearIdx_CEM_r5", "wue"), n_boot, 5306),
        "E_Asym_vs_HybridSlack_r5_WUE": clustered_paired_bootstrap_es(_ind_cl("AsymCredit_r5", "wue"), _ind_cl("Hybrid_CG_Slack_EDF_r5", "wue"), n_boot, 5307),
        "E_Asym_vs_LinearCEM_r5_Stress3": clustered_paired_bootstrap_es(_s3_cl("AsymCredit_r5"), _s3_cl("LinearIdx_CEM_r5"), n_boot, 5308),
        "E_Asym_vs_HybridSlack_r5_Stress3": clustered_paired_bootstrap_es(_s3_cl("AsymCredit_r5"), _s3_cl("Hybrid_CG_Slack_EDF_r5"), n_boot, 5309),
        "E_Asym_vs_Shield_r5_Recov28": clustered_paired_bootstrap_es(_sh_single_cl("AsymCredit_r5", "ns_bler_recover_28pct_10s"), _sh_single_cl("ShieldInLoop_r5_r5", "ns_bler_recover_28pct_10s"), n_boot, 5310),
        "E_Asym_vs_Shield_r5_Stress3": clustered_paired_bootstrap_es(_s3_cl("AsymCredit_r5"), _s3_cl("ShieldInLoop_r5_r5"), n_boot, 5311),
        "E_SINRNom_Asym_vs_CG_Met": clustered_paired_bootstrap_es(_sc_cl("phy_sinr_bler_nominal", "AsymCredit_r5", "met"), _sc_cl("phy_sinr_bler_nominal", "CG_Type1_PF", "met"), n_boot, 5312),
        "E_SINRNom_Asym_vs_CG_AET": clustered_paired_bootstrap_es(_sc_cl("phy_sinr_bler_nominal", "AsymCredit_r5", "async"), _sc_cl("phy_sinr_bler_nominal", "CG_Type1_PF", "async"), n_boot, 5313),
        "E_DCI4_Asym_vs_LinearCEM_AET": clustered_paired_bootstrap_es(_sc_cl("pdcch_4dci", "AsymCredit_r5", "async"), _sc_cl("pdcch_4dci", "LinearIdx_CEM_r5", "async"), n_boot, 5314),
        "E_DCI6_Asym_vs_CG_AET": clustered_paired_bootstrap_es(_sc_cl("pdcch_6dci", "AsymCredit_r5", "async"), _sc_cl("pdcch_6dci", "CG_Type1_PF", "async"), n_boot, 5315),
        "E_DCI8_Asym_vs_CG_AET": clustered_paired_bootstrap_es(_sc_cl("pdcch_8dci", "AsymCredit_r5", "async"), _sc_cl("pdcch_8dci", "CG_Type1_PF", "async"), n_boot, 5316),
        "E_DCI8_Asym_vs_LinearCEM_AET": clustered_paired_bootstrap_es(_sc_cl("pdcch_8dci", "AsymCredit_r5", "async"), _sc_cl("pdcch_8dci", "LinearIdx_CEM_r5", "async"), n_boot, 5317),
        "E_Burst_Asym_vs_HybridSlack_AET": clustered_paired_bootstrap_es(_sc_cl("nonbler_async_burst", "AsymCredit_r5", "async"), _sc_cl("nonbler_async_burst", "Hybrid_CG_Slack_EDF_r5", "async"), n_boot, 5318),
        "E_Drift_Asym_vs_LinearCEM_AET": clustered_paired_bootstrap_es(_sc_cl("nonbler_periodic_tscai_drift", "AsymCredit_r5", "async"), _sc_cl("nonbler_periodic_tscai_drift", "LinearIdx_CEM_r5", "async"), n_boot, 5319),
        "E_Drift_Asym_vs_Static_PVI": clustered_paired_bootstrap_es(_sc_cl("nonbler_periodic_tscai_drift", "AsymCredit_r5", "vis"), _sc_cl("nonbler_periodic_tscai_drift", "AsymCredit_Static_r5", "vis"), n_boot, 5320),
    }
    _apply_holm_inplace(tests_exploratory)

    # === 4. EVALUATE LOCKED PROTOCOL GATES (VERBATIM FROM PROTOCOL_P2.md) ===
    asym_met = ind_agg["AsymCredit_r5"]["all_slas_met_frac_mean"]
    dynv_nom_diff = ind_agg["AsymCredit_r5"]["async_event_rate_mean"] - ind_agg["AsymCredit_Static_r5"]["async_event_rate_mean"]
    gate_primary = {
        "indist_all_met_ge_995": asym_met >= 0.995,
        "P2_C1_beats_LinearCEM_gt_1pp_holm": (
            tests_primary["P2_C1_Asym_vs_LinearCEM_r5_AET"]["sig_holm_005"]
            and tests_primary["P2_C1_Asym_vs_LinearCEM_r5_AET"]["mean_diff"] > 0.010
        ),
        "P2_C2_beats_HybridSlack_gt_1pp_holm": (
            tests_primary["P2_C2_Asym_vs_HybridSlack_r5_AET"]["sig_holm_005"]
            and tests_primary["P2_C2_Asym_vs_HybridSlack_r5_AET"]["mean_diff"] > 0.010
        ),
        "P2_C3_beats_CG_gt_10pp_holm": (
            tests_primary["P2_C3_Asym_vs_CG_r5_AET"]["sig_holm_005"]
            and tests_primary["P2_C3_Asym_vs_CG_r5_AET"]["mean_diff"] > 0.100
        ),
        "P2_C4_DynV_gt_Static_stress3_holm_and_zero_nom_tax": (
            tests_primary["P2_C4_DynV_vs_Static_r5_Stress3"]["sig_holm_005"]
            and tests_primary["P2_C4_DynV_vs_Static_r5_Stress3"]["mean_diff"] > 0.0
            and dynv_nom_diff >= -0.005
        ),
    }
    gate_primary["PASS"] = all(gate_primary.values())

    burst_dynv_diff = (
        agg_by_scen["nonbler_async_burst"]["AsymCredit_r5"]["async"]
        - agg_by_scen["nonbler_async_burst"]["AsymCredit_Static_r5"]["async"]
    )
    gate_secondary = {
        "P2_S1_Raw_Autonomy_ge_10pp_holm": (
            tests_secondary["P2_S1_Decoupling_Raw_Autonomy"]["sig_holm_005"]
            and tests_secondary["P2_S1_Decoupling_Raw_Autonomy"]["mean_diff"] >= 0.100
        ),
        "P2_S2_r3_Stress3_gt_Shield_holm": (
            tests_secondary["P2_S2_Decoupling_r3_Stress3"]["sig_holm_005"]
            and tests_secondary["P2_S2_Decoupling_r3_Stress3"]["mean_diff"] > 0.0
        ),
        "P2_S3_SINRNom_beats_LinearCEM_and_Met_ge_CG": (
            tests_secondary["P2_S3_SINRNom_Asym_vs_LinearCEM_AET"]["sig_holm_005"]
            and tests_secondary["P2_S3_SINRNom_Asym_vs_LinearCEM_AET"]["mean_diff"] > 0.0
            and agg_by_scen["phy_sinr_bler_nominal"]["AsymCredit_r5"]["met"]
            >= agg_by_scen["phy_sinr_bler_nominal"]["CG_Type1_PF"]["met"] - 1e-12
        ),
        "P2_S4_SINRNom_beats_HybridSlack_holm": (
            tests_secondary["P2_S4_SINRNom_Asym_vs_HybridSlack_AET"]["sig_holm_005"]
            and tests_secondary["P2_S4_SINRNom_Asym_vs_HybridSlack_AET"]["mean_diff"] > 0.0
        ),
        "P2_S5_SINROLLA_DynV_gt_Static_Met_holm": (
            tests_secondary["P2_S5_SINROLLA_DynV_vs_Static_Met"]["sig_holm_005"]
            and tests_secondary["P2_S5_SINROLLA_DynV_vs_Static_Met"]["mean_diff"] > 0.0
        ),
        "P2_S6_NonBLER_Burst_beats_LinearCEM_Met995_ZeroTax": (
            tests_secondary["P2_S6_NonBLER_Burst_Asym_vs_LinearCEM_AET"]["sig_holm_005"]
            and tests_secondary["P2_S6_NonBLER_Burst_Asym_vs_LinearCEM_AET"]["mean_diff"] > 0.0
            and agg_by_scen["nonbler_async_burst"]["AsymCredit_r5"]["met"] >= 0.995
            and burst_dynv_diff >= -0.005
        ),
    }
    gate_secondary["PASS"] = all(gate_secondary.values())

    summary = {
        "split": split,
        "episodes": [episodes[0], episodes[-1]],
        "n_episodes": len(episodes),
        "cf_episodes": [cf_episodes[0], cf_episodes[-1]],
        "n_seeds": len(seeds),
        "n_boot": n_boot,
        "prior_frozen_locks_verified": n_prior_locks,
        "checkpoint_sha256": ckpt_hashes,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "panel_wall_seconds": {
            "panel1_main": d1["elapsed_seconds"],
            "panel2_raw_cf": d2["elapsed_seconds"],
            "panel3_phy_pdcch": d3["elapsed_seconds"],
            "panel4_load_nonbler": d4["elapsed_seconds"],
        },
        "gates": {
            "Gate_P2_Primary": gate_primary,
            "Gate_P2_Secondary_Mechanism": gate_secondary,
            "BOTH_GATES_PASS": bool(gate_primary["PASS"] and gate_secondary["PASS"]),
        },
        "ind_agg": ind_agg,
        "sh_agg_3": sh_agg_3,
        "sh_agg_tig": sh_agg_tig,
        "miss_break": miss_break,
        "raw_agg": raw_agg,
        "cf_agg": cf_agg,
        "agg_by_scen": agg_by_scen,
        "cap_bounds": d4["cap_bounds"],
        "tests_primary": tests_primary,
        "tests_secondary": tests_secondary,
        "tests_exploratory": tests_exploratory,
    }
    summary_path = out_dir / f"summary_p2_{tag}.json"
    write_json(summary_path, summary)

    # ---------------- MARKDOWN REPORT ----------------
    report_path = out_dir / (f"REPORT_P2_CERT14.md" if split == "cert" else f"REPORT_P2_{tag.upper()}.md")
    _write_p2_markdown_report(summary, report_path)

    # ---------------- 4 CAMERA-READY SVG FIGURES ----------------
    fig_paths: List[Path] = []
    if generate_figures:
        from r20_6g_tsn.std_rl.generate_p2_paper_figures import generate_all_p2_figures

        fig_paths = generate_all_p2_figures(summary, out_dir / "figures")

    # ---------------- FINAL SHA-256 FREEZE LOCK ----------------
    if write_freeze_lock and split == "cert":
        n_post = verify_all_83_prior_locks_untouched()
        lock_files = [
            out_dir / "PROTOCOL_P2.md",
            Path("r20_6g_tsn/std_rl/p2_mainline_b_cert14.py"),
            Path("r20_6g_tsn/std_rl/generate_p2_paper_figures.py"),
            p1_cache,
            p2_cache,
            p3_cache,
            p4_cache,
            summary_path,
            report_path,
            *fig_paths,
        ]
        lock_payload = {
            "slice": f"CERT14 [{episodes[0]}..{episodes[-1]}] (N={len(episodes)})",
            "prior_frozen_locks_verified_post_run": n_post,
            "checkpoint_sha256": ckpt_hashes,
            "locked_artifacts_sha256": {p.as_posix(): sha256_file(p) for p in lock_files if p.exists()},
        }
        write_json(out_dir / "P2_CERT14_SHA256_LOCK.json", lock_payload)

    print(
        f"[P2 DONE] {tag} in {summary['elapsed_seconds']:.1f}s | "
        f"Gate_P2_Primary={gate_primary['PASS']} | Gate_P2_Secondary_Mechanism={gate_secondary['PASS']}",
        flush=True,
    )
    return summary


def _fmt_test_row(name: str, t: dict) -> str:
    return (
        f"| `{name}` | {t['mean_diff']*100:+.2f} pp | "
        f"[{t['ci95_low']*100:+.2f}, {t['ci95_high']*100:+.2f}] pp | "
        f"{t['ep_win_tie_loss']} | {t['boot_p_raw_str']} | {t['p_holm_str']} | **{t['sig_holm_005']}** |"
    )


def _write_p2_markdown_report(summary: dict, out_md: Path) -> None:
    ind = summary["ind_agg"]
    s3 = summary["sh_agg_3"]
    tig = summary["sh_agg_tig"]
    raw = summary["raw_agg"]
    cf = summary["cf_agg"]
    sc = summary["agg_by_scen"]
    gp = summary["gates"]["Gate_P2_Primary"]
    gs = summary["gates"]["Gate_P2_Secondary_Mechanism"]

    def _s3_mean(arm: str) -> float:
        return sum(s3[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0

    def _raw_str(arm: str) -> str:
        base = arm.replace("_Static_r5", "").replace("_r5", "").replace("_r3", "")
        rk = f"{base}_Raw"
        if rk in raw:
            return f"{raw[rk]['all_met']*100:.2f}%"
        return "—"

    def _cf_nom_str(arm: str) -> str:
        if arm in cf and "nominal_inf" in cf[arm]:
            return f"{cf[arm]['nominal_inf']['cbf_true_override_frac']*100:.2f}%"
        return "—"

    md: List[str] = [
        f"# P2 Final Blind Confirmation Report — Mainline B (`{summary['split'].upper()} [{summary['episodes'][0]}..{summary['episodes'][1]}]`, `N = {summary['n_episodes']}`, `{summary['n_seeds']}` Seeds)",
        "",
        f"- **83/83 Prior Frozen Locks Verified**: `{summary['prior_frozen_locks_verified']}/83` | **Zero Retraining** | **Total Runtime**: `{summary['elapsed_seconds']:.1f}s`",
        f"- **`Gate_P2_Primary` (4 Primary Confirmatory Tests)**: **`{gp['PASS']}`** (`{gp}`)",
        f"- **`Gate_P2_Secondary_Mechanism` (6 Secondary Tests)**: **`{gs['PASS']}`** (`{gs}`)",
        f"- **BOTH GATES PASS**: **`{summary['gates']['BOTH_GATES_PASS']}`**",
        "",
        "## 1. Primary Confirmatory Table (Paper Table I — `CERT14`, `N = 64`)",
        "",
        "| Arm | In-Dist Met% | In-Dist AET% | In-Dist W-UE% | BLER20% | OLLA% | Recov28% (10s) | 3-Stress Mean | SLA Tighten% | Nom CBF Ovr% | Raw No-BBF Met% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    main_order = (
        "AsymCredit_r5",
        "AsymCredit_Static_r5",
        "AsymCredit_r3",
        "Learned_RD_r5",
        "Learned_RD_r3",
        "ShieldInLoop_r5_r5",
        "ShieldInLoop_r5_r3",
        "CEM_MLP_r5",
        "LinearIdx_CEM_r5",
        "Hybrid_CG_Slack_EDF_r5",
        "Hybrid_CG_Strict_EDF",
        "CG_Type1_PF",
    )
    for arm in main_order:
        ia = ind[arm]
        t_val = f"{tig['ood_sla_tighten_pure'][arm]['all_slas_met_frac_mean']*100:.2f}%" if arm in tig["ood_sla_tighten_pure"] else "—"
        md.append(
            f"| `{arm}` | {ia['all_slas_met_frac_mean']*100:.2f}% | {ia['async_event_rate_mean']*100:.2f}% | "
            f"{ia['async_worst_ue_mean']*100:.2f}% | {s3['imp_high_bler_20pct'][arm]['all_slas_met_frac_mean']*100:.2f}% | "
            f"{s3['phy_olla_inspired_shock'][arm]['all_slas_met_frac_mean']*100:.2f}% | "
            f"{s3['ns_bler_recover_28pct_10s'][arm]['all_slas_met_frac_mean']*100:.2f}% | "
            f"**{_s3_mean(arm):.2f}%** | {t_val} | {_cf_nom_str(arm)} | {_raw_str(arm)} |"
        )

    md += [
        "",
        "### 1b. 4-Knob Pareto Curves (`r = 2, 3, 4, 5` — Data for Paper Fig. 2a)",
        "",
        "| Family | `r=5` (AET / 3-Stress) | `r=4` (AET / 3-Stress) | `r=3` (AET / 3-Stress) | `r=2` (AET / 3-Stress) |",
        "|---|---|---|---|---|",
    ]
    for pref in ("AsymCredit", "Learned_RD", "ShieldInLoop_r5"):
        cells = [
            f"{ind[f'{pref}_r{r}']['async_event_rate_mean']*100:.2f}% / {_s3_mean(f'{pref}_r{r}'):.2f}% (Met {ind[f'{pref}_r{r}']['all_slas_met_frac_mean']*100:.1f}%)"
            for r in (5, 4, 3, 2)
        ]
        md.append(f"| `{pref}` | {' | '.join(cells)} |")

    md += [
        "",
        "## 2. Continuous SINR-Margin BLER + Real OLLA & Non-BLER Disturbances (Paper Table II & Fig. 4)",
        "",
        "| Arm | `SINR-Nom` Met% | `SINR-Nom` AET% | `SINR-OLLA` Met% | `SINR-OLLA` AET% | `Burst` Met% | `Burst` AET% | `TSCAI-Drift` CPT/PVI% | `TSCAI-Drift` AET% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sc_arms = (
        "AsymCredit_r5",
        "AsymCredit_Static_r5",
        "AsymCredit_r3",
        "Learned_RD_r5",
        "ShieldInLoop_r5_r5",
        "LinearIdx_CEM_r5",
        "Hybrid_CG_Slack_EDF_r5",
        "Hybrid_CG_Strict_EDF",
        "CG_Type1_PF",
    )
    for arm in sc_arms:
        sn = sc["phy_sinr_bler_nominal"][arm]
        so = sc["phy_sinr_bler_olla_shock"][arm]
        sb = sc["nonbler_async_burst"][arm]
        sd_r = sc["nonbler_periodic_tscai_drift"][arm]
        md.append(
            f"| `{arm}` | {sn['met']*100:.2f}% | {sn['async']*100:.2f}% | "
            f"{so['met']*100:.2f}% | {so['async']*100:.2f}% | "
            f"{sb['met']*100:.2f}% | {sb['async']*100:.2f}% | "
            f"{sd_r['plc']*100:.2f}% / {sd_r['vis']*100:.2f}% | {sd_r['async']*100:.2f}% |"
        )

    md += [
        "",
        "## 3. PDCCH `4 / 6 / 8` DCI & 5-Level Load Sweep `0.50x..1.50x` (Paper Fig. 3)",
        "",
        "| Arm | `4 DCI` (Met / AET) | `6 DCI` (Met / AET) | `8 DCI` (Met / AET) | `0.50x` AET | `0.75x` AET | `1.00x` AET | `1.25x` AET | `1.50x` AET |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for arm in sc_arms:
        d4s = sc["pdcch_4dci"][arm]
        d6s = sc["pdcch_6dci"][arm]
        d8s = sc["pdcch_8dci"][arm]
        md.append(
            f"| `{arm}` | {d4s['met']*100:.1f}% / {d4s['async']*100:.2f}% | "
            f"{d6s['met']*100:.1f}% / {d6s['async']*100:.2f}% | "
            f"{d8s['met']*100:.1f}% / {d8s['async']*100:.2f}% | "
            f"{sc['load_0.50x'][arm]['async']*100:.2f}% | {sc['load_0.75x'][arm]['async']*100:.2f}% | "
            f"{sc['load_1.00x'][arm]['async']*100:.2f}% | {sc['load_1.25x'][arm]['async']*100:.2f}% | "
            f"{sc['load_1.50x'][arm]['async']*100:.2f}% |"
        )
    ceil_row = [f"{sc[f'load_{lm:.2f}x']['AsyncOnly_EDF_Ceiling']['async']*100:.2f}%" for lm in (0.50, 0.75, 1.00, 1.25, 1.50)]
    md.append(f"| `AsyncOnly_EDF_Ceiling` | — | — | — | {' | '.join(ceil_row)} |")

    md += [
        "",
        "## 4. Formal Confirmatory Hypothesis Tests (Episode-Clustered Paired Bootstrap, Holm-Bonferroni `FWER <= 0.05`)",
        "",
        "### 4a. Primary Confirmatory Family (`Gate_P2_Primary` — 4 Tests)",
        "",
        "| Test | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p | Holm p | Sig `<= 0.05` |",
        "|---|---:|---|---|---:|---:|:---:|",
    ]
    for k, v in summary["tests_primary"].items():
        md.append(_fmt_test_row(k, v))

    md += [
        "",
        "### 4b. Secondary Mechanism & Credibility Family (`Gate_P2_Secondary_Mechanism` — 6 Tests)",
        "",
        "| Test | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p | Holm p | Sig `<= 0.05` |",
        "|---|---:|---|---|---:|---:|:---:|",
    ]
    for k, v in summary["tests_secondary"].items():
        md.append(_fmt_test_row(k, v))

    md += [
        "",
        "### 4c. Exploratory Diagnostics (Within-Family Holm)",
        "",
        "| Test | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p | Holm p | Sig `<= 0.05` |",
        "|---|---:|---|---|---:|---:|:---:|",
    ]
    for k, v in summary["tests_exploratory"].items():
        md.append(_fmt_test_row(k, v))

    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="P2 Final Blind Confirmation Runner (`CERT14 [2640..2703]`)")
    ap.add_argument("--i-confirm-approved-one-shot-p2-cert14", action="store_true")
    ap.add_argument("--smoke-train", action="store_true")
    ap.add_argument("--max-workers", type=int, default=16)
    args = ap.parse_args()

    if args.smoke_train:
        smoke_dir = P2_OUT_DIR / "_smoke_train_check"
        run_p2_confirmation(
            out_dir=smoke_dir,
            split="train",
            episodes=(10, 11),
            cf_episodes=(10, 11),
            seeds=(11, 22),
            cf_seeds=(11, 22),
            allow_cert=False,
            n_boot=200,
            max_workers=min(args.max_workers, 4),
            generate_figures=True,
            write_freeze_lock=False,
        )
        return

    if not args.i_confirm_approved_one_shot_p2_cert14:
        raise SystemExit("Refusing blind CERT14 execution without --i-confirm-approved-one-shot-p2-cert14")

    run_p2_confirmation(
        out_dir=P2_OUT_DIR,
        split="cert",
        episodes=CERT14_EPISODES,
        cf_episodes=CERT14_CF32_EPISODES,
        seeds=E3_SEEDS_10,
        cf_seeds=V45_SEEDS_5,
        allow_cert=True,
        n_boot=4000,
        max_workers=args.max_workers,
        generate_figures=True,
        write_freeze_lock=True,
    )


if __name__ == "__main__":
    main()
