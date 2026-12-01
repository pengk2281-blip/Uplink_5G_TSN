"""v5 Cross-Layer Validation Study (`OARC-v4`) on Untouched `DEV [1016..1079]` (`N = 64`, `10` Seeds).

ZERO edits to ANY of the `96/96` frozen SHA-256 locks (`83` prior + `13` P2 CERT14).
ZERO retraining (`p1_b1_trained_bundle.json`, `p1_1_2_trained_bundle.json` verified by SHA-256).
ZERO `CERT` access (`allow_cert = False` strictly enforced).

Incremental 3-Panel Architecture:
  - Panel A (`v5_panel_a_phy_dev64.json`): Continuous SINR-BLER + Chase + Real Closed-Loop OLLA
      (`min_mcs = 0` `SINR-Nom` & `SINR-OLLA`, plus legacy `min_mcs = 5` `SINR-Nom` continuity),
      comparing `Asym_v5_r5`, `Asym_v5_NoLA_r5`, `Asym_v5_Static_NoLA_r5`, `RD_v5_r5`, `Shield_v5_r5`,
      equal-frontend `LinearIdx_v5_r5`, `HybridSlack_v5_r5`, `CG_StdOLLA10%`, and fair `CG_URLLC_OLLA3%`.
  - Panel B (`v5_panel_b_nonbler_dev64.json`): Strictly Non-BLER `TSCAI-Drift` & `Async Burst`
      comparing full `OARC-v4` (`CausalTSCAI ON`) vs `Asym_v5_NoTrack_r5` (`CausalTSCAI OFF`),
      `Asym_v5_Static_r5`, `RD_v5_r5`, `Shield_v5_r5`, equal-frontend `LinearIdx_v5_r5`, `HybridSlack_v5_r5`,
      and `CG_Type1_PF`, reporting explicit `All-Met%` in EVERY row!
  - Panel C (`v5_panel_c_main_cf_dev64.json`): Standard 3-Regime In-Dist + `3-Stress` + `Tighten` +
      Counterfactual Override Audit (`N = 32`, `5` seeds `11..55`) comparing `Asym_v5_r5`,
      `Asym_v5_SlackRetry`, `Asym_v5_Static_r5`, `RD_v5_r5`, `Shield_v5_r5`, `LinearIdx_v5_r5`,
      `HybridSlack_v5_r5`, and `CG_Type1_PF`.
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
from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config, sha256_file, write_json
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_impairment_cfg_and_channel
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import _agg_arms, _agg_shifts, _cluster_ind_by_ep
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STATIC_R5_CFG, C5_STRESS_3
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import _apply_holm_inplace, clustered_paired_bootstrap_es
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, _c8_main_worker
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.std_rl.oarc_v4_crosslayer import (
    HybridCGSlackOARCv4Policy,
    LinearIndexOARCv4Policy,
    OARCv4CrossLayerPolicy,
    make_v5_phy_cfg,
    make_v5_phy_channel,
)
from r20_6g_tsn.std_rl.p1_3_4_credibility_and_generalization import (
    _agg_scenario_dict,
    build_nonbler_async_burst_messages,
    build_nonbler_periodic_tscai_drift_messages,
)
from r20_6g_tsn.std_rl.p1_mainline_b_backbone import P1B1_BUNDLE
from r20_6g_tsn.std_rl.p2_mainline_b_cert14 import P2_OUT_DIR, verify_p2_checkpoint_hashes
from r20_6g_tsn.std_rl.run_p1_1_2_study import (
    P1_CF32_EPISODES,
    P1_DEV64_EPISODES,
    P1_TRAIN_BUNDLE,
    verify_all_83_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.stage_v45_stdrl_successor import V45_SEEDS_5


V5_OUT_DIR = Path("r20_6g_tsn/artifacts/v5_oarc_v4_crosslayer_dev64_20261130")


def verify_all_96_frozen_locks_untouched() -> int:
    """Verify ALL `96/96` frozen SHA-256 locks (`83` prior `v4/v4.5/v4.6` + `13` `P2 CERT14`) are intact."""
    n83 = verify_all_83_prior_locks_untouched()
    p2_lock_path = P2_OUT_DIR / "P2_CERT14_SHA256_LOCK.json"
    if not p2_lock_path.exists():
        raise FileNotFoundError(f"Missing P2 freeze lock manifest: {p2_lock_path}")
    lk = json.loads(p2_lock_path.read_text(encoding="utf-8"))["locked_artifacts_sha256"]
    for rel, exp in lk.items():
        got = sha256_file(Path(rel))
        if got != exp:
            raise RuntimeError(f"Frozen P2 CERT14 lock mismatch for {rel}: {got} != {exp}")
    tot = n83 + len(lk)
    if tot != 96:
        raise RuntimeError(f"Expected 96 total frozen locks, got {tot}")
    return tot


# ---------------------------------------------------------------------------
# 1. Parallel Evaluation Workers (`DEV [1016..1079]`, `allow_cert = False`!)
# ---------------------------------------------------------------------------

def _v5_scenario_worker(args):
    scen_name, arm_name, sd, pol, split, episodes = args
    seed_cfg = SeedSplitConfig()
    urllc_olla = arm_name == "CG_URLLC_OLLA3%"
    if scen_name == "phy_m0_sinr_nom":
        cfg = make_v5_phy_cfg(min_mcs=0)
        phy_mode = "phy_sinr_bler_nominal"
    elif scen_name == "phy_m0_sinr_olla":
        cfg = make_v5_phy_cfg(min_mcs=0)
        phy_mode = "phy_sinr_bler_olla_shock"
    elif scen_name == "phy_m5_sinr_nom":
        cfg = make_v5_phy_cfg(min_mcs=5)
        phy_mode = "phy_sinr_bler_nominal"
    elif scen_name in ("nonbler_async_burst", "nonbler_periodic_tscai_drift"):
        cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
        phy_mode = None
    else:
        raise ValueError(f"unknown v5 scenario={scen_name!r}")

    ep_rows: List[dict] = []
    init_tx_sum = init_nack_sum = 0
    bler_sum = 0.0
    drift_trigs = 0
    for ep in episodes:
        cm = None
        cc = None
        if phy_mode is not None:
            cc = make_v5_phy_channel(phy_mode, split, ep, cfg, urllc_olla=urllc_olla)
        elif scen_name == "nonbler_async_burst":
            cm = build_nonbler_async_burst_messages(split, ep, cfg)
        elif scen_name == "nonbler_periodic_tscai_drift":
            cm = build_nonbler_periodic_tscai_drift_messages(split, ep, cfg)

        res = run_episode(split, ep, cfg, pol, seed_cfg, False, custom_messages=cm, custom_channel=cc)
        if cc is not None:
            init_tx_sum += cc.init_tx_count
            init_nack_sum += cc.init_nack_count
            bler_sum += cc.sum_init_bler
        if hasattr(pol, "frontend"):
            drift_trigs += int(pol.frontend.drift_triggers)
        ep_rows.append({
            "ep": int(ep),
            "met": 1.0 if res.all_protected_slas_met else 0.0,
            "sf": float(res.sla_shortfall_sum),
            "plc": float(res.class_timely_rate["motion_plc"]),
            "vis": float(res.class_timely_rate["vision_sensor"]),
            "async": float(res.class_timely_rate["async_event"]),
            "wue": float(res.class_worst_ue_rate["async_event"]),
            "plc_fail": 1 if any(res.ue_timely_rate[u] + 1e-12 < 0.98 for u in (0, 1, 2, 3)) else 0,
            "vis_fail": 1 if any(res.ue_timely_rate[u] + 1e-12 < 0.90 for u in (4, 5, 6, 7)) else 0,
            "prb": float(res.prb_utilization),
        })

    n = float(len(ep_rows))
    agg = {
        "met": round(sum(r["met"] for r in ep_rows) / n, 5),
        "sf": round(sum(r["sf"] for r in ep_rows) / n, 6),
        "plc": round(sum(r["plc"] for r in ep_rows) / n, 5),
        "vis": round(sum(r["vis"] for r in ep_rows) / n, 5),
        "async": round(sum(r["async"] for r in ep_rows) / n, 5),
        "wue": round(sum(r["wue"] for r in ep_rows) / n, 5),
        "prb": round(sum(r["prb"] for r in ep_rows) / n, 5),
        "plc_fail_frac": round(sum(r["plc_fail"] for r in ep_rows) / n, 5),
        "vis_fail_frac": round(sum(r["vis_fail"] for r in ep_rows) / n, 5),
        "emp_init_bler": round(init_nack_sum / float(max(1, init_tx_sum)), 5) if init_tx_sum > 0 else None,
        "tscai_drift_triggers": drift_trigs,
    }
    return scen_name, arm_name, sd, agg, ep_rows


def _v5_cf_worker(args):
    arm, sd, pol, regime, split, episodes = args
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
            raise ValueError(regime)
        run_episode(split, ep, cfg, pol, seed_cfg, False, custom_channel=cc)
        rates = pol.summary_rates()
        for k, v in rates.items():
            acc[k] = acc.get(k, 0.0) + float(v)
    n = float(len(episodes))
    return arm, regime, sd, {k: v / n for k, v in acc.items()}


def _build_phy_arm_policies(b1: dict, p1: dict, seeds: Sequence[int]) -> List[Tuple[str, int, object]]:
    asym_ck, sh_ck = b1["checkpoints"]["asym_credit"], b1["checkpoints"]["shield_in_loop_r5"]
    rd_ck = p1["checkpoints"]["learned_rd"]
    lin_ck, hsl_ck = p1["checkpoints"]["linear_idx_cem"], p1["checkpoints"]["hybrid_cg_slack_edf"]
    out: List[Tuple[str, int, object]] = []
    for sd in seeds:
        s = str(sd)
        out.append(("Asym_v5_r5", sd, OARCv4CrossLayerPolicy(asym_ck[s], f"a5_{sd}", C7_OARC_DYNV_R5_CFG, True, True, "none")))
        out.append(("Asym_v5_NoLA_r5", sd, OARCv4CrossLayerPolicy(asym_ck[s], f"anl5_{sd}", C7_OARC_DYNV_R5_CFG, True, False, "none")))
        out.append(("Asym_v5_Static_NoLA_r5", sd, OARCv4CrossLayerPolicy(asym_ck[s], f"ast5_{sd}", C5_STATIC_R5_CFG, True, False, "none")))
        out.append(("RD_v5_r5", sd, OARCv4CrossLayerPolicy(rd_ck[s], f"rd5_{sd}", C7_OARC_DYNV_R5_CFG, True, True, "none")))
        out.append(("Shield_v5_r5", sd, OARCv4CrossLayerPolicy(sh_ck[s], f"sh5_{sd}", C7_OARC_DYNV_R5_CFG, True, True, "none")))
        out.append(("LinearIdx_v5_r5", sd, LinearIndexOARCv4Policy(lin_ck[s], f"lin5_{sd}", C7_OARC_DYNV_R5_CFG, True, True)))
        out.append(("HybridSlack_v5_r5", sd, HybridCGSlackOARCv4Policy(hsl_ck[s], f"hsl5_{sd}", C7_OARC_DYNV_R5_CFG, True, True)))
    out.append(("CG_StdOLLA10%", -1, CGType1PFBaseline("cg_olla10")))
    out.append(("CG_URLLC_OLLA3%", -1, CGType1PFBaseline("cg_olla3")))
    return out


def _build_nonbler_arm_policies(b1: dict, p1: dict, seeds: Sequence[int]) -> List[Tuple[str, int, object]]:
    asym_ck, sh_ck = b1["checkpoints"]["asym_credit"], b1["checkpoints"]["shield_in_loop_r5"]
    rd_ck = p1["checkpoints"]["learned_rd"]
    lin_ck, hsl_ck = p1["checkpoints"]["linear_idx_cem"], p1["checkpoints"]["hybrid_cg_slack_edf"]
    out: List[Tuple[str, int, object]] = []
    for sd in seeds:
        s = str(sd)
        out.append(("Asym_v5_r5", sd, OARCv4CrossLayerPolicy(asym_ck[s], f"a5_{sd}", C7_OARC_DYNV_R5_CFG, True, False, "none")))
        out.append(("Asym_v5_NoTrack_r5", sd, OARCv4CrossLayerPolicy(asym_ck[s], f"ant5_{sd}", C7_OARC_DYNV_R5_CFG, False, False, "none")))
        out.append(("Asym_v5_Static_r5", sd, OARCv4CrossLayerPolicy(asym_ck[s], f"ast5_{sd}", C5_STATIC_R5_CFG, True, False, "none")))
        out.append(("RD_v5_r5", sd, OARCv4CrossLayerPolicy(rd_ck[s], f"rd5_{sd}", C7_OARC_DYNV_R5_CFG, True, False, "none")))
        out.append(("Shield_v5_r5", sd, OARCv4CrossLayerPolicy(sh_ck[s], f"sh5_{sd}", C7_OARC_DYNV_R5_CFG, True, False, "none")))
        out.append(("LinearIdx_v5_r5", sd, LinearIndexOARCv4Policy(lin_ck[s], f"lin5_{sd}", C7_OARC_DYNV_R5_CFG, True, False)))
        out.append(("HybridSlack_v5_r5", sd, HybridCGSlackOARCv4Policy(hsl_ck[s], f"hsl5_{sd}", C7_OARC_DYNV_R5_CFG, True, False)))
    out.append(("CG_Type1_PF", -1, CGType1PFBaseline("cg_t1")))
    return out


# ---------------------------------------------------------------------------
# 2. Full End-to-End `DEV [1016..1079]` Runner, Statistical Tests & Report
# ---------------------------------------------------------------------------

def run_v5_dev64_study(
    out_dir: Path = V5_OUT_DIR,
    split: str = "dev",
    episodes: Tuple[int, ...] = P1_DEV64_EPISODES,
    cf_episodes: Tuple[int, ...] = P1_CF32_EPISODES,
    seeds: Tuple[int, ...] = E3_SEEDS_10,
    cf_seeds: Tuple[int, ...] = V45_SEEDS_5,
    n_boot: int = 4000,
    max_workers: int = 16,
) -> dict:
    if split == "cert":
        raise PermissionError("v5 study is strictly DEV/TRAIN only — CERT access is forbidden!")
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    n96 = verify_all_96_frozen_locks_untouched()
    verify_p2_checkpoint_hashes()

    b1 = json.loads(P1B1_BUNDLE.read_text(encoding="utf-8"))
    p1 = json.loads(P1_TRAIN_BUNDLE.read_text(encoding="utf-8"))
    tag = "dev64" if split == "dev" else f"{split}_smoke"

    pa_path = out_dir / f"v5_panel_a_phy_{tag}.json"
    pb_path = out_dir / f"v5_panel_b_nonbler_{tag}.json"
    pc_path = out_dir / f"v5_panel_c_main_cf_{tag}.json"

    # ---------------- PANEL A: Continuous PHY (min_mcs=0 & legacy min_mcs=5) ----------------
    if pa_path.exists():
        da = json.loads(pa_path.read_text(encoding="utf-8"))
        print(f"[v5 Panel A] Loaded cached {pa_path.name}.", flush=True)
    else:
        ta = time.perf_counter()
        jobs_a = []
        for scen in ("phy_m0_sinr_nom", "phy_m0_sinr_olla", "phy_m5_sinr_nom"):
            for arm, sd, pol in _build_phy_arm_policies(b1, p1, seeds):
                jobs_a.append((scen, arm, sd, pol, split, episodes))
        raw_a: Dict[str, dict] = {}
        ep_a: Dict[str, dict] = {}
        print(f"[v5 Panel A] Running Continuous PHY ({split}, N={len(episodes)}): {len(jobs_a)} jobs...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs_a))) as pool:
            for scen, arm, sd, agg, rows in pool.map(_v5_scenario_worker, jobs_a):
                raw_a.setdefault(scen, {}).setdefault(arm, {})[str(sd)] = agg
                ep_a.setdefault(scen, {}).setdefault(arm, {})[str(sd)] = rows
                done += 1
                if done % 36 == 0 or done == len(jobs_a):
                    print(f"  [v5 Panel A] {done}/{len(jobs_a)} done ({time.perf_counter() - ta:.1f}s)", flush=True)
        da = {"raw": raw_a, "ep": ep_a, "elapsed_seconds": round(time.perf_counter() - ta, 2)}
        write_json(pa_path, da)

    # ---------------- PANEL B: Non-BLER TSCAI-Drift & Burst ----------------
    if pb_path.exists():
        db = json.loads(pb_path.read_text(encoding="utf-8"))
        print(f"[v5 Panel B] Loaded cached {pb_path.name}.", flush=True)
    else:
        tb = time.perf_counter()
        jobs_b = []
        for scen in ("nonbler_periodic_tscai_drift", "nonbler_async_burst"):
            for arm, sd, pol in _build_nonbler_arm_policies(b1, p1, seeds):
                jobs_b.append((scen, arm, sd, pol, split, episodes))
        raw_b: Dict[str, dict] = {}
        ep_b: Dict[str, dict] = {}
        print(f"[v5 Panel B] Running Non-BLER TSCAI-Drift & Burst ({split}, N={len(episodes)}): {len(jobs_b)} jobs...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs_b))) as pool:
            for scen, arm, sd, agg, rows in pool.map(_v5_scenario_worker, jobs_b):
                raw_b.setdefault(scen, {}).setdefault(arm, {})[str(sd)] = agg
                ep_b.setdefault(scen, {}).setdefault(arm, {})[str(sd)] = rows
                done += 1
                if done % 36 == 0 or done == len(jobs_b):
                    print(f"  [v5 Panel B] {done}/{len(jobs_b)} done ({time.perf_counter() - tb:.1f}s)", flush=True)
        db = {"raw": raw_b, "ep": ep_b, "elapsed_seconds": round(time.perf_counter() - tb, 2)}
        write_json(pb_path, db)

    # ---------------- PANEL C: Main In-Dist + 3-Stress + Tighten + CF Override ----------------
    if pc_path.exists():
        dc = json.loads(pc_path.read_text(encoding="utf-8"))
        print(f"[v5 Panel C] Loaded cached {pc_path.name}.", flush=True)
    else:
        tc = time.perf_counter()
        asym_ck, sh_ck = b1["checkpoints"]["asym_credit"], b1["checkpoints"]["shield_in_loop_r5"]
        rd_ck = p1["checkpoints"]["learned_rd"]
        lin_ck, hsl_ck = p1["checkpoints"]["linear_idx_cem"], p1["checkpoints"]["hybrid_cg_slack_edf"]
        jobs_c = [("CG_Type1_PF", -1, CGType1PFBaseline("cg_t1"), C8_SHIFTS, split, episodes, False)]
        for sd in seeds:
            s = str(sd)
            jobs_c.append(("Asym_v5_r5", sd, OARCv4CrossLayerPolicy(asym_ck[s], f"a5_{sd}", C7_OARC_DYNV_R5_CFG, True, False, "none"), C8_SHIFTS, split, episodes, False))
            jobs_c.append(("Asym_v5_SlackRetry", sd, OARCv4CrossLayerPolicy(asym_ck[s], f"asr5_{sd}", C7_OARC_DYNV_R5_CFG, True, False, "slack_retry"), C8_SHIFTS, split, episodes, False))
            jobs_c.append(("Asym_v5_Static_r5", sd, OARCv4CrossLayerPolicy(asym_ck[s], f"ast5_{sd}", C5_STATIC_R5_CFG, True, False, "none"), C8_SHIFTS, split, episodes, False))
            jobs_c.append(("RD_v5_r5", sd, OARCv4CrossLayerPolicy(rd_ck[s], f"rd5_{sd}", C7_OARC_DYNV_R5_CFG, True, False, "none"), C8_SHIFTS, split, episodes, False))
            jobs_c.append(("Shield_v5_r5", sd, OARCv4CrossLayerPolicy(sh_ck[s], f"sh5_{sd}", C7_OARC_DYNV_R5_CFG, True, False, "none"), C8_SHIFTS, split, episodes, False))
            jobs_c.append(("LinearIdx_v5_r5", sd, LinearIndexOARCv4Policy(lin_ck[s], f"lin5_{sd}", C7_OARC_DYNV_R5_CFG, True, False), C8_SHIFTS, split, episodes, False))
            jobs_c.append(("HybridSlack_v5_r5", sd, HybridCGSlackOARCv4Policy(hsl_ck[s], f"hsl5_{sd}", C7_OARC_DYNV_R5_CFG, True, False), C8_SHIFTS, split, episodes, False))

        ind_raw, ind_ep, sh_raw, sh_ep = {}, {}, {}, {}
        print(f"[v5 Panel C] Running Main + 3-Stress + Tighten ({split}, N={len(episodes)}): {len(jobs_c)} jobs...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=min(max_workers, len(jobs_c))) as pool:
            for arm, sd, i3, ie, sa, se in pool.map(_c8_main_worker, jobs_c):
                ind_raw.setdefault(arm, {})[str(sd)] = i3
                ind_ep.setdefault(arm, {})[str(sd)] = ie
                sh_raw.setdefault(arm, {})[str(sd)] = sa
                sh_ep.setdefault(arm, {})[str(sd)] = se
                done += 1
                if done % 16 == 0 or done == len(jobs_c):
                    print(f"  [v5 Panel C] {done}/{len(jobs_c)} done ({time.perf_counter() - tc:.1f}s)", flush=True)

        # Counterfactual Override Audit (`N=32`, 5 seeds)
        cf_jobs = []
        for sd in cf_seeds:
            s = str(sd)
            for rg in ("nominal_inf", "imp_high_bler_20pct", "ood_sla_tighten_pure"):
                cf_jobs.append(("Asym_v5_r5", sd, OARCv4CrossLayerPolicy(asym_ck[s], f"cf_a5_{sd}", C7_OARC_DYNV_R5_CFG, True, False, "none", True), rg, split, cf_episodes))
                cf_jobs.append(("Asym_v5_SlackRetry", sd, OARCv4CrossLayerPolicy(asym_ck[s], f"cf_asr_{sd}", C7_OARC_DYNV_R5_CFG, True, False, "slack_retry", True), rg, split, cf_episodes))
                cf_jobs.append(("RD_v5_r5", sd, OARCv4CrossLayerPolicy(rd_ck[s], f"cf_rd_{sd}", C7_OARC_DYNV_R5_CFG, True, False, "none", True), rg, split, cf_episodes))
                cf_jobs.append(("Shield_v5_r5", sd, OARCv4CrossLayerPolicy(sh_ck[s], f"cf_sh_{sd}", C7_OARC_DYNV_R5_CFG, True, False, "none", True), rg, split, cf_episodes))
        cf_bkt: Dict[str, Dict[str, List[dict]]] = {}
        with ProcessPoolExecutor(max_workers=min(max_workers, len(cf_jobs))) as pool:
            for arm, rg, _, rates in pool.map(_v5_cf_worker, cf_jobs):
                cf_bkt.setdefault(arm, {}).setdefault(rg, []).append(rates)
        cf_agg = {
            arm: {rg: {k: round(sum(r[k] for r in rows) / float(len(rows)), 5) for k in rows[0]} for rg, rows in rg_map.items()}
            for arm, rg_map in cf_bkt.items()
        }
        dc = {"ind_raw": ind_raw, "ind_ep": ind_ep, "sh_raw": sh_raw, "sh_ep": sh_ep, "cf_agg": cf_agg, "elapsed_seconds": round(time.perf_counter() - tc, 2)}
        write_json(pc_path, dc)

    # ---------------- MERGE, STATS & STRICT ABSOLUTE + RELATIVE GATES ----------------
    all_sc_raw = {**da["raw"], **db["raw"]}
    all_sc_ep = {**da["ep"], **db["ep"]}
    agg_sc = {sc: _agg_scenario_dict(amap) for sc, amap in all_sc_raw.items()}
    # Add trigger counts into agg_sc cleanly
    for sc, amap in all_sc_raw.items():
        for arm, sd_map in amap.items():
            agg_sc[sc][arm]["tscai_drift_triggers_tot"] = sum(int(v.get("tscai_drift_triggers", 0)) for v in sd_map.values())

    ind_agg = _agg_arms(dc["ind_raw"])
    sh_agg_3 = _agg_shifts(dc["sh_raw"], C5_STRESS_3)
    sh_agg_tig = _agg_shifts(dc["sh_raw"], ("ood_sla_tighten_pure",))
    cf_agg = dc["cf_agg"]

    def _sc_cl(scen: str, arm: str, key: str) -> List[List[float]]:
        sd_map = all_sc_ep[scen][arm]
        if "-1" in sd_map:
            return [[float(r[key]) for r in sd_map["-1"]]]
        return [[float(r[key]) for r in sd_map[str(sd)]] for sd in seeds]

    def _ind_cl(arm: str, key: str) -> List[List[float]]:
        if "-1" in dc["ind_ep"][arm]:
            return [_cluster_ind_by_ep(dc["ind_ep"][arm]["-1"], episodes, key)]
        return [_cluster_ind_by_ep(dc["ind_ep"][arm][str(sd)], episodes, key) for sd in seeds]

    def _s3_cl(arm: str) -> List[List[float]]:
        if "-1" in dc["sh_ep"][arm]:
            return [[sum(dc["sh_ep"][arm]["-1"][rg][i]["met"] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))]]
        return [[sum(dc["sh_ep"][arm][str(sd)][rg][i]["met"] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))] for sd in seeds]

    # Family 1: Continuous PHY (`min_mcs = 0`)
    tests_phy = {
        "V5_SINRNom_vs_CG3_Met": clustered_paired_bootstrap_es(_sc_cl("phy_m0_sinr_nom", "Asym_v5_r5", "met"), _sc_cl("phy_m0_sinr_nom", "CG_URLLC_OLLA3%", "met"), n_boot, 6101),
        "V5_SINRNom_vs_CG3_AET": clustered_paired_bootstrap_es(_sc_cl("phy_m0_sinr_nom", "Asym_v5_r5", "async"), _sc_cl("phy_m0_sinr_nom", "CG_URLLC_OLLA3%", "async"), n_boot, 6102),
        "V5_SINRNom_vs_Linear_AET": clustered_paired_bootstrap_es(_sc_cl("phy_m0_sinr_nom", "Asym_v5_r5", "async"), _sc_cl("phy_m0_sinr_nom", "LinearIdx_v5_r5", "async"), n_boot, 6103),
        "V5_SINRNom_vs_Hybrid_AET": clustered_paired_bootstrap_es(_sc_cl("phy_m0_sinr_nom", "Asym_v5_r5", "async"), _sc_cl("phy_m0_sinr_nom", "HybridSlack_v5_r5", "async"), n_boot, 6104),
        "V5_SINROLLA_vs_StaticNoLA_Met": clustered_paired_bootstrap_es(_sc_cl("phy_m0_sinr_olla", "Asym_v5_r5", "met"), _sc_cl("phy_m0_sinr_olla", "Asym_v5_Static_NoLA_r5", "met"), n_boot, 6105),
        "V5_SINROLLA_vs_StaticNoLA_AET": clustered_paired_bootstrap_es(_sc_cl("phy_m0_sinr_olla", "Asym_v5_r5", "async"), _sc_cl("phy_m0_sinr_olla", "Asym_v5_Static_NoLA_r5", "async"), n_boot, 6106),
        "V5_SINROLLA_vs_CG3_Met": clustered_paired_bootstrap_es(_sc_cl("phy_m0_sinr_olla", "Asym_v5_r5", "met"), _sc_cl("phy_m0_sinr_olla", "CG_URLLC_OLLA3%", "met"), n_boot, 6107),
        "V5_SINROLLA_vs_CG3_AET": clustered_paired_bootstrap_es(_sc_cl("phy_m0_sinr_olla", "Asym_v5_r5", "async"), _sc_cl("phy_m0_sinr_olla", "CG_URLLC_OLLA3%", "async"), n_boot, 6108),
    }
    _apply_holm_inplace(tests_phy)

    # Family 2: Non-BLER TSCAI-Drift & Burst
    tests_nonbler = {
        "V5_TSCAI_vs_NoTrack_Met": clustered_paired_bootstrap_es(_sc_cl("nonbler_periodic_tscai_drift", "Asym_v5_r5", "met"), _sc_cl("nonbler_periodic_tscai_drift", "Asym_v5_NoTrack_r5", "met"), n_boot, 6201),
        "V5_TSCAI_vs_NoTrack_AET": clustered_paired_bootstrap_es(_sc_cl("nonbler_periodic_tscai_drift", "Asym_v5_r5", "async"), _sc_cl("nonbler_periodic_tscai_drift", "Asym_v5_NoTrack_r5", "async"), n_boot, 6202),
        "V5_TSCAI_vs_Linear_AET": clustered_paired_bootstrap_es(_sc_cl("nonbler_periodic_tscai_drift", "Asym_v5_r5", "async"), _sc_cl("nonbler_periodic_tscai_drift", "LinearIdx_v5_r5", "async"), n_boot, 6203),
        "V5_TSCAI_vs_Hybrid_AET": clustered_paired_bootstrap_es(_sc_cl("nonbler_periodic_tscai_drift", "Asym_v5_r5", "async"), _sc_cl("nonbler_periodic_tscai_drift", "HybridSlack_v5_r5", "async"), n_boot, 6204),
        "V5_Burst_vs_Linear_AET": clustered_paired_bootstrap_es(_sc_cl("nonbler_async_burst", "Asym_v5_r5", "async"), _sc_cl("nonbler_async_burst", "LinearIdx_v5_r5", "async"), n_boot, 6205),
        "V5_Burst_vs_Hybrid_AET": clustered_paired_bootstrap_es(_sc_cl("nonbler_async_burst", "Asym_v5_r5", "async"), _sc_cl("nonbler_async_burst", "HybridSlack_v5_r5", "async"), n_boot, 6206),
    }
    _apply_holm_inplace(tests_nonbler)

    # Family 3: Minimal-Override `SlackRetry` & Main Pareto vs `Shield`, `Linear`, `Hybrid`
    tests_main = {
        "V5_SlackRetry_vs_Linear_AET": clustered_paired_bootstrap_es(_ind_cl("Asym_v5_SlackRetry", "async"), _ind_cl("LinearIdx_v5_r5", "async"), n_boot, 6301),
        "V5_SlackRetry_vs_Hybrid_AET": clustered_paired_bootstrap_es(_ind_cl("Asym_v5_SlackRetry", "async"), _ind_cl("HybridSlack_v5_r5", "async"), n_boot, 6302),
        "V5_SlackRetry_vs_Shield_AET": clustered_paired_bootstrap_es(_ind_cl("Asym_v5_SlackRetry", "async"), _ind_cl("Shield_v5_r5", "async"), n_boot, 6303),
        "V5_SafeDef_vs_Shield_Stress3": clustered_paired_bootstrap_es(_s3_cl("Asym_v5_r5"), _s3_cl("Shield_v5_r5"), n_boot, 6304),
        "V5_SafeDef_vs_Linear_Stress3": clustered_paired_bootstrap_es(_s3_cl("Asym_v5_r5"), _s3_cl("LinearIdx_v5_r5"), n_boot, 6305),
        "V5_SafeDef_vs_Hybrid_Stress3": clustered_paired_bootstrap_es(_s3_cl("Asym_v5_r5"), _s3_cl("HybridSlack_v5_r5"), n_boot, 6306),
        "V5_SafeDef_vs_Static_Stress3": clustered_paired_bootstrap_es(_s3_cl("Asym_v5_r5"), _s3_cl("Asym_v5_Static_r5"), n_boot, 6307),
    }
    _apply_holm_inplace(tests_main)

    # Evaluate Strict Pre-Registered Gates
    dynv_nola_met_diff = agg_sc["phy_m0_sinr_nom"]["Asym_v5_NoLA_r5"]["met"] - agg_sc["phy_m0_sinr_nom"]["Asym_v5_Static_NoLA_r5"]["met"]
    gate_phy = {
        "sinr_nom_abs_met_ge_95": agg_sc["phy_m0_sinr_nom"]["Asym_v5_r5"]["met"] >= 0.950,
        "sinr_nom_zero_dynv_met_tax": dynv_nola_met_diff >= -0.005,
        "sinr_nom_beats_cg3_lin_hyb_holm": all(
            tests_phy[k]["sig_holm_005"] and tests_phy[k]["mean_diff"] > 0.0
            for k in ("V5_SINRNom_vs_CG3_Met", "V5_SINRNom_vs_CG3_AET", "V5_SINRNom_vs_Linear_AET", "V5_SINRNom_vs_Hybrid_AET")
        ),
        "sinr_olla_abs_met_ge_80": agg_sc["phy_m0_sinr_olla"]["Asym_v5_r5"]["met"] >= 0.800,
        "sinr_olla_beats_static_and_cg3_both_axes_holm": all(
            tests_phy[k]["sig_holm_005"] and tests_phy[k]["mean_diff"] > 0.0
            for k in ("V5_SINROLLA_vs_StaticNoLA_Met", "V5_SINROLLA_vs_StaticNoLA_AET", "V5_SINROLLA_vs_CG3_Met", "V5_SINROLLA_vs_CG3_AET")
        ),
    }
    gate_phy["PASS"] = all(gate_phy.values())

    burst_tax = agg_sc["nonbler_async_burst"]["Asym_v5_r5"]["async"] - agg_sc["nonbler_async_burst"]["Asym_v5_Static_r5"]["async"]
    gate_tscai = {
        "tscai_abs_met_ge_90": agg_sc["nonbler_periodic_tscai_drift"]["Asym_v5_r5"]["met"] >= 0.900,
        "tscai_beats_notrack_lin_hyb_holm": all(
            tests_nonbler[k]["sig_holm_005"] and tests_nonbler[k]["mean_diff"] > 0.0
            for k in ("V5_TSCAI_vs_NoTrack_Met", "V5_TSCAI_vs_NoTrack_AET", "V5_TSCAI_vs_Linear_AET", "V5_TSCAI_vs_Hybrid_AET")
        ),
        "burst_met_ge_995_zero_false_trigs_and_zero_tax": (
            agg_sc["nonbler_async_burst"]["Asym_v5_r5"]["met"] >= 0.995
            and agg_sc["nonbler_async_burst"]["Asym_v5_r5"]["tscai_drift_triggers_tot"] == 0
            and cf_agg["Asym_v5_r5"]["nominal_inf"]["tscai_drift_triggers"] == 0.0
            and burst_tax >= -0.005
        ),
        "burst_beats_lin_hyb_holm": all(
            tests_nonbler[k]["sig_holm_005"] and tests_nonbler[k]["mean_diff"] > 0.0
            for k in ("V5_Burst_vs_Linear_AET", "V5_Burst_vs_Hybrid_AET")
        ),
    }
    gate_tscai["PASS"] = all(gate_tscai.values())

    gate_ovr = {
        "slack_retry_indist_met_ge_995": ind_agg["Asym_v5_SlackRetry"]["all_slas_met_frac_mean"] >= 0.995,
        "slack_retry_nom_ovr_le_15pct": cf_agg["Asym_v5_SlackRetry"]["nominal_inf"]["cbf_true_override_frac"] <= 0.150,
        "slack_retry_aet_noninf_shield_and_beats_lin_hyb": (
            tests_main["V5_SlackRetry_vs_Shield_AET"]["mean_diff"] >= -0.010
            and tests_main["V5_SlackRetry_vs_Linear_AET"]["sig_holm_005"]
            and tests_main["V5_SlackRetry_vs_Linear_AET"]["mean_diff"] > 0.0
            and tests_main["V5_SlackRetry_vs_Hybrid_AET"]["sig_holm_005"]
            and tests_main["V5_SlackRetry_vs_Hybrid_AET"]["mean_diff"] > 0.0
        ),
        "safedef_beats_shield_lin_hyb_stress3_holm": all(
            tests_main[k]["sig_holm_005"] and tests_main[k]["mean_diff"] > 0.0
            for k in ("V5_SafeDef_vs_Shield_Stress3", "V5_SafeDef_vs_Linear_Stress3", "V5_SafeDef_vs_Hybrid_Stress3")
        ),
    }
    gate_ovr["PASS"] = all(gate_ovr.values())

    summary = {
        "split": split,
        "episodes": [episodes[0], episodes[-1]],
        "n_episodes": len(episodes),
        "n_seeds": len(seeds),
        "frozen_locks_verified": n96,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gates": {
            "Gate_V5_PHY": gate_phy,
            "Gate_V5_TSCAI_NonBLER": gate_tscai,
            "Gate_V5_MinimalOverride_Pareto": gate_ovr,
            "ALL_3_GATES_PASS": bool(gate_phy["PASS"] and gate_tscai["PASS"] and gate_ovr["PASS"]),
        },
        "agg_sc": agg_sc,
        "ind_agg": ind_agg,
        "sh_agg_3": sh_agg_3,
        "sh_agg_tig": sh_agg_tig,
        "cf_agg": cf_agg,
        "tests_phy": tests_phy,
        "tests_nonbler": tests_nonbler,
        "tests_main": tests_main,
    }
    write_json(out_dir / f"summary_v5_{tag}.json", summary)
    _write_v5_report(summary, out_dir / (f"REPORT_V5_DEV64.md" if split == "dev" else f"REPORT_V5_{tag.upper()}.md"))
    print(
        f"[v5 DONE] {tag} in {summary['elapsed_seconds']:.1f}s | "
        f"PHY={gate_phy['PASS']} | TSCAI={gate_tscai['PASS']} | OVR={gate_ovr['PASS']} | ALL={summary['gates']['ALL_3_GATES_PASS']}",
        flush=True,
    )
    return summary


def _fmt_tr(name: str, t: dict) -> str:
    return (
        f"| `{name}` | {t['mean_diff']*100:+.2f} pp | [{t['ci95_low']*100:+.2f}, {t['ci95_high']*100:+.2f}] pp | "
        f"{t['ep_win_tie_loss']} | {t['boot_p_raw_str']} | {t['p_holm_str']} | **{t['sig_holm_005']}** |"
    )


def _write_v5_report(s: dict, out_md: Path) -> None:
    sc, ind, s3, tig, cf = s["agg_sc"], s["ind_agg"], s["sh_agg_3"], s["sh_agg_tig"], s["cf_agg"]
    gp, gt, go = s["gates"]["Gate_V5_PHY"], s["gates"]["Gate_V5_TSCAI_NonBLER"], s["gates"]["Gate_V5_MinimalOverride_Pareto"]

    def _s3m(arm: str) -> float:
        return sum(s3[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0

    md: List[str] = [
        f"# v5 Cross-Layer Validation Report (`OARC-v4` — `{s['split'].upper()} [{s['episodes'][0]}..{s['episodes'][1]}]`, `N = {s['n_episodes']}`, `{s['n_seeds']}` Seeds)",
        "",
        f"- **96/96 Prior Frozen Locks Verified**: `{s['frozen_locks_verified']}/96` | **Zero Retraining** | **`CERT` Access**: `False` | **Runtime**: `{s['elapsed_seconds']:.1f}s`",
        "- **Unified `All-Met%` Definition Across ALL Tables**: Fraction of episodes in which **EVERY protected UE meets its individual SLA (`every CPT UE >= 98.0%` AND `every PVI UE >= 90.0%`)**.",
        f"- **`Gate_V5_PHY`**: **`{gp['PASS']}`** (`{gp}`)",
        f"- **`Gate_V5_TSCAI_NonBLER`**: **`{gt['PASS']}`** (`{gt}`)",
        f"- **`Gate_V5_MinimalOverride_Pareto`**: **`{go['PASS']}`** (`{go}`)",
        f"- **ALL 3 STRICT ABSOLUTE + RELATIVE GATES PASS**: **`{s['gates']['ALL_3_GATES_PASS']}`**",
        "",
        "## 1. Continuous SINR-Margin BLER + Chase + Real Closed-Loop OLLA (Explicit `All-Met%` in Every Column)",
        "",
        "| Arm | `m0 SINR-Nom` **All-Met%** | `m0 SINR-Nom` AET% | `m0 SINR-Nom` BLER | `m0 SINR-OLLA` **All-Met%** | `m0 SINR-OLLA` AET% | `m0 SINR-OLLA` BLER | `m5 SINR-Nom` **All-Met%** | `m5 SINR-Nom` AET% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("Asym_v5_r5", "Asym_v5_NoLA_r5", "Asym_v5_Static_NoLA_r5", "RD_v5_r5", "Shield_v5_r5", "LinearIdx_v5_r5", "HybridSlack_v5_r5", "CG_URLLC_OLLA3%", "CG_StdOLLA10%"):
        n0, o0, n5 = sc["phy_m0_sinr_nom"][arm], sc["phy_m0_sinr_olla"][arm], sc["phy_m5_sinr_nom"][arm]
        md.append(
            f"| `{arm}` | **{n0['met']*100:.2f}%** | {n0['async']*100:.2f}% | {n0['emp_init_bler']*100:.2f}% | "
            f"**{o0['met']*100:.2f}%** | {o0['async']*100:.2f}% | {o0['emp_init_bler']*100:.2f}% | "
            f"**{n5['met']*100:.2f}%** | {n5['async']*100:.2f}% |"
        )

    md += [
        "",
        "## 2. Strictly Non-BLER Disturbances: `TSCAI-Drift` & `Async Burst` (Explicit `All-Met%` Mandatory!)",
        "",
        "| Arm | `TSCAI-Drift` **All-Met%** | `TSCAI-Drift` CPT/PVI% | `TSCAI-Drift` AET% | `TSCAI` Drift Trigs | `Burst` **All-Met%** | `Burst` AET% | `Burst` False Trigs |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ("Asym_v5_r5", "Asym_v5_NoTrack_r5", "Asym_v5_Static_r5", "RD_v5_r5", "Shield_v5_r5", "LinearIdx_v5_r5", "HybridSlack_v5_r5", "CG_Type1_PF"):
        td, tb = sc["nonbler_periodic_tscai_drift"][arm], sc["nonbler_async_burst"][arm]
        md.append(
            f"| `{arm}` | **{td['met']*100:.2f}%** | {td['plc']*100:.2f}% / {td['vis']*100:.2f}% | {td['async']*100:.2f}% | {td['tscai_drift_triggers_tot']} | "
            f"**{tb['met']*100:.2f}%** | {tb['async']*100:.2f}% | {tb['tscai_drift_triggers_tot']} |"
        )

    md += [
        "",
        "## 3. Minimal-Intervention `Lex-BBF` (`SlackRetry`) & Transparent Pareto vs. `Shield` / `Learned_RD` / Equal-Frontend Baselines",
        "",
        "| Arm | In-Dist **All-Met%** | In-Dist AET% | In-Dist W-UE% | BLER20% | OLLA% | Recov28% | **3-Stress** | Tighten% | **Nom CBF Ovr%** (UE / Slot) | Nom TSCAI False Trigs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for arm in ("Asym_v5_r5", "Asym_v5_SlackRetry", "Asym_v5_Static_r5", "RD_v5_r5", "Shield_v5_r5", "LinearIdx_v5_r5", "HybridSlack_v5_r5", "CG_Type1_PF"):
        ia = ind[arm]
        if arm in cf:
            c = cf[arm]["nominal_inf"]
            ovr_s = f"**{c['cbf_true_override_frac']*100:.2f}%** ({c['ue_set_change_frac']*100:.1f}% / {c['slot_only_swap_frac']*100:.1f}%)"
            trg_s = f"{c['tscai_drift_triggers']:.2f}"
        else:
            ovr_s, trg_s = "—", "—"
        md.append(
            f"| `{arm}` | **{ia['all_slas_met_frac_mean']*100:.2f}%** | {ia['async_event_rate_mean']*100:.2f}% | {ia['async_worst_ue_mean']*100:.2f}% | "
            f"{s3['imp_high_bler_20pct'][arm]['all_slas_met_frac_mean']*100:.2f}% | {s3['phy_olla_inspired_shock'][arm]['all_slas_met_frac_mean']*100:.2f}% | "
            f"{s3['ns_bler_recover_28pct_10s'][arm]['all_slas_met_frac_mean']*100:.2f}% | **{_s3m(arm):.2f}%** | "
            f"{tig['ood_sla_tighten_pure'][arm]['all_slas_met_frac_mean']*100:.2f}% | {ovr_s} | {trg_s} |"
        )

    for sec_title, tmap in (
        ("4a. Continuous PHY Confirmatory Tests (`Gate_V5_PHY`)", s["tests_phy"]),
        ("4b. Non-BLER `TSCAI-Drift` & `Burst` Tests (`Gate_V5_TSCAI_NonBLER`)", s["tests_nonbler"]),
        ("4c. Minimal-Override & Transparent Pareto Tests (`Gate_V5_MinimalOverride_Pareto`)", s["tests_main"]),
    ):
        md += ["", f"### {sec_title}", "", "| Test | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p | Holm p | Sig `<= 0.05` |", "|---|---:|---|---|---:|---:|:---:|"]
        for k, v in tmap.items():
            md.append(_fmt_tr(k, v))

    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="v5 OARC-v4 Cross-Layer Study (`DEV [1016..1079]`, ZERO CERT access)")
    ap.add_argument("--smoke-train", action="store_true")
    ap.add_argument("--max-workers", type=int, default=16)
    args = ap.parse_args()
    if args.smoke_train:
        run_v5_dev64_study(
            out_dir=V5_OUT_DIR / "_smoke_train",
            split="train",
            episodes=(10, 11),
            cf_episodes=(10, 11),
            seeds=(11, 22),
            cf_seeds=(11, 22),
            n_boot=100,
            max_workers=min(args.max_workers, 4),
        )
        return
    run_v5_dev64_study(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
