"""v6.1 Core-Refined Unified Cross-Layer Study (`OARC-v4.6`, DEV64 -> Blind CERT16 Ready).

Clean successor to `v6_unified_study.py` preserving ALL `171/171` prior frozen locks:
  - `96` prior frozen locks (`v4`..`P2 CERT14`)
  - `17` `v5.2` DEV archive locks
  - `22` `v5.3` DEV archive locks
  - `18` `v5.3` CERT15 final blind-confirmation locks
  - `18` `v6` DEV archive locks

Organizes the entire study cleanly around ONE Primary Contribution + ONE Supporting Contribution
(per `THESIS_GOALS.md` Section 1) while separating extensions and honest validity boundaries:
  - PRIMARY (Core RL + VQ): Barrier-free `Slot-Aligned AsymCredit-VQ-CPPO` (`225` params) breaking
    the open-loop `NoVQ` safety-efficiency cliff (verified across the COMPLETE 5-point 10-seed
    same-collector `NoVQ` Pareto frontier `lam_max in {2.2, 4.0, 5.0, 6.0, 8.0}`) and eliminating
    Shield Addiction while beating equal-frontend `CausalExact1Batch_BnB`, `LinearIdx`, `HybridSlack`,
    `VQ-DPP`, `M-LWDF`, and `CG_Type1_PF`.
  - SUPPORTING (Causal Risk-Adaptive Cross-Layer Execution): `OARC-v4.6` combining the symmetric
    Freedman-Bernstein risk-adaptive barrier (`r_min = 3` in nominal -> `r_stress = 5` ONLY under
    causal `link_stress`, eliminating permanent batch-0 PLC takeover!) with pure-dynamic `OARC-LA v2`
    (tested on continuous SINR and honestly labeled 3GPP TS 38.214 Table 5.1.3.1-1 abstract LDPC link).
  - EXTENSIONS & VALIDITY ENVELOPE: `CausalTSCAI v2` + `NoisySR`, congested `24/32 UE`, ExtVal,
    PDCCH/Load sweeps with SLA-feasible `NonCausal_SLAFeasible_Oracle_BnB` and `CausalExact1Batch_BnB`,
    matched `10x64` sensitivity, honest Proposition 6 assumptions + empirical correlated-fade gap,
    and measured per-batch latency & training/tuning cost ledger.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config, sha256_file, write_json
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.external_validity_c6_v4 import (
    MultiCellICIChannel,
    make_shifted_mix_cfg,
    run_episode_c6_custom_tsn,
)
from r20_6g_tsn.hetero_vq.fair_baselines_and_offpol_c7_v4 import UnalignedTwoHopTandemTSNPort
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_scaled_cell_config
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import _agg_arms, _agg_shifts
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_OARC_DYNV_R3_CFG, C5_STATIC_R5_CFG, C5_STRESS_3
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import (
    C6_LOO_NOCBF_CFG,
    _apply_holm_inplace,
    clustered_paired_bootstrap_es,
)
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, _c8_main_worker
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.std_rl.oarc_v4_crosslayer import (
    build_tscai_drift_sweep_messages,
    make_v5_phy_cfg,
    make_v5_phy_channel,
)
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import (
    OARCv45CrossLayerPolicy,
    make_congested_scaled_cell_config,
)
from r20_6g_tsn.std_rl.p1_3_4_credibility_and_generalization import (
    AsyncOnlyEDFCeilingPolicy,
    build_nonbler_async_burst_messages,
    build_nonbler_periodic_tscai_drift_messages,
    compute_exogenous_grant_capacity_bound,
    make_load_scaled_cfg,
    make_pdcch_cfg,
)
from r20_6g_tsn.std_rl.p1_mainline_b_backbone import P1B1_BUNDLE
from r20_6g_tsn.std_rl.run_p1_1_2_study import P1_CF32_EPISODES, P1_DEV64_EPISODES, P1_TRAIN_BUNDLE
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import (
    EXTVAL_REGIMES as V5_EXTVAL_REGIMES,
    PDCCH_LOAD_REGIMES,
    _agg_raw_ind_dict,
    _agg_v51_scen_dict,
    _fmt_base_pass,
    _fmt_p,
    _fmt_pct_ci,
    _mat_ind,
    _mat_scen,
    _mat_shift,
    _mat_stress3,
    _rollout_slip_counts_ind,
    _v51_raw_indist_worker,
    base_episode_all_pass_stats,
    clustered_mean_ci95,
)
from r20_6g_tsn.std_rl.v5_3_train_asym_novq import V53_ASYM_NOVQ_BUNDLE
from r20_6g_tsn.std_rl.v5_3_unified_study import _agg_cf_v53, _v53_cf_audit_worker
from r20_6g_tsn.std_rl.v6_slot_aligned_and_novq_trainers import (
    V6_NOVQ_TUNED_BUNDLE,
    V6_SLOT_ALIGNED_REW_BUNDLE,
)
from r20_6g_tsn.std_rl.v6_unified_study import (
    CERT16_EPISODES,
    CERT16_SUB_EPISODES,
    V6_EXTVAL_REGIMES,
    V6_NOISY_SR_DROP_PROB,
    V6_NOISY_SR_EXTRA_DELAY_US,
    V6_TSCAI_CORE_SCENARIOS,
    V6_TSCAI_CTRL_NOISY_SCENARIOS,
    _agg_v6_scen_dict,
)
from r20_6g_tsn.std_rl.v6_1_core_refinement import (
    BufferedMLWDFOARCv46Policy,
    BufferedVQDPPOARCv46Policy,
    CausalExact1BatchBnBPolicy,
    HybridCGSlackOARCv46Policy,
    LinearIndexOARCv46Policy,
    NonCausalSLAFeasibleOracleBnB,
    OARC_V61_ADAPT_BASE_CFG,
    OARCv46CrossLayerPolicy,
    benchmark_v61_runtime_including_exact_bnb,
    compute_honest_proposition6_table,
    make_abstract_ldpc_phy_channel,
)
from r20_6g_tsn.std_rl.v6_1_novq_pareto_trainer import (
    V61_NOVQ_PARETO_BUNDLE,
    V61_OUT_DIR,
    verify_all_171_prior_locks_untouched,
)


V61_CERT16_DEFAULT_OUT_DIR = Path("r20_6g_tsn/artifacts/v6_1_cert16_final_20261202")
V61_OARCV46_RULES = V61_OUT_DIR / "v61_oarc_v46_train120_tuned_rules_and_bnb.json"

V61_PHY_SCENARIOS: Tuple[str, ...] = (
    "phy_m0_sinr_nom",
    "phy_m0_sinr_olla",
    "phy_m5_sinr_nom",
    "abstract_ldpc_nom",
    "abstract_ldpc_olla_shock",
)

V61_DETERMINISTIC_ARMS = {
    "CausalExact1Batch_BnB",
    "VQDPP_v61_Tuned",
    "MLWDF_v61_Tuned",
    "CG_Type1_PF",
    "CG_StdOLLA10%",
    "CG_URLLC_OLLA3%",
    "AsyncOnly_EDF_Ceiling",
    "NonCausal_SLAFeasible_Oracle_BnB",
}


def _seeds_for_arm(arm: str, seeds: Tuple[int, ...]) -> Tuple[int, ...]:
    return (seeds[0],) if arm in V61_DETERMINISTIC_ARMS else seeds


# ---------------------------------------------------------------------------
# 1. Cryptographic `--final-cert16` Guard (Verifies ALL `171/171` Prior Locks)
# ---------------------------------------------------------------------------

def verify_v61_cert16_preflight_guard(protocol_path: Path, confirm_single_shot: bool) -> dict:
    if not confirm_single_shot:
        raise PermissionError("CERT16 refused: must pass `--i-accept-single-shot-cert16` explicitly.")
    if protocol_path is None or not protocol_path.exists():
        raise PermissionError(f"CERT16 refused: locked protocol file not found: {protocol_path}")
    if "DRAFT" in protocol_path.name.upper():
        raise PermissionError(f"CERT16 refused: protocol filename contains DRAFT ({protocol_path.name}).")
    txt = protocol_path.read_text(encoding="utf-8")
    if "AWAITING EXPLICIT USER APPROVAL" in txt.upper() or "STATUS**: **DRAFT" in txt.upper():
        raise PermissionError(f"CERT16 refused: protocol {protocol_path.name} is still marked DRAFT / unapproved.")

    prior_locks = verify_all_171_prior_locks_untouched()
    pat = re.compile(r"\|\s*`([^`]+)`\s*\|\s*`([0-9a-fA-F]{64})`\s*\|")
    locked_hashes: Dict[str, str] = {m.group(1).replace("\\", "/"): m.group(2).lower() for m in pat.finditer(txt)}
    required_files = [
        "r20_6g_tsn/std_rl/v6_1_core_refinement.py",
        "r20_6g_tsn/std_rl/v6_1_novq_pareto_trainer.py",
        "r20_6g_tsn/std_rl/v6_1_unified_study.py",
        "r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_slot_aligned_rew_bundle.json",
        "r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_asym_novq_tunedpid_bundle.json",
        "r20_6g_tsn/artifacts/v6_1_refined_dev64_20261202/v61_novq_pareto_10seeds_bundle.json",
        "r20_6g_tsn/artifacts/v6_1_refined_dev64_20261202/v61_oarc_v46_train120_tuned_rules_and_bnb.json",
        "r20_6g_tsn/artifacts/p1_mainline_b_backbone_20261129/p1_b1_trained_bundle.json",
        "r20_6g_tsn/artifacts/p1_credit_and_index_20261129/p1_1_2_trained_bundle.json",
        "r20_6g_tsn/artifacts/v5_3_hardened_dev64_20261201/v53_asym_novq_samepid_bundle.json",
    ]
    missing_in_proto = [f for f in required_files if f not in locked_hashes]
    if missing_in_proto:
        raise RuntimeError(f"CERT16 refused: protocol missing required SHA-256 entries: {missing_in_proto}")
    mismatches: List[str] = []
    for rel_p, exp_h in locked_hashes.items():
        p = Path(rel_p)
        if not p.exists():
            mismatches.append(f"MISSING {rel_p}")
        else:
            act_h = sha256_file(p).lower()
            if act_h != exp_h:
                mismatches.append(f"SHA256 MISMATCH {rel_p}: proto={exp_h[:12]} disk={act_h[:12]}")
    if mismatches:
        raise RuntimeError("CERT16 refused due to pre-execution SHA-256 mismatch:\n  " + "\n  ".join(mismatches))

    return {
        "guard_passed": True,
        "protocol_path": str(protocol_path).replace("\\", "/"),
        "protocol_sha256": sha256_file(protocol_path),
        "prior_locks_verified": prior_locks,
        "protocol_hashes_verified": len(locked_hashes),
    }


# ---------------------------------------------------------------------------
# 2. Equal-Frontend `OARC-v4.6` Rule & Exact 1-Batch B&B Tuning strictly on `TRAIN[0..39]`
# ---------------------------------------------------------------------------

def _eval_v61_rule_120_worker(args):
    family, idx, params = args
    cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    seed_cfg = SeedSplitConfig()
    if family == "vqdpp":
        pol = BufferedVQDPPOARCv46Policy(params, f"v61_vq_{idx}", OARC_V61_ADAPT_BASE_CFG, r_stress=5)
    elif family == "mlwdf":
        pol = BufferedMLWDFOARCv46Policy(params, f"v61_ml_{idx}", OARC_V61_ADAPT_BASE_CFG, r_stress=5)
    elif family == "bnb":
        pol = CausalExact1BatchBnBPolicy(params, f"v61_bnb_{idx}", OARC_V61_ADAPT_BASE_CFG, r_stress=5)
    else:
        raise ValueError(family)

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


def tune_v61_rules_and_bnb_on_train(out_path: Path = V61_OARCV46_RULES, max_workers: int = 14) -> dict:
    """Tune 16-pt grids for `VQ-DPP`, `M-LWDF`, AND `CausalExact1Batch_BnB` directly on `OARC-v4.6`
    (`r_adapt: 3 -> 5`) strictly on `TRAIN [0..39] x 3 regimes = 120 eps` (ZERO DEV/CERT leakage)."""
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    vqdpp_grid = [
        {"v_async": va, "base_plc": bp, "base_vis": bv, "w_plc": wp, "w_vis": wv, "w_fair": wf, "prb_pen": pp}
        for (va, bp, bv, wp, wv, wf, pp) in (
            (0.8, 2.8, 1.8, 18.0, 14.0, 0.85, 0.016),
            (1.2, 2.4, 1.4, 16.0, 12.0, 0.90, 0.014),
            (1.6, 2.0, 1.2, 18.0, 14.0, 1.10, 0.012),
            (2.0, 1.6, 1.0, 22.0, 18.0, 1.10, 0.012),
            (2.5, 1.4, 0.8, 28.0, 22.0, 1.20, 0.010),
            (3.2, 1.2, 0.7, 36.0, 28.0, 1.10, 0.010),
            (4.0, 1.0, 0.5, 44.0, 34.0, 1.20, 0.010),
            (5.0, 0.8, 0.4, 54.0, 44.0, 1.40, 0.010),
            (2.8, 0.8, 0.45, 14.0, 10.0, 1.00, 0.010),
            (3.8, 0.6, 0.35, 12.0, 9.0, 1.20, 0.008),
            (5.0, 0.5, 0.25, 10.0, 8.0, 1.20, 0.008),
            (1.5, 1.4, 0.80, 10.0, 8.0, 1.40, 0.010),
            (2.2, 1.2, 0.65, 12.0, 9.0, 1.50, 0.010),
            (3.0, 2.0, 1.00, 20.0, 14.0, 1.20, 0.010),
            (4.5, 2.5, 1.20, 24.0, 16.0, 1.30, 0.010),
            (6.0, 3.0, 1.40, 30.0, 20.0, 1.40, 0.008),
        )
    ]
    mlwdf_grid = [
        {"w_q_buf": wq, "async_scale": asc, "prb_pen": 0.008}
        for wq in (1.5, 3.5, 8.0, 18.0)
        for asc in (0.35, 0.65, 1.00, 1.40)
    ]
    bnb_grid = [
        {
            "w_vq": wq,
            "v_async": va,
            "base_plc": bp,
            "base_vis": bv,
            "w_fair": wf,
            "w_urg": wu,
            "w_frag": 0.28,
            "prb_pen": pp,
        }
        for (wq, va, bp, bv, wf, wu, pp) in (
            (10.0, 4.0, 0.50, 0.25, 0.90, 0.12, 0.35),
            (14.0, 4.0, 1.20, 0.50, 0.90, 0.12, 0.35),
            (18.0, 3.5, 1.80, 0.70, 0.90, 0.14, 0.30),
            (22.0, 3.0, 2.40, 0.90, 1.00, 0.14, 0.30),
            (28.0, 2.5, 3.00, 1.20, 1.00, 0.16, 0.25),
            (16.0, 4.5, 2.80, 0.80, 1.10, 0.15, 0.30),
            (20.0, 5.0, 3.50, 1.00, 1.10, 0.15, 0.25),
            (26.0, 4.5, 4.00, 1.20, 1.20, 0.16, 0.25),
            (32.0, 4.0, 4.50, 1.40, 1.20, 0.18, 0.20),
            (18.0, 5.5, 5.00, 1.10, 1.00, 0.15, 0.25),
            (24.0, 6.0, 6.00, 1.30, 1.10, 0.16, 0.20),
            (30.0, 5.0, 6.50, 1.60, 1.30, 0.18, 0.20),
            (14.0, 3.5, 3.50, 1.50, 0.85, 0.12, 0.35),
            (20.0, 4.0, 4.50, 1.80, 1.00, 0.14, 0.30),
            (28.0, 3.5, 5.50, 2.20, 1.15, 0.16, 0.25),
            (36.0, 4.0, 7.00, 2.50, 1.20, 0.18, 0.20),
        )
    ]

    jobs = (
        [("vqdpp", i, p) for i, p in enumerate(vqdpp_grid)]
        + [("mlwdf", i, p) for i, p in enumerate(mlwdf_grid)]
        + [("bnb", i, p) for i, p in enumerate(bnb_grid)]
    )
    print(f"[v6.1 Rule+BnB Tune] Tuning 16x3 OARC-v4.6 VQ-DPP/M-LWDF/ExactBnB grids on TRAIN[0..39] (120 eps/pt)...", flush=True)
    res_vq, res_ml, res_bnb = [], [], []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for fam, rec in pool.map(_eval_v61_rule_120_worker, jobs):
            if fam == "vqdpp":
                res_vq.append(rec)
            elif fam == "mlwdf":
                res_ml.append(rec)
            else:
                res_bnb.append(rec)

    def _pick(rows: List[dict]) -> dict:
        feas = [r for r in rows if r["train_all_met"] >= 0.995]
        pool_r = feas if feas else rows
        return max(
            pool_r,
            key=lambda r: (r["train_all_met"] >= 0.995, round(r["train_all_met"], 3), r["train_async"] + 0.15 * r["train_wue"], -r["train_sf"]),
        )

    payload = {
        "tuning_split": "TRAIN[0..39]_3REGIMES_120EPS_OARC_V46_ADAPT_ZERO_DEV_CERT_ACCESS",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "best_vqdpp_strict": _pick(res_vq),
        "best_mlwdf_strict": _pick(res_ml),
        "best_bnb_strict": _pick(res_bnb),
        "vqdpp_grid": sorted(res_vq, key=lambda r: r["idx"]),
        "mlwdf_grid": sorted(res_ml, key=lambda r: r["idx"]),
        "bnb_grid": sorted(res_bnb, key=lambda r: r["idx"]),
    }
    write_json(out_path, payload)
    print(
        f"[v6.1 Rule+BnB Tune DONE] ({payload['elapsed_seconds']}s): "
        f"VQDPP={payload['best_vqdpp_strict']['train_all_met']*100:.1f}%/{payload['best_vqdpp_strict']['train_async']*100:.2f}% | "
        f"MLWDF={payload['best_mlwdf_strict']['train_all_met']*100:.1f}%/{payload['best_mlwdf_strict']['train_async']*100:.2f}% | "
        f"ExactBnB={payload['best_bnb_strict']['train_all_met']*100:.1f}%/{payload['best_bnb_strict']['train_async']*100:.2f}%",
        flush=True,
    )
    return payload


# ---------------------------------------------------------------------------
# 3. Unified `OARC-v4.6` Policy Builder & Scenario Worker
# ---------------------------------------------------------------------------

def _build_v61_policy(
    arm: str,
    sd: int,
    slot_ck: dict,
    novq_lam8_ck: dict,
    novq_pareto_ck: dict,
    p1b1: dict,
    p1_12: dict,
    v53_novq: dict,
    v61_rules: dict,
    record_cf: bool = False,
    sr_drop_prob: float = 0.0,
    sr_extra_delay_us: int = 0,
):
    s = str(sd)
    fe_kw = {"sr_drop_prob": sr_drop_prob, "sr_extra_delay_us": sr_extra_delay_us}

    # --- Flagship `Slot-Aligned AsymCredit` + `OARC-v4.6` (`r_adapt: 3 -> 5`) ---
    if arm == "SlotAligned_v61_Adapt":
        return OARCv46CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", record_cf, r_stress=5, **fe_kw)
    if arm == "SlotAligned_v61_NoLAVQ":
        return OARCv46CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, OARC_V61_ADAPT_BASE_CFG, True, True, False, "none", record_cf, r_stress=5, **fe_kw)
    if arm == "SlotAligned_v61_NoLA":
        return OARCv46CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, OARC_V61_ADAPT_BASE_CFG, True, False, True, "none", record_cf, r_stress=5, **fe_kw)
    if arm == "SlotAligned_v61_Static_NoLA":
        return OARCv45CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, C5_STATIC_R5_CFG, True, False, True, "none", record_cf, **fe_kw)
    if arm == "SlotAligned_v61_NoTrack":
        return OARCv46CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, OARC_V61_ADAPT_BASE_CFG, False, True, True, "none", record_cf, r_stress=5, **fe_kw)
    if arm == "SlotAligned_v61_FixedR5":
        return OARCv45CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, True, "none", record_cf, **fe_kw)
    if arm == "SlotAligned_v61_FixedR3":
        return OARCv45CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, C5_OARC_DYNV_R3_CFG, True, True, True, "none", record_cf, **fe_kw)
    if arm == "SlotAligned_v61_StaticR5":
        return OARCv45CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, C5_STATIC_R5_CFG, True, True, True, "none", record_cf, **fe_kw)
    if arm == "SlotAligned_v61_Raw":
        return OARCv45CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, C6_LOO_NOCBF_CFG, True, True, True, "none", False, **fe_kw)

    # --- Head-to-Head Legacy `AsymCredit` & Training/Credit Ablations on Exact Same `OARC-v4.6` ---
    if arm == "Asym_v61_Adapt":
        return OARCv46CrossLayerPolicy(p1b1["asym_credit"][s], arm, OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", record_cf, r_stress=5, **fe_kw)
    if arm == "Asym_v61_Raw":
        return OARCv45CrossLayerPolicy(p1b1["asym_credit"][s], arm, C6_LOO_NOCBF_CFG, True, True, True, "none", False, **fe_kw)
    if arm == "Shield_v61_Adapt":
        return OARCv46CrossLayerPolicy(p1b1["shield_in_loop_r5"][s], arm, OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", record_cf, r_stress=5, **fe_kw)
    if arm == "Shield_v61_FixedR5":
        return OARCv45CrossLayerPolicy(p1b1["shield_in_loop_r5"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, True, "none", record_cf, **fe_kw)
    if arm == "Shield_v61_Raw":
        return OARCv45CrossLayerPolicy(p1b1["shield_in_loop_r5"][s], arm, C6_LOO_NOCBF_CFG, True, True, True, "none", False, **fe_kw)
    if arm == "RD_v61_Adapt":
        return OARCv46CrossLayerPolicy(p1_12["learned_rd"][s], arm, OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", record_cf, r_stress=5, **fe_kw)
    if arm == "Naive_Matched_v61_Adapt":
        return OARCv46CrossLayerPolicy(p1_12["naive_matched"][s], arm, OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", record_cf, r_stress=5, **fe_kw)
    if arm == "UnifBack3_v61_Adapt":
        return OARCv46CrossLayerPolicy(p1_12["unifback_3"][s], arm, OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", record_cf, r_stress=5, **fe_kw)

    # --- Complete 5-Point Same-Collector `NoVQ` Pareto Frontier (`lam_max in {2.2, 4.0, 5.0, 6.0, 8.0}`) ---
    novq_map = {
        "2.2": v53_novq["asym_novq_samepid"],
        "4.0": novq_pareto_ck["novq_lam_4"],
        "5.0": novq_pareto_ck["novq_lam_5"],
        "6.0": novq_pareto_ck["novq_lam_6"],
        "8.0": novq_lam8_ck["asym_novq_tunedpid"],
    }
    for lm_tag, ck_dict in novq_map.items():
        if arm == f"NoVQ_lam{lm_tag}_FullNoVQ":
            return OARCv46CrossLayerPolicy(
                ck_dict[s], arm, OARC_V61_ADAPT_BASE_CFG, True, True, False, "none", record_cf,
                use_vq=False, ablation_mode="no_vq", r_stress=5, **fe_kw,
            )
        if arm == f"NoVQ_lam{lm_tag}_WithLAVQ":
            return OARCv46CrossLayerPolicy(
                ck_dict[s], arm, OARC_V61_ADAPT_BASE_CFG, True, True, True, "none", record_cf,
                use_vq=False, ablation_mode="no_vq", r_stress=5, **fe_kw,
            )
        if arm == f"NoVQ_lam{lm_tag}_Raw":
            return OARCv45CrossLayerPolicy(
                ck_dict[s], arm, C6_LOO_NOCBF_CFG, True, True, False, "none", False,
                use_vq=False, ablation_mode="no_vq", **fe_kw,
            )

    # --- Equal-Frontend Strong Deployable Baselines + Exact 1-Batch B&B + SLA-Feasible Oracle ---
    if arm == "CausalExact1Batch_BnB":
        return CausalExact1BatchBnBPolicy(v61_rules["best_bnb_strict"]["params"], arm, OARC_V61_ADAPT_BASE_CFG, r_stress=5, **fe_kw)
    if arm == "LinearIdx_v61_Adapt":
        return LinearIndexOARCv46Policy(p1_12["linear_idx_cem"][s], arm, OARC_V61_ADAPT_BASE_CFG, True, True, r_stress=5, **fe_kw)
    if arm == "LinearIdx_v61_Raw":
        return LinearIndexOARCv46Policy(p1_12["linear_idx_cem"][s], arm, C6_LOO_NOCBF_CFG, True, True, r_stress=-1, **fe_kw)
    if arm == "HybridSlack_v61_Adapt":
        return HybridCGSlackOARCv46Policy(p1_12["hybrid_cg_slack_edf"][s], arm, OARC_V61_ADAPT_BASE_CFG, True, True, r_stress=5, **fe_kw)
    if arm == "VQDPP_v61_Tuned":
        return BufferedVQDPPOARCv46Policy(v61_rules["best_vqdpp_strict"]["params"], arm, OARC_V61_ADAPT_BASE_CFG, True, True, r_stress=5, **fe_kw)
    if arm == "MLWDF_v61_Tuned":
        return BufferedMLWDFOARCv46Policy(v61_rules["best_mlwdf_strict"]["params"], arm, OARC_V61_ADAPT_BASE_CFG, True, True, r_stress=5, **fe_kw)
    if arm in ("CG_Type1_PF", "CG_StdOLLA10%", "CG_URLLC_OLLA3%"):
        return CGType1PFBaseline(name=arm)
    if arm == "AsyncOnly_EDF_Ceiling":
        return AsyncOnlyEDFCeilingPolicy()
    if arm == "NonCausal_SLAFeasible_Oracle_BnB":
        return NonCausalSLAFeasibleOracleBnB(name=arm)
    raise ValueError(f"unknown v6.1 arm={arm!r}")


def _v61_scenario_worker(args):
    scen_name, arm_name, sd, pol, split, episodes, allow_cert = args
    seed_cfg = SeedSplitConfig()
    urllc_olla = arm_name == "CG_URLLC_OLLA3%"
    phy_kind: Optional[str] = None
    phy_mode: Optional[str] = None

    if scen_name == "phy_m0_sinr_nom":
        cfg = make_v5_phy_cfg(min_mcs=0)
        phy_kind, phy_mode = "v5", "phy_sinr_bler_nominal"
    elif scen_name == "phy_m0_sinr_olla":
        cfg = make_v5_phy_cfg(min_mcs=0)
        phy_kind, phy_mode = "v5", "phy_sinr_bler_olla_shock"
    elif scen_name == "phy_m5_sinr_nom":
        cfg = make_v5_phy_cfg(min_mcs=5)
        phy_kind, phy_mode = "v5", "phy_sinr_bler_nominal"
    elif scen_name in ("abstract_ldpc_nom", "abstract_ldpc_olla_shock"):
        cfg = make_v5_phy_cfg(min_mcs=0)
        phy_kind, phy_mode = "ldpc", scen_name
    elif scen_name in (
        "nonbler_async_burst",
        "nonbler_periodic_tscai_drift",
        "tscai_neg_2ms",
        "tscai_pos_2ms",
        "tscai_pos_6ms",
        "tscai_jitter_recover",
        "tscai_415_noisySR",
        "tscai_600_noisySR",
        "unaligned_2hop_tsn",
        "multicell_ici_surge",
    ):
        cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    elif scen_name in ("congested_24ue", "congested_32ue"):
        cfg = make_congested_scaled_cell_config(scen_name)
    elif scen_name == "scale_20ue":
        cfg = make_scaled_cell_config("load_20ue")
    elif scen_name == "scale_24ue":
        cfg = make_scaled_cell_config("bw30_24ue")
    elif scen_name == "scale_32ue":
        cfg = make_scaled_cell_config("bw40_32ue")
    elif scen_name in ("mix_plc_heavy", "mix_vision_heavy", "mix_bursty_exp"):
        cfg = make_shifted_mix_cfg(scen_name)
    elif scen_name.startswith("pdcch_"):
        cfg = make_pdcch_cfg(int(scen_name.split("_")[1].replace("dci", "")))
    elif scen_name.startswith("load_"):
        cfg = make_load_scaled_cfg(float(scen_name.split("_")[1].replace("x", "")))
    else:
        raise ValueError(f"unknown v6.1 scenario={scen_name!r}")

    ep_rows: List[dict] = []
    init_tx_sum = init_nack_sum = 0
    drift_trigs = 0
    sr_drops = 0
    for ep in episodes:
        cc = None
        if phy_kind == "v5":
            cc = make_v5_phy_channel(phy_mode, split, ep, cfg, urllc_olla=urllc_olla)
            r = run_episode(split, ep, cfg, pol, seed_cfg, allow_cert, custom_channel=cc)
        elif phy_kind == "ldpc":
            cc = make_abstract_ldpc_phy_channel(phy_mode, split, ep, cfg, urllc_olla=urllc_olla)
            r = run_episode(split, ep, cfg, pol, seed_cfg, allow_cert, custom_channel=cc)
        elif scen_name == "nonbler_async_burst":
            cm = build_nonbler_async_burst_messages(split, ep, cfg)
            r = run_episode(split, ep, cfg, pol, seed_cfg, allow_cert, custom_messages=cm)
        elif scen_name in ("nonbler_periodic_tscai_drift", "tscai_415_noisySR"):
            cm = build_nonbler_periodic_tscai_drift_messages(split, ep, cfg)
            r = run_episode(split, ep, cfg, pol, seed_cfg, allow_cert, custom_messages=cm)
        elif scen_name == "tscai_neg_2ms":
            cm = build_tscai_drift_sweep_messages(split, ep, cfg, drift_us=-2000, jitter_us=0)
            r = run_episode(split, ep, cfg, pol, seed_cfg, allow_cert, custom_messages=cm)
        elif scen_name == "tscai_pos_2ms":
            cm = build_tscai_drift_sweep_messages(split, ep, cfg, drift_us=2000, jitter_us=0)
            r = run_episode(split, ep, cfg, pol, seed_cfg, allow_cert, custom_messages=cm)
        elif scen_name in ("tscai_pos_6ms", "tscai_600_noisySR"):
            cm = build_tscai_drift_sweep_messages(split, ep, cfg, drift_us=6000, jitter_us=0)
            r = run_episode(split, ep, cfg, pol, seed_cfg, allow_cert, custom_messages=cm)
        elif scen_name == "tscai_jitter_recover":
            cm = build_tscai_drift_sweep_messages(
                split, ep, cfg, drift_us=4150, jitter_us=500, drift_lo_ms=1_000, drift_hi_ms=2_500
            )
            r = run_episode(split, ep, cfg, pol, seed_cfg, allow_cert, custom_messages=cm)
        elif scen_name == "unaligned_2hop_tsn":
            port = UnalignedTwoHopTandemTSNPort(cfg.tsn, split, ep, cfg)
            e = run_episode_c6_custom_tsn(
                split, ep, cfg, pol, port, seed_cfg, allow_cert, wired_xt_frames_per_cycle=3, wired_xt_wire_bytes=400
            )
            r = e.base
        elif scen_name == "multicell_ici_surge":
            cc = MultiCellICIChannel(split, ep, cfg.num_ues, cfg.total_batches, cfg.channel)
            r = run_episode(split, ep, cfg, pol, seed_cfg, allow_cert, custom_channel=cc)
        else:
            r = run_episode(split, ep, cfg, pol, seed_cfg, allow_cert)

        plc_spec = next(sp for sp in cfg.classes if sp.name == "motion_plc")
        vis_spec = next(sp for sp in cfg.classes if sp.name == "vision_sensor")
        ep_rows.append(
            {
                "ep": int(ep),
                "met": 1.0 if r.all_protected_slas_met else 0.0,
                "sf": float(r.sla_shortfall_sum),
                "plc": float(r.class_timely_rate["motion_plc"]),
                "vis": float(r.class_timely_rate["vision_sensor"]),
                "async": float(r.class_timely_rate["async_event"]),
                "wue": float(r.class_worst_ue_rate["async_event"]),
                "plc_fail": 1 if any(r.ue_timely_rate[u] + 1e-12 < plc_spec.sla_target_timely for u in plc_spec.ue_ids) else 0,
                "vis_fail": 1 if any(r.ue_timely_rate[u] + 1e-12 < vis_spec.sla_target_timely for u in vis_spec.ue_ids) else 0,
                "prb": float(r.prb_utilization),
            }
        )
        if cc is not None and hasattr(cc, "init_tx_count"):
            init_tx_sum += cc.init_tx_count
            init_nack_sum += cc.init_nack_count
        if hasattr(pol, "frontend"):
            drift_trigs += int(getattr(pol.frontend, "drift_triggers", 0))
            sr_drops += int(getattr(pol.frontend, "sr_dropped_events", 0))

    n = float(len(ep_rows))
    agg = {
        "met": round(sum(x["met"] for x in ep_rows) / n, 5),
        "sf": round(sum(x["sf"] for x in ep_rows) / n, 6),
        "plc": round(sum(x["plc"] for x in ep_rows) / n, 5),
        "vis": round(sum(x["vis"] for x in ep_rows) / n, 5),
        "async": round(sum(x["async"] for x in ep_rows) / n, 5),
        "wue": round(sum(x["wue"] for x in ep_rows) / n, 5),
        "prb": round(sum(x["prb"] for x in ep_rows) / n, 5),
        "plc_fail_frac": round(sum(x["plc_fail"] for x in ep_rows) / n, 5),
        "vis_fail_frac": round(sum(x["vis_fail"] for x in ep_rows) / n, 5),
        "emp_init_bler": round(init_nack_sum / float(max(1, init_tx_sum)), 5) if init_tx_sum > 0 else None,
        "tscai_drift_triggers": drift_trigs,
        "sr_dropped_events": sr_drops,
    }
    return scen_name, arm_name, sd, agg, ep_rows


# ---------------------------------------------------------------------------
# 4. Main v6.1 Unified Runner (`DEV64` default; `CERT16` strictly guarded!)
# ---------------------------------------------------------------------------

def run_v61_unified_study(
    out_dir: Path = V61_OUT_DIR,
    split: str = "dev",
    episodes: Tuple[int, ...] = P1_DEV64_EPISODES,
    sub_episodes: Tuple[int, ...] = P1_CF32_EPISODES,
    seeds: Tuple[int, ...] = E3_SEEDS_10,
    n_boot: int = 4000,
    max_workers: int = 14,
    allow_cert: bool = False,
    cert_guard_info: Optional[dict] = None,
) -> dict:
    if split == "cert":
        if not allow_cert or cert_guard_info is None or not cert_guard_info.get("guard_passed"):
            raise PermissionError("v6.1 strictly forbids CERT execution without verified pre-flight guard!")

    prior_locks = verify_all_171_prior_locks_untouched()
    for req_b, lbl in (
        (V6_SLOT_ALIGNED_REW_BUNDLE, "v6 Reward-Aligned SlotAligned AsymCredit bundle"),
        (V6_NOVQ_TUNED_BUNDLE, "v6 NoVQ lam=8.0 bundle"),
        (V61_NOVQ_PARETO_BUNDLE, "v6.1 NoVQ Pareto lam={4,5,6} bundle"),
        (V53_ASYM_NOVQ_BUNDLE, "v5.3 NoVQ lam=2.2 bundle"),
    ):
        if not req_b.exists():
            raise FileNotFoundError(f"Missing {lbl}: {req_b}")

    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    slot_payload = json.loads(V6_SLOT_ALIGNED_REW_BUNDLE.read_text(encoding="utf-8"))
    novq_lam8_payload = json.loads(V6_NOVQ_TUNED_BUNDLE.read_text(encoding="utf-8"))
    novq_pareto_payload = json.loads(V61_NOVQ_PARETO_BUNDLE.read_text(encoding="utf-8"))
    slot_ck = slot_payload["checkpoints"]
    novq_lam8_ck = novq_lam8_payload["checkpoints"]
    novq_pareto_ck = novq_pareto_payload["checkpoints"]
    p1b1 = json.loads(P1B1_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]
    p1_12 = json.loads(P1_TRAIN_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]
    v53_novq = json.loads(V53_ASYM_NOVQ_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]
    rules_path = V61_OARCV46_RULES if V61_OARCV46_RULES.exists() else (out_dir / "v61_oarc_v46_train120_tuned_rules_and_bnb.json")
    v61_rules = tune_v61_rules_and_bnb_on_train(out_path=rules_path, max_workers=max_workers)

    def _pol(arm: str, sd: int, record_cf: bool = False, sr_drop: float = 0.0, sr_delay: int = 0):
        return _build_v61_policy(
            arm, sd, slot_ck, novq_lam8_ck, novq_pareto_ck, p1b1, p1_12, v53_novq, v61_rules,
            record_cf=record_cf, sr_drop_prob=sr_drop, sr_extra_delay_us=sr_delay,
        )

    # =========================================================================
    # PANEL 1: Core Flagship, Equal-Frontend Baselines, Exact 1-Batch B&B,
    #          Complete 5-Point NoVQ Pareto Frontier, Raw Autonomy & 10x64 CF Audit
    # =========================================================================
    p1_path = out_dir / f"v61_panel1_core_pareto_{split}.json"
    novq_lam_tags = ("2.2", "4.0", "5.0", "6.0", "8.0")
    novq_pareto_only_arms = ("NoVQ_lam2.2_FullNoVQ", "NoVQ_lam4.0_FullNoVQ", "NoVQ_lam5.0_FullNoVQ")
    main_arms = (
        "SlotAligned_v61_Adapt",
        "SlotAligned_v61_FixedR5",
        "SlotAligned_v61_FixedR3",
        "SlotAligned_v61_StaticR5",
        "Asym_v61_Adapt",
        "Shield_v61_Adapt",
        "Shield_v61_FixedR5",
        "Naive_Matched_v61_Adapt",
        "UnifBack3_v61_Adapt",
        *(f"NoVQ_lam{lm}_FullNoVQ" for lm in novq_lam_tags),
        "CausalExact1Batch_BnB",
        "LinearIdx_v61_Adapt",
        "HybridSlack_v61_Adapt",
        "VQDPP_v61_Tuned",
        "MLWDF_v61_Tuned",
        "CG_Type1_PF",
        "NonCausal_SLAFeasible_Oracle_BnB",
    )
    raw_arms = (
        "SlotAligned_v61_Raw",
        "Asym_v61_Raw",
        "Shield_v61_Raw",
        *(f"NoVQ_lam{lm}_Raw" for lm in novq_lam_tags),
        "LinearIdx_v61_Raw",
    )
    cf_arms = (
        "SlotAligned_v61_Adapt",
        "SlotAligned_v61_FixedR5",
        "SlotAligned_v61_FixedR3",
        "Asym_v61_Adapt",
        "Shield_v61_Adapt",
        "NoVQ_lam6.0_FullNoVQ",
        "NoVQ_lam8.0_FullNoVQ",
    )

    t0 = time.perf_counter()
    if p1_path.exists():
        p1 = json.loads(p1_path.read_text(encoding="utf-8"))
        ind_raw = {a: p1["ind_raw"].get(a, {}) for a in main_arms}
        ind_ep = {a: p1["ind_ep"].get(a, {}) for a in main_arms}
        sh_raw = {a: p1["sh_raw"].get(a, {}) for a in main_arms}
        sh_ep = {a: p1["sh_ep"].get(a, {}) for a in main_arms}
        raw_ind = {a: p1["raw_ind"].get(a, {}) for a in raw_arms}
        raw_ep = {a: p1["raw_ep"].get(a, {}) for a in raw_arms}
        cf_by_arm = {a: p1["cf_by_arm"].get(a, {}) for a in cf_arms}
        cf_ep_by_arm = {a: p1["cf_ep_by_arm"].get(a, {}) for a in cf_arms}
    else:
        ind_raw = {a: {} for a in main_arms}
        ind_ep = {a: {} for a in main_arms}
        sh_raw = {a: {} for a in main_arms}
        sh_ep = {a: {} for a in main_arms}
        raw_ind = {a: {} for a in raw_arms}
        raw_ep = {a: {} for a in raw_arms}
        cf_by_arm = {a: {} for a in cf_arms}
        cf_ep_by_arm = {a: {} for a in cf_arms}

    # On DEV64 ONLY (NEVER on CERT16!), seed unchanged bit-identical frozen v6 DEV arms
    reused_v6_dev_cache_sha256: Dict[str, str] = {}
    v6_p1_dev = Path("r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_panel1_main_ablations_dev.json")
    if split == "dev" and not allow_cert and v6_p1_dev.exists():
        v6_p1 = json.loads(v6_p1_dev.read_text(encoding="utf-8"))
        reused_v6_dev_cache_sha256[str(v6_p1_dev).replace("\\", "/")] = sha256_file(v6_p1_dev)
        main_alias = {
            "SlotAligned_v61_FixedR5": "SlotAligned_v6_r5",
            "SlotAligned_v61_FixedR3": "SlotAligned_v6_r3",
            "SlotAligned_v61_StaticR5": "SlotAligned_v6_Static_r5",
            "Shield_v61_FixedR5": "Shield_v6_r5",
            "CG_Type1_PF": "CG_Type1_PF",
        }
        for dst, src in main_alias.items():
            if not ind_raw[dst] and src in v6_p1["ind_raw"]:
                ind_raw[dst] = v6_p1["ind_raw"][src]
                ind_ep[dst] = v6_p1["ind_ep"][src]
                sh_raw[dst] = v6_p1["sh_raw"][src]
                sh_ep[dst] = v6_p1["sh_ep"][src]
        raw_alias = {
            "SlotAligned_v61_Raw": "SlotAligned_v6_Raw",
            "Asym_v61_Raw": "Asym_v6_Raw",
            "Shield_v61_Raw": "Shield_v6_Raw",
            "NoVQ_lam8.0_Raw": "NoVQ_TunedPID_v6_Raw",
            "NoVQ_lam2.2_Raw": "Asym_NoVQ_SamePID_v6_Raw",
            "LinearIdx_v61_Raw": "LinearIdx_v6_Raw",
        }
        for dst, src in raw_alias.items():
            if not raw_ind[dst] and src in v6_p1["raw_ind"]:
                raw_ind[dst] = v6_p1["raw_ind"][src]
                raw_ep[dst] = v6_p1["raw_ep"][src]
        cf_alias = {
            "SlotAligned_v61_FixedR5": "SlotAligned_v6_r5",
            "SlotAligned_v61_FixedR3": "SlotAligned_v6_r3",
        }
        for dst, src in cf_alias.items():
            if not cf_by_arm[dst] and src in v6_p1["cf_by_arm"]:
                cf_by_arm[dst] = v6_p1["cf_by_arm"][src]
                cf_ep_by_arm[dst] = v6_p1["cf_ep_by_arm"][src]

    jobs_main = [
        (a, sd, _pol(a, sd), () if a in novq_pareto_only_arms else C8_SHIFTS, split, episodes, allow_cert)
        for a in main_arms
        for sd in _seeds_for_arm(a, seeds)
        if str(sd) not in ind_raw[a]
    ]
    jobs_raw = [
        (a, sd, _pol(a, sd), split, episodes, allow_cert)
        for a in raw_arms
        for sd in seeds
        if str(sd) not in raw_ind[a]
    ]
    jobs_cf = [
        (a, sd, _pol(a, sd, record_cf=True), split, episodes, allow_cert)
        for a in cf_arms
        for sd in seeds
        if str(sd) not in cf_by_arm[a]
    ]
    if jobs_main or jobs_raw or jobs_cf or not p1_path.exists():
        print(
            f"[v6.1 Panel 1] Running {len(jobs_main)} main + {len(jobs_raw)} raw + {len(jobs_cf)} full-{len(seeds)}x{len(episodes)} CF jobs...",
            flush=True,
        )
        def _save_p1_partial() -> None:
            write_json(
                p1_path,
                {
                    "ind_raw": ind_raw,
                    "ind_ep": ind_ep,
                    "sh_raw": sh_raw,
                    "sh_ep": sh_ep,
                    "raw_ind": raw_ind,
                    "raw_ep": raw_ep,
                    "cf_by_arm": cf_by_arm,
                    "cf_ep_by_arm": cf_ep_by_arm,
                    "cf_agg": {},
                    "partial": True,
                    "elapsed_seconds": round(time.perf_counter() - t0, 2),
                },
            )

        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            if jobs_main:
                futs = [pool.submit(_c8_main_worker, j) for j in jobs_main]
                done_n = 0
                for fut in as_completed(futs):
                    a, sd, ind_a, ind_e, sh_a, sh_e = fut.result()
                    ind_raw[a][str(sd)] = ind_a
                    ind_ep[a][str(sd)] = ind_e
                    sh_raw[a][str(sd)] = sh_a
                    sh_ep[a][str(sd)] = sh_e
                    done_n += 1
                    if done_n % 15 == 0 or done_n == len(jobs_main):
                        print(
                            f"  [v6.1 P1 main {done_n:3d}/{len(jobs_main)}] {time.perf_counter()-t0:6.1f}s | last={a} s={sd} met={ind_a['all_slas_met_frac']*100:.1f}% aet={ind_a['async_event_rate']*100:.2f}%",
                            flush=True,
                        )
                _save_p1_partial()
            if jobs_raw:
                futs = [pool.submit(_v51_raw_indist_worker, j) for j in jobs_raw]
                done_n = 0
                for fut in as_completed(futs):
                    a, sd, agg, rows = fut.result()
                    raw_ind[a][str(sd)] = agg
                    raw_ep[a][str(sd)] = rows
                    done_n += 1
                    if done_n % 20 == 0 or done_n == len(jobs_raw):
                        print(f"  [v6.1 P1 raw  {done_n:3d}/{len(jobs_raw)}] {time.perf_counter()-t0:6.1f}s | last={a} s={sd}", flush=True)
                _save_p1_partial()
            if jobs_cf:
                futs = [pool.submit(_v53_cf_audit_worker, j) for j in jobs_cf]
                done_n = 0
                for fut in as_completed(futs):
                    a, sd, agg, ep_rows = fut.result()
                    cf_by_arm[a][str(sd)] = agg
                    cf_ep_by_arm[a][str(sd)] = ep_rows
                    done_n += 1
                    if done_n % 20 == 0 or done_n == len(jobs_cf):
                        print(f"  [v6.1 P1 cf   {done_n:3d}/{len(jobs_cf)}] {time.perf_counter()-t0:6.1f}s | last={a} s={sd} ovr={agg['cbf_true_override_frac']*100:.2f}%", flush=True)
        cf_agg = {a: _agg_cf_v53(cf_by_arm[a], cf_ep_by_arm[a], n_boot=n_boot) for a in cf_arms}
        p1 = {
            "ind_raw": ind_raw,
            "ind_ep": ind_ep,
            "sh_raw": sh_raw,
            "sh_ep": sh_ep,
            "raw_ind": raw_ind,
            "raw_ep": raw_ep,
            "cf_by_arm": cf_by_arm,
            "cf_ep_by_arm": cf_ep_by_arm,
            "cf_agg": cf_agg,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        write_json(p1_path, p1)
        print(f"[v6.1 Panel 1] Saved to {p1_path} ({p1['elapsed_seconds']}s)", flush=True)
    else:
        print(f"[v6.1 Panel 1] Loaded from {p1_path}", flush=True)

    # =========================================================================
    # PANEL 2: Supporting Cross-Layer PHY + Abstract TS 38.214 T5.1.3.1-1 LDPC + 2x2 VQ
    # =========================================================================
    p2_path = out_dir / f"v61_panel2_phy_ldpc_2x2vq_{split}.json"
    phy_arms = (
        "SlotAligned_v61_Adapt",
        "SlotAligned_v61_NoLAVQ",
        "SlotAligned_v61_FixedR5",
        "SlotAligned_v61_NoLA",
        "SlotAligned_v61_Static_NoLA",
        "NoVQ_lam6.0_WithLAVQ",
        "NoVQ_lam6.0_FullNoVQ",
        "NoVQ_lam8.0_WithLAVQ",
        "NoVQ_lam8.0_FullNoVQ",
        "CausalExact1Batch_BnB",
        "LinearIdx_v61_Adapt",
        "HybridSlack_v61_Adapt",
        "VQDPP_v61_Tuned",
        "MLWDF_v61_Tuned",
        "CG_StdOLLA10%",
        "CG_URLLC_OLLA3%",
    )
    t0 = time.perf_counter()
    if p2_path.exists():
        p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        phy_raw = {sc: {a: p2["raw"].get(sc, {}).get(a, {}) for a in phy_arms} for sc in V61_PHY_SCENARIOS}
        phy_ep = {sc: {a: p2["ep"].get(sc, {}).get(a, {}) for a in phy_arms} for sc in V61_PHY_SCENARIOS}
    else:
        phy_raw = {sc: {a: {} for a in phy_arms} for sc in V61_PHY_SCENARIOS}
        phy_ep = {sc: {a: {} for a in phy_arms} for sc in V61_PHY_SCENARIOS}

    jobs_phy = [
        (sc, a, sd, _pol(a, sd), split, episodes, allow_cert)
        for sc in V61_PHY_SCENARIOS
        for a in phy_arms
        if not phy_raw[sc][a]
        for sd in _seeds_for_arm(a, seeds)
    ]
    if jobs_phy or not p2_path.exists():
        print(f"[v6.1 Panel 2] Running {len(jobs_phy)} PHY + Abstract LDPC + 2x2 VQ jobs...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_v61_scenario_worker, j) for j in jobs_phy]
            done_n = 0
            for fut in as_completed(futs):
                sc, a, sd, agg, rows = fut.result()
                phy_raw[sc][a][str(sd)] = agg
                phy_ep[sc][a][str(sd)] = rows
                done_n += 1
                if done_n % 60 == 0 or done_n == len(jobs_phy):
                    print(f"  [v6.1 P2 {done_n:3d}/{len(jobs_phy)}] {time.perf_counter()-t0:6.1f}s | last={sc}/{a} s={sd} met={agg['met']*100:.1f}%", flush=True)
        p2 = {"raw": phy_raw, "ep": phy_ep, "elapsed_seconds": round(time.perf_counter() - t0, 2)}
        write_json(p2_path, p2)
        print(f"[v6.1 Panel 2] Saved to {p2_path} ({p2['elapsed_seconds']}s)", flush=True)
    else:
        print(f"[v6.1 Panel 2] Loaded from {p2_path}", flush=True)

    # =========================================================================
    # PANEL 3: Extensions — CausalTSCAI v2 + Non-Ideal NoisySR
    # =========================================================================
    p3_path = out_dir / f"v61_panel3_ext_tscai_noisysr_{split}.json"
    tscai_core_arms = (
        "SlotAligned_v61_Adapt",
        "SlotAligned_v61_NoTrack",
        "CausalExact1Batch_BnB",
        "LinearIdx_v61_Adapt",
        "HybridSlack_v61_Adapt",
        "VQDPP_v61_Tuned",
        "MLWDF_v61_Tuned",
        "CG_Type1_PF",
    )
    tscai_ctrl_arms = (
        "SlotAligned_v61_Adapt",
        "SlotAligned_v61_NoTrack",
        "LinearIdx_v61_Adapt",
        "CG_Type1_PF",
    )
    t0 = time.perf_counter()
    if p3_path.exists():
        p3 = json.loads(p3_path.read_text(encoding="utf-8"))
        tc_raw = {sc: {a: p3["core_raw"].get(sc, {}).get(a, {}) for a in tscai_core_arms} for sc in V6_TSCAI_CORE_SCENARIOS}
        tc_ep = {sc: {a: p3["core_ep"].get(sc, {}).get(a, {}) for a in tscai_core_arms} for sc in V6_TSCAI_CORE_SCENARIOS}
        tn_raw = {sc: {a: p3["ctrl_raw"].get(sc, {}).get(a, {}) for a in tscai_ctrl_arms} for sc in V6_TSCAI_CTRL_NOISY_SCENARIOS}
        tn_ep = {sc: {a: p3["ctrl_ep"].get(sc, {}).get(a, {}) for a in tscai_ctrl_arms} for sc in V6_TSCAI_CTRL_NOISY_SCENARIOS}
    else:
        tc_raw = {sc: {a: {} for a in tscai_core_arms} for sc in V6_TSCAI_CORE_SCENARIOS}
        tc_ep = {sc: {a: {} for a in tscai_core_arms} for sc in V6_TSCAI_CORE_SCENARIOS}
        tn_raw = {sc: {a: {} for a in tscai_ctrl_arms} for sc in V6_TSCAI_CTRL_NOISY_SCENARIOS}
        tn_ep = {sc: {a: {} for a in tscai_ctrl_arms} for sc in V6_TSCAI_CTRL_NOISY_SCENARIOS}

    jobs_tc = [
        (sc, a, sd, _pol(a, sd), split, episodes, allow_cert)
        for sc in V6_TSCAI_CORE_SCENARIOS
        for a in tscai_core_arms
        if not tc_raw[sc][a]
        for sd in _seeds_for_arm(a, seeds)
    ]
    jobs_tn = []
    for sc in V6_TSCAI_CTRL_NOISY_SCENARIOS:
        is_noisy = sc.endswith("_noisySR")
        sr_d = V6_NOISY_SR_DROP_PROB if is_noisy else 0.0
        sr_del = V6_NOISY_SR_EXTRA_DELAY_US if is_noisy else 0
        for a in tscai_ctrl_arms:
            if not tn_raw[sc][a]:
                for sd in _seeds_for_arm(a, seeds):
                    jobs_tn.append((sc, a, sd, _pol(a, sd, sr_drop=sr_d, sr_delay=sr_del), split, episodes, allow_cert))
    if jobs_tc or jobs_tn or not p3_path.exists():
        print(f"[v6.1 Panel 3] Running {len(jobs_tc)} TSCAI core + {len(jobs_tn)} NoisySR/ctrl jobs...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            if jobs_tc:
                futs = [pool.submit(_v61_scenario_worker, j) for j in jobs_tc]
                done_n = 0
                for fut in as_completed(futs):
                    sc, a, sd, agg, rows = fut.result()
                    tc_raw[sc][a][str(sd)] = agg
                    tc_ep[sc][a][str(sd)] = rows
                    done_n += 1
                    if done_n % 40 == 0 or done_n == len(jobs_tc):
                        print(f"  [v6.1 P3 core {done_n:3d}/{len(jobs_tc)}] {time.perf_counter()-t0:6.1f}s | last={sc}/{a}", flush=True)
            if jobs_tn:
                futs = [pool.submit(_v61_scenario_worker, j) for j in jobs_tn]
                done_n = 0
                for fut in as_completed(futs):
                    sc, a, sd, agg, rows = fut.result()
                    tn_raw[sc][a][str(sd)] = agg
                    tn_ep[sc][a][str(sd)] = rows
                    done_n += 1
                    if done_n % 40 == 0 or done_n == len(jobs_tn):
                        print(f"  [v6.1 P3 ctrl {done_n:3d}/{len(jobs_tn)}] {time.perf_counter()-t0:6.1f}s | last={sc}/{a}", flush=True)
        p3 = {
            "core_raw": tc_raw,
            "core_ep": tc_ep,
            "ctrl_raw": tn_raw,
            "ctrl_ep": tn_ep,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        write_json(p3_path, p3)
        print(f"[v6.1 Panel 3] Saved to {p3_path} ({p3['elapsed_seconds']}s)", flush=True)
    else:
        print(f"[v6.1 Panel 3] Loaded from {p3_path}", flush=True)

    # =========================================================================
    # PANEL 4: Validity Envelope — Congested 24/32 UE, ExtVal, PDCCH/Load
    #          (with SLA-Feasible Oracle & CausalExact1Batch_BnB!) + 10x64 Sensitivity
    # =========================================================================
    p4_path = out_dir / f"v61_panel4_envelope_sens_{split}.json"
    ext_arms = (
        "SlotAligned_v61_Adapt",
        "SlotAligned_v61_FixedR5",
        "CausalExact1Batch_BnB",
        "LinearIdx_v61_Adapt",
        "HybridSlack_v61_Adapt",
        "VQDPP_v61_Tuned",
        "MLWDF_v61_Tuned",
        "CG_Type1_PF",
    )
    pl_arms = (
        "SlotAligned_v61_Adapt",
        "SlotAligned_v61_FixedR5",
        "CausalExact1Batch_BnB",
        "LinearIdx_v61_Adapt",
        "HybridSlack_v61_Adapt",
        "VQDPP_v61_Tuned",
        "CG_Type1_PF",
        "NonCausal_SLAFeasible_Oracle_BnB",
        "AsyncOnly_EDF_Ceiling",
    )
    sens_specs = [
        ("phy_m0_sinr_nom", "la_gain_0.85x", {"la_gain_scale": 0.85, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("phy_m0_sinr_nom", "la_gain_1.35x", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("phy_m0_sinr_nom", "la_gain_1.85x", {"la_gain_scale": 1.85, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("phy_m0_sinr_olla", "la_gain_0.85x", {"la_gain_scale": 0.85, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("phy_m0_sinr_olla", "la_gain_1.35x", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("phy_m0_sinr_olla", "la_gain_1.85x", {"la_gain_scale": 1.85, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("nonbler_periodic_tscai_drift", "tscai_rp_20", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("nonbler_periodic_tscai_drift", "tscai_rp_32", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 32}),
        ("tscai_jitter_recover", "tscai_rp_20", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("tscai_jitter_recover", "tscai_rp_32", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 32}),
    ]
    t0 = time.perf_counter()
    if p4_path.exists():
        p4 = json.loads(p4_path.read_text(encoding="utf-8"))
        ext_raw = {sc: {a: p4["ext_raw"].get(sc, {}).get(a, {}) for a in ext_arms} for sc in V6_EXTVAL_REGIMES}
        pl_raw = {sc: {a: p4["pl_raw"].get(sc, {}).get(a, {}) for a in pl_arms} for sc in PDCCH_LOAD_REGIMES}
        sens_raw = p4.get("sens_raw", {})
    else:
        p4 = {}
        ext_raw = {sc: {a: {} for a in ext_arms} for sc in V6_EXTVAL_REGIMES}
        pl_raw = {sc: {a: {} for a in pl_arms} for sc in PDCCH_LOAD_REGIMES}
        sens_raw = {}

    jobs_ext = [
        (sc, a, sd, _pol(a, sd), split, sub_episodes, allow_cert)
        for sc in V6_EXTVAL_REGIMES
        for a in ext_arms
        if not ext_raw[sc][a]
        for sd in _seeds_for_arm(a, seeds)
    ]
    jobs_pl = [
        (sc, a, sd, _pol(a, sd), split, sub_episodes, allow_cert)
        for sc in PDCCH_LOAD_REGIMES
        for a in pl_arms
        if not pl_raw[sc][a]
        for sd in _seeds_for_arm(a, seeds)
    ]
    jobs_sens = []
    for sc, vtag, kw in sens_specs:
        if not sens_raw.get(sc, {}).get(vtag):
            for sd in seeds:
                pol = OARCv46CrossLayerPolicy(
                    slot_ck["slot_aligned_asym"][str(sd)], f"sens_{vtag}", OARC_V61_ADAPT_BASE_CFG,
                    True, True, True, "none", False, r_stress=5, **kw,
                )
                jobs_sens.append((sc, vtag, sd, pol, split, episodes, allow_cert))

    if jobs_ext or jobs_pl or jobs_sens or not p4_path.exists() or p4.get("partial"):
        print(f"[v6.1 Panel 4] Running {len(jobs_ext)} ExtVal + {len(jobs_pl)} PDCCH/Load + {len(jobs_sens)} Sens(10x64) jobs...", flush=True)
        def _save_p4_partial() -> None:
            write_json(
                p4_path,
                {
                    "ext_raw": ext_raw,
                    "pl_raw": pl_raw,
                    "sens_raw": sens_raw,
                    "partial": True,
                    "elapsed_seconds": round(time.perf_counter() - t0, 2),
                },
            )

        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            if jobs_ext:
                futs = [pool.submit(_v61_scenario_worker, j) for j in jobs_ext]
                done_n = 0
                for fut in as_completed(futs):
                    sc, a, sd, agg, _ = fut.result()
                    ext_raw[sc][a][str(sd)] = agg
                    done_n += 1
                    if done_n % 60 == 0 or done_n == len(jobs_ext):
                        print(f"  [v6.1 P4 ext  {done_n:3d}/{len(jobs_ext)}] {time.perf_counter()-t0:6.1f}s | last={sc}/{a}", flush=True)
                _save_p4_partial()
            if jobs_pl:
                futs = [pool.submit(_v61_scenario_worker, j) for j in jobs_pl]
                done_n = 0
                for fut in as_completed(futs):
                    sc, a, sd, agg, _ = fut.result()
                    pl_raw[sc][a][str(sd)] = agg
                    done_n += 1
                    if done_n % 60 == 0 or done_n == len(jobs_pl):
                        print(f"  [v6.1 P4 p/l  {done_n:3d}/{len(jobs_pl)}] {time.perf_counter()-t0:6.1f}s | last={sc}/{a}", flush=True)
                _save_p4_partial()
            if jobs_sens:
                futs = [pool.submit(_v61_scenario_worker, j) for j in jobs_sens]
                done_n = 0
                for fut in as_completed(futs):
                    sc, vtag, sd, agg, _ = fut.result()
                    sens_raw.setdefault(sc, {}).setdefault(vtag, {})[str(sd)] = agg
                    done_n += 1
                    if done_n % 25 == 0 or done_n == len(jobs_sens):
                        print(f"  [v6.1 P4 sens {done_n:3d}/{len(jobs_sens)}] {time.perf_counter()-t0:6.1f}s | last={sc}/{vtag}", flush=True)
        load_cap_bounds = {
            f"load_{lf:.2f}x": compute_exogenous_grant_capacity_bound(split, sub_episodes, make_load_scaled_cfg(lf))
            for lf in (0.50, 0.75, 1.00, 1.25, 1.50)
        }
        scale_cap_bounds = {
            "congested_24ue": compute_exogenous_grant_capacity_bound(split, sub_episodes, make_congested_scaled_cell_config("congested_24ue")),
            "congested_32ue": compute_exogenous_grant_capacity_bound(split, sub_episodes, make_congested_scaled_cell_config("congested_32ue")),
            "scale_20ue": compute_exogenous_grant_capacity_bound(split, sub_episodes, make_scaled_cell_config("load_20ue")),
            "scale_24ue": compute_exogenous_grant_capacity_bound(split, sub_episodes, make_scaled_cell_config("bw30_24ue")),
            "scale_32ue": compute_exogenous_grant_capacity_bound(split, sub_episodes, make_scaled_cell_config("bw40_32ue")),
        }
        p4 = {
            "ext_raw": ext_raw,
            "pl_raw": pl_raw,
            "sens_raw": sens_raw,
            "load_cap_bounds": load_cap_bounds,
            "scale_cap_bounds": scale_cap_bounds,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        write_json(p4_path, p4)
        print(f"[v6.1 Panel 4] Saved to {p4_path} ({p4['elapsed_seconds']}s)", flush=True)
    else:
        print(f"[v6.1 Panel 4] Loaded from {p4_path}", flush=True)

    # =========================================================================
    # PANEL 5: Honest Proposition 6 (with Empirical Gap) & Latency incl. Exact B&B
    # =========================================================================
    ind_agg = _agg_arms(p1["ind_raw"])
    sh_agg = _agg_shifts({a: v for a, v in p1["sh_raw"].items() if a not in novq_pareto_only_arms}, C8_SHIFTS)
    raw_agg = _agg_raw_ind_dict(p1["raw_ind"])
    emp_b20 = sh_agg["imp_high_bler_20pct"]["SlotAligned_v61_Adapt"]["all_slas_met_frac_mean"]

    p5_path = out_dir / f"v61_panel5_theory_latency_{split}.json"
    if p5_path.exists():
        p5 = json.loads(p5_path.read_text(encoding="utf-8"))
    else:
        print("[v6.1 Panel 5] Computing honest Proposition 6 bounds + runtime latency (incl. Exact 1-Batch B&B)...", flush=True)
        p5 = {
            "theory": compute_honest_proposition6_table(empirical_bler20_met=emp_b20),
            "latency": benchmark_v61_runtime_including_exact_bnb(
                bnb_params=v61_rules["best_bnb_strict"]["params"],
                v61_rules=v61_rules,
                n_episodes=6,
            ),
        }
        write_json(p5_path, p5)

    # =========================================================================
    # STATISTICAL AGGREGATION, HOLM-FWER TESTS & 4 CLEAN POWERED GATES
    # =========================================================================
    main_ci: Dict[str, dict] = {}
    for a in main_arms:
        m_met = _mat_ind(p1["ind_ep"][a], episodes, "met")
        m_aet = _mat_ind(p1["ind_ep"][a], episodes, "async")
        m_wue = _mat_ind(p1["ind_ep"][a], episodes, "wue")
        has_shifts = a not in novq_pareto_only_arms
        if has_shifts:
            st_mats = {rg: _mat_shift(p1["sh_ep"][a], rg, "met") for rg in C5_STRESS_3}
            st_cis = {rg: clustered_mean_ci95(v, n_boot=n_boot, seed=202611 + idx) for idx, (rg, v) in enumerate(st_mats.items())}
            worst_rg = min(C5_STRESS_3, key=lambda rg: st_cis[rg]["mean"])
            s3_ci = clustered_mean_ci95(_mat_stress3(p1["sh_ep"][a]), n_boot=n_boot, seed=202604)
            w_ci = st_cis[worst_rg]
        else:
            st_cis, worst_rg, s3_ci, w_ci = None, None, None, None
        slp_n, tot_n = _rollout_slip_counts_ind(p1["ind_ep"][a])
        main_ci[a] = {
            "indist_met_ci": clustered_mean_ci95(m_met, n_boot=n_boot, seed=202601),
            "indist_base_pass": base_episode_all_pass_stats(m_met),
            "indist_aet_ci": clustered_mean_ci95(m_aet, n_boot=n_boot, seed=202602),
            "indist_wue_ci": clustered_mean_ci95(m_wue, n_boot=n_boot, seed=202603),
            "indist_slips": {"slips": int(slp_n), "total": int(tot_n)},
            "stress3_ci": s3_ci,
            "per_stress_ci": st_cis,
            "worst_stress_regime": worst_rg,
            "worst_stress_ci": w_ci,
        }

    raw_ci = {}
    for a in raw_arms:
        r_slp, r_tot = _rollout_slip_counts_ind(p1["raw_ep"][a])
        raw_ci[a] = {
            "met_ci": clustered_mean_ci95(_mat_ind(p1["raw_ep"][a], episodes, "met"), n_boot=n_boot, seed=202620),
            "slips": {"slips": int(r_slp), "total": int(r_tot)},
            "aet_ci": clustered_mean_ci95(_mat_ind(p1["raw_ep"][a], episodes, "async"), n_boot=n_boot, seed=202621),
        }

    phy_agg = {sc: _agg_v51_scen_dict(p2["raw"][sc]) for sc in V61_PHY_SCENARIOS}
    phy_ci = {
        sc: {
            a: {
                "met_ci": clustered_mean_ci95(_mat_scen(p2["ep"][sc][a], "met"), n_boot=n_boot, seed=202630),
                "aet_ci": clustered_mean_ci95(_mat_scen(p2["ep"][sc][a], "async"), n_boot=n_boot, seed=202631),
            }
            for a in phy_arms
        }
        for sc in V61_PHY_SCENARIOS
    }
    tc_agg = {sc: _agg_v6_scen_dict(p3["core_raw"][sc]) for sc in V6_TSCAI_CORE_SCENARIOS}
    tn_agg = {sc: _agg_v6_scen_dict(p3["ctrl_raw"][sc]) for sc in V6_TSCAI_CTRL_NOISY_SCENARIOS}
    ext_agg = {sc: _agg_v51_scen_dict(p4["ext_raw"][sc]) for sc in V6_EXTVAL_REGIMES}
    pl_agg = {sc: _agg_v51_scen_dict(p4["pl_raw"][sc]) for sc in PDCCH_LOAD_REGIMES}
    sens_agg = {sc: _agg_v51_scen_dict(v_map) for sc, v_map in p4["sens_raw"].items()}

    def _pt(ma, mb, sd_off: int) -> dict:
        return clustered_paired_bootstrap_es(ma, mb, n_boot=n_boot, seed=20261202 + sd_off)

    def _cf_mat(arm: str, key: str) -> List[List[float]]:
        ep_map = p1["cf_ep_by_arm"][arm]
        sds = sorted(ep_map.keys(), key=lambda x: int(x))
        return [[float(r[key]) for r in ep_map[sd]] for sd in sds]

    sa = "SlotAligned_v61_Adapt"
    sa_aet = _mat_ind(p1["ind_ep"][sa], episodes, "async")
    sa_wue = _mat_ind(p1["ind_ep"][sa], episodes, "wue")
    sa_s3 = _mat_stress3(p1["sh_ep"][sa])
    sa_raw_met = _mat_ind(p1["raw_ep"]["SlotAligned_v61_Raw"], episodes, "met")

    # Family 1: Core Flagship (`m = 12` confirmatory Holm tests)
    fam_core = {
        "Core_AET_vs_CausalExactBnB": _pt(sa_aet, _mat_ind(p1["ind_ep"]["CausalExact1Batch_BnB"], episodes, "async"), 1),
        "Core_AET_vs_LinearIdx": _pt(sa_aet, _mat_ind(p1["ind_ep"]["LinearIdx_v61_Adapt"], episodes, "async"), 2),
        "Core_AET_vs_HybridSlack": _pt(sa_aet, _mat_ind(p1["ind_ep"]["HybridSlack_v61_Adapt"], episodes, "async"), 3),
        "Core_AET_vs_VQDPP_Tuned": _pt(sa_aet, _mat_ind(p1["ind_ep"]["VQDPP_v61_Tuned"], episodes, "async"), 4),
        "Core_AET_vs_MLWDF_Tuned": _pt(sa_aet, _mat_ind(p1["ind_ep"]["MLWDF_v61_Tuned"], episodes, "async"), 5),
        "Core_AET_vs_CG": _pt(sa_aet, _mat_ind(p1["ind_ep"]["CG_Type1_PF"], episodes, "async"), 6),
        "Core_AET_Gain_Adapt_vs_FixedR5": _pt(sa_aet, _mat_ind(p1["ind_ep"]["SlotAligned_v61_FixedR5"], episodes, "async"), 7),
        "Core_Stress3_Gain_Adapt_vs_FixedR3": _pt(sa_s3, _mat_stress3(p1["sh_ep"]["SlotAligned_v61_FixedR3"]), 8),
        "Core_Stress3_vs_Shield": _pt(sa_s3, _mat_stress3(p1["sh_ep"]["Shield_v61_Adapt"]), 9),
        "Core_RawMet_vs_Shield": _pt(sa_raw_met, _mat_ind(p1["raw_ep"]["Shield_v61_Raw"], episodes, "met"), 10),
        "Core_OvrCut_FixedR5_minus_Adapt": _pt(_cf_mat("SlotAligned_v61_FixedR5", "ovr"), _cf_mat(sa, "ovr"), 11),
        "Core_UnchGrantGain_Adapt_vs_FixedR5": _pt(_cf_mat(sa, "unch_grant"), _cf_mat("SlotAligned_v61_FixedR5", "unch_grant"), 12),
    }
    _apply_holm_inplace(fam_core)

    # Family 2: VQ 5-Point Pareto Frontier, 2x2 VQ Decoupling & Exact Credit (`m = 12`)
    fam_vq_credit = {
        "Pareto_AET_vs_NoVQ_lam6": _pt(sa_aet, _mat_ind(p1["ind_ep"]["NoVQ_lam6.0_FullNoVQ"], episodes, "async"), 21),
        "Pareto_WUE_vs_NoVQ_lam6": _pt(sa_wue, _mat_ind(p1["ind_ep"]["NoVQ_lam6.0_FullNoVQ"], episodes, "wue"), 22),
        "Pareto_AET_vs_NoVQ_lam8": _pt(sa_aet, _mat_ind(p1["ind_ep"]["NoVQ_lam8.0_FullNoVQ"], episodes, "async"), 23),
        "Pareto_WUE_vs_NoVQ_lam8": _pt(sa_wue, _mat_ind(p1["ind_ep"]["NoVQ_lam8.0_FullNoVQ"], episodes, "wue"), 24),
        "Pareto_AET_vs_NoVQ_lam5": _pt(sa_aet, _mat_ind(p1["ind_ep"]["NoVQ_lam5.0_FullNoVQ"], episodes, "async"), 25),
        "Pareto_RawMet_vs_NoVQ_lam2.2": _pt(sa_raw_met, _mat_ind(p1["raw_ep"]["NoVQ_lam2.2_Raw"], episodes, "met"), 26),
        "Abl_DeployLAVQ_m0OLLA_Slot": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"][sa], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["SlotAligned_v61_NoLAVQ"], "met"),
            27,
        ),
        "Abl_DeployLAVQ_m0OLLA_NoVQ6": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["NoVQ_lam6.0_WithLAVQ"], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["NoVQ_lam6.0_FullNoVQ"], "met"),
            28,
        ),
        "Abl_DeployLAVQ_m0OLLA_NoVQ8": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["NoVQ_lam8.0_WithLAVQ"], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["NoVQ_lam8.0_FullNoVQ"], "met"),
            29,
        ),
        "Abl_FullVQ_m0OLLA_vs_FullNoVQ6": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"][sa], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["NoVQ_lam6.0_FullNoVQ"], "met"),
            30,
        ),
        "Abl_Credit_AET_vs_NaiveMatched": _pt(sa_aet, _mat_ind(p1["ind_ep"]["Naive_Matched_v61_Adapt"], episodes, "async"), 31),
        "Abl_Credit_AET_vs_UnifBack3": _pt(sa_aet, _mat_ind(p1["ind_ep"]["UnifBack3_v61_Adapt"], episodes, "async"), 32),
    }
    _apply_holm_inplace(fam_vq_credit)

    # Family 3: Supporting Cross-Layer PHY & Abstract TS 38.214 T5.1.3.1-1 LDPC (`m = 11`)
    fam_phy = {
        "PHY_Nom_Met_vs_CG3": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_nom"][sa], "met"), _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["CG_URLLC_OLLA3%"], "met"), 41),
        "PHY_Nom_AET_vs_LinearIdx": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_nom"][sa], "async"), _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["LinearIdx_v61_Adapt"], "async"), 42),
        "PHY_Nom_AET_vs_HybridSlack": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_nom"][sa], "async"), _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["HybridSlack_v61_Adapt"], "async"), 43),
        "PHY_Nom_AET_vs_VQDPP": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_nom"][sa], "async"), _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["VQDPP_v61_Tuned"], "async"), 44),
        "PHY_Nom_AET_vs_MLWDF": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_nom"][sa], "async"), _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["MLWDF_v61_Tuned"], "async"), 45),
        "PHY_OLLA_Met_vs_StaticNoLA": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_olla"][sa], "met"), _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["SlotAligned_v61_Static_NoLA"], "met"), 46),
        "PHY_OLLA_AET_vs_StaticNoLA": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_olla"][sa], "async"), _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["SlotAligned_v61_Static_NoLA"], "async"), 47),
        "PHY_OLLA_Met_vs_CG3": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_olla"][sa], "met"), _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["CG_URLLC_OLLA3%"], "met"), 48),
        "LDPC_Nom_Met_vs_CG3": _pt(_mat_scen(p2["ep"]["abstract_ldpc_nom"][sa], "met"), _mat_scen(p2["ep"]["abstract_ldpc_nom"]["CG_URLLC_OLLA3%"], "met"), 49),
        "LDPC_OLLA_Met_vs_CG3": _pt(_mat_scen(p2["ep"]["abstract_ldpc_olla_shock"][sa], "met"), _mat_scen(p2["ep"]["abstract_ldpc_olla_shock"]["CG_URLLC_OLLA3%"], "met"), 50),
        "LDPC_OLLA_Met_vs_StaticNoLA": _pt(_mat_scen(p2["ep"]["abstract_ldpc_olla_shock"][sa], "met"), _mat_scen(p2["ep"]["abstract_ldpc_olla_shock"]["SlotAligned_v61_Static_NoLA"], "met"), 51),
    }
    _apply_holm_inplace(fam_phy)

    # Family 4: Extensions — CausalTSCAI v2 + NoisySR (`m = 8`)
    fam_tscai = {
        "TSCAI_415_Met_vs_NoTrack": _pt(_mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"][sa], "met"), _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["SlotAligned_v61_NoTrack"], "met"), 61),
        "TSCAI_415_AET_vs_NoTrack": _pt(_mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"][sa], "async"), _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["SlotAligned_v61_NoTrack"], "async"), 62),
        "TSCAI_415_AET_vs_LinearIdx": _pt(_mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"][sa], "async"), _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["LinearIdx_v61_Adapt"], "async"), 63),
        "TSCAI_415_AET_vs_HybridSlack": _pt(_mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"][sa], "async"), _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["HybridSlack_v61_Adapt"], "async"), 64),
        "TSCAI_600_Met_vs_NoTrack": _pt(_mat_scen(p3["core_ep"]["tscai_pos_6ms"][sa], "met"), _mat_scen(p3["core_ep"]["tscai_pos_6ms"]["SlotAligned_v61_NoTrack"], "met"), 65),
        "TSCAI_JRec_Met_vs_NoTrack": _pt(_mat_scen(p3["core_ep"]["tscai_jitter_recover"][sa], "met"), _mat_scen(p3["core_ep"]["tscai_jitter_recover"]["SlotAligned_v61_NoTrack"], "met"), 66),
        "TSCAI_415_NoisySR_Met_vs_NoTrack": _pt(_mat_scen(p3["ctrl_ep"]["tscai_415_noisySR"][sa], "met"), _mat_scen(p3["ctrl_ep"]["tscai_415_noisySR"]["SlotAligned_v61_NoTrack"], "met"), 67),
        "TSCAI_600_NoisySR_Met_vs_NoTrack": _pt(_mat_scen(p3["ctrl_ep"]["tscai_600_noisySR"][sa], "met"), _mat_scen(p3["ctrl_ep"]["tscai_600_noisySR"]["SlotAligned_v61_NoTrack"], "met"), 68),
    }
    _apply_holm_inplace(fam_tscai)

    # Exploratory Head-to-Head Diagnostics
    h2h = {
        "H2H_Adapt_minus_FixedR5_Stress3": _pt(sa_s3, _mat_stress3(p1["sh_ep"]["SlotAligned_v61_FixedR5"]), 81),
        "H2H_Adapt_minus_FixedR5_BLER20": _pt(
            _mat_shift(p1["sh_ep"][sa], "imp_high_bler_20pct", "met"),
            _mat_shift(p1["sh_ep"]["SlotAligned_v61_FixedR5"], "imp_high_bler_20pct", "met"),
            82,
        ),
        "H2H_Adapt_minus_Asym_AET": _pt(sa_aet, _mat_ind(p1["ind_ep"]["Asym_v61_Adapt"], episodes, "async"), 83),
        "H2H_Adapt_minus_ShieldR5_AET": _pt(sa_aet, _mat_ind(p1["ind_ep"]["Shield_v61_FixedR5"], episodes, "async"), 84),
        "H2H_Adapt_minus_Lin_IndMet": _pt(
            _mat_ind(p1["ind_ep"][sa], episodes, "met"),
            _mat_ind(p1["ind_ep"]["LinearIdx_v61_Adapt"], episodes, "met"),
            85,
        ),
        "H2H_Adapt_minus_Hyb_IndMet": _pt(
            _mat_ind(p1["ind_ep"][sa], episodes, "met"),
            _mat_ind(p1["ind_ep"]["HybridSlack_v61_Adapt"], episodes, "met"),
            86,
        ),
        "H2H_Adapt_minus_Asym_Stress3": _pt(sa_s3, _mat_stress3(p1["sh_ep"]["Asym_v61_Adapt"]), 87),
        "H2H_Adapt_minus_Naive_Stress3": _pt(sa_s3, _mat_stress3(p1["sh_ep"]["Naive_Matched_v61_Adapt"]), 88),
        "H2H_Adapt_minus_BnB_Stress3": _pt(sa_s3, _mat_stress3(p1["sh_ep"]["CausalExact1Batch_BnB"]), 89),
        "H2H_Adapt_minus_Hyb_m0OLLA_Met": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"][sa], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["HybridSlack_v61_Adapt"], "met"),
            90,
        ),
    }

    # --- 4 Clean, Un-Relaxed Powered Gates ---
    sa_cf = p1["cf_agg"][sa]
    gate_core = {
        "indist_met_ge_995_and_cp95_ge_92": (
            ind_agg[sa]["all_slas_met_frac_mean"] >= 0.995
            and main_ci[sa]["indist_base_pass"]["cp95_lower"] >= 0.92
        ),
        "aet_beats_all_6_deployable_baselines_and_fixedR5_holm": all(
            fam_core[k]["mean_diff"] > 0 and fam_core[k]["sig_holm_005"]
            for k in (
                "Core_AET_vs_CausalExactBnB",
                "Core_AET_vs_LinearIdx",
                "Core_AET_vs_HybridSlack",
                "Core_AET_vs_VQDPP_Tuned",
                "Core_AET_vs_MLWDF_Tuned",
                "Core_AET_vs_CG",
                "Core_AET_Gain_Adapt_vs_FixedR5",
            )
        ),
        "stress3_beats_fixedR3_and_shield_holm_and_noninf_fixedR5": (
            fam_core["Core_Stress3_Gain_Adapt_vs_FixedR3"]["mean_diff"] > 0
            and fam_core["Core_Stress3_Gain_Adapt_vs_FixedR3"]["sig_holm_005"]
            and fam_core["Core_Stress3_vs_Shield"]["mean_diff"] > 0
            and fam_core["Core_Stress3_vs_Shield"]["sig_holm_005"]
            and h2h["H2H_Adapt_minus_FixedR5_Stress3"]["ci95_low"] >= -0.020
        ),
        "raw_autonomy_beats_shield_ge_25pp_holm": (
            fam_core["Core_RawMet_vs_Shield"]["mean_diff"] >= 0.25
            and fam_core["Core_RawMet_vs_Shield"]["sig_holm_005"]
        ),
        "true_rl_autonomy_mean_ovr_le_5pct_max_le_10pct_unch_ge_98pct": (
            sa_cf["cbf_true_override_frac"] <= 0.05
            and sa_cf["override_seed_max"] <= 0.10
            and sa_cf["rl_unchanged_grant_frac"] >= 0.98
            and fam_core["Core_OvrCut_FixedR5_minus_Adapt"]["mean_diff"] > 0
            and fam_core["Core_OvrCut_FixedR5_minus_Adapt"]["sig_holm_005"]
        ),
    }
    gate_core["PASS"] = all(gate_core.values())

    # Check strict Pareto dominance over EVERY feasible point in the 5-point NoVQ curve
    pareto_rows = []
    pareto_strictly_dominated_all_feasible = True
    for lm in novq_lam_tags:
        a_full = f"NoVQ_lam{lm}_FullNoVQ"
        a_raw = f"NoVQ_lam{lm}_Raw"
        met_f = ind_agg[a_full]["all_slas_met_frac_mean"]
        aet_f = ind_agg[a_full]["async_event_rate_mean"]
        wue_f = ind_agg[a_full]["async_worst_ue_mean"]
        vis_f = ind_agg[a_full]["vision_sensor_rate_mean"]
        plc_f = ind_agg[a_full]["motion_plc_rate_mean"]
        raw_m = raw_agg[a_raw]["all_slas_met_frac"]
        raw_a = raw_agg[a_raw]["async_event_rate"]
        t_aet = _pt(sa_aet, _mat_ind(p1["ind_ep"][a_full], episodes, "async"), 90 + int(float(lm) * 10))
        if met_f >= 0.995 and not (t_aet["mean_diff"] > 0 and t_aet["ci95_low"] > 0):
            pareto_strictly_dominated_all_feasible = False
        pareto_rows.append(
            {
                "lam_max": float(lm),
                "full_all_met": met_f,
                "full_plc": plc_f,
                "full_vis": vis_f,
                "full_aet": aet_f,
                "full_wue": wue_f,
                "raw_all_met": raw_m,
                "raw_aet": raw_a,
                "slot_minus_novq_aet_pp": round(t_aet["mean_diff"] * 100.0, 2),
                "slot_minus_novq_aet_ci95_pp": [round(t_aet["ci95_low"] * 100.0, 2), round(t_aet["ci95_high"] * 100.0, 2)],
            }
        )

    gate_vq_credit = {
        "novq_lam6_and_lam8_converged_ge_995": (
            ind_agg["NoVQ_lam6.0_FullNoVQ"]["all_slas_met_frac_mean"] >= 0.995
            and ind_agg["NoVQ_lam8.0_FullNoVQ"]["all_slas_met_frac_mean"] >= 0.995
        ),
        "vq_strictly_dominates_all_feasible_novq_pareto_points": pareto_strictly_dominated_all_feasible,
        "train_vq_aet_wue_beats_novq6_and_novq8_holm": all(
            fam_vq_credit[k]["mean_diff"] > 0 and fam_vq_credit[k]["sig_holm_005"]
            for k in (
                "Pareto_AET_vs_NoVQ_lam6",
                "Pareto_WUE_vs_NoVQ_lam6",
                "Pareto_AET_vs_NoVQ_lam8",
                "Pareto_WUE_vs_NoVQ_lam8",
            )
        ),
        "deploy_la_vq_m0_olla_holm_sig": all(
            fam_vq_credit[k]["mean_diff"] > 0 and fam_vq_credit[k]["sig_holm_005"]
            for k in (
                "Abl_DeployLAVQ_m0OLLA_Slot",
                "Abl_DeployLAVQ_m0OLLA_NoVQ6",
                "Abl_DeployLAVQ_m0OLLA_NoVQ8",
            )
        ),
        "exact_credit_beats_naive_and_unif_holm": all(
            fam_vq_credit[k]["mean_diff"] > 0 and fam_vq_credit[k]["sig_holm_005"]
            for k in ("Abl_Credit_AET_vs_NaiveMatched", "Abl_Credit_AET_vs_UnifBack3")
        ),
    }
    gate_vq_credit["PASS"] = all(gate_vq_credit.values())

    gate_phy = {
        "m0_sinr_nom_met_ge_94": phy_agg["phy_m0_sinr_nom"][sa]["met"] >= 0.94,
        "m0_sinr_olla_met_ge_85": phy_agg["phy_m0_sinr_olla"][sa]["met"] >= 0.85,
        "abstract_ldpc_nom_met_ge_95": phy_agg["abstract_ldpc_nom"][sa]["met"] >= 0.95,
        "abstract_ldpc_olla_met_ge_85": phy_agg["abstract_ldpc_olla_shock"][sa]["met"] >= 0.85,
        "phy_all_11_holm_sig": all(v["mean_diff"] > 0 and v["sig_holm_005"] for v in fam_phy.values()),
    }
    gate_phy["PASS"] = all(gate_phy.values())

    zero_false_trigs = (
        sa_cf["nom_tscai_false_triggers_mean"] == 0.0
        and tc_agg["nonbler_async_burst"][sa]["tscai_drift_triggers"] == 0
        and tn_agg["tscai_neg_2ms"][sa]["tscai_drift_triggers"] == 0
        and tn_agg["tscai_pos_2ms"][sa]["tscai_drift_triggers"] == 0
    )
    rp20_415 = sens_agg["nonbler_periodic_tscai_drift"]["tscai_rp_20"]["met"]
    rp32_415 = sens_agg["nonbler_periodic_tscai_drift"]["tscai_rp_32"]["met"]
    rp20_jrec = sens_agg["tscai_jitter_recover"]["tscai_rp_20"]["met"]
    rp32_jrec = sens_agg["tscai_jitter_recover"]["tscai_rp_32"]["met"]
    gate_ext_tscai = {
        "tscai_415_met_ge_95": tc_agg["nonbler_periodic_tscai_drift"][sa]["met"] >= 0.95,
        "tscai_600_met_ge_92": tc_agg["tscai_pos_6ms"][sa]["met"] >= 0.92,
        "tscai_jrec_met_ge_92": tc_agg["tscai_jitter_recover"][sa]["met"] >= 0.92,
        "zero_false_triggers_nom_burst_neg2_pos2": zero_false_trigs,
        "noisy_sr_events_genuinely_dropped": (
            tn_agg["tscai_415_noisySR"][sa]["sr_dropped_events"] > 0
            and tn_agg["tscai_600_noisySR"][sa]["sr_dropped_events"] > 0
        ),
        "tscai_rp32_within_3pp_of_rp20": ((rp20_415 - rp32_415) <= 0.03 and (rp20_jrec - rp32_jrec) <= 0.03),
        "tscai_all_8_holm_sig": all(v["mean_diff"] > 0 and v["sig_holm_005"] for v in fam_tscai.values()),
    }
    gate_ext_tscai["PASS"] = all(gate_ext_tscai.values())

    summary_path = out_dir / f"summary_v61_{split}.json"
    report_path = out_dir / f"REPORT_V61_{split.upper()}.md"
    summary = {
        "study": f"v6.1 Core-Refined Unified Cross-Layer Study (`OARC-v4.6`, {split.upper()} N={len(episodes)}, {len(seeds)} Seeds)",
        "prior_locks_verified": prior_locks,
        "cert_accessed": bool(split == "cert"),
        "cert_guard_info": cert_guard_info,
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "gates": {
            "Gate_V61_Core": gate_core,
            "Gate_V61_VQ_Pareto_And_Credit": gate_vq_credit,
            "Gate_V61_PHY_AbstractLDPC": gate_phy,
            "Gate_V61_Extensions_TSCAI": gate_ext_tscai,
            "ALL_4_V61_GATES_PASS": bool(
                gate_core["PASS"] and gate_vq_credit["PASS"] and gate_phy["PASS"] and gate_ext_tscai["PASS"]
            ),
        },
        "ind_agg": ind_agg,
        "sh_agg": sh_agg,
        "raw_agg": raw_agg,
        "cf_agg": p1["cf_agg"],
        "main_ci": main_ci,
        "raw_ci": raw_ci,
        "novq_pareto_frontier": pareto_rows,
        "phy_agg": phy_agg,
        "phy_ci": phy_ci,
        "tc_agg": tc_agg,
        "tn_agg": tn_agg,
        "ext_agg": ext_agg,
        "pl_agg": pl_agg,
        "load_cap_bounds": p4["load_cap_bounds"],
        "scale_cap_bounds": p4["scale_cap_bounds"],
        "sens_agg": sens_agg,
        "theory_and_latency": p5,
        "tests": {
            "core_flagship": fam_core,
            "vq_pareto_and_credit": fam_vq_credit,
            "phy_abstract_ldpc": fam_phy,
            "ext_tscai_noisysr": fam_tscai,
        },
        "h2h": h2h,
    }
    write_json(summary_path, summary)

    # --- Generate Clean, Core-First Markdown Report ---
    lines: List[str] = [
        f"# {summary['study']}",
        "",
        f"- **Prior Locks Verified**: `{prior_locks['total']}/171` untouched (`96` v4..P2 + `17` v5.2 + `22` v5.3 DEV + `18` v5.3 CERT15 + `18` v6 DEV)",
        f"- **CERT Accessed**: `{summary['cert_accessed']}` | **Elapsed**: `{summary['elapsed_seconds']}s`",
        "- **Core Contribution (1 Primary + 1 Support)**:",
        "  - **Primary (RL + VQ)**: Barrier-free `Slot-Aligned AsymCredit-VQ-CPPO` (`225` params) breaking the open-loop `NoVQ` safety-efficiency cliff & Shield Addiction;",
        "  - **Support (Causal Risk-Adaptive Execution)**: `OARC-v4.6` symmetric Freedman risk-adaptive barrier (`r_min = 3` nominal -> `r_stress = 5` on `link_stress`, zero permanent batch-0 PLC takeover) + pure-dynamic `OARC-LA v2`.",
        f"- **4 Powered Gates**: `Core={gate_core['PASS']}` | `VQ_Pareto_Credit={gate_vq_credit['PASS']}` | `PHY_AbstractLDPC={gate_phy['PASS']}` | `Ext_TSCAI={gate_ext_tscai['PASS']}` | **`ALL_4_V61_GATES_PASS={summary['gates']['ALL_4_V61_GATES_PASS']}`**",
        "",
        "## 1. Core Claim — Unified Main In-Dist (with Per-Class PLC/Vision), 3-Stress & True RL Autonomy (`OARC-v4.6`)",
        "",
        "| Arm | In-Dist All-Met (95% CI) | Base-Ep Pass (`CP95`) | Slips | PLC% / Vis% | AET (95% CI) | W-UE (95% CI) | 3-Stress (95% CI) | BLER20 | OLLA-Shock | Recov28%-10s |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in main_arms:
        c = main_ci[a]
        ps = c["per_stress_ci"]
        ia = ind_agg[a]
        s3_s = _fmt_pct_ci(c["stress3_ci"]) if c["stress3_ci"] is not None else "— (Pareto)"
        b20_s = f"{ps['imp_high_bler_20pct']['mean']*100:.2f}%" if ps else "—"
        oll_s = f"{ps['phy_olla_inspired_shock']['mean']*100:.2f}%" if ps else "—"
        rec_s = f"{ps['ns_bler_recover_28pct_10s']['mean']*100:.2f}%" if ps else "—"
        lines.append(
            f"| `{a}` | {_fmt_pct_ci(c['indist_met_ci'])} | {_fmt_base_pass(c['indist_base_pass'])} | "
            f"`{c['indist_slips']['slips']}/{c['indist_slips']['total']}` | "
            f"{ia['motion_plc_rate_mean']*100:.2f}% / {ia['vision_sensor_rate_mean']*100:.2f}% | "
            f"{_fmt_pct_ci(c['indist_aet_ci'])} | {_fmt_pct_ci(c['indist_wue_ci'])} | "
            f"{s3_s} | {b20_s} | {oll_s} | {rec_s} |"
        )

    lines.extend([
        "",
        "### 1B. Raw Autonomy (No-BBF) & Full `10 seeds x 64 eps` Counterfactual Override Audit",
        "",
        "| Arm | Raw All-Met (95% CI) | Raw Slips | Raw AET | Batch Ovr% (95% CI) | Seed `[min / med / max]` (`std`) | UE-Set% | Slot-Only% | Unch. Grant% (95% CI) |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for a in cf_arms:
        r_arm = a.replace("_Adapt", "_Raw").replace("_FixedR5", "_Raw").replace("_FixedR3", "_Raw").replace("_FullNoVQ", "_Raw")
        rc = raw_ci.get(r_arm)
        ra = raw_agg.get(r_arm)
        r_met_s = _fmt_pct_ci(rc["met_ci"]) if rc else "—"
        r_slp_s = f"`{rc['slips']['slips']}/{rc['slips']['total']}`" if rc else "—"
        r_aet_s = f"{ra['async_event_rate']*100:.2f}%" if ra else "—"
        cf = p1["cf_agg"][a]
        lines.append(
            f"| `{a}` | {r_met_s} | {r_slp_s} | {r_aet_s} | "
            f"{cf['cbf_true_override_frac']*100:.2f}% [{cf['cbf_true_override_frac_ci95'][0]*100:.2f}, {cf['cbf_true_override_frac_ci95'][1]*100:.2f}] | "
            f"`[{cf['override_seed_min']*100:.1f} / {cf['override_seed_median']*100:.1f} / {cf['override_seed_max']*100:.1f}]` (`{cf['override_seed_std']*100:.1f}`) | "
            f"{cf['ue_set_change_frac']*100:.2f}% | {cf['slot_only_swap_frac']*100:.2f}% | "
            f"{cf['rl_unchanged_grant_frac']*100:.2f}% [{cf['rl_unchanged_grant_frac_ci95'][0]*100:.2f}, {cf['rl_unchanged_grant_frac_ci95'][1]*100:.2f}] |"
        )

    lines.extend([
        "",
        "## 2. Core VQ Proof — Complete 5-Point Same-Collector `NoVQ` Pareto Frontier (`lam_max in {2.2, 4.0, 5.0, 6.0, 8.0}`, 10 Seeds Each)",
        "",
        "| Policy | `lam_max` | Full All-Met% | PLC% | Vision% (SLA=90%) | Full AET% | Full W-UE% | Raw All-Met% | Raw AET% | `SlotAligned - NoVQ` AET (95% CI) |",
        "|---|---|---|---|---|---|---|---|---|---|",
        f"| **`SlotAligned_v61_Adapt` (VQ)** | `2.2` (VQ) | **{ind_agg[sa]['all_slas_met_frac_mean']*100:.2f}%** | {ind_agg[sa]['motion_plc_rate_mean']*100:.2f}% | **{ind_agg[sa]['vision_sensor_rate_mean']*100:.2f}%** | **{ind_agg[sa]['async_event_rate_mean']*100:.2f}%** | **{ind_agg[sa]['async_worst_ue_mean']*100:.2f}%** | **{raw_agg['SlotAligned_v61_Raw']['all_slas_met_frac']*100:.2f}%** | **{raw_agg['SlotAligned_v61_Raw']['async_event_rate']*100:.2f}%** | **Reference** |",
    ])
    for row in pareto_rows:
        lines.append(
            f"| `NoVQ_lam{row['lam_max']:g}` (No VQ) | `{row['lam_max']:g}` | {row['full_all_met']*100:.2f}% | "
            f"{row['full_plc']*100:.2f}% | {row['full_vis']*100:.2f}% | {row['full_aet']*100:.2f}% | {row['full_wue']*100:.2f}% | "
            f"{row['raw_all_met']*100:.2f}% | {row['raw_aet']*100:.2f}% | "
            f"{row['slot_minus_novq_aet_pp']:+.2f} pp [{row['slot_minus_novq_aet_ci95_pp'][0]:+.2f}, {row['slot_minus_novq_aet_ci95_pp'][1]:+.2f}] |"
        )

    lines.extend([
        "",
        "## 3. Supporting Claim — Continuous PHY, Abstract 3GPP TS 38.214 Table 5.1.3.1-1 LDPC Link & Clean 2x2 VQ Factorial",
        "",
        "> Note: `Abstract LDPC` uses the modulation ladder of 3GPP TS 38.214 Table 5.1.3.1-1 (MCS 0..20) with literature-motivated single-SINR waterfall thresholds (`alpha=2.60 dB^-1`) and analytical IR-HARQ gain (`3.8*log2(attempt)` dB) — an analytical link abstraction, NOT bit-level LDPC/EESM decoding.",
        "",
        "| Arm | `m0 SINR-Nom` Met / AET | `m0 SINR-OLLA` Met / AET | `m5 SINR-Nom` Met / AET | `Abstract LDPC Nom` Met / AET | `Abstract LDPC OLLA` Met / AET |",
        "|---|---|---|---|---|---|",
    ])
    for a in phy_arms:
        lines.append(
            f"| `{a}` | "
            + " | ".join(
                f"{phy_agg[sc][a]['met']*100:.2f}% / {phy_agg[sc][a]['async']*100:.2f}%"
                for sc in V61_PHY_SCENARIOS
            )
            + " |"
        )

    lines.extend([
        "",
        "## 4. Extensions — Multi-Regime `CausalTSCAI v2` & Non-Ideal Control-Plane `NoisySR` (`15%` Drop + `5 ms` Delay)",
        "",
        "| Arm | `Burst` Met / AET (Trigs) | `+4.15ms` Met / AET (Trigs) | `+6.0ms` Met / AET (Trigs) | `JitterRec` Met / AET (Trigs) | `-2ms` / `+2ms` Trigs | `+4.15ms NoisySR` Met (Drops) | `+6.0ms NoisySR` Met (Drops) |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for a in tscai_core_arms:
        c_s = " | ".join(
            f"{tc_agg[sc][a]['met']*100:.2f}% / {tc_agg[sc][a]['async']*100:.2f}% (`{tc_agg[sc][a]['tscai_drift_triggers']}`)"
            for sc in V6_TSCAI_CORE_SCENARIOS
        )
        if a in tscai_ctrl_arms:
            n_s = (
                f"`{tn_agg['tscai_neg_2ms'][a]['tscai_drift_triggers']}` / `{tn_agg['tscai_pos_2ms'][a]['tscai_drift_triggers']}` | "
                f"{tn_agg['tscai_415_noisySR'][a]['met']*100:.2f}% (`{tn_agg['tscai_415_noisySR'][a]['sr_dropped_events']}`) | "
                f"{tn_agg['tscai_600_noisySR'][a]['met']*100:.2f}% (`{tn_agg['tscai_600_noisySR'][a]['sr_dropped_events']}`)"
            )
        else:
            n_s = "— | — | —"
        lines.append(f"| `{a}` | {c_s} | {n_s} |")

    lines.extend([
        "",
        "## 5. Validity Envelope — Congested Large-Scale (`24/32 UE`), ExtVal & PDCCH/Load (with SLA-Feasible Oracle & Exact 1-Batch B&B)",
        "",
        "| Scenario | " + " | ".join(f"`{a}`" for a in ext_arms) + " |",
        "|---|" + "|".join("---" for _ in ext_arms) + "|",
    ])
    for sc in V6_EXTVAL_REGIMES:
        lines.append(
            f"| `{sc}` | "
            + " | ".join(f"{ext_agg[sc][a]['met']*100:.1f}% / {ext_agg[sc][a]['async']*100:.1f}%" for a in ext_arms)
            + " |"
        )

    lines.extend([
        "",
        "### 5B. PDCCH & Load Sweep (`NonCausal_SLAFeasible_Oracle_BnB` & `CausalExact1Batch_BnB`)",
        "",
        "| Scenario | Exog. Load | " + " | ".join(f"`{a}`" for a in pl_arms) + " |",
        "|---|---|" + "|".join("---" for _ in pl_arms) + "|",
    ])
    for sc in PDCCH_LOAD_REGIMES:
        cb = p4["load_cap_bounds"].get(sc)
        cb_s = f"{cb['total_grant_load_ratio_mean']*100:.1f}%" if cb else "—"
        lines.append(
            f"| `{sc}` | {cb_s} | "
            + " | ".join(f"{pl_agg[sc][a]['met']*100:.1f}% / {pl_agg[sc][a]['async']*100:.1f}%" for a in pl_arms)
            + " |"
        )

    lines.extend([
        "",
        "### 5C. Matched `10 seeds x 64 eps` Hyperparameter Sensitivity (`SlotAligned_v61_Adapt`)",
        "",
        "| Scenario | Variant | All-Met% | AET% | Trigs |",
        "|---|---|---|---|---|",
    ])
    for sc, vtag, _ in sens_specs:
        rec = sens_agg[sc][vtag]
        lines.append(f"| `{sc}` | `{vtag}` | {rec['met']*100:.2f}% | {rec['async']*100:.2f}% | `{rec['tscai_drift_triggers']}` |")

    lines.extend([
        "",
        "## 6. Honest Theory (Explicit Assumptions + Empirical Correlated-Fade Gap) & Runtime / Training Cost Ledger",
        "",
        f"> **Proposition 6 Scope**: {p5['theory']['explicit_assumptions']}",
        f"> **Empirical Correlated-Channel `BLER20` All-Met (`SlotAligned_v61_Adapt`)**: `{p5['theory']['empirical_bler20_met_pct']}%` (vs idealized stationary i.i.d. `U0` proxy `100.00%`, `U1` proxy `16.12%`).",
        "",
        "| Scale | Policy | Params / Mem | Mean (`us`) | p50 (`us`) | p95 (`us`) | p99 (`us`) | B&B Nodes/Batch |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for sc_tag, m in p5["latency"].items():
        for nm, d in m.items():
            nd = str(d.get("mean_bnb_nodes_per_batch", "—"))
            lines.append(
                f"| `{sc_tag}` | `{nm}` | `{d['params']}` / `{d['est_state_kib']:.2f} KiB` | "
                f"{d['mean_us']:.1f} | {d['p50_us']:.1f} | {d['p95_us']:.1f} | {d['p99_us']:.1f} | {nd} |"
            )

    lines.extend([
        "",
        "### 6B. Explicit Offline Training / Tuning Cost Ledger (`THESIS_GOALS.md` Section 5)",
        "- **`SlotAligned_v61_Adapt` (RL flagship)**: `960` `TRAIN` eps/seed × `10` seeds (`755 s` total on 10 workers; zero re-training needed for `OARC-v4.6` adaptive deployment!).",
        "- **`NoVQ_lam{2.2, 4, 5, 6, 8}` (Pareto ablations)**: identical `960` `TRAIN` eps/seed × `10` seeds per `lam_max` point (`AsymNoVQExactCollector`).",
        f"- **`CausalExact1Batch_BnB` / `VQDPP_v61_Tuned` / `MLWDF_v61_Tuned`**: `16`-point grid × `120` `TRAIN` eps/point each (`{v61_rules['elapsed_seconds']}s` total for all 3 families).",
        "",
        "## 7. Confirmatory Within-Family Holm-FWER Statistical Tests & Head-to-Head Diagnostics",
        "",
    ])
    for fam_nm, fam_d in summary["tests"].items():
        lines.extend([
            f"### Family `{fam_nm}` (`m = {len(fam_d)}`)",
            "| Contrast | Mean Diff | 95% CI | Raw `p` | Holm `p` | Sig (0.05) |",
            "|---|---|---|---|---|---|",
        ])
        for k, v in fam_d.items():
            lines.append(
                f"| `{k}` | {v['mean_diff']*100:+.2f} pp | [{v['ci95_low']*100:+.2f}, {v['ci95_high']*100:+.2f}] pp | "
                f"{v['boot_p_raw_str']} | {v['p_holm_str']} | `{v['sig_holm_005']}` |"
            )
        lines.append("")

    lines.extend([
        "### Head-to-Head Diagnostics (Exploratory, NOT Holm-adjusted)",
        "| Contrast | Mean Diff | 95% CI |",
        "|---|---|---|",
    ])
    for k, v in h2h.items():
        lines.append(f"| `{k}` | {v['mean_diff']*100:+.2f} pp | [{v['ci95_low']*100:+.2f}, {v['ci95_high']*100:+.2f}] pp |")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Write SHA-256 lock manifest
    lock_name = "V61_CERT16_SHA256_LOCK.json" if split == "cert" else "V61_DEV_SHA256_LOCK.json"
    code_files = [
        "r20_6g_tsn/std_rl/v6_1_core_refinement.py",
        "r20_6g_tsn/std_rl/v6_1_novq_pareto_trainer.py",
        "r20_6g_tsn/std_rl/v6_1_unified_study.py",
        "r20_6g_tsn/tests/test_v6_1_refinement.py",
    ]
    ck_files = [
        str(V6_SLOT_ALIGNED_REW_BUNDLE).replace("\\", "/"),
        str(V6_NOVQ_TUNED_BUNDLE).replace("\\", "/"),
        str(V61_NOVQ_PARETO_BUNDLE).replace("\\", "/"),
        str(rules_path).replace("\\", "/"),
        str(P1B1_BUNDLE).replace("\\", "/"),
        str(P1_TRAIN_BUNDLE).replace("\\", "/"),
        str(V53_ASYM_NOVQ_BUNDLE).replace("\\", "/"),
    ]
    out_files = [
        str(p1_path).replace("\\", "/"),
        str(p2_path).replace("\\", "/"),
        str(p3_path).replace("\\", "/"),
        str(p4_path).replace("\\", "/"),
        str(p5_path).replace("\\", "/"),
        str(summary_path).replace("\\", "/"),
        str(report_path).replace("\\", "/"),
    ]
    lock_payload = {
        "manifest_version": "v61_core_refined_unified_oarc_v46",
        "split": split,
        "prior_locks_verified": prior_locks,
        "cert_guard_info": cert_guard_info,
        "reused_v6_dev_cache_sha256": reused_v6_dev_cache_sha256,
        "code_sha256": {f: sha256_file(Path(f)) for f in code_files},
        "checkpoints_and_rules_sha256": {f: sha256_file(Path(f)) for f in ck_files},
        "outputs_sha256": {f: sha256_file(Path(f)) for f in out_files},
    }
    write_json(out_dir / lock_name, lock_payload)
    print(f"[v6.1 {split.upper()} DONE] ALL_4_V61_GATES_PASS={summary['gates']['ALL_4_V61_GATES_PASS']} | {summary['elapsed_seconds']}s | report={report_path}", flush=True)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="v6.1 Core-Refined Unified Cross-Layer Study (`OARC-v4.6`, DEV64 / Guarded CERT16)")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--tune-only", action="store_true", help="Only run TRAIN[0..39] rule+BnB tuning and exit.")
    ap.add_argument("--final-cert16", action="store_true", help="Execute strictly guarded single-shot blind CERT16 [2768..2831].")
    ap.add_argument("--confirm-locked-protocol", type=str, default=None)
    ap.add_argument("--i-accept-single-shot-cert16", action="store_true")
    ap.add_argument("--dry-run-cert16-guard", action="store_true")
    args = ap.parse_args(argv)

    if args.tune_only:
        verify_all_171_prior_locks_untouched()
        tune_v61_rules_and_bnb_on_train(max_workers=args.workers)
        return 0

    if args.final_cert16:
        proto = Path(args.confirm_locked_protocol) if args.confirm_locked_protocol else None
        guard_info = verify_v61_cert16_preflight_guard(proto, bool(args.i_accept_single_shot_cert16))
        if args.dry_run_cert16_guard:
            print(json.dumps(guard_info, indent=2), flush=True)
            return 0
        if V61_CERT16_DEFAULT_OUT_DIR.exists() and any(V61_CERT16_DEFAULT_OUT_DIR.iterdir()):
            raise RuntimeError(f"CERT16 refused: output directory already non-empty: {V61_CERT16_DEFAULT_OUT_DIR}")
        run_v61_unified_study(
            out_dir=V61_CERT16_DEFAULT_OUT_DIR,
            split="cert",
            episodes=CERT16_EPISODES,
            sub_episodes=CERT16_SUB_EPISODES,
            seeds=E3_SEEDS_10,
            n_boot=4000,
            max_workers=args.workers,
            allow_cert=True,
            cert_guard_info=guard_info,
        )
        return 0

    run_v61_unified_study(
        out_dir=V61_OUT_DIR,
        split="dev",
        episodes=P1_DEV64_EPISODES,
        sub_episodes=P1_CF32_EPISODES,
        seeds=E3_SEEDS_10,
        n_boot=4000,
        max_workers=args.workers,
        allow_cert=False,
        cert_guard_info=None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
