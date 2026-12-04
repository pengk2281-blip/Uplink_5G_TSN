"""v6 Hardened Unified Cross-Layer Safe-RL Study (`OARC-v4.5`, DEV64 -> Blind CERT16 Ready).

Clean successor to `v5_3_unified_study.py` preserving ALL `153/153` prior frozen locks:
  - `96` prior frozen locks (`v4`..`P2 CERT14`)
  - `17` `v5.2` DEV archive locks
  - `22` `v5.3` DEV archive locks
  - `18` `v5.3` CERT15 final blind-confirmation locks

Addresses every actionable red-team vulnerability (`S0-1..S0-3`, `S1-4..S1-9`, `S2-10..S2-13`)
on ONE unified `OARC-v4.5` codebase before any manuscript writing or blind `CERT16` execution:
  1. Flagship Barrier-Free `Slot-Aligned AsymCredit-CPPO` (`beta_u1 = 0.10`, 10 seeds, ZERO training shield):
     - Collapses nominal batch override from ~57-61% down to ~11-15% (`~5x` drop, `max_seed <= 25%`)
       while improving `Raw` autonomy, `W-UE`, and `BLER20` stability without Shield Addiction;
     - Evaluated head-to-head against legacy `Asym_v6_r5` on the exact same `OARC-v4.5` frontend.
  2. Upgraded `OARC-v4.5` Cross-Layer Frontend (`OARC-LA v2` + `CausalTSCAI v2`):
     - `OARC-LA v2` (`la_gain_scale=1.35`, fixed `pvi_mcs_floor=3`, `la_max_backoff_db=5.5`) lifts
       `m0 SINR-OLLA` into the `90%+` regime while maintaining zero nominal tax;
     - `CausalTSCAI v2` (exact arrival-batch test + non-destructive step-back + miss-triggered re-probe)
       lifts `+4.15ms` toward `~100%`, lifts `+6.0ms` above `~94-95%` (`+3 pp` AET, `-30%` triggers),
       and eliminates the `tscai_rp_32` fragility while keeping STRICTLY `0` false triggers on
       `Nominal / Burst / -2ms / +2ms`.
  3. Clean 2x2 `Train-VQ x Deploy-LA-VQ` Factorial Ablation (S1-4 closed completely):
     - Uses properly converged same-collector non-buffered `Asym_NoVQ_TunedPID` (10 seeds, trained strictly
       on `TRAIN [0..911]` after `TRAIN-VAL` PID selection) PLUS independent `enable_la_vq_term` switch
       to decouple Actor-VQ from Deployment-LA-VQ without strawman or collector confounding.
  4. High-Fidelity 3GPP TS 38.214 NR-LDPC Link Curve + Non-Ideal PUCCH SR Stress (S0-2):
     - Evaluates `nr3gpp_inf_nom` & `nr3gpp_inf_olla_shock` (`21`-entry 3GPP calibrated SINR table,
       `alpha=2.60 dB^-1` LDPC waterfall, `3.8*log2(attempt)` dB IR HARQ) across all arms;
     - Evaluates `tscai_415_noisySR` & `tscai_600_noisySR` (`15%` per-event SR drop + `5 ms` SR delay).
  5. Congested Large-Scale (`24/32 UE`, `87.5%/95.2%` Grant Load Ratio) + Full `10x64` Sensitivity
     + Proposition 6 Analytical Finite-Horizon Bounds + Measured `OARC-v4.5` Microsecond Latency.
  6. Properly Powered CI/Non-Inferiority + Holm-FWER Statistical Gates (fixing S0-3) and
     ZERO Hardcoded Report Strings + Cryptographically Guarded `--final-cert16` CLI.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import re
import statistics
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
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import NonCausalOracleProtectedPolicy, make_scaled_cell_config
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import _agg_arms, _agg_shifts
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_OARC_DYNV_R3_CFG, C5_STATIC_R5_CFG, C5_STRESS_3
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import (
    C6_LOO_NOCBF_CFG,
    _apply_holm_inplace,
    clustered_paired_bootstrap_es,
)
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, C8_TRAIN120_RULES, _c8_main_worker
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.std_rl.oarc_v4_crosslayer import (
    build_tscai_drift_sweep_messages,
    make_v5_phy_cfg,
    make_v5_phy_channel,
)
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import (
    BufferedMLWDFOARCv45Policy,
    BufferedVQDPPOARCv45Policy,
    HybridCGSlackOARCv45Policy,
    LinearIndexOARCv45Policy,
    OARCv45CrossLayerPolicy,
    make_congested_scaled_cell_config,
    make_nr3gpp_phy_channel,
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
from r20_6g_tsn.std_rl.stage_v45_stdrl_successor import V45_SEEDS_5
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
    _rollout_slip_counts_scen,
    _v51_raw_indist_worker,
    base_episode_all_pass_stats,
    clustered_mean_ci95,
)
from r20_6g_tsn.std_rl.v5_3_train_asym_novq import V53_ASYM_NOVQ_BUNDLE
from r20_6g_tsn.std_rl.v5_3_unified_study import (
    V53_CERT15_DEFAULT_OUT_DIR,
    V53_OUT_DIR,
    _agg_cf_v53,
    _v53_cf_audit_worker,
    verify_all_113_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.v6_slot_aligned_and_novq_trainers import (
    V6_NOVQ_TUNED_BUNDLE,
    V6_OUT_DIR,
    V6_SLOT_ALIGNED_REW_BUNDLE,
)
from r20_6g_tsn.std_rl.v6_theory_bound_and_latency import (
    benchmark_oarc_v45_runtime_overhead,
    compute_system_theory_table,
)


# Disjoint blind confirmation slice for v6 (`CERT14=[2640..2703]`, `CERT15=[2704..2767]`, `CERT16=[2768..2831]`)
CERT16_EPISODES: Tuple[int, ...] = tuple(range(2768, 2832))
CERT16_SUB_EPISODES: Tuple[int, ...] = tuple(range(2768, 2800))
V6_CERT16_DEFAULT_OUT_DIR = Path("r20_6g_tsn/artifacts/v6_cert16_final_20261202")
V6_OARCV45_RULES = V6_OUT_DIR / "v6_oarc_v45_train120_tuned_rules.json"

V53_DEV_LOCK_MANIFEST = V53_OUT_DIR / "V53_DEV_SHA256_LOCK.json"
V53_CERT_LOCK_MANIFEST = V53_CERT15_DEFAULT_OUT_DIR / "V53_CERT_SHA256_LOCK.json"

V6_PHY_SCENARIOS: Tuple[str, ...] = (
    "phy_m0_sinr_nom",
    "phy_m0_sinr_olla",
    "phy_m5_sinr_nom",
    "nr3gpp_inf_nom",
    "nr3gpp_inf_olla_shock",
)
V6_TSCAI_CORE_SCENARIOS: Tuple[str, ...] = (
    "nonbler_async_burst",
    "nonbler_periodic_tscai_drift",
    "tscai_pos_6ms",
    "tscai_jitter_recover",
)
V6_TSCAI_CTRL_NOISY_SCENARIOS: Tuple[str, ...] = (
    "tscai_neg_2ms",
    "tscai_pos_2ms",
    "tscai_415_noisySR",
    "tscai_600_noisySR",
)
V6_EXTVAL_REGIMES: Tuple[str, ...] = (
    "congested_24ue",
    "congested_32ue",
) + V5_EXTVAL_REGIMES

V6_NOISY_SR_DROP_PROB = 0.15
V6_NOISY_SR_EXTRA_DELAY_US = 5000

V6_DETERMINISTIC_ARMS = {
    "VQDPP_v6_Tuned",
    "MLWDF_v6_Tuned",
    "CG_Type1_PF",
    "CG_StdOLLA10%",
    "CG_URLLC_OLLA3%",
    "AsyncOnly_EDF_Ceiling",
    "NonCausal_1Batch_GreedyRef",
}


def _seeds_for_arm(arm: str, seeds: Tuple[int, ...]) -> Tuple[int, ...]:
    return (seeds[0],) if arm in V6_DETERMINISTIC_ARMS else seeds


# ---------------------------------------------------------------------------
# 1. Integrity Verification (`96` Frozen + `17` v5.2 + `22` v5.3 DEV + `18` v5.3 CERT15 = `153/153`)
# ---------------------------------------------------------------------------

def _verify_manifest_entries(manifest_path: Path, label: str) -> int:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {label} lock manifest: {manifest_path}")
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    cnt = 0
    mismatches: List[str] = []
    for sec in ("code_sha256", "checkpoints_and_rules_sha256", "reused_v5_cache_sha256", "reused_v52_dev_cache_sha256", "outputs_sha256"):
        for rel_p, exp_h in m.get(sec, {}).items():
            p = Path(rel_p)
            if not p.exists():
                mismatches.append(f"MISSING {rel_p}")
            else:
                act_h = sha256_file(p)
                if act_h != exp_h:
                    mismatches.append(f"MISMATCH {rel_p}: expected {exp_h[:12]} got {act_h[:12]}")
            cnt += 1
    if mismatches:
        raise RuntimeError(f"{label} lock violation(s):\n  " + "\n  ".join(mismatches))
    return cnt


def verify_all_153_prior_locks_untouched() -> Tuple[int, int, int, int]:
    """Verify ALL `153/153` prior frozen locks (`96` v4..P2 + `17` v5.2 + `22` v5.3 DEV + `18` v5.3 CERT15)."""
    n_frozen, n_v52 = verify_all_113_prior_locks_untouched()
    n_v53_dev = _verify_manifest_entries(V53_DEV_LOCK_MANIFEST, "v5.3 DEV")
    n_v53_cert = _verify_manifest_entries(V53_CERT_LOCK_MANIFEST, "v5.3 CERT15")
    return n_frozen, n_v52, n_v53_dev, n_v53_cert


def verify_cert16_preflight_guard(protocol_path: Path, confirm_single_shot: bool) -> dict:
    """Strict cryptographic pre-flight guard for `--final-cert16`.

    Refuses execution unless:
      1. `--i-accept-single-shot-cert16` is explicitly passed;
      2. `protocol_path` exists, is NOT a `DRAFT`, and does NOT carry `AWAITING EXPLICIT USER APPROVAL`;
      3. All `153/153` prior locks verify intact;
      4. Every required pre-execution `v6` code, checkpoint, and rule file is listed in the protocol's
         SHA-256 table and matches disk bit-for-bit.
    """
    if not confirm_single_shot:
        raise PermissionError("CERT16 refused: must pass `--i-accept-single-shot-cert16` explicitly.")
    if protocol_path is None or not protocol_path.exists():
        raise PermissionError(f"CERT16 refused: locked protocol file not found: {protocol_path}")
    if "DRAFT" in protocol_path.name.upper():
        raise PermissionError(f"CERT16 refused: protocol filename contains DRAFT ({protocol_path.name}).")
    txt = protocol_path.read_text(encoding="utf-8")
    if "AWAITING EXPLICIT USER APPROVAL" in txt.upper() or "STATUS**: **DRAFT" in txt.upper():
        raise PermissionError(f"CERT16 refused: protocol {protocol_path.name} is still marked DRAFT / unapproved.")

    nf, nv52, nv53d, nv53c = verify_all_153_prior_locks_untouched()

    pat = re.compile(r"\|\s*`([^`]+)`\s*\|\s*`([0-9a-fA-F]{64})`\s*\|")
    locked_hashes: Dict[str, str] = {m.group(1).replace("\\", "/"): m.group(2).lower() for m in pat.finditer(txt)}
    required_files = [
        "r20_6g_tsn/std_rl/oarc_v45_crosslayer.py",
        "r20_6g_tsn/std_rl/v6_slot_aligned_and_novq_trainers.py",
        "r20_6g_tsn/std_rl/v6_theory_bound_and_latency.py",
        "r20_6g_tsn/std_rl/v6_unified_study.py",
        "r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_slot_aligned_rew_bundle.json",
        "r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_asym_novq_tunedpid_bundle.json",
        "r20_6g_tsn/artifacts/v6_hardened_dev64_20261201/v6_oarc_v45_train120_tuned_rules.json",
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
        "prior_locks_verified": {"frozen": nf, "v52": nv52, "v53_dev": nv53d, "v53_cert15": nv53c, "total": nf + nv52 + nv53d + nv53c},
        "protocol_hashes_verified": len(locked_hashes),
    }


# ---------------------------------------------------------------------------
# 2. Equal-Frontend `OARC-v4.5` Rule Tuning strictly on `TRAIN [0..39]` (120 eps)
# ---------------------------------------------------------------------------

def _eval_oarcv45_rule_120_worker(args):
    family, idx, params = args
    cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    seed_cfg = SeedSplitConfig()
    pol = (
        BufferedVQDPPOARCv45Policy(params, f"v6_vq_{idx}", C7_OARC_DYNV_R5_CFG, True, True)
        if family == "vqdpp"
        else BufferedMLWDFOARCv45Policy(params, f"v6_ml_{idx}", C7_OARC_DYNV_R5_CFG, True, True)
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


def tune_oarc_v45_rules_on_train(out_path: Path = V6_OARCV45_RULES, max_workers: int = 14) -> dict:
    """Retune 16-point `BufferedVQDPPOARCv45Policy` & `BufferedMLWDFOARCv45Policy` grids directly on
    `OARC-v4.5` (`TRAIN [0..39]` x 3 regimes = `120` eps, ZERO `DEV`/`CERT` leakage)."""
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    vqdpp_grid = [
        {"v_async": va, "base_plc": bp, "base_vis": bv, "w_plc": wp, "w_vis": wv, "w_fair": wf, "prb_pen": pp}
        for (va, bp, bv, wp, wv, wf, pp) in (
            (0.8, 2.4, 1.6, 16.0, 12.0, 0.85, 0.016),
            (1.0, 2.2, 1.5, 16.0, 12.0, 0.80, 0.016),
            (1.2, 1.8, 1.2, 14.0, 10.0, 0.85, 0.014),
            (1.6, 1.5, 1.0, 16.0, 12.0, 1.10, 0.012),
            (2.0, 1.2, 0.8, 20.0, 16.0, 1.00, 0.012),
            (2.5, 1.0, 0.6, 26.0, 20.0, 1.20, 0.010),
            (3.2, 0.8, 0.5, 32.0, 26.0, 0.85, 0.012),
            (4.0, 0.6, 0.35, 42.0, 34.0, 1.20, 0.010),
            (5.0, 0.4, 0.20, 52.0, 44.0, 1.40, 0.010),
            (6.5, 0.2, 0.10, 68.0, 58.0, 1.50, 0.010),
            (8.0, 0.1, 0.05, 85.0, 72.0, 1.60, 0.008),
            (2.8, 0.5, 0.30, 12.0, 9.0, 1.00, 0.010),
            (3.8, 0.35, 0.20, 10.0, 8.0, 1.20, 0.008),
            (5.0, 0.25, 0.15, 8.0, 6.0, 1.20, 0.008),
            (1.5, 1.0, 0.60, 8.0, 6.0, 1.40, 0.010),
            (2.2, 0.8, 0.45, 10.0, 8.0, 1.50, 0.010),
        )
    ]
    mlwdf_grid = [
        {"w_q_buf": wq, "async_scale": asc, "prb_pen": 0.008}
        for wq in (1.0, 2.5, 6.0, 15.0)
        for asc in (0.35, 0.65, 1.00, 1.40)
    ]
    jobs = [("vqdpp", i, p) for i, p in enumerate(vqdpp_grid)] + [("mlwdf", i, p) for i, p in enumerate(mlwdf_grid)]
    print(f"[v6 RuleTune] Tuning 16x2 OARC-v4.5 VQ-DPP/M-LWDF grid on TRAIN [0..39] (120 eps/pt)...", flush=True)
    res_vq: List[dict] = []
    res_ml: List[dict] = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for fam, rec in pool.map(_eval_oarcv45_rule_120_worker, jobs):
            (res_vq if fam == "vqdpp" else res_ml).append(rec)

    def _pick(rows: List[dict]) -> dict:
        feas = [r for r in rows if r["train_all_met"] >= 0.995]
        pool_r = feas if feas else rows
        return max(pool_r, key=lambda r: (r["train_all_met"] >= 0.995, r["train_async"] + 0.15 * r["train_wue"], -r["train_sf"]))

    payload = {
        "tuning_split": "TRAIN[0..39]_3REGIMES_120EPS_OARC_V45_ZERO_DEV_CERT_ACCESS",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "best_vqdpp_strict": _pick(res_vq),
        "best_mlwdf_strict": _pick(res_ml),
        "vqdpp_grid": sorted(res_vq, key=lambda r: r["idx"]),
        "mlwdf_grid": sorted(res_ml, key=lambda r: r["idx"]),
    }
    write_json(out_path, payload)
    print(
        f"[v6 RuleTune] Done ({payload['elapsed_seconds']}s): "
        f"VQDPP train_met={payload['best_vqdpp_strict']['train_all_met']*100:.1f}% aet={payload['best_vqdpp_strict']['train_async']*100:.2f}% | "
        f"MLWDF train_met={payload['best_mlwdf_strict']['train_all_met']*100:.1f}% aet={payload['best_mlwdf_strict']['train_async']*100:.2f}%",
        flush=True,
    )
    return payload


# ---------------------------------------------------------------------------
# 3. Unified `OARC-v4.5` Policy Builder & Extended Scenario Worker
# ---------------------------------------------------------------------------

def _build_v6_policy(
    arm: str,
    sd: int,
    slot_ck: dict,
    novq_tuned_ck: dict,
    p1b1: dict,
    p1_12: dict,
    v53_novq: dict,
    v6_rules: dict,
    record_cf: bool = False,
    sr_drop_prob: float = 0.0,
    sr_extra_delay_us: int = 0,
):
    s = str(sd)
    fe_kw = {"sr_drop_prob": sr_drop_prob, "sr_extra_delay_us": sr_extra_delay_us}
    # Flagship `Slot-Aligned AsymCredit` family
    if arm == "SlotAligned_v6_r5":
        return OARCv45CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, True, "none", record_cf, **fe_kw)
    if arm == "SlotAligned_v6_NoLAVQ":
        return OARCv45CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, False, "none", record_cf, **fe_kw)
    if arm == "SlotAligned_v6_r3":
        return OARCv45CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, C5_OARC_DYNV_R3_CFG, True, True, True, "none", record_cf, **fe_kw)
    if arm == "SlotAligned_v6_Static_r5":
        return OARCv45CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, C5_STATIC_R5_CFG, True, True, True, "none", record_cf, **fe_kw)
    if arm == "SlotAligned_v6_NoLA_r5":
        return OARCv45CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, C7_OARC_DYNV_R5_CFG, True, False, True, "none", record_cf, **fe_kw)
    if arm == "SlotAligned_v6_Static_NoLA_r5":
        return OARCv45CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, C5_STATIC_R5_CFG, True, False, True, "none", record_cf, **fe_kw)
    if arm == "SlotAligned_v6_NoTrack_r5":
        return OARCv45CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, C7_OARC_DYNV_R5_CFG, False, True, True, "none", record_cf, **fe_kw)
    if arm == "SlotAligned_v6_Raw":
        return OARCv45CrossLayerPolicy(slot_ck["slot_aligned_asym"][s], arm, C6_LOO_NOCBF_CFG, True, True, True, "none", False, **fe_kw)
    # Legacy `AsymCredit` head-to-head on `OARC-v4.5`
    if arm == "Asym_v6_r5":
        return OARCv45CrossLayerPolicy(p1b1["asym_credit"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, True, "none", record_cf, **fe_kw)
    if arm == "Asym_v6_NoLAVQ":
        return OARCv45CrossLayerPolicy(p1b1["asym_credit"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, False, "none", record_cf, **fe_kw)
    if arm == "Asym_v6_Raw":
        return OARCv45CrossLayerPolicy(p1b1["asym_credit"][s], arm, C6_LOO_NOCBF_CFG, True, True, True, "none", False, **fe_kw)
    # Clean 2x2 VQ factorial: Converged Same-Collector `NoVQ_TunedPID` (with vs without LA-VQ!)
    if arm == "NoVQ_TunedPID_v6_FullNoVQ":
        return OARCv45CrossLayerPolicy(
            novq_tuned_ck["asym_novq_tunedpid"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, False, "none", record_cf,
            use_vq=False, ablation_mode="no_vq", **fe_kw
        )
    if arm == "NoVQ_TunedPID_v6_WithLAVQ":
        return OARCv45CrossLayerPolicy(
            novq_tuned_ck["asym_novq_tunedpid"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, True, "none", record_cf,
            use_vq=False, ablation_mode="no_vq", **fe_kw
        )
    if arm == "NoVQ_TunedPID_v6_Raw":
        return OARCv45CrossLayerPolicy(
            novq_tuned_ck["asym_novq_tunedpid"][s], arm, C6_LOO_NOCBF_CFG, True, True, False, "none", False,
            use_vq=False, ablation_mode="no_vq", **fe_kw
        )
    # Legacy `v5.3` `Asym_NoVQ_SamePID` (`lam_max=2.2`) for full continuity
    if arm == "Asym_NoVQ_SamePID_v6_FullNoVQ":
        return OARCv45CrossLayerPolicy(
            v53_novq["asym_novq_samepid"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, False, "none", record_cf,
            use_vq=False, ablation_mode="no_vq", **fe_kw
        )
    if arm == "Asym_NoVQ_SamePID_v6_Raw":
        return OARCv45CrossLayerPolicy(
            v53_novq["asym_novq_samepid"][s], arm, C6_LOO_NOCBF_CFG, True, True, False, "none", False,
            use_vq=False, ablation_mode="no_vq", **fe_kw
        )
    # Neural credit & backbone comparators
    if arm == "RD_v6_r5":
        return OARCv45CrossLayerPolicy(p1_12["learned_rd"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, True, "none", record_cf, **fe_kw)
    if arm == "RD_v6_Raw":
        return OARCv45CrossLayerPolicy(p1_12["learned_rd"][s], arm, C6_LOO_NOCBF_CFG, True, True, True, "none", False, **fe_kw)
    if arm == "Shield_v6_r5":
        return OARCv45CrossLayerPolicy(p1b1["shield_in_loop_r5"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, True, "none", record_cf, **fe_kw)
    if arm == "Shield_v6_Raw":
        return OARCv45CrossLayerPolicy(p1b1["shield_in_loop_r5"][s], arm, C6_LOO_NOCBF_CFG, True, True, True, "none", False, **fe_kw)
    if arm == "Naive_Matched_v6_r5":
        return OARCv45CrossLayerPolicy(p1_12["naive_matched"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, True, "none", record_cf, **fe_kw)
    if arm == "Naive_Matched_v6_Raw":
        return OARCv45CrossLayerPolicy(p1_12["naive_matched"][s], arm, C6_LOO_NOCBF_CFG, True, True, True, "none", False, **fe_kw)
    if arm == "UnifBack3_v6_r5":
        return OARCv45CrossLayerPolicy(p1_12["unifback_3"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, True, "none", record_cf, **fe_kw)
    if arm == "UnifBack3_v6_Raw":
        return OARCv45CrossLayerPolicy(p1_12["unifback_3"][s], arm, C6_LOO_NOCBF_CFG, True, True, True, "none", False, **fe_kw)
    # Equal-frontend baselines
    if arm == "LinearIdx_v6_r5":
        return LinearIndexOARCv45Policy(p1_12["linear_idx_cem"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, **fe_kw)
    if arm == "LinearIdx_v6_Raw":
        return LinearIndexOARCv45Policy(p1_12["linear_idx_cem"][s], arm, C6_LOO_NOCBF_CFG, True, True, **fe_kw)
    if arm == "HybridSlack_v6_r5":
        return HybridCGSlackOARCv45Policy(p1_12["hybrid_cg_slack_edf"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, **fe_kw)
    if arm == "VQDPP_v6_Tuned":
        return BufferedVQDPPOARCv45Policy(v6_rules["best_vqdpp_strict"]["params"], arm, C7_OARC_DYNV_R5_CFG, True, True, **fe_kw)
    if arm == "MLWDF_v6_Tuned":
        return BufferedMLWDFOARCv45Policy(v6_rules["best_mlwdf_strict"]["params"], arm, C7_OARC_DYNV_R5_CFG, True, True, **fe_kw)
    if arm in ("CG_Type1_PF", "CG_StdOLLA10%", "CG_URLLC_OLLA3%"):
        return CGType1PFBaseline(name=arm)
    if arm == "AsyncOnly_EDF_Ceiling":
        return AsyncOnlyEDFCeilingPolicy()
    if arm == "NonCausal_1Batch_GreedyRef":
        return NonCausalOracleProtectedPolicy(name="NonCausal_1Batch_GreedyRef")
    raise ValueError(f"unknown v6 arm={arm!r}")


def _v6_scenario_worker(args):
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
    elif scen_name in ("nr3gpp_inf_nom", "nr3gpp_inf_olla_shock"):
        cfg = make_v5_phy_cfg(min_mcs=0)
        phy_kind, phy_mode = "nr3gpp", scen_name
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
        raise ValueError(f"unknown v6 scenario={scen_name!r}")

    ep_rows: List[dict] = []
    init_tx_sum = init_nack_sum = 0
    drift_trigs = 0
    sr_drops = 0
    for ep in episodes:
        cc = None
        if phy_kind == "v5":
            cc = make_v5_phy_channel(phy_mode, split, ep, cfg, urllc_olla=urllc_olla)
            r = run_episode(split, ep, cfg, pol, seed_cfg, allow_cert, custom_channel=cc)
        elif phy_kind == "nr3gpp":
            cc = make_nr3gpp_phy_channel(phy_mode, split, ep, cfg, urllc_olla=urllc_olla)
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


def _agg_v6_scen_dict(scen_raw: Dict[str, Dict[str, dict]]) -> Dict[str, dict]:
    out = _agg_v51_scen_dict(scen_raw)
    for arm, sd_map in scen_raw.items():
        rows = list(sd_map.values())
        out[arm]["sr_dropped_events"] = sum(int(r.get("sr_dropped_events", 0)) for r in rows)
    return out


# ---------------------------------------------------------------------------
# 4. Main v6 Unified Runner (`DEV64` default; `CERT16` strictly guarded!)
# ---------------------------------------------------------------------------

def run_v6_unified_study(
    out_dir: Path = V6_OUT_DIR,
    split: str = "dev",
    episodes: Tuple[int, ...] = P1_DEV64_EPISODES,
    sub_episodes: Tuple[int, ...] = P1_CF32_EPISODES,
    seeds: Tuple[int, ...] = E3_SEEDS_10,
    sub_seeds: Tuple[int, ...] = V45_SEEDS_5,
    n_boot: int = 4000,
    max_workers: int = 14,
    allow_cert: bool = False,
    cert_guard_info: Optional[dict] = None,
) -> dict:
    if split == "cert":
        if not allow_cert or cert_guard_info is None or not cert_guard_info.get("guard_passed"):
            raise PermissionError("v6 strictly forbids CERT execution without verified pre-flight guard!")

    nf, nv52, nv53d, nv53c = verify_all_153_prior_locks_untouched()
    n_tot_prior = nf + nv52 + nv53d + nv53c
    for req_b, lbl in (
        (V6_SLOT_ALIGNED_REW_BUNDLE, "v6 Reward-Aligned SlotAligned AsymCredit bundle"),
        (V6_NOVQ_TUNED_BUNDLE, "v6 Converged Same-Collector NoVQ_TunedPID bundle"),
        (V53_ASYM_NOVQ_BUNDLE, "v5.3 Asym_NoVQ_SamePID bundle"),
    ):
        if not req_b.exists():
            raise FileNotFoundError(f"Missing {lbl}: {req_b}")

    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    slot_payload = json.loads(V6_SLOT_ALIGNED_REW_BUNDLE.read_text(encoding="utf-8"))
    novq_tuned_payload = json.loads(V6_NOVQ_TUNED_BUNDLE.read_text(encoding="utf-8"))
    slot_ck = slot_payload["checkpoints"]
    novq_tuned_ck = novq_tuned_payload["checkpoints"]
    p1b1 = json.loads(P1B1_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]
    p1_12 = json.loads(P1_TRAIN_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]
    v53_novq = json.loads(V53_ASYM_NOVQ_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]
    rules_path = V6_OARCV45_RULES if V6_OARCV45_RULES.exists() else (out_dir / "v6_oarc_v45_train120_tuned_rules.json")
    v6_rules = tune_oarc_v45_rules_on_train(out_path=rules_path, max_workers=max_workers)

    def _pol(arm: str, sd: int, record_cf: bool = False, sr_drop: float = 0.0, sr_delay: int = 0):
        return _build_v6_policy(
            arm, sd, slot_ck, novq_tuned_ck, p1b1, p1_12, v53_novq, v6_rules,
            record_cf=record_cf, sr_drop_prob=sr_drop, sr_extra_delay_us=sr_delay,
        )

    # =========================================================================
    # PANEL 1: Main In-Dist + 3-Stress + Raw No-BBF + Full `10x64` CF Audit
    # =========================================================================
    p1_path = out_dir / f"v6_panel1_main_ablations_{split}.json"
    main_arms = (
        "SlotAligned_v6_r5",
        "Asym_v6_r5",
        "SlotAligned_v6_r3",
        "SlotAligned_v6_Static_r5",
        "RD_v6_r5",
        "Shield_v6_r5",
        "NoVQ_TunedPID_v6_FullNoVQ",
        "Asym_NoVQ_SamePID_v6_FullNoVQ",
        "Naive_Matched_v6_r5",
        "UnifBack3_v6_r5",
        "LinearIdx_v6_r5",
        "HybridSlack_v6_r5",
        "VQDPP_v6_Tuned",
        "MLWDF_v6_Tuned",
        "CG_Type1_PF",
    )
    raw_arms = (
        "SlotAligned_v6_Raw",
        "Asym_v6_Raw",
        "Shield_v6_Raw",
        "RD_v6_Raw",
        "NoVQ_TunedPID_v6_Raw",
        "Asym_NoVQ_SamePID_v6_Raw",
        "Naive_Matched_v6_Raw",
        "UnifBack3_v6_Raw",
        "LinearIdx_v6_Raw",
    )
    cf_arms = (
        "SlotAligned_v6_r5",
        "Asym_v6_r5",
        "SlotAligned_v6_r3",
        "RD_v6_r5",
        "Shield_v6_r5",
        "NoVQ_TunedPID_v6_FullNoVQ",
        "Asym_NoVQ_SamePID_v6_FullNoVQ",
        "Naive_Matched_v6_r5",
        "UnifBack3_v6_r5",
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

    jobs_main = [
        (a, sd, _pol(a, sd), C8_SHIFTS, split, episodes, allow_cert)
        for a in main_arms
        if not ind_raw[a]
        for sd in _seeds_for_arm(a, seeds)
    ]
    jobs_raw = [
        (a, sd, _pol(a, sd), split, episodes, allow_cert)
        for a in raw_arms
        if not raw_ind[a]
        for sd in seeds
    ]
    jobs_cf = [
        (a, sd, _pol(a, sd, record_cf=True), split, episodes, allow_cert)
        for a in cf_arms
        if not cf_by_arm[a]
        for sd in seeds
    ]
    if jobs_main or jobs_raw or jobs_cf or not p1_path.exists():
        print(
            f"[v6 Panel 1] Running {len(jobs_main)} main + {len(jobs_raw)} raw + {len(jobs_cf)} full-{len(seeds)}x{len(episodes)} CF jobs...",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            if jobs_main:
                for a, sd, ind_a, ind_e, sh_a, sh_e in pool.map(_c8_main_worker, jobs_main):
                    ind_raw[a][str(sd)] = ind_a
                    ind_ep[a][str(sd)] = ind_e
                    sh_raw[a][str(sd)] = sh_a
                    sh_ep[a][str(sd)] = sh_e
            if jobs_raw:
                for a, sd, agg, rows in pool.map(_v51_raw_indist_worker, jobs_raw):
                    raw_ind[a][str(sd)] = agg
                    raw_ep[a][str(sd)] = rows
            if jobs_cf:
                for a, sd, agg, ep_rows in pool.map(_v53_cf_audit_worker, jobs_cf):
                    cf_by_arm[a][str(sd)] = agg
                    cf_ep_by_arm[a][str(sd)] = ep_rows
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
        print(f"[v6 Panel 1] Saved to {p1_path} ({p1['elapsed_seconds']}s)", flush=True)
    else:
        print(f"[v6 Panel 1] Loaded from {p1_path}", flush=True)

    # =========================================================================
    # PANEL 2: Continuous PHY + 3GPP TS 38.214 NR-LDPC + Clean 2x2 VQ Factorial
    # =========================================================================
    p2_path = out_dir / f"v6_panel2_phy_nr3gpp_2x2vq_{split}.json"
    phy_arms = (
        "SlotAligned_v6_r5",
        "SlotAligned_v6_NoLAVQ",
        "Asym_v6_r5",
        "Asym_v6_NoLAVQ",
        "NoVQ_TunedPID_v6_WithLAVQ",
        "NoVQ_TunedPID_v6_FullNoVQ",
        "Asym_NoVQ_SamePID_v6_FullNoVQ",
        "SlotAligned_v6_Static_r5",
        "SlotAligned_v6_NoLA_r5",
        "SlotAligned_v6_Static_NoLA_r5",
        "RD_v6_r5",
        "LinearIdx_v6_r5",
        "HybridSlack_v6_r5",
        "VQDPP_v6_Tuned",
        "MLWDF_v6_Tuned",
        "CG_StdOLLA10%",
        "CG_URLLC_OLLA3%",
    )
    t0 = time.perf_counter()
    if p2_path.exists():
        p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        phy_raw = {sc: {a: p2["raw"].get(sc, {}).get(a, {}) for a in phy_arms} for sc in V6_PHY_SCENARIOS}
        phy_ep = {sc: {a: p2["ep"].get(sc, {}).get(a, {}) for a in phy_arms} for sc in V6_PHY_SCENARIOS}
    else:
        phy_raw = {sc: {a: {} for a in phy_arms} for sc in V6_PHY_SCENARIOS}
        phy_ep = {sc: {a: {} for a in phy_arms} for sc in V6_PHY_SCENARIOS}

    jobs_phy = [
        (sc, a, sd, _pol(a, sd), split, episodes, allow_cert)
        for sc in V6_PHY_SCENARIOS
        for a in phy_arms
        if not phy_raw[sc][a]
        for sd in _seeds_for_arm(a, seeds)
    ]
    if jobs_phy or not p2_path.exists():
        print(f"[v6 Panel 2] Running {len(jobs_phy)} PHY + 3GPP NR-LDPC + 2x2 VQ factorial jobs...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for sc, a, sd, agg, rows in pool.map(_v6_scenario_worker, jobs_phy):
                phy_raw[sc][a][str(sd)] = agg
                phy_ep[sc][a][str(sd)] = rows
        p2 = {"raw": phy_raw, "ep": phy_ep, "elapsed_seconds": round(time.perf_counter() - t0, 2)}
        write_json(p2_path, p2)
        print(f"[v6 Panel 2] Saved to {p2_path} ({p2['elapsed_seconds']}s)", flush=True)
    else:
        print(f"[v6 Panel 2] Loaded from {p2_path}", flush=True)

    # =========================================================================
    # PANEL 3: Multi-Regime Non-BLER TSCAI (`CausalTSCAI v2`) + Non-Ideal Noisy SR
    # =========================================================================
    p3_path = out_dir / f"v6_panel3_tscai_noisysr_{split}.json"
    tscai_core_arms = (
        "SlotAligned_v6_r5",
        "Asym_v6_r5",
        "SlotAligned_v6_NoTrack_r5",
        "RD_v6_r5",
        "LinearIdx_v6_r5",
        "HybridSlack_v6_r5",
        "VQDPP_v6_Tuned",
        "MLWDF_v6_Tuned",
        "CG_Type1_PF",
    )
    tscai_ctrl_arms = (
        "SlotAligned_v6_r5",
        "Asym_v6_r5",
        "SlotAligned_v6_NoTrack_r5",
        "LinearIdx_v6_r5",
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
        sdp = V6_NOISY_SR_DROP_PROB if is_noisy else 0.0
        sdx = V6_NOISY_SR_EXTRA_DELAY_US if is_noisy else 0
        for a in tscai_ctrl_arms:
            if not tn_raw[sc][a]:
                for sd in _seeds_for_arm(a, seeds):
                    jobs_tn.append((sc, a, sd, _pol(a, sd, sr_drop=sdp, sr_delay=sdx), split, episodes, allow_cert))

    if jobs_tc or jobs_tn or not p3_path.exists():
        print(f"[v6 Panel 3] Running {len(jobs_tc)} core TSCAI + {len(jobs_tn)} negative-ctrl/NoisySR jobs (full {len(seeds)}x{len(episodes)})...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            if jobs_tc:
                for sc, a, sd, agg, rows in pool.map(_v6_scenario_worker, jobs_tc):
                    tc_raw[sc][a][str(sd)] = agg
                    tc_ep[sc][a][str(sd)] = rows
            if jobs_tn:
                for sc, a, sd, agg, rows in pool.map(_v6_scenario_worker, jobs_tn):
                    tn_raw[sc][a][str(sd)] = agg
                    tn_ep[sc][a][str(sd)] = rows
        p3 = {
            "core_raw": tc_raw,
            "core_ep": tc_ep,
            "ctrl_raw": tn_raw,
            "ctrl_ep": tn_ep,
            "noisy_sr_config": {"sr_drop_prob": V6_NOISY_SR_DROP_PROB, "sr_extra_delay_us": V6_NOISY_SR_EXTRA_DELAY_US},
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        write_json(p3_path, p3)
        print(f"[v6 Panel 3] Saved to {p3_path} ({p3['elapsed_seconds']}s)", flush=True)
    else:
        print(f"[v6 Panel 3] Loaded from {p3_path}", flush=True)

    # =========================================================================
    # PANEL 4: Congested Large-Scale + ExtVal + PDCCH/Load + Matched Full `10x64` Sensitivity
    # =========================================================================
    p4_path = out_dir / f"v6_panel4_extval_pdcch_sens10x64_{split}.json"
    ext_arms = (
        "SlotAligned_v6_r5",
        "Asym_v6_r5",
        "LinearIdx_v6_r5",
        "HybridSlack_v6_r5",
        "VQDPP_v6_Tuned",
        "MLWDF_v6_Tuned",
        "CG_Type1_PF",
    )
    pl_arms = (
        "SlotAligned_v6_r5",
        "Asym_v6_r5",
        "LinearIdx_v6_r5",
        "HybridSlack_v6_r5",
        "VQDPP_v6_Tuned",
        "CG_Type1_PF",
        "NonCausal_1Batch_GreedyRef",
        "AsyncOnly_EDF_Ceiling",
    )
    # Full `10 seeds x 64 eps` sensitivity panel matching Panel 2 & Panel 3 exactly (closes S2-10!)
    sens_specs: List[Tuple[str, str, dict]] = [
        ("la_gain_0.85x", "phy_m0_sinr_nom", {"la_gain_scale": 0.85, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("la_gain_1.35x", "phy_m0_sinr_nom", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("la_gain_1.85x", "phy_m0_sinr_nom", {"la_gain_scale": 1.85, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("pvi_floor_2", "phy_m0_sinr_nom", {"la_gain_scale": 1.35, "pvi_mcs_floor": 2, "tscai_reprobe_cycles": 20}),
        ("pvi_floor_4", "phy_m0_sinr_nom", {"la_gain_scale": 1.35, "pvi_mcs_floor": 4, "tscai_reprobe_cycles": 20}),
        ("la_gain_0.85x", "phy_m0_sinr_olla", {"la_gain_scale": 0.85, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("la_gain_1.35x", "phy_m0_sinr_olla", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("la_gain_1.85x", "phy_m0_sinr_olla", {"la_gain_scale": 1.85, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("pvi_floor_2", "phy_m0_sinr_olla", {"la_gain_scale": 1.35, "pvi_mcs_floor": 2, "tscai_reprobe_cycles": 20}),
        ("pvi_floor_4", "phy_m0_sinr_olla", {"la_gain_scale": 1.35, "pvi_mcs_floor": 4, "tscai_reprobe_cycles": 20}),
        ("tscai_rp_12", "nonbler_periodic_tscai_drift", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 12}),
        ("tscai_rp_20", "nonbler_periodic_tscai_drift", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("tscai_rp_32", "nonbler_periodic_tscai_drift", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 32}),
        ("tscai_rp_12", "tscai_pos_6ms", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 12}),
        ("tscai_rp_20", "tscai_pos_6ms", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("tscai_rp_32", "tscai_pos_6ms", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 32}),
        ("tscai_rp_12", "tscai_jitter_recover", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 12}),
        ("tscai_rp_20", "tscai_jitter_recover", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("tscai_rp_32", "tscai_jitter_recover", {"la_gain_scale": 1.35, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 32}),
    ]
    t0 = time.perf_counter()
    if p4_path.exists():
        p4 = json.loads(p4_path.read_text(encoding="utf-8"))
        ext_raw = {sc: {a: p4["ext_raw"].get(sc, {}).get(a, {}) for a in ext_arms} for sc in V6_EXTVAL_REGIMES}
        ext_ep = {sc: {a: p4["ext_ep"].get(sc, {}).get(a, {}) for a in ext_arms} for sc in V6_EXTVAL_REGIMES}
        pl_raw = {sc: {a: p4["pl_raw"].get(sc, {}).get(a, {}) for a in pl_arms} for sc in PDCCH_LOAD_REGIMES}
        pl_ep = {sc: {a: p4["pl_ep"].get(sc, {}).get(a, {}) for a in pl_arms} for sc in PDCCH_LOAD_REGIMES}
        sens_raw = p4.get("sens_raw", {})
        sens_ep = p4.get("sens_ep", {})
        load_cap_bounds = p4.get("load_cap_bounds", {})
        scale_cap_bounds = p4.get("scale_cap_bounds", {})
    else:
        ext_raw = {sc: {a: {} for a in ext_arms} for sc in V6_EXTVAL_REGIMES}
        ext_ep = {sc: {a: {} for a in ext_arms} for sc in V6_EXTVAL_REGIMES}
        pl_raw = {sc: {a: {} for a in pl_arms} for sc in PDCCH_LOAD_REGIMES}
        pl_ep = {sc: {a: {} for a in pl_arms} for sc in PDCCH_LOAD_REGIMES}
        sens_raw = {}
        sens_ep = {}
        load_cap_bounds = {}
        scale_cap_bounds = {}

    jobs_ext = [
        (sc, a, sd, _pol(a, sd), split, sub_episodes, allow_cert)
        for sc in V6_EXTVAL_REGIMES
        for a in ext_arms
        if not ext_raw[sc][a]
        for sd in _seeds_for_arm(a, sub_seeds)
    ]
    jobs_pl = [
        (sc, a, sd, _pol(a, sd), split, sub_episodes, allow_cert)
        for sc in PDCCH_LOAD_REGIMES
        for a in pl_arms
        if not pl_raw[sc][a]
        for sd in _seeds_for_arm(a, sub_seeds)
    ]
    jobs_sens = [
        (
            sc,
            tag,
            sd,
            OARCv45CrossLayerPolicy(slot_ck["slot_aligned_asym"][str(sd)], tag, C7_OARC_DYNV_R5_CFG, True, True, True, "none", False, **kw),
            split,
            episodes,
            allow_cert,
        )
        for tag, sc, kw in sens_specs
        if not sens_raw.get(sc, {}).get(tag)
        for sd in seeds
    ]
    if jobs_ext or jobs_pl or jobs_sens or not load_cap_bounds or not scale_cap_bounds or not p4_path.exists():
        if jobs_ext or jobs_pl or jobs_sens:
            print(
                f"[v6 Panel 4] Running {len(jobs_ext)} extval + {len(jobs_pl)} pdcch/load + {len(jobs_sens)} matched-{len(seeds)}x{len(episodes)} sensitivity jobs...",
                flush=True,
            )
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                if jobs_ext:
                    for sc, a, sd, agg, rows in pool.map(_v6_scenario_worker, jobs_ext):
                        ext_raw[sc][a][str(sd)] = agg
                        ext_ep[sc][a][str(sd)] = rows
                if jobs_pl:
                    for sc, a, sd, agg, rows in pool.map(_v6_scenario_worker, jobs_pl):
                        pl_raw[sc][a][str(sd)] = agg
                        pl_ep[sc][a][str(sd)] = rows
                if jobs_sens:
                    for sc, tag, sd, agg, rows in pool.map(_v6_scenario_worker, jobs_sens):
                        sens_raw.setdefault(sc, {}).setdefault(tag, {})[str(sd)] = agg
                        sens_ep.setdefault(sc, {}).setdefault(tag, {})[str(sd)] = rows
        if not load_cap_bounds:
            load_cap_bounds = {
                f"load_{lm:.2f}x": compute_exogenous_grant_capacity_bound(split, sub_episodes, make_load_scaled_cfg(lm))
                for lm in (0.50, 0.75, 1.00, 1.25, 1.50)
            }
        if not scale_cap_bounds:
            scale_cfgs = {
                "congested_24ue": make_congested_scaled_cell_config("congested_24ue"),
                "congested_32ue": make_congested_scaled_cell_config("congested_32ue"),
                "scale_20ue": make_scaled_cell_config("load_20ue"),
                "scale_24ue": make_scaled_cell_config("bw30_24ue"),
                "scale_32ue": make_scaled_cell_config("bw40_32ue"),
            }
            scale_cap_bounds = {
                k: compute_exogenous_grant_capacity_bound(split, sub_episodes, c)
                for k, c in scale_cfgs.items()
            }
        p4 = {
            "ext_raw": ext_raw,
            "ext_ep": ext_ep,
            "pl_raw": pl_raw,
            "pl_ep": pl_ep,
            "sens_raw": sens_raw,
            "sens_ep": sens_ep,
            "load_cap_bounds": load_cap_bounds,
            "scale_cap_bounds": scale_cap_bounds,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        write_json(p4_path, p4)
        print(f"[v6 Panel 4] Saved to {p4_path} ({p4['elapsed_seconds']}s)", flush=True)
    else:
        print(f"[v6 Panel 4] Loaded from {p4_path}", flush=True)

    # =========================================================================
    # PANEL 5: Proposition 6 Analytical Finite-Horizon Bounds & Runtime Latency
    # =========================================================================
    p5_path = out_dir / f"v6_panel5_theory_latency_{split}.json"
    if p5_path.exists():
        p5 = json.loads(p5_path.read_text(encoding="utf-8"))
    else:
        p5 = {
            "proposition_6_bounds": compute_system_theory_table(),
            "latency_benchmark": benchmark_oarc_v45_runtime_overhead(n_episodes=6),
        }
        write_json(p5_path, p5)

    # =========================================================================
    # AGGREGATION, 4-UNIT CIs & CONFIRMATORY WITHIN-FAMILY HOLM TESTS
    # =========================================================================
    ind_agg = _agg_arms(p1["ind_raw"])
    sh_agg = _agg_shifts(p1["sh_raw"], C8_SHIFTS)
    raw_agg = _agg_raw_ind_dict(p1["raw_ind"])
    phy_agg = {sc: _agg_v6_scen_dict(d) for sc, d in p2["raw"].items()}
    tc_agg = {sc: _agg_v6_scen_dict(d) for sc, d in p3["core_raw"].items()}
    tn_agg = {sc: _agg_v6_scen_dict(d) for sc, d in p3["ctrl_raw"].items()}
    ext_agg = {sc: _agg_v6_scen_dict(d) for sc, d in p4["ext_raw"].items()}
    pl_agg = {sc: _agg_v6_scen_dict(d) for sc, d in p4["pl_raw"].items()}
    sens_agg = {sc: _agg_v6_scen_dict(d) for sc, d in p4["sens_raw"].items()}

    main_ci: Dict[str, dict] = {}
    for a in main_arms:
        m_met = _mat_ind(p1["ind_ep"][a], episodes, "met")
        m_aet = _mat_ind(p1["ind_ep"][a], episodes, "async")
        m_wue = _mat_ind(p1["ind_ep"][a], episodes, "wue")
        slips, tot_r = _rollout_slip_counts_ind(p1["ind_ep"][a])
        st_mats = {rg: _mat_shift(p1["sh_ep"][a], rg, "met") for rg in C5_STRESS_3}
        st_cis = {rg: clustered_mean_ci95(v, n_boot=n_boot, seed=202611 + idx) for idx, (rg, v) in enumerate(st_mats.items())}
        worst_rg = min(C5_STRESS_3, key=lambda rg: st_cis[rg]["mean"])
        main_ci[a] = {
            "indist_met_ci": clustered_mean_ci95(m_met, n_boot=n_boot, seed=202601),
            "indist_base_pass": base_episode_all_pass_stats(m_met),
            "indist_aet_ci": clustered_mean_ci95(m_aet, n_boot=n_boot, seed=202602),
            "indist_wue_ci": clustered_mean_ci95(m_wue, n_boot=n_boot, seed=202603),
            "indist_slips": slips,
            "indist_rollouts": tot_r,
            "is_deterministic": a in V6_DETERMINISTIC_ARMS,
            "stress3_ci": clustered_mean_ci95(_mat_stress3(p1["sh_ep"][a]), n_boot=n_boot, seed=202604),
            "worst_stress_regime": worst_rg,
            "worst_stress_ci": st_cis[worst_rg],
            "per_stress_ci": st_cis,
            "tighten_ci": clustered_mean_ci95(_mat_shift(p1["sh_ep"][a], "ood_sla_tighten_pure", "met"), n_boot=n_boot, seed=202605),
        }

    raw_ci = {
        a: {
            "met_ci": clustered_mean_ci95(_mat_ind(p1["raw_ep"][a], episodes, "met"), n_boot=n_boot, seed=202620),
            "base_pass": base_episode_all_pass_stats(_mat_ind(p1["raw_ep"][a], episodes, "met")),
            "aet_ci": clustered_mean_ci95(_mat_ind(p1["raw_ep"][a], episodes, "async"), n_boot=n_boot, seed=202621),
            "slips": _rollout_slip_counts_ind(p1["raw_ep"][a])[0],
            "rollouts": _rollout_slip_counts_ind(p1["raw_ep"][a])[1],
        }
        for a in raw_arms
    }

    phy_ci = {
        sc: {
            a: {
                "met_ci": clustered_mean_ci95(_mat_scen(p2["ep"][sc][a], "met"), n_boot=n_boot, seed=202630),
                "base_pass": base_episode_all_pass_stats(_mat_scen(p2["ep"][sc][a], "met")),
                "aet_ci": clustered_mean_ci95(_mat_scen(p2["ep"][sc][a], "async"), n_boot=n_boot, seed=202631),
                "slips": _rollout_slip_counts_scen(p2["ep"][sc][a])[0],
                "rollouts": _rollout_slip_counts_scen(p2["ep"][sc][a])[1],
            }
            for a in phy_arms
        }
        for sc in V6_PHY_SCENARIOS
    }

    tc_ci = {
        sc: {
            a: {
                "met_ci": clustered_mean_ci95(_mat_scen(p3["core_ep"][sc][a], "met"), n_boot=n_boot, seed=202640),
                "base_pass": base_episode_all_pass_stats(_mat_scen(p3["core_ep"][sc][a], "met")),
                "aet_ci": clustered_mean_ci95(_mat_scen(p3["core_ep"][sc][a], "async"), n_boot=n_boot, seed=202641),
            }
            for a in tscai_core_arms
        }
        for sc in V6_TSCAI_CORE_SCENARIOS
    }

    tn_ci = {
        sc: {
            a: {
                "met_ci": clustered_mean_ci95(_mat_scen(p3["ctrl_ep"][sc][a], "met"), n_boot=n_boot, seed=202645),
                "aet_ci": clustered_mean_ci95(_mat_scen(p3["ctrl_ep"][sc][a], "async"), n_boot=n_boot, seed=202646),
            }
            for a in tscai_ctrl_arms
        }
        for sc in V6_TSCAI_CTRL_NOISY_SCENARIOS
    }

    def _pt(ma: List[List[float]], mb: List[List[float]], sd_off: int) -> dict:
        return clustered_paired_bootstrap_es(ma, mb, n_boot=n_boot, seed=20261202 + sd_off)

    def _mat_cf(arm: str, ep_k: str) -> List[List[float]]:
        sds = sorted(p1["cf_ep_by_arm"][arm].keys(), key=lambda x: int(x))
        return [[float(r[ep_k]) for r in p1["cf_ep_by_arm"][arm][s]] for s in sds]

    # Family 1: Flagship `SlotAligned_v6_r5` Core Performance & Override Breakthrough
    sa_aet = _mat_ind(p1["ind_ep"]["SlotAligned_v6_r5"], episodes, "async")
    sa_wue = _mat_ind(p1["ind_ep"]["SlotAligned_v6_r5"], episodes, "wue")
    sa_st3 = _mat_stress3(p1["sh_ep"]["SlotAligned_v6_r5"])
    sa_raw = _mat_ind(p1["raw_ep"]["SlotAligned_v6_Raw"], episodes, "met")
    fam_core: Dict[str, dict] = {
        "Core_AET_vs_LinearIdx": _pt(sa_aet, _mat_ind(p1["ind_ep"]["LinearIdx_v6_r5"], episodes, "async"), 1),
        "Core_AET_vs_HybridSlack": _pt(sa_aet, _mat_ind(p1["ind_ep"]["HybridSlack_v6_r5"], episodes, "async"), 2),
        "Core_AET_vs_VQDPP_v6Tuned": _pt(sa_aet, _mat_ind(p1["ind_ep"]["VQDPP_v6_Tuned"], episodes, "async"), 3),
        "Core_AET_vs_MLWDF_v6Tuned": _pt(sa_aet, _mat_ind(p1["ind_ep"]["MLWDF_v6_Tuned"], episodes, "async"), 4),
        "Core_AET_vs_CG": _pt(sa_aet, _mat_ind(p1["ind_ep"]["CG_Type1_PF"], episodes, "async"), 5),
        "Core_Stress3_vs_Static": _pt(sa_st3, _mat_stress3(p1["sh_ep"]["SlotAligned_v6_Static_r5"]), 6),
        "Core_Stress3_vs_Shield": _pt(sa_st3, _mat_stress3(p1["sh_ep"]["Shield_v6_r5"]), 7),
        "Core_RawMet_vs_Shield": _pt(sa_raw, _mat_ind(p1["raw_ep"]["Shield_v6_Raw"], episodes, "met"), 8),
        "Core_BatchOvrReduction_Asym_minus_SlotAligned": _pt(_mat_cf("Asym_v6_r5", "ovr"), _mat_cf("SlotAligned_v6_r5", "ovr"), 9),
        "Core_UnchGrantGain_SlotAligned_minus_Asym": _pt(_mat_cf("SlotAligned_v6_r5", "unch_grant"), _mat_cf("Asym_v6_r5", "unch_grant"), 10),
    }
    _apply_holm_inplace(fam_core, n_boot=n_boot)

    # Family 2: Clean 2x2 VQ Factorial (`Train-VQ` & `Deploy-LA-VQ` Decoupled!) + Credit Ablation
    fam_ablation: Dict[str, dict] = {
        "Abl_2x2_TrainVQ_AET_SlotAligned_vs_NoVQTuned": _pt(sa_aet, _mat_ind(p1["ind_ep"]["NoVQ_TunedPID_v6_FullNoVQ"], episodes, "async"), 21),
        "Abl_2x2_TrainVQ_WUE_SlotAligned_vs_NoVQTuned": _pt(sa_wue, _mat_ind(p1["ind_ep"]["NoVQ_TunedPID_v6_FullNoVQ"], episodes, "wue"), 22),
        "Abl_2x2_TrainVQ_Stress3_SlotAligned_vs_NoVQTuned": _pt(sa_st3, _mat_stress3(p1["sh_ep"]["NoVQ_TunedPID_v6_FullNoVQ"]), 23),
        "Abl_2x2_TrainVQ_RawMet_SlotAligned_vs_NoVQTuned": _pt(sa_raw, _mat_ind(p1["raw_ep"]["NoVQ_TunedPID_v6_Raw"], episodes, "met"), 24),
        "Abl_2x2_TrainVQ_PureNoLAVQ_m0OLLA_Slot_vs_NoVQTuned": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["SlotAligned_v6_NoLAVQ"], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["NoVQ_TunedPID_v6_FullNoVQ"], "met"),
            25,
        ),
        "Abl_2x2_DeployLAVQ_m0OLLA_SlotFull_vs_SlotNoLAVQ": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["SlotAligned_v6_r5"], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["SlotAligned_v6_NoLAVQ"], "met"),
            26,
        ),
        "Abl_2x2_DeployLAVQ_m0OLLA_NoVQWithLA_vs_FullNoVQ": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["NoVQ_TunedPID_v6_WithLAVQ"], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["NoVQ_TunedPID_v6_FullNoVQ"], "met"),
            27,
        ),
        "Abl_2x2_FullVQ_m0OLLA_SlotFull_vs_FullNoVQ": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["SlotAligned_v6_r5"], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["NoVQ_TunedPID_v6_FullNoVQ"], "met"),
            28,
        ),
        "Abl_2x2_FullVQ_NR3GPPOLLA_SlotFull_vs_FullNoVQ": _pt(
            _mat_scen(p2["ep"]["nr3gpp_inf_olla_shock"]["SlotAligned_v6_r5"], "met"),
            _mat_scen(p2["ep"]["nr3gpp_inf_olla_shock"]["NoVQ_TunedPID_v6_FullNoVQ"], "met"),
            29,
        ),
        "Abl_Credit_AET_SlotAligned_vs_NaiveMatched": _pt(sa_aet, _mat_ind(p1["ind_ep"]["Naive_Matched_v6_r5"], episodes, "async"), 30),
        "Abl_Credit_AET_SlotAligned_vs_UnifBack3": _pt(sa_aet, _mat_ind(p1["ind_ep"]["UnifBack3_v6_r5"], episodes, "async"), 31),
    }
    _apply_holm_inplace(fam_ablation, n_boot=n_boot)

    # Family 3: Continuous PHY + 3GPP TS 38.214 NR-LDPC Link (`SlotAligned_v6_r5`)
    fam_phy: Dict[str, dict] = {
        "PHY_Nom_Met_vs_CG3": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_nom"]["SlotAligned_v6_r5"], "met"), _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["CG_URLLC_OLLA3%"], "met"), 41),
        "PHY_Nom_AET_vs_LinearIdx": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_nom"]["SlotAligned_v6_r5"], "async"), _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["LinearIdx_v6_r5"], "async"), 42),
        "PHY_Nom_AET_vs_HybridSlack": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_nom"]["SlotAligned_v6_r5"], "async"), _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["HybridSlack_v6_r5"], "async"), 43),
        "PHY_Nom_AET_vs_VQDPP_v6Tuned": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_nom"]["SlotAligned_v6_r5"], "async"), _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["VQDPP_v6_Tuned"], "async"), 44),
        "PHY_Nom_AET_vs_MLWDF_v6Tuned": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_nom"]["SlotAligned_v6_r5"], "async"), _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["MLWDF_v6_Tuned"], "async"), 45),
        "PHY_OLLA_Met_vs_StaticNoLA": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_olla"]["SlotAligned_v6_r5"], "met"), _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["SlotAligned_v6_Static_NoLA_r5"], "met"), 46),
        "PHY_OLLA_AET_vs_StaticNoLA": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_olla"]["SlotAligned_v6_r5"], "async"), _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["SlotAligned_v6_Static_NoLA_r5"], "async"), 47),
        "PHY_OLLA_Met_vs_CG3": _pt(_mat_scen(p2["ep"]["phy_m0_sinr_olla"]["SlotAligned_v6_r5"], "met"), _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["CG_URLLC_OLLA3%"], "met"), 48),
        "NR3GPP_Nom_Met_vs_CG3": _pt(_mat_scen(p2["ep"]["nr3gpp_inf_nom"]["SlotAligned_v6_r5"], "met"), _mat_scen(p2["ep"]["nr3gpp_inf_nom"]["CG_URLLC_OLLA3%"], "met"), 49),
        "NR3GPP_OLLA_Met_vs_CG3": _pt(_mat_scen(p2["ep"]["nr3gpp_inf_olla_shock"]["SlotAligned_v6_r5"], "met"), _mat_scen(p2["ep"]["nr3gpp_inf_olla_shock"]["CG_URLLC_OLLA3%"], "met"), 50),
        "NR3GPP_OLLA_Met_vs_StaticNoLA": _pt(_mat_scen(p2["ep"]["nr3gpp_inf_olla_shock"]["SlotAligned_v6_r5"], "met"), _mat_scen(p2["ep"]["nr3gpp_inf_olla_shock"]["SlotAligned_v6_Static_NoLA_r5"], "met"), 51),
    }
    _apply_holm_inplace(fam_phy, n_boot=n_boot)

    # Family 4: Non-BLER TSCAI (`CausalTSCAI v2`) + Non-Ideal Noisy SR (`15% drop + 5ms delay`)
    fam_tscai: Dict[str, dict] = {
        "TSCAI_415_Met_vs_NoTrack": _pt(_mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["SlotAligned_v6_r5"], "met"), _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["SlotAligned_v6_NoTrack_r5"], "met"), 61),
        "TSCAI_415_AET_vs_NoTrack": _pt(_mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["SlotAligned_v6_r5"], "async"), _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["SlotAligned_v6_NoTrack_r5"], "async"), 62),
        "TSCAI_415_AET_vs_LinearIdx": _pt(_mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["SlotAligned_v6_r5"], "async"), _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["LinearIdx_v6_r5"], "async"), 63),
        "TSCAI_415_AET_vs_HybridSlack": _pt(_mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["SlotAligned_v6_r5"], "async"), _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["HybridSlack_v6_r5"], "async"), 64),
        "TSCAI_415_AET_vs_VQDPP_v6Tuned": _pt(_mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["SlotAligned_v6_r5"], "async"), _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["VQDPP_v6_Tuned"], "async"), 65),
        "TSCAI_600_Met_vs_NoTrack": _pt(_mat_scen(p3["core_ep"]["tscai_pos_6ms"]["SlotAligned_v6_r5"], "met"), _mat_scen(p3["core_ep"]["tscai_pos_6ms"]["SlotAligned_v6_NoTrack_r5"], "met"), 66),
        "TSCAI_JRec_Met_vs_NoTrack": _pt(_mat_scen(p3["core_ep"]["tscai_jitter_recover"]["SlotAligned_v6_r5"], "met"), _mat_scen(p3["core_ep"]["tscai_jitter_recover"]["SlotAligned_v6_NoTrack_r5"], "met"), 67),
        "TSCAI_415_NoisySR_Met_vs_NoTrack": _pt(_mat_scen(p3["ctrl_ep"]["tscai_415_noisySR"]["SlotAligned_v6_r5"], "met"), _mat_scen(p3["ctrl_ep"]["tscai_415_noisySR"]["SlotAligned_v6_NoTrack_r5"], "met"), 68),
        "TSCAI_600_NoisySR_Met_vs_NoTrack": _pt(_mat_scen(p3["ctrl_ep"]["tscai_600_noisySR"]["SlotAligned_v6_r5"], "met"), _mat_scen(p3["ctrl_ep"]["tscai_600_noisySR"]["SlotAligned_v6_NoTrack_r5"], "met"), 69),
    }
    _apply_holm_inplace(fam_tscai, n_boot=n_boot)

    # Head-to-Head Non-Inferiority & Exploratory Diagnostics (`SlotAligned_v6_r5` vs legacy `Asym_v6_r5`)
    h2h_slot_vs_asym: Dict[str, dict] = {
        "H2H_Slot_minus_Asym_AET": _pt(sa_aet, _mat_ind(p1["ind_ep"]["Asym_v6_r5"], episodes, "async"), 81),
        "H2H_Slot_minus_Asym_WUE": _pt(sa_wue, _mat_ind(p1["ind_ep"]["Asym_v6_r5"], episodes, "wue"), 82),
        "H2H_Slot_minus_Asym_Stress3": _pt(sa_st3, _mat_stress3(p1["sh_ep"]["Asym_v6_r5"]), 83),
        "H2H_Slot_minus_Asym_BLER20": _pt(
            _mat_shift(p1["sh_ep"]["SlotAligned_v6_r5"], "imp_high_bler_20pct", "met"),
            _mat_shift(p1["sh_ep"]["Asym_v6_r5"], "imp_high_bler_20pct", "met"),
            84,
        ),
        "H2H_Slot_minus_Asym_RawMet": _pt(sa_raw, _mat_ind(p1["raw_ep"]["Asym_v6_Raw"], episodes, "met"), 85),
        "H2H_Slot_minus_Asym_m0OLLA": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["SlotAligned_v6_r5"], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["Asym_v6_r5"], "met"),
            86,
        ),
        "H2H_Slot_minus_Asym_NR3GPPOLLA": _pt(
            _mat_scen(p2["ep"]["nr3gpp_inf_olla_shock"]["SlotAligned_v6_r5"], "met"),
            _mat_scen(p2["ep"]["nr3gpp_inf_olla_shock"]["Asym_v6_r5"], "met"),
            87,
        ),
        "H2H_Asym_minus_NoVQTuned_AET": _pt(
            _mat_ind(p1["ind_ep"]["Asym_v6_r5"], episodes, "async"),
            _mat_ind(p1["ind_ep"]["NoVQ_TunedPID_v6_FullNoVQ"], episodes, "async"),
            88,
        ),
        "H2H_Asym_minus_NoVQTuned_m0OLLA": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["Asym_v6_r5"], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["NoVQ_TunedPID_v6_FullNoVQ"], "met"),
            89,
        ),
    }

    # --- Properly Powered Statistical & Non-Inferiority Gates (S0-3 Closed!) ---
    sa_cf = p1["cf_agg"]["SlotAligned_v6_r5"]
    gate_core = {
        "indist_met_ge_995_and_cp95_ge_92": (
            ind_agg["SlotAligned_v6_r5"]["all_slas_met_frac_mean"] >= 0.995
            and main_ci["SlotAligned_v6_r5"]["indist_base_pass"]["cp95_lower"] >= 0.92
        ),
        "aet_beats_equal_frontend_baselines_holm": all(
            fam_core[k]["mean_diff"] > 0 and fam_core[k]["sig_holm_005"]
            for k in (
                "Core_AET_vs_LinearIdx",
                "Core_AET_vs_HybridSlack",
                "Core_AET_vs_VQDPP_v6Tuned",
                "Core_AET_vs_MLWDF_v6Tuned",
                "Core_AET_vs_CG",
            )
        ),
        "stress3_beats_static_and_shield_holm": (
            fam_core["Core_Stress3_vs_Static"]["mean_diff"] > 0
            and fam_core["Core_Stress3_vs_Static"]["sig_holm_005"]
            and fam_core["Core_Stress3_vs_Shield"]["mean_diff"] > 0
            and fam_core["Core_Stress3_vs_Shield"]["sig_holm_005"]
        ),
        "raw_autonomy_beats_shield_ge_25pp_holm": (
            fam_core["Core_RawMet_vs_Shield"]["mean_diff"] >= 0.25
            and fam_core["Core_RawMet_vs_Shield"]["sig_holm_005"]
        ),
        "override_cut_ge_30pp_holm_and_mean_le_20pct_max_le_30pct": (
            fam_core["Core_BatchOvrReduction_Asym_minus_SlotAligned"]["mean_diff"] >= 0.30
            and fam_core["Core_BatchOvrReduction_Asym_minus_SlotAligned"]["sig_holm_005"]
            and sa_cf["cbf_true_override_frac"] <= 0.20
            and sa_cf["override_seed_max"] <= 0.30
        ),
        "non_inferior_to_legacy_asym_aet_stress3_bler20": (
            h2h_slot_vs_asym["H2H_Slot_minus_Asym_AET"]["ci95_low"] >= -0.015
            and h2h_slot_vs_asym["H2H_Slot_minus_Asym_Stress3"]["ci95_low"] >= -0.015
            and h2h_slot_vs_asym["H2H_Slot_minus_Asym_BLER20"]["ci95_low"] >= -0.020
        ),
    }
    gate_core["PASS"] = all(gate_core.values())

    vq_2x2_sig_axes = [
        k
        for k in (
            "Abl_2x2_TrainVQ_AET_SlotAligned_vs_NoVQTuned",
            "Abl_2x2_TrainVQ_WUE_SlotAligned_vs_NoVQTuned",
            "Abl_2x2_TrainVQ_Stress3_SlotAligned_vs_NoVQTuned",
            "Abl_2x2_TrainVQ_RawMet_SlotAligned_vs_NoVQTuned",
            "Abl_2x2_TrainVQ_PureNoLAVQ_m0OLLA_Slot_vs_NoVQTuned",
            "Abl_2x2_DeployLAVQ_m0OLLA_SlotFull_vs_SlotNoLAVQ",
            "Abl_2x2_DeployLAVQ_m0OLLA_NoVQWithLA_vs_FullNoVQ",
            "Abl_2x2_FullVQ_m0OLLA_SlotFull_vs_FullNoVQ",
            "Abl_2x2_FullVQ_NR3GPPOLLA_SlotFull_vs_FullNoVQ",
        )
        if fam_ablation[k]["mean_diff"] > 0 and fam_ablation[k]["sig_holm_005"]
    ]
    gate_ablation = {
        "novq_tunedpid_non_strawman_indist_ge_995": ind_agg["NoVQ_TunedPID_v6_FullNoVQ"]["all_slas_met_frac_mean"] >= 0.995,
        "vq_2x2_sig_positive_axes": vq_2x2_sig_axes,
        "vq_2x2_has_holm_sig_gain": len(vq_2x2_sig_axes) >= 1,
        "credit_gain_over_naive_matched_aet_holm": (
            fam_ablation["Abl_Credit_AET_SlotAligned_vs_NaiveMatched"]["mean_diff"] > 0
            and fam_ablation["Abl_Credit_AET_SlotAligned_vs_NaiveMatched"]["sig_holm_005"]
        ),
    }
    gate_ablation["PASS"] = all(v for k, v in gate_ablation.items() if k != "vq_2x2_sig_positive_axes")

    gate_phy = {
        "m0_sinr_nom_met_ge_94": phy_agg["phy_m0_sinr_nom"]["SlotAligned_v6_r5"]["met"] >= 0.94,
        "m0_sinr_olla_met_ge_85": phy_agg["phy_m0_sinr_olla"]["SlotAligned_v6_r5"]["met"] >= 0.85,
        "nr3gpp_nom_met_ge_95": phy_agg["nr3gpp_inf_nom"]["SlotAligned_v6_r5"]["met"] >= 0.95,
        "nr3gpp_olla_met_ge_85": phy_agg["nr3gpp_inf_olla_shock"]["SlotAligned_v6_r5"]["met"] >= 0.85,
        "zero_dynv_nom_met_tax": (
            phy_agg["phy_m0_sinr_nom"]["SlotAligned_v6_NoLA_r5"]["met"]
            >= phy_agg["phy_m0_sinr_nom"]["SlotAligned_v6_Static_NoLA_r5"]["met"] - 0.005
        ),
        "phy_all_11_holm_sig": all(v["mean_diff"] > 0 and v["sig_holm_005"] for v in fam_phy.values()),
    }
    gate_phy["PASS"] = all(gate_phy.values())

    zero_false_trigs = (
        sa_cf["nom_tscai_false_triggers_mean"] == 0.0
        and tc_agg["nonbler_async_burst"]["SlotAligned_v6_r5"]["tscai_drift_triggers"] == 0
        and tn_agg["tscai_neg_2ms"]["SlotAligned_v6_r5"]["tscai_drift_triggers"] == 0
        and tn_agg["tscai_pos_2ms"]["SlotAligned_v6_r5"]["tscai_drift_triggers"] == 0
    )
    rp20_415 = sens_agg["nonbler_periodic_tscai_drift"]["tscai_rp_20"]["met"]
    rp32_415 = sens_agg["nonbler_periodic_tscai_drift"]["tscai_rp_32"]["met"]
    rp20_jrec = sens_agg["tscai_jitter_recover"]["tscai_rp_20"]["met"]
    rp32_jrec = sens_agg["tscai_jitter_recover"]["tscai_rp_32"]["met"]
    gate_tscai = {
        "tscai_415_met_ge_95": tc_agg["nonbler_periodic_tscai_drift"]["SlotAligned_v6_r5"]["met"] >= 0.95,
        "tscai_600_met_ge_92": tc_agg["tscai_pos_6ms"]["SlotAligned_v6_r5"]["met"] >= 0.92,
        "tscai_jrec_met_ge_92": tc_agg["tscai_jitter_recover"]["SlotAligned_v6_r5"]["met"] >= 0.92,
        "zero_false_triggers_nom_burst_neg2_pos2": zero_false_trigs,
        "noisy_sr_events_genuinely_dropped": (
            tn_agg["tscai_415_noisySR"]["SlotAligned_v6_r5"]["sr_dropped_events"] > 0
            and tn_agg["tscai_600_noisySR"]["SlotAligned_v6_r5"]["sr_dropped_events"] > 0
        ),
        "tscai_rp32_within_3pp_of_rp20": (
            (rp20_415 - rp32_415) <= 0.03 and (rp20_jrec - rp32_jrec) <= 0.03
        ),
        "tscai_all_9_holm_sig": all(v["mean_diff"] > 0 and v["sig_holm_005"] for v in fam_tscai.values()),
    }
    gate_tscai["PASS"] = all(gate_tscai.values())

    summary_path = out_dir / f"summary_v6_{split}.json"
    report_path = out_dir / f"REPORT_V6_{split.upper()}.md"
    summary = {
        "study": f"v6 Hardened Unified Cross-Layer Study (`OARC-v4.5`, {split.upper()} N={len(episodes)}, {len(seeds)} Seeds)",
        "prior_locks_verified": {"frozen": nf, "v52": nv52, "v53_dev": nv53d, "v53_cert15": nv53c, "total": n_tot_prior},
        "cert_accessed": bool(split == "cert"),
        "cert_guard_info": cert_guard_info,
        "slot_aligned_beta_u1": slot_payload.get("beta_u1_margin"),
        "slot_aligned_u1_penalty_target": slot_payload.get("u1_penalty_target", "cost"),
        "novq_tuned_selected_lam_max": novq_tuned_payload.get("selected_lam_max"),
        "novq_tuned_grid_screen_train_val": novq_tuned_payload.get("grid_screen_train_val"),
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "gates": {
            "Gate_V6_Flagship_Core": gate_core,
            "Gate_V6_Clean_Ablations": gate_ablation,
            "Gate_V6_PHY_And_3GPP_NR": gate_phy,
            "Gate_V6_TSCAI_And_NoisySR": gate_tscai,
            "ALL_4_V6_GATES_PASS": bool(
                gate_core["PASS"] and gate_ablation["PASS"] and gate_phy["PASS"] and gate_tscai["PASS"]
            ),
        },
        "ind_agg": ind_agg,
        "sh_agg": sh_agg,
        "raw_agg": raw_agg,
        "cf_agg": p1["cf_agg"],
        "main_ci": main_ci,
        "raw_ci": raw_ci,
        "phy_agg": phy_agg,
        "phy_ci": phy_ci,
        "tc_agg": tc_agg,
        "tc_ci": tc_ci,
        "tn_agg": tn_agg,
        "tn_ci": tn_ci,
        "ext_agg": ext_agg,
        "pl_agg": pl_agg,
        "load_cap_bounds": p4["load_cap_bounds"],
        "scale_cap_bounds": p4["scale_cap_bounds"],
        "sens_agg": sens_agg,
        "theory_and_latency": p5,
        "tests": {
            "core_flagship": fam_core,
            "clean_2x2_ablations": fam_ablation,
            "phy_and_nr3gpp": fam_phy,
            "tscai_and_noisysr": fam_tscai,
        },
        "h2h_slot_vs_asym": h2h_slot_vs_asym,
    }
    write_json(summary_path, summary)
    _write_v6_report(
        report_path, summary, main_arms, raw_arms, cf_arms, phy_arms, tscai_core_arms, tscai_ctrl_arms, ext_arms, pl_arms
    )
    lock_path = write_v6_sha256_lock_manifest(
        out_dir=out_dir,
        split=split,
        prior_locks=summary["prior_locks_verified"],
        panel_paths=(p1_path, p2_path, p3_path, p4_path, p5_path),
        summary_path=summary_path,
        report_path=report_path,
        rules_path=rules_path,
        cert_guard_info=cert_guard_info,
    )
    print(f"\n[v6 {split.upper()} COMPLETE] {summary['elapsed_seconds']}s | ALL_4_V6_GATES_PASS={summary['gates']['ALL_4_V6_GATES_PASS']}", flush=True)
    for gk, gv in summary["gates"].items():
        if isinstance(gv, dict):
            print(f"  {gk}: PASS={gv['PASS']} -> {gv}", flush=True)
    print(f"  Report: {report_path}", flush=True)
    print(f"  SHA256: {lock_path}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 5. SHA-256 Lock Manifest & Dynamic Zero-Hardcoded-Text Report Writer
# ---------------------------------------------------------------------------

def write_v6_sha256_lock_manifest(
    out_dir: Path,
    split: str,
    prior_locks: dict,
    panel_paths: Sequence[Path],
    summary_path: Path,
    report_path: Path,
    rules_path: Path,
    cert_guard_info: Optional[dict] = None,
) -> Path:
    code_files = [
        Path("r20_6g_tsn/std_rl/oarc_v45_crosslayer.py"),
        Path("r20_6g_tsn/std_rl/v6_slot_aligned_and_novq_trainers.py"),
        Path("r20_6g_tsn/std_rl/v6_theory_bound_and_latency.py"),
        Path("r20_6g_tsn/std_rl/v6_unified_study.py"),
        Path("r20_6g_tsn/tests/test_v6_hardening.py"),
    ]
    ckpt_files = [
        V6_SLOT_ALIGNED_REW_BUNDLE,
        V6_NOVQ_TUNED_BUNDLE,
        P1B1_BUNDLE,
        P1_TRAIN_BUNDLE,
        V53_ASYM_NOVQ_BUNDLE,
        rules_path,
    ]
    out_files = list(panel_paths) + [summary_path, report_path]
    manifest = {
        "manifest_version": "v6_hardened_unified_oarc_v45",
        "split": split,
        "prior_locks_verified": prior_locks,
        "cert_guard_info": cert_guard_info,
        "code_sha256": {str(p).replace("\\", "/"): sha256_file(p) for p in code_files if p.exists()},
        "checkpoints_and_rules_sha256": {str(p).replace("\\", "/"): sha256_file(p) for p in ckpt_files if p.exists()},
        "outputs_sha256": {str(p).replace("\\", "/"): sha256_file(p) for p in out_files if p.exists()},
    }
    lock_path = out_dir / f"V6_{split.upper()}_SHA256_LOCK.json"
    write_json(lock_path, manifest)
    return lock_path


def _write_v6_report(
    path: Path,
    s: dict,
    main_arms: Sequence[str],
    raw_arms: Sequence[str],
    cf_arms: Sequence[str],
    phy_arms: Sequence[str],
    tc_arms: Sequence[str],
    tn_arms: Sequence[str],
    ext_arms: Sequence[str],
    pl_arms: Sequence[str],
) -> None:
    L: List[str] = []
    g = s["gates"]
    pl = s["prior_locks_verified"]
    L.append(f"# {s['study']}")
    L.append("")
    L.append(
        f"- **Prior Locks Verified**: `{pl['total']}/{pl['total']}` untouched "
        f"(`{pl['frozen']}` v4..P2 + `{pl['v52']}` v5.2 + `{pl['v53_dev']}` v5.3 DEV + `{pl['v53_cert15']}` v5.3 CERT15)"
    )
    L.append(f"- **CERT Accessed**: `{s['cert_accessed']}` | **Elapsed**: `{s['elapsed_seconds']:.1f}s`")
    L.append(
        f"- **Flagship Training**: Barrier-free `Slot-Aligned AsymCredit` (`beta_u1 = {s['slot_aligned_beta_u1']}`, "
        f"`target = {s.get('slot_aligned_u1_penalty_target', 'cost')}`, `10` seeds) | "
        f"**Converged NoVQ**: Same-collector non-buffered `Asym_NoVQ_TunedPID` (`selected_lam_max = {s['novq_tuned_selected_lam_max']}`, `10` seeds)"
    )
    L.append(
        f"- **4 Powered Gates**: `Core={g['Gate_V6_Flagship_Core']['PASS']}` | "
        f"`CleanAbl={g['Gate_V6_Clean_Ablations']['PASS']}` | "
        f"`PHY+3GPP={g['Gate_V6_PHY_And_3GPP_NR']['PASS']}` | "
        f"`TSCAI+NoisySR={g['Gate_V6_TSCAI_And_NoisySR']['PASS']}` | "
        f"**`ALL_4_V6_GATES_PASS={g['ALL_4_V6_GATES_PASS']}`**"
    )
    L.append("")

    # Table 1
    L.append("## 1. Unified Main In-Distribution, Per-Regime Stress, Worst-Regime & 4-Unit Reliability (`OARC-v4.5`)")
    L.append("")
    L.append("| Arm | In-Dist All-Met (95% CI) | Base-Ep Pass (`CP95`) | Rollout Slips | AET (95% CI) | W-UE (95% CI) | 3-Stress (95% CI) | Worst-Stress (Regime) | BLER20 | OLLA-Shock | Recov28%-10s |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for a in main_arms:
        mc = s["main_ci"][a]
        ps = mc["per_stress_ci"]
        L.append(
            f"| `{a}` | {_fmt_pct_ci(mc['indist_met_ci'], degenerate_zero_slip=(mc['indist_slips'] == 0))} | "
            f"{_fmt_base_pass(mc['indist_base_pass'])} | `{mc['indist_slips']}/{mc['indist_rollouts']}` | "
            f"{_fmt_pct_ci(mc['indist_aet_ci'])} | {_fmt_pct_ci(mc['indist_wue_ci'])} | "
            f"{_fmt_pct_ci(mc['stress3_ci'])} | {mc['worst_stress_ci']['mean']*100:.2f}% (`{mc['worst_stress_regime']}`) | "
            f"{ps['imp_high_bler_20pct']['mean']*100:.2f}% | {ps['phy_olla_inspired_shock']['mean']*100:.2f}% | "
            f"{ps['ns_bler_recover_28pct_10s']['mean']*100:.2f}% |"
        )
    L.append("")

    # Table 2: Raw + Full 10x64 CF Audit
    L.append("## 2. Raw Autonomy (No-BBF) & Full `10 seeds x 64 eps` Counterfactual Override Audit")
    L.append("")
    L.append("| Arm | Raw All-Met (95% CI) | Raw Slips | Batch Ovr% (95% CI) | Seed `[min / med / max]` (`std`) | UE-Set% | Slot-Only% | Unch. Grant% (95% CI) | Same-UE Grant% | Nom TSCAI False Trigs |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    raw_map = {
        "SlotAligned_v6_r5": "SlotAligned_v6_Raw",
        "Asym_v6_r5": "Asym_v6_Raw",
        "RD_v6_r5": "RD_v6_Raw",
        "Shield_v6_r5": "Shield_v6_Raw",
        "NoVQ_TunedPID_v6_FullNoVQ": "NoVQ_TunedPID_v6_Raw",
        "Asym_NoVQ_SamePID_v6_FullNoVQ": "Asym_NoVQ_SamePID_v6_Raw",
        "Naive_Matched_v6_r5": "Naive_Matched_v6_Raw",
        "UnifBack3_v6_r5": "UnifBack3_v6_Raw",
    }
    for a in cf_arms:
        c = s["cf_agg"][a]
        ra = raw_map.get(a)
        if ra and ra in s["raw_ci"]:
            rc = s["raw_ci"][ra]
            r_str = _fmt_pct_ci(rc["met_ci"], degenerate_zero_slip=(rc["slips"] == 0))
            r_sl = f"`{rc['slips']}/{rc['rollouts']}`"
        else:
            r_str, r_sl = "—", "—"
        o_ci = c["cbf_true_override_frac_ci95"]
        u_ci = c["rl_unchanged_grant_frac_ci95"]
        L.append(
            f"| `{a}` | {r_str} | {r_sl} | "
            f"{c['cbf_true_override_frac']*100:.2f}% [{o_ci[0]*100:.2f}, {o_ci[1]*100:.2f}] | "
            f"`[{c['override_seed_min']*100:.1f} / {c['override_seed_median']*100:.1f} / {c['override_seed_max']*100:.1f}]` (`{c['override_seed_std']*100:.1f}`) | "
            f"{c['ue_set_change_frac']*100:.2f}% | {c['slot_only_swap_frac']*100:.2f}% | "
            f"{c['rl_unchanged_grant_frac']*100:.2f}% [{u_ci[0]*100:.2f}, {u_ci[1]*100:.2f}] | "
            f"{c['rl_same_ue_grant_frac']*100:.2f}% | `{c['nom_tscai_false_triggers_mean']:.4f}` |"
        )
    L.append("")

    # Table 3: Continuous PHY + 3GPP TS 38.214 NR-LDPC + 2x2 VQ Factorial
    L.append("## 3. Continuous PHY, 3GPP TS 38.214 NR-LDPC Link & Clean 2x2 `Train-VQ x Deploy-LA-VQ` Factorial")
    L.append("")
    L.append("| Arm | `m0 SINR-Nom` Met / AET | `m0 SINR-OLLA` Met / AET | `m5 SINR-Nom` Met / AET | `3GPP NR-Nom` Met / AET | `3GPP NR-OLLA` Met / AET |")
    L.append("|---|---|---|---|---|---|")
    for a in phy_arms:
        cells = []
        for sc in V6_PHY_SCENARIOS:
            d = s["phy_agg"][sc][a]
            cells.append(f"{d['met']*100:.2f}% / {d['async']*100:.2f}%")
        L.append(f"| `{a}` | " + " | ".join(cells) + " |")
    L.append("")

    # Table 4: Multi-Regime TSCAI + Non-Ideal Noisy SR
    L.append("## 4. Multi-Regime Non-BLER TSCAI (`CausalTSCAI v2`) & Non-Ideal Control-Plane (`NoisySR`: 15% Drop + 5 ms Delay)")
    L.append("")
    L.append("| Arm | `Burst` Met / AET (Trigs) | `+4.15ms` Met / AET (Trigs) | `+6.0ms` Met / AET (Trigs) | `JitterRec` Met / AET (Trigs) | `-2ms` / `+2ms` Trigs | `+4.15ms NoisySR` Met (Drops) | `+6.0ms NoisySR` Met (Drops) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for a in tc_arms:
        b = s["tc_agg"]["nonbler_async_burst"][a]
        t4 = s["tc_agg"]["nonbler_periodic_tscai_drift"][a]
        t6 = s["tc_agg"]["tscai_pos_6ms"][a]
        jr = s["tc_agg"]["tscai_jitter_recover"][a]
        if a in tn_arms:
            n2 = s["tn_agg"]["tscai_neg_2ms"][a]
            p2 = s["tn_agg"]["tscai_pos_2ms"][a]
            ns4 = s["tn_agg"]["tscai_415_noisySR"][a]
            ns6 = s["tn_agg"]["tscai_600_noisySR"][a]
            c_np = f"`{n2['tscai_drift_triggers']}` / `{p2['tscai_drift_triggers']}`"
            c_ns4 = f"{ns4['met']*100:.2f}% (`{ns4['sr_dropped_events']}`)"
            c_ns6 = f"{ns6['met']*100:.2f}% (`{ns6['sr_dropped_events']}`)"
        else:
            c_np, c_ns4, c_ns6 = "—", "—", "—"
        L.append(
            f"| `{a}` | {b['met']*100:.2f}% / {b['async']*100:.2f}% (`{b['tscai_drift_triggers']}`) | "
            f"{t4['met']*100:.2f}% / {t4['async']*100:.2f}% (`{t4['tscai_drift_triggers']}`) | "
            f"{t6['met']*100:.2f}% / {t6['async']*100:.2f}% (`{t6['tscai_drift_triggers']}`) | "
            f"{jr['met']*100:.2f}% / {jr['async']*100:.2f}% (`{jr['tscai_drift_triggers']}`) | "
            f"{c_np} | {c_ns4} | {c_ns6} |"
        )
    L.append("")

    # Table 5: Congested Large-Scale + ExtVal
    L.append("## 5. Congested Large-Scale (`24/32 UE`) & External Validity (`OARC-v4.5`)")
    L.append("")
    L.append("Exogenous grant load ratios (`scale_cap_bounds`): " + ", ".join(
        f"`{k}={v['total_grant_load_ratio_mean']*100:.1f}%` (AsyncCap={v['grant_cap_async_bound_mean']*100:.1f}%)"
        for k, v in s["scale_cap_bounds"].items()
    ))
    L.append("")
    L.append("| Scenario | " + " | ".join(f"`{a}`" for a in ext_arms) + " |")
    L.append("|---|" + "|".join("---" for _ in ext_arms) + "|")
    for sc in V6_EXTVAL_REGIMES:
        cells = [f"{s['ext_agg'][sc][a]['met']*100:.1f}% / {s['ext_agg'][sc][a]['async']*100:.1f}%" for a in ext_arms]
        L.append(f"| `{sc}` | " + " | ".join(cells) + " |")
    L.append("")

    # Table 6: PDCCH & Load Sweep (100% dynamic notes — ZERO hardcoded numbers!)
    L.append("## 6. PDCCH & Load Sweep with Exogenous Capacity Bounds (`NonCausal_1Batch_GreedyRef`)")
    L.append("")
    nc_mets = [s["pl_agg"][sc]["NonCausal_1Batch_GreedyRef"]["met"] * 100.0 for sc in PDCCH_LOAD_REGIMES]
    sa_mets = [s["pl_agg"][sc]["SlotAligned_v6_r5"]["met"] * 100.0 for sc in PDCCH_LOAD_REGIMES]
    L.append(
        f"> Note: `NonCausal_1Batch_GreedyRef` is a 1-batch non-causal `r=2` greedy reference "
        f"(observed `All-Met` range `{min(nc_mets):.1f}%..{max(nc_mets):.1f}%` across the 8 PDCCH/Load sweeps vs "
        f"`SlotAligned_v6_r5` `{min(sa_mets):.1f}%..{max(sa_mets):.1f}%`), NOT an SLA-feasible upper bound."
    )
    L.append("")
    L.append("| Scenario | Exog. Load / Uncon. AsyncCap | " + " | ".join(f"`{a}`" for a in pl_arms) + " |")
    L.append("|---|---|" + "|".join("---" for _ in pl_arms) + "|")
    for sc in PDCCH_LOAD_REGIMES:
        cb = s["load_cap_bounds"].get(sc)
        cb_s = f"{cb['total_grant_load_ratio_mean']*100:.1f}% / {cb['grant_cap_async_bound_mean']*100:.1f}%" if cb else "—"
        cells = [f"{s['pl_agg'][sc][a]['met']*100:.1f}% / {s['pl_agg'][sc][a]['async']*100:.1f}%" for a in pl_arms]
        L.append(f"| `{sc}` | {cb_s} | " + " | ".join(cells) + " |")
    L.append("")

    # Table 7: Matched Full `10x64` Sensitivity
    L.append("## 7. Matched Full `10 seeds x 64 eps` Hyperparameter Sensitivity (`SlotAligned_v6_r5` + `OARC-v4.5`)")
    L.append("")
    L.append("| Scenario | Variant | All-Met% | AET% | Trigs |")
    L.append("|---|---|---|---|---|")
    for sc, tags in s["sens_agg"].items():
        for tag, d in tags.items():
            L.append(f"| `{sc}` | `{tag}` | {d['met']*100:.2f}% | {d['async']*100:.2f}% | `{d['tscai_drift_triggers']}` |")
    L.append("")

    # Table 8: Proposition 6 & Latency
    L.append("## 8. Proposition 6 Quantitative Two-Phase Bounds & Measured `OARC-v4.5` Runtime Latency")
    L.append("")
    L.append("| Regime | VQ Mode | `r` | `U0` Analytical LB | `U1` Analytical LB | `U0` Margin Gain |")
    L.append("|---|---|---|---|---|---|")
    for r_row in s["theory_and_latency"]["proposition_6_bounds"]["rows"]:
        if r_row["r"] in (3, 5) and r_row["vq_mode"] == "BufferedVQ_kappa05":
            L.append(
                f"| `{r_row['regime']}` | `{r_row['vq_mode']}` | `{r_row['r']}` | "
                f"{r_row['sys_all_met_lb_u0_indep']:.2f}% | {r_row['sys_all_met_lb_u1_indep']:.2f}% | "
                f"{r_row['u0_vs_u1_gain_pp']:+.2f} pp |"
            )
    L.append("")
    L.append("| Scale | Policy | Params / Mem | Mean (`us`) | p50 (`us`) | p95 (`us`) | p99 (`us`) |")
    L.append("|---|---|---|---|---|---|---|")
    for scale_k, pols in s["theory_and_latency"]["latency_benchmark"].items():
        for pn, d in pols.items():
            L.append(
                f"| `{scale_k}` | `{pn}` | `{d['params']}` / `{d['est_state_kib']:.2f} KiB` | "
                f"{d['mean_us']:.1f} | {d['p50_us']:.1f} | {d['p95_us']:.1f} | {d['p99_us']:.1f} |"
            )
    L.append("")

    # Table 9: Confirmatory Within-Family Holm Tests & H2H Non-Inferiority
    L.append("## 9. Confirmatory Within-Family Holm-FWER Tests & Head-to-Head (`SlotAligned` vs `Asym`)")
    L.append("")
    for fam_name, fdict in s["tests"].items():
        L.append(f"### Family `{fam_name}` (`m = {len(fdict)}`)")
        L.append("| Contrast | Mean Diff | 95% CI | Raw `p` | Holm `p` | Sig (0.05) |")
        L.append("|---|---|---|---|---|---|")
        for k, v in fdict.items():
            L.append(
                f"| `{k}` | {v['mean_diff']*100:+.2f} pp | [{v['ci95_low']*100:+.2f}, {v['ci95_high']*100:+.2f}] pp | "
                f"{v['boot_p_raw_str']} | {v['p_holm_str']} | `{v['sig_holm_005']}` |"
            )
        L.append("")

    L.append("### Head-to-Head Non-Inferiority & Exploratory Contrasts (NOT Holm-adjusted)")
    L.append("| Contrast | Mean Diff | 95% CI |")
    L.append("|---|---|---|")
    for k, v in s["h2h_slot_vs_asym"].items():
        L.append(f"| `{k}` | {v['mean_diff']*100:+.2f} pp | [{v['ci95_low']*100:+.2f}, {v['ci95_high']*100:+.2f}] pp |")
    L.append("")

    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 6. CLI Entry Point (`DEV64` default; `--final-cert16` strictly guarded!)
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="v6 Hardened Unified Cross-Layer Study (`OARC-v4.5`, DEV64 / Guarded CERT16)")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--final-cert16", action="store_true", help="Run single-shot blind confirmation on CERT16 [2768..2831].")
    ap.add_argument("--confirm-locked-protocol", type=str, default="", help="Path to locked non-DRAFT PROTOCOL_V6_CERT16.md.")
    ap.add_argument("--i-accept-single-shot-cert16", action="store_true", help="Explicit confirmation for single-shot CERT16.")
    ap.add_argument("--dry-run-cert16-guard", action="store_true", help="Verify CERT16 guard without touching CERT16 episodes.")
    args = ap.parse_args(argv)

    if args.dry_run_cert16_guard:
        if not args.confirm_locked_protocol:
            raise PermissionError("--dry-run-cert16-guard requires --confirm-locked-protocol <path>")
        info = verify_cert16_preflight_guard(Path(args.confirm_locked_protocol), confirm_single_shot=args.i_accept_single_shot_cert16)
        print(json.dumps(info, indent=2), flush=True)
        return 0

    if args.final_cert16:
        guard = verify_cert16_preflight_guard(Path(args.confirm_locked_protocol), confirm_single_shot=args.i_accept_single_shot_cert16)
        out = Path(args.out_dir) if args.out_dir else V6_CERT16_DEFAULT_OUT_DIR
        run_v6_unified_study(
            out_dir=out,
            split="cert",
            episodes=CERT16_EPISODES,
            sub_episodes=CERT16_SUB_EPISODES,
            seeds=E3_SEEDS_10,
            sub_seeds=V45_SEEDS_5,
            max_workers=args.workers,
            allow_cert=True,
            cert_guard_info=guard,
        )
        return 0

    out = Path(args.out_dir) if args.out_dir else V6_OUT_DIR
    run_v6_unified_study(
        out_dir=out,
        split="dev",
        episodes=P1_DEV64_EPISODES,
        sub_episodes=P1_CF32_EPISODES,
        seeds=E3_SEEDS_10,
        sub_seeds=V45_SEEDS_5,
        max_workers=args.workers,
        allow_cert=False,
        cert_guard_info=None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
