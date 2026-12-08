r"""v9.1 Pre-Registered One-Shot Blind Confirmation Study (`CERT19 = cert[3000..3103]`, `N = 104`, `10` seeds).

Strictly additive & Route-A zero-modification compliant:
  1. ZERO modifications to ANY frozen file across `v4..v8` (`326/326` locks), `v9` (`12/12` locks),
     or `v9.1 dev[1604..1707]` (`13/13` locks) — total `351/351` prior SHA-256 locks verified untouched.
  2. ZERO weight/hyperparameter/code changes to `PredVQ-RL v9.1`: 100% reuses frozen `v9_1_stage1` & `v9_1_stage2`
     10-seed checkpoints, ISO C99 kernel (`predvq_native_kernel_v9.c`), and C++17 stack (`indep_nr_tsn_stack_sim_v9_1.cpp`).
  3. Allocates orthogonal i.i.d. extension blind slice `CERT19 = cert[3000..3103]` (`N = 104`) via explicit
     `SeedSplitConfig(cert_episodes=(2000, 3104))` without touching locked `config.py`.
  4. Enforces pre-execution SHA-256 protocol freeze (`PROTOCOL_CERT19_LOCKED.md`), `--dry-run-smoke` on `train[0..3]`,
     and ONE-SHOT empty-receipt execution guard (`EXECUTION_RECEIPT_CERT19.json`).
  5. Pre-registers the `m = 6` Global Holm-Bonferroni primary family (`H1..H6`, isomorphic to `CERT18`),
     secondary confirmatory tests (`Adapt vs s0`, `vs v8`, `vs LinearIdxV91`, `vs StaticContract_Alpha98`),
     dual 11-regime boundary ledgers (`b_sla >= 95%` AND strict Pareto `b_sla >= ref_sla - 0.10 pp`),
     and the 5 Route-A secondary component ablation arms (`Abl1_NoUnmaskVt`, `Abl2_FixedVmax`,
     `Abl3_CusumMax10`, `Abl4_NoLAObs`, `Abl5_NoBudget`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import (
    MS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.external_validity_c6_v4 import (
    MultiCellICIChannel,
    make_shifted_mix_cfg,
    run_episode_c6_custom_tsn,
)
from r20_6g_tsn.hetero_vq.fair_baselines_and_offpol_c7_v4 import UnalignedTwoHopTandemTSNPort
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import make_scaled_cell_config
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import _apply_holm_inplace
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, _run_c8_regime_eps
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10, IN_DIST_REGIMES
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import make_congested_scaled_cell_config
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import (
    _mat_ind,
    _mat_shift,
    _mat_stress3,
    _rollout_slip_counts_ind,
    clustered_mean_ci95,
)
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel
from r20_6g_tsn.std_rl.v7_3_1_patch_core import LGQPQMix2TierFullOARCShellPolicy
from r20_6g_tsn.std_rl.v7_3_surgical_core import Becker2025HybridCGDynPolicy, LGQPQMix2TierPolicy
from r20_6g_tsn.std_rl.v7_3_trainers import V73_BECKER_10SEED_BUNDLE
from r20_6g_tsn.std_rl.v7_4_core_and_baselines import FixedPLCPriorityPureVQDPPPolicy
from r20_6g_tsn.std_rl.v7_4_trainers_and_study import NOVQ_LAM_SWEEP_4, V74_QMIX_5S_BUNDLE
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import paired_dual_stats_v75
from r20_6g_tsn.std_rl.v7_6_reviewer_fortification import clopper_pearson_zero_failure_lb
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalExact1BatchBnBv2Policy
from r20_6g_tsn.std_rl.v7_trainers import V7_OARCV5_RULES
from r20_6g_tsn.std_rl.v8_baselines_and_c99 import (
    PredVQv8NativeC99Policy,
    export_python_sync_episodes_for_cpp_v8,
)
from r20_6g_tsn.std_rl.v8_cert18_core_and_study import (
    CPP_V8_REGIMES_7,
    PARETO_RISK_S_5,
    TIMING_CFGS_4,
    V8_STAGE1_BUNDLE,
    V8_STAGE2_BUNDLE,
    _run_episode_indep_eesm_v8,
)
from r20_6g_tsn.std_rl.v8_predvq_core import (
    build_nonaligned_phase_messages,
    make_timing_regime_cell_config,
    run_episode_with_tscai_bats,
)
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import (
    HardPLCPredVQHybridV91Policy,
    LinearIdxV91Policy,
    PredVQv91NativeC99Policy,
    compile_v91_cpp_stack,
    run_standalone_cpp17_stack_v91,
    v91_hyper_vector,
    verify_cross_language_grant_parity_v91,
)
from r20_6g_tsn.std_rl.v9_1_dev104_study import (
    STAGE1_V91_ARMS_5,
    V91_FROZEN_ARCH,
    V91_LOCK_PATH,
    V91_STAGE1_BUNDLE,
    V91_STAGE2_BUNDLE,
)
from r20_6g_tsn.std_rl.v9_1_predvq_core import V91ArchConfig
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import compile_v9_c99_kernel
from r20_6g_tsn.std_rl.v9_dev104_study import (
    GEN_SCENARIOS_11,
    V9_LOCK_PATH,
    verify_all_326_prior_locks_untouched,
)

# Orthogonal extension blind confirmation slice `CERT19 = cert[3000..3103]` (`N = 104`, i.i.d. SHA-256 / SplitMix64)
CERT19_EPISODES: Tuple[int, ...] = tuple(range(3000, 3104))
CERT19_SEED_CFG: SeedSplitConfig = SeedSplitConfig(cert_episodes=(2000, 3104))

CERT19_OUT_DIR = Path("r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208")
CERT19_PROTOCOL_PATH = CERT19_OUT_DIR / "PROTOCOL_CERT19_LOCKED.md"
CERT19_DETAILS_PATH = CERT19_OUT_DIR / "v9_1_cert19_full_details.json"
CERT19_SUMMARY_PATH = CERT19_OUT_DIR / "summary_v9_1_cert19.json"
CERT19_RECEIPT_PATH = CERT19_OUT_DIR / "EXECUTION_RECEIPT_CERT19.json"
CERT19_LOCK_PATH = CERT19_OUT_DIR / "V9_1_CERT19_SHA256_LOCK.json"

# Portable repo-relative kernel paths (identical SHA-256 lock keys across Linux gpu3 & Windows)
REL_C99_V9_HDR = Path("r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v9.h")
REL_C99_V9_SRC = Path("r20_6g_tsn/std_rl/c_kernel/predvq_native_kernel_v9.c")
REL_CPP_V91_SRC = Path("r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v9_1.cpp")

# Route-A pre-registered secondary component ablation arms (zero weight edits)
ROUTE_A_ABLATION_ARMS: Tuple[str, ...] = (
    "Abl1_NoUnmaskVt",
    "Abl2_FixedVmax",
    "Abl3_CusumMax10",
    "Abl4_NoLAObs",
    "Abl5_NoBudget",
)
ROUTE_A_ABLATION_GEN_REGIMES: Tuple[str, ...] = (
    "eesm_nom",
    "eesm_olla",
    "eesm_bler20",
    "multicell_ici_surge",
)


def _ablation_arch_and_dynv(arm: str) -> Tuple[V91ArchConfig, bool]:
    a0 = V91_FROZEN_ARCH
    if arm == "Abl1_NoUnmaskVt":
        return replace(a0, vt_la_gain=0.0), True
    if arm == "Abl2_FixedVmax":
        return replace(a0, vt_la_gain=0.0), False
    if arm == "Abl3_CusumMax10":
        return replace(a0, cusum_max=10.0), True
    if arm == "Abl4_NoLAObs":
        return replace(a0, avg_la_gain=0.0, vt_la_gain=0.0), True
    if arm == "Abl5_NoBudget":
        return replace(a0, budget_lin_gain=0.0), True
    raise ValueError(f"Unknown ablation arm={arm!r}")


def verify_all_351_prior_locks_untouched() -> Dict[str, int]:
    """Verify all `326` `v4..v8` locks + `12` `v9 dev104` locks + `13` `v9.1 dev104` locks (`351/351`)."""
    base = verify_all_326_prior_locks_untouched()
    out = dict(base)
    for tag, lp, exp_n in (("v9_dev104", V9_LOCK_PATH, 12), ("v9_1_dev104", V91_LOCK_PATH, 13)):
        doc = json.loads(lp.read_text(encoding="utf-8"))
        files = doc["files"]
        if len(files) != exp_n:
            raise RuntimeError(f"Expected {exp_n} lock entries in {lp}, found {len(files)}")
        for k, exp_h in files.items():
            rel = k.split("Uplink_5G_TSN/")[-1]
            cur_h = sha256_file(Path(rel))
            if cur_h != exp_h:
                raise RuntimeError(f"Prior lock mismatch in {tag} on {rel}: expected {exp_h}, got {cur_h}")
        out[tag] = len(files)
    out["total_all_prior"] = base["total"] + out["v9_dev104"] + out["v9_1_dev104"]
    if out["total_all_prior"] != 351:
        raise RuntimeError(f"Expected 351 total prior locks, got {out}")
    return out


def _required_cert19_pre_lock_inputs() -> Tuple[Path, ...]:
    return (
        Path("r20_6g_tsn/std_rl/v9_1_predvq_core.py"),
        Path("r20_6g_tsn/std_rl/v9_1_baselines_and_c99.py"),
        Path("r20_6g_tsn/std_rl/v9_1_cert19_study.py"),
        REL_C99_V9_HDR,
        REL_C99_V9_SRC,
        REL_CPP_V91_SRC,
        V91_STAGE1_BUNDLE,
        V91_STAGE2_BUNDLE,
        V8_STAGE1_BUNDLE,
        V8_STAGE2_BUNDLE,
        V74_QMIX_5S_BUNDLE,
        V7_OARCV5_RULES,
        V73_BECKER_10SEED_BUNDLE,
    )


def freeze_cert19_protocol() -> dict:
    locks = verify_all_351_prior_locks_untouched()
    for out_p in (CERT19_DETAILS_PATH, CERT19_SUMMARY_PATH, CERT19_RECEIPT_PATH, CERT19_LOCK_PATH):
        if out_p.exists():
            raise RuntimeError(f"Pre-registration violated: {out_p} already exists before CERT19 protocol freeze!")
    hashes = {p.as_posix(): sha256_file(p) for p in _required_cert19_pre_lock_inputs()}
    lines = [
        "# Pre-Registered One-Shot Blind Confirmation Protocol (`v9.1` — `CERT19 = cert[3000..3103]`, `N = 104`)",
        "",
        f"- **UTC Timestamp Locked**: `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "- **Target Blind Slice**: `CERT19 = cert[3000..3103]` (`split='cert'`, `N = 104` virgin orthogonal extension episodes; `SeedSplitConfig(cert_episodes=(2000, 3104))`; ZERO overlap with `train[0..999]`, `dev[1000..1999]`, or retired `cert[2000..2999]`).",
        "- **Provenance & User Authorization Disclosure (Route A)**:",
        "  - Prior generations (`v4..v8`) exhausted `cert[2000..2999]` (`CERT1..CERT18`, locked untouched under `326/326` SHA-256 hashes).",
        "  - On virgin development slice `dev[1604..1707]` (`N = 104`, 10 seeds), frozen `v9.1` passed `4/5` pre-registered dev gates (`G1..G4`) and `4/5` mechanical hard gates (`M2..M5`), beating frozen `v8` across `3-Stress (+2.44 pp, p=0.0025)`, `99%/95% Tighten (+8.85 pp, p<1e-4)`, `eesm_nom (+9.09 pp)`, `eesm_olla (+6.97 pp)`, C++17 `7/7` regimes (`+5.0..+18.1 pp`), equal-pool `NoVQ_lam6 (+12.50 pp, p<1e-4)`, and equal-pool `LinearIdxV91 (+3.71 pp Async, +8.62 pp 3-Stress)`, with `0/55` strict Pareto losses (`G5` flagged only `scale_24ue` vs `99.62%`-SLA `LinearIdxV91` at `-0.44 pp, p=0.237` while `v9.1` maintained `100.00%` SLA).",
        "  - Zero-retrain `DEV64` 10-seed structural diagnostic further verified `< 0.65 pp` reliance on deployment-only `V_t` / `unmask_vt` (`3-Stress -0.10 pp`, Python `eesm_bler20 -0.63 pp`, C++17 `eesm_bler20 +0.62 pp`).",
        "  - Based on this evidence, the project owner explicitly authorized **Route A**: launching ONE-SHOT `CERT19 = cert[3000..3103]` on the exact already-frozen `v9.1` weights (`0` algorithm/weight edits) despite the `G5` literal flag, while explicitly noting `CERT19` does not preclude future follow-up revisions if needed.",
        "- **One-Shot Execution Guarantee**: `CERT19` is guarded by empty-receipt lock (`EXECUTION_RECEIPT_CERT19.json`); ZERO re-runs or post-CERT19 parameter tuning allowed on `cert[3000..3103]`.",
        f"- **Prior Locks Verified Untouched**: `{json.dumps(locks)}`",
        f"- **Frozen Architecture (`V91_FROZEN_ARCH`)**: `{json.dumps(asdict(V91_FROZEN_ARCH))}`",
        "",
        "## Pre-Registered Primary Confirmatory Family (`Global Holm-Bonferroni m = 6, FWER <= 0.05`, 10,000 Clustered Bootstrap Draws)",
        "",
        "1. `H1_VQ_Stress_Gain_vs_NoVQ6`: `PredVQ_v9_1_Adapt` > equal-pool `NoVQ_v9_1_lam6.0` on `3-Stress SLA`;",
        "2. `H2_Contract_vs_StaticClass_Cfg4`: `PredVQ_v9_1` > `StaticClass_CPT_Only` on `cfg4_continuous_nonaligned` Nominal Async;",
        "3. `H3_PureRule_Gain_vs_FixedPLCPure`: `PredVQ_v9_1_Adapt` > `FixedPLCPrio_PureVQDPP` on Nominal Async;",
        "4. `H4_MARL_Gain_vs_QMIX5s`: `PredVQ_v9_1_Adapt` > `QMIX_2Tier_5s_FullShell` on Nominal Async;",
        "5. `H5_ExactBnB_Gain`: `PredVQ_v9_1_Adapt` > `CausalExact1Batch_BnB_v2` on Nominal Async;",
        "6. `H6_Autonomous_vs_HardPLCHybrid_PLCHeavy`: `PredVQ_v9_1_Adapt` > `HardPLC_PredVQ_v9_1` on `mix_plc_heavy` Async.",
        "",
        "## Pre-Registered Secondary Confirmatory Checks & Component Ablations (Route A)",
        "",
        "- `S1`: `PredVQ_v9_1_Adapt` vs `PredVQ_v9_1_s0.00` on `3-Stress SLA` (adaptive causal risk modulation gain);",
        "- `S2`: `PredVQ_v9_1_Adapt` vs frozen `PredVQ_v8_Adapt` on `3-Stress SLA`, `99%/95% Tighten SLA`, `eesm_nom`, `eesm_olla`, `eesm_bler20`, and C++17 `7` regimes;",
        "- `S3`: `PredVQ_v9_1_Adapt` vs equal-pool `LinearIdxV91_46p` on Nominal Async & `3-Stress SLA`;",
        "- `S4`: `PredVQ_v9_1` vs class-name-free `StaticContract_Alpha98` across `cfg1..cfg4`;",
        "- `S5` (Route-A Pre-Registered Secondary Component Ablations, 10 seeds each): `Abl1_NoUnmaskVt`, `Abl2_FixedVmax` (`V_t=4.0` train-deploy identical), `Abl3_CusumMax10`, `Abl4_NoLAObs`, `Abl5_NoBudget`;",
        "- Dual 11-regime boundary ledger reporting BOTH original `v8` threshold (`b_sla >= 95%`) AND strict Pareto (`b_sla >= ref_sla - 0.10 pp`).",
        "",
        "## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)",
        "",
    ] + [f"- `{k}`: `{v}`" for k, v in hashes.items()]
    CERT19_OUT_DIR.mkdir(parents=True, exist_ok=True)
    CERT19_PROTOCOL_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"protocol_path": CERT19_PROTOCOL_PATH.as_posix(), "protocol_sha256": sha256_file(CERT19_PROTOCOL_PATH), "inputs": hashes}


def verify_cert19_pre_exec_hashes() -> str:
    txt = CERT19_PROTOCOL_PATH.read_text(encoding="utf-8")
    for p in _required_cert19_pre_lock_inputs():
        cur = sha256_file(p)
        if f"- `{p.as_posix()}`: `{cur}`" not in txt:
            raise RuntimeError(f"Post-lock modification detected for {p.as_posix()} against {CERT19_PROTOCOL_PATH}!")
    return sha256_file(CERT19_PROTOCOL_PATH)


def _load_all_cert19_bundles() -> dict:
    return {
        "v91_s1": json.loads(V91_STAGE1_BUNDLE.read_text(encoding="utf-8")),
        "v91_s2": json.loads(V91_STAGE2_BUNDLE.read_text(encoding="utf-8")),
        "v8_s1": json.loads(V8_STAGE1_BUNDLE.read_text(encoding="utf-8")),
        "v8_s2": json.loads(V8_STAGE2_BUNDLE.read_text(encoding="utf-8")),
        "qmix": json.loads(V74_QMIX_5S_BUNDLE.read_text(encoding="utf-8")),
        "v7_rules": json.loads(V7_OARCV5_RULES.read_text(encoding="utf-8")),
        "becker10": json.loads(V73_BECKER_10SEED_BUNDLE.read_text(encoding="utf-8")),
    }


def _make_cert19_policy(arm: str, seed: int, bundles: dict):
    ss = str(seed)
    b91 = bundles["v91_s2"]["checkpoints_best_val"]
    f91 = bundles["v91_s2"]["checkpoints_final_iter"]
    v8b = bundles["v8_s2"]["checkpoints_best_val"]

    if arm == "PredVQ_v9_1_Adapt":
        return PredVQv91NativeC99Policy(b91["predvq_v9_1"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
    if arm == "PredVQ_v9_1_FinalIter":
        return PredVQv91NativeC99Policy(f91["predvq_v9_1"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
    if arm.startswith("PredVQ_v9_1_s"):
        sv = float(arm.split("PredVQ_v9_1_s")[1])
        return PredVQv91NativeC99Policy(b91["predvq_v9_1"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=sv, arch=V91_FROZEN_ARCH)
    if arm in ROUTE_A_ABLATION_ARMS:
        arch_ab, dyn_v = _ablation_arch_and_dynv(arm)
        ocfg = replace(OARC_V61_ADAPT_BASE_CFG, enable_dyn_v=dyn_v)
        return PredVQv91NativeC99Policy(b91["predvq_v9_1"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None, arch=arch_ab, oarc_cfg=ocfg)
    if arm.startswith("NoVQ_v9_1_lam"):
        lam_s = arm.split("NoVQ_v9_1_lam")[1]
        return PredVQv91NativeC99Policy(b91[f"novq_v9_1_lam{lam_s}"][ss], name=f"{arm}_s{seed}", mode="no_vq", fixed_risk_s=0.0, arch=V91_FROZEN_ARCH, enable_la_vq_term=False)
    if arm == "LinearIdxV91_46p":
        return LinearIdxV91Policy(bundles["v91_s2"]["linear_v9_1_46p_checkpoints"][ss], name=f"{arm}_s{seed}", arch=V91_FROZEN_ARCH)
    if arm == "HardPLC_PredVQ_v9_1":
        return HardPLCPredVQHybridV91Policy(b91["predvq_v9_1"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
    if arm == "PredVQ_v8_Adapt":
        return PredVQv8NativeC99Policy(v8b["predvq_ms"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None)
    if arm == "PredVQ_v8_s0.00":
        return PredVQv8NativeC99Policy(v8b["predvq_ms"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=0.0)
    if arm == "FixedPLCPrio_PureVQDPP":
        return FixedPLCPriorityPureVQDPPPolicy(bundles["v7_rules"]["best_vqdpp"]["params"], name=arm, r_stress=5)
    if arm == "CausalExact1Batch_BnB_v2":
        return CausalExact1BatchBnBv2Policy(name=arm, r_stress=5)
    if arm == "QMIX_2Tier_5s_FullShell":
        return LGQPQMix2TierFullOARCShellPolicy(bundles["qmix"]["agent_checkpoints_best_val"][ss], name=f"{arm}_s{seed}", r_stress=5, record_cf_audit=True)
    if arm == "QMIX_2Tier_5s_Unshielded":
        return LGQPQMix2TierPolicy(bundles["qmix"]["agent_checkpoints_best_val"][ss], name=f"{arm}_s{seed}")
    if arm == "Becker2025_HybridCG_10s":
        return Becker2025HybridCGDynPolicy(bundles["becker10"]["params_by_seed"][ss], name=f"{arm}_s{seed}")
    if arm == "CG_Type1_PF":
        return CGType1PFBaseline()
    raise ValueError(f"Unknown CERT19 arm={arm!r}")


def _cert19_main_worker(args):
    """Exact replica of `_c8_main_worker` passing explicit `CERT19_SEED_CFG` without touching locked `config.py`."""
    arm, sd, pol, shift_rgs, split_nm, eps, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = CERT19_SEED_CFG
    by_rg, ind_rows = {}, []
    for rg in IN_DIST_REGIMES:
        agg, rows = _run_c8_regime_eps(rg, pol, split_nm, eps, allow_cert, base_cfg, seed_cfg)
        by_rg[rg] = agg
        ind_rows.extend(rows)
    sh_rows: Dict[str, List[dict]] = {}
    for rg in shift_rgs:
        _, rows = _run_c8_regime_eps(rg, pol, split_nm, eps, allow_cert, base_cfg, seed_cfg)
        sh_rows[rg] = rows
    return arm, sd, ind_rows, sh_rows


def _cert19_gen_worker(args) -> Tuple[str, str, int, List[float], List[float], List[float]]:
    scen, arm, sd, pol, split_nm, eps, allow_cert = args
    sc = CERT19_SEED_CFG
    if scen in ("eesm_nom", "eesm_olla", "eesm_bler20"):
        mm = {"eesm_nom": "eesm_nom", "eesm_olla": "eesm_olla_shock", "eesm_bler20": "eesm_bler20"}
        mets, asys, prbs = [], [], []
        for ep in eps:
            ce, che = make_indep_eesm_cfg_and_channel(mm[scen], split_nm, ep)
            r = _run_episode_indep_eesm_v8(split_nm, ep, ce, pol, sc, che, allow_cert)
            mets.append(1.0 if r.all_protected_slas_met else 0.0)
            asys.append(float(r.class_timely_rate["async_event"]))
            prbs.append(float(r.prb_utilization))
        return scen, arm, sd, mets, asys, prbs

    if scen == "fixed_res_20ue":
        cfg = make_scaled_cell_config("load_20ue")
    elif scen in ("congested_24ue", "congested_32ue"):
        cfg = make_congested_scaled_cell_config(scen)
    elif scen == "scale_24ue":
        cfg = make_scaled_cell_config("bw30_24ue")
    elif scen == "scale_32ue":
        cfg = make_scaled_cell_config("bw40_32ue")
    elif scen == "mix_plc_heavy":
        cfg = make_shifted_mix_cfg("mix_plc_heavy")
    elif scen in ("multicell_ici_surge", "unaligned_2hop_tsn"):
        cfg = make_v4_cell_config(5_000 * MS)
    else:
        raise ValueError(f"Unknown scenario={scen!r}")

    mets, asys, prbs = [], [], []
    for ep in eps:
        if scen == "multicell_ici_surge":
            ch_i = MultiCellICIChannel(split_nm, ep, cfg.num_ues, cfg.total_batches, cfg.channel)
            r = run_episode(split_nm, ep, cfg, pol, sc, allow_cert, custom_channel=ch_i)
        elif scen == "unaligned_2hop_tsn":
            port = UnalignedTwoHopTandemTSNPort(cfg.tsn, split_nm, ep, cfg)
            r = run_episode_c6_custom_tsn(split_nm, ep, cfg, pol, port, sc, allow_cert, wired_xt_frames_per_cycle=3, wired_xt_wire_bytes=400).base
        else:
            r = run_episode(split_nm, ep, cfg, pol, sc, allow_cert)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        asys.append(float(r.class_timely_rate["async_event"]))
        prbs.append(float(r.prb_utilization))
    return scen, arm, sd, mets, asys, prbs


def _cert19_timing_worker(args) -> Tuple[str, str, int, dict]:
    rg_tag, arm_nm, pol_kind, pol_mode, mask_cls, sd, th, split_nm, eps, allow_cert = args
    if pol_kind == "v8":
        pol = PredVQv8NativeC99Policy(th, name=f"c19_v8_{sd}", mode="pred_vq", fixed_risk_s=None, mask_class_identity=True)
    else:
        arch = replace(V91_FROZEN_ARCH, mask_class_identity=mask_cls)
        pol = PredVQv91NativeC99Policy(th, name=f"c19_{arm_nm}_{sd}", mode=pol_mode, fixed_risk_s=None, arch=arch)
    sc = CERT19_SEED_CFG
    eval_cfg = make_timing_regime_cell_config(rg_tag, 5_000 * MS)
    bler_cfg = replace(eval_cfg, channel=replace(eval_cfg.channel, bler_init=0.20, min_mcs=5))
    nonaligned = rg_tag == "cfg4_continuous_nonaligned"
    ns_l, na_l, nw_l, bs_l, ba_l = [], [], [], [], []
    for ep in eps:
        cm, bats = (build_nonaligned_phase_messages(split_nm, ep, eval_cfg) if nonaligned else (None, None))
        rn = run_episode_with_tscai_bats(split_nm, ep, eval_cfg, pol, sc, allow_cert, bats_ns=bats, custom_messages=cm)
        ns_l.append(1.0 if rn.all_protected_slas_met else 0.0)
        na_l.append(float(rn.class_timely_rate["async_event"]))
        nw_l.append(float(rn.class_worst_ue_rate["async_event"]))
        rb = run_episode_with_tscai_bats(split_nm, ep, bler_cfg, pol, sc, allow_cert, bats_ns=bats, custom_messages=cm)
        bs_l.append(1.0 if rb.all_protected_slas_met else 0.0)
        ba_l.append(float(rb.class_timely_rate["async_event"]))
    return rg_tag, arm_nm, sd, {"nom_sla": ns_l, "nom_asy": na_l, "nom_wue": nw_l, "bler20_sla": bs_l, "bler20_asy": ba_l}


def _cert19_qmix_cf_worker(args) -> Tuple[int, float]:
    sd, qmix_th, split_nm, eps, allow_cert = args
    nom_cfg = make_v4_cell_config(5_000 * MS)
    qp = LGQPQMix2TierFullOARCShellPolicy(qmix_th, name=f"c19_qmix_cf_{sd}", r_stress=5, record_cf_audit=True)
    for ep in eps:
        run_episode(split_nm, ep, nom_cfg, qp, CERT19_SEED_CFG, allow_cert)
    return sd, float(qp.summary_rates()["cbf_true_override_frac"])


def _cert19_cpp_worker(args):
    rg_nm, pol_specs, out_str, ep_s, ep_c, sync_str = args
    doc = run_standalone_cpp17_stack_v91(
        pol_specs, Path(out_str), ep_start=ep_s, ep_count=ep_c, regime=rg_nm,
        sync_episodes_path=(Path(sync_str) if sync_str else None),
    )
    return rg_nm, doc["results"]


def _make_cpp_cert19_specs(bundles: dict, seeds: Sequence[int]) -> List[dict]:
    b91 = bundles["v91_s2"]["checkpoints_best_val"]
    v8b = bundles["v8_s2"]["checkpoints_best_val"]
    hv = v91_hyper_vector(V91_FROZEN_ARCH)
    specs: List[dict] = []
    for sd in seeds:
        ss = str(sd)
        specs.append({"arm": "PredVQ_v9_1_Adapt", "seed": sd, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91["predvq_v9_1"][ss], "hyper": hv})
        specs.append({"arm": "PredVQ_v9_1_s0.00", "seed": sd, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": 0.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91["predvq_v9_1"][ss], "hyper": hv})
        # Route-A secondary component ablations supported natively by frozen indep_nr_tsn_stack_sim_v9_1.cpp via hyper vector
        for ab_nm in ("Abl1_NoUnmaskVt", "Abl3_CusumMax10", "Abl4_NoLAObs", "Abl5_NoBudget"):
            ab_arch, _ = _ablation_arch_and_dynv(ab_nm)
            specs.append({"arm": ab_nm, "seed": sd, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": ab_arch.eta_pred, "theta": b91["predvq_v9_1"][ss], "hyper": v91_hyper_vector(ab_arch)})
        specs.append({"arm": "LinearIdxV91_46p", "seed": sd, "kind": "linear_idx_v9_1", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": bundles["v91_s2"]["linear_v9_1_46p_checkpoints"][ss], "hyper": hv})
        specs.append({"arm": "HardPLC_PredVQ_v9_1", "seed": sd, "kind": "hard_plc_predvq_v9_1", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91["predvq_v9_1"][ss], "hyper": hv})
        specs.append({"arm": "NoVQ_v9_1_lam6.0", "seed": sd, "kind": "predvq_v9_1_mlp", "mode_code": 2, "mask_class_id": 1, "use_vq": False, "fixed_risk_s": 0.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91["novq_v9_1_lam6.0"][ss], "hyper": hv})
        specs.append({"arm": "PredVQ_v8_Adapt", "seed": sd, "kind": "predvq_v8_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": v8b["predvq_ms"][ss]})
        specs.append({"arm": "QMIX_2Tier_5s_Unshielded", "seed": sd, "kind": "lgqp_qmix_2tier", "use_vq": True, "r_min": -1, "r_stress": -1, "theta": bundles["qmix"]["agent_checkpoints_best_val"][ss]})
        specs.append({"arm": "QMIX_2Tier_5s_FullShell", "seed": sd, "kind": "lgqp_qmix_2tier", "use_vq": True, "use_oarc_la": True, "r_min": 3, "r_stress": 5, "theta": bundles["qmix"]["agent_checkpoints_best_val"][ss]})
    vp = bundles["v7_rules"]["best_vqdpp"]["params"]
    vr_hy = [float(vp["v_async"]), float(vp["base_plc"]), float(vp["base_vis"]), float(vp["w_plc"]), float(vp["w_vis"]), float(vp["w_fair"]), float(vp["prb_pen"])]
    specs.append({"arm": "FixedPLCPrio_PureVQDPP", "seed": 11, "kind": "fixed_plc_pure_vqdpp", "use_vq": True, "r_min": 3, "r_stress": 5, "hyper": vr_hy})
    specs.append({"arm": "CausalExact1Batch_BnB_v2", "seed": 11, "kind": "causal_exact_1batch_bnb", "use_vq": True, "r_min": 3, "r_stress": 5, "hyper": [24.0, 4.5, 1.10, 0.16, 0.28, 0.25, 6.5, 3.0, 2.5]})
    specs.append({"arm": "CG_Type1_PF", "seed": 11, "kind": "cg_type1_pf", "use_vq": False, "r_min": -1, "r_stress": -1})
    return specs


def detect_cert19_dual_boundaries(gen_summary: Dict[str, dict], ref_arm: str = "PredVQ_v9_1_Adapt") -> dict:
    """Report BOTH original `v8` threshold (`b_sla >= 95%`) AND strict Pareto (`b_sla >= ref_sla - 0.10 pp`)."""
    comp_arms = ("LinearIdxV91_46p", "FixedPLCPrio_PureVQDPP", "NoVQ_v9_1_lam6.0", "QMIX_2Tier_5s_Unshielded", "HardPLC_PredVQ_v9_1")
    sla_hi: List[dict] = []
    asy_v8_rule: List[dict] = []
    asy_strict_pareto: List[dict] = []
    for sc_n, g in gen_summary.items():
        r_sla = g[ref_arm]["sla"]["mean"]
        r_asy = g[ref_arm]["async_timely"]["mean"]
        for ba in comp_arms:
            if ba not in g:
                continue
            b_sla = g[ba]["sla"]["mean"]
            b_asy = g[ba]["async_timely"]["mean"]
            if b_sla - r_sla >= 0.01:
                sla_hi.append({"scenario": sc_n, "baseline_arm": ba, "ref_minus_base_sla_pp": round((r_sla - b_sla) * 100.0, 2)})
            if b_asy - r_asy >= 0.0025 and b_sla >= 0.95:
                row = {
                    "scenario": sc_n,
                    "baseline_arm": ba,
                    "ref_minus_base_async_pp": round((r_asy - b_asy) * 100.0, 2),
                    "ref_sla_pct": round(r_sla * 100.0, 2),
                    "baseline_sla_pct": round(b_sla * 100.0, 2),
                }
                asy_v8_rule.append(row)
                if b_sla >= r_sla - 0.001:
                    asy_strict_pareto.append(row)
    return {
        "original_v8_rule_universal_dominance": (len(sla_hi) == 0 and len(asy_v8_rule) == 0),
        "strict_pareto_universal_dominance": (len(sla_hi) == 0 and len(asy_strict_pareto) == 0),
        "scenarios_where_baseline_sla_exceeds_proposed": sla_hi,
        "scenarios_where_feasible95_baseline_async_exceeds_proposed": asy_v8_rule,
        "scenarios_where_strict_pareto_baseline_async_exceeds_proposed": asy_strict_pareto,
    }


def execute_cert19_oneshot(workers: int = 56, smoke_dir: Optional[Path] = None) -> dict:
    """Execute pre-registered ONE-SHOT blind confirmation on `CERT19 = cert[3000..3103]` (`N = 104`, 10 seeds)."""
    t0 = time.perf_counter()
    smoke_mode = smoke_dir is not None
    out_dir = smoke_dir if smoke_dir is not None else CERT19_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    locks = verify_all_351_prior_locks_untouched()
    prot_sha = "SMOKE_DRY_RUN" if smoke_mode else verify_cert19_pre_exec_hashes()

    receipt_p = out_dir / CERT19_RECEIPT_PATH.name
    details_p = out_dir / CERT19_DETAILS_PATH.name
    summary_p = out_dir / CERT19_SUMMARY_PATH.name
    lock_p = out_dir / CERT19_LOCK_PATH.name

    if not smoke_mode:
        if receipt_p.exists():
            raise RuntimeError(f"ONE-SHOT GUARD TRIGGERED: {receipt_p} already exists! Refusing to re-run CERT19!")
        write_json(receipt_p, {
            "status": "STARTED",
            "utc_started": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "slice": "cert[3000..3103]",
            "n_episodes": len(CERT19_EPISODES),
            "allow_cert": True,
            "protocol_sha256": prot_sha,
        })

    bundles = _load_all_cert19_bundles()
    seeds = list(E3_SEEDS_10[:2] if smoke_mode else E3_SEEDS_10)
    split_nm = "train" if smoke_mode else "cert"
    allow_cert = not smoke_mode
    eps: Tuple[int, ...] = (0, 1, 2, 3) if smoke_mode else CERT19_EPISODES

    main_arms: List[Tuple[str, List[int]]] = [
        ("PredVQ_v9_1_Adapt", seeds),
        ("PredVQ_v9_1_FinalIter", seeds),
        *[(f"PredVQ_v9_1_s{sv:.2f}", seeds) for sv in PARETO_RISK_S_5],
        *[(ab, seeds) for ab in ROUTE_A_ABLATION_ARMS],
        *[(f"NoVQ_v9_1_lam{lam:.1f}", seeds) for lam in NOVQ_LAM_SWEEP_4],
        ("LinearIdxV91_46p", seeds),
        ("HardPLC_PredVQ_v9_1", seeds),
        ("PredVQ_v8_Adapt", seeds),
        ("PredVQ_v8_s0.00", seeds),
        ("FixedPLCPrio_PureVQDPP", [11]),
        ("CausalExact1Batch_BnB_v2", [11]),
        ("QMIX_2Tier_5s_FullShell", seeds),
        ("QMIX_2Tier_5s_Unshielded", seeds),
        ("Becker2025_HybridCG_10s", seeds),
        ("CG_Type1_PF", [11]),
    ]
    gen_arms_all11: List[Tuple[str, List[int]]] = [
        ("PredVQ_v9_1_Adapt", seeds),
        ("PredVQ_v9_1_s0.00", seeds),
        ("PredVQ_v8_Adapt", seeds),
        ("HardPLC_PredVQ_v9_1", seeds),
        ("LinearIdxV91_46p", seeds),
        ("NoVQ_v9_1_lam6.0", seeds),
        ("FixedPLCPrio_PureVQDPP", [11]),
        ("CausalExact1Batch_BnB_v2", [11]),
        ("QMIX_2Tier_5s_Unshielded", seeds),
    ]

    compile_v9_c99_kernel()
    compile_v91_cpp_stack()
    cpp_specs = _make_cpp_cert19_specs(bundles, seeds)
    parity_specs = []
    for want_arm in ("PredVQ_v9_1_Adapt", "LinearIdxV91_46p", "HardPLC_PredVQ_v9_1", "NoVQ_v9_1_lam6.0", "CausalExact1Batch_BnB_v2"):
        sp = next(x for x in cpp_specs if x["arm"] == want_arm and x["seed"] == 11)
        parity_specs.append((sp, _make_cert19_policy(want_arm, 11, bundles)))
    with tempfile.TemporaryDirectory() as td_par:
        cpp_parity_res = verify_cross_language_grant_parity_v91(
            parity_specs, Path(td_par), arch=V91_FROZEN_ARCH, n_snapshots=(12 if smoke_mode else 48)
        )
    sync_path = out_dir / "tmp_sync_eesm_bler20_cert19.json"
    export_python_sync_episodes_for_cpp_v8(split_nm, eps, "eesm_bler20", sync_path, num_ues=16, allow_cert=allow_cert)

    print(
        f"[V9.1 CERT19 {'SMOKE' if smoke_mode else 'BLIND ONE-SHOT'}] Parity verified "
        f"(mismatches={cpp_parity_res['total_mismatches']}/{cpp_parity_res['n_snapshots']*cpp_parity_res['n_arms_tested']}). "
        f"Launching eval on {split_nm}[{eps[0]}..{eps[-1]}] (N={len(eps)}) across {workers} workers...",
        flush=True,
    )

    ind_r_by: Dict[str, Dict[str, list]] = {}
    sh_r_by: Dict[str, Dict[str, dict]] = {}
    gen_raw: Dict[str, Dict[str, Dict[str, dict]]] = {sc_n: {} for sc_n in GEN_SCENARIOS_11}
    timing_raw: Dict[str, Dict[str, Dict[str, dict]]] = {rg: {} for rg in TIMING_CFGS_4}
    cpp_results: Dict[str, dict] = {}
    cpp_sync_res: dict = {}
    qmix_cf_by_seed: Dict[int, float] = {}

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        f_main = {}
        for arm, s_list in main_arms:
            for sd in s_list:
                pol = _make_cert19_policy(arm, sd, bundles)
                f_main[pool.submit(_cert19_main_worker, (arm, sd, pol, C8_SHIFTS, split_nm, eps, allow_cert))] = (arm, sd)

        f_gen = {}
        for sc_n in GEN_SCENARIOS_11:
            arms_here = list(gen_arms_all11)
            if sc_n in ROUTE_A_ABLATION_GEN_REGIMES:
                arms_here.extend((ab, seeds) for ab in ROUTE_A_ABLATION_ARMS)
            for arm, s_list in arms_here:
                for sd in s_list:
                    pol = _make_cert19_policy(arm, sd, bundles)
                    f_gen[pool.submit(_cert19_gen_worker, (sc_n, arm, sd, pol, split_nm, eps, allow_cert))] = (sc_n, arm, sd)

        f_tim = {}
        for rg_tag in TIMING_CFGS_4:
            for arm_nm, coll_mode, mask_cls in STAGE1_V91_ARMS_5:
                pol_mode = "pred_vq" if coll_mode == "pred_vq" else "settled_vq"
                for sd in seeds:
                    th = bundles["v91_s1"]["checkpoints_best"][rg_tag][arm_nm][str(sd)]
                    f_tim[pool.submit(_cert19_timing_worker, (rg_tag, arm_nm, "v91", pol_mode, mask_cls, sd, th, split_nm, eps, allow_cert))] = (rg_tag, arm_nm, sd)
            for sd in seeds:
                th8 = bundles["v8_s1"]["checkpoints_best"][rg_tag]["PredVQ_RL"][str(sd)]
                f_tim[pool.submit(_cert19_timing_worker, (rg_tag, "PredVQ_v8_RL", "v8", "pred_vq", True, sd, th8, split_nm, eps, allow_cert))] = (rg_tag, "PredVQ_v8_RL", sd)

        f_qmix_cf = {
            pool.submit(_cert19_qmix_cf_worker, (sd, bundles["qmix"]["agent_checkpoints_best_val"][str(sd)], split_nm, eps, allow_cert)): sd
            for sd in seeds
        }

        f_cpp = {}
        for rg_nm in CPP_V8_REGIMES_7:
            out_p = out_dir / f"tmp_cpp_c19_{rg_nm}.json"
            f_cpp[pool.submit(_cert19_cpp_worker, (rg_nm, cpp_specs, str(out_p), int(eps[0]), len(eps), None))] = rg_nm
        out_sync = out_dir / "tmp_cpp_c19_sync_eesm_bler20.json"
        sync_specs = [
            c for c in cpp_specs
            if c["arm"] in ("PredVQ_v9_1_Adapt", "PredVQ_v8_Adapt", "LinearIdxV91_46p", "HardPLC_PredVQ_v9_1", "NoVQ_v9_1_lam6.0")
        ]
        f_cpp_sync = pool.submit(_cert19_cpp_worker, ("cpp_16ue_eesm_bler20", sync_specs, str(out_sync), int(eps[0]), len(eps), str(sync_path)))

        for f in as_completed(f_main):
            arm, sd, ir, sr = f.result()
            ind_r_by.setdefault(arm, {})[str(sd)] = ir
            sh_r_by.setdefault(arm, {})[str(sd)] = sr
        print(f"  [DONE] Panel A Main + Tighten + Route-A Ablations ({len(f_main)} jobs) in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_gen):
            sc_n, arm, sd, ms, asys, prbs = f.result()
            gen_raw[sc_n].setdefault(arm, {})[str(sd)] = {"sla": ms, "async": asys, "prb": prbs}
        print(f"  [DONE] Panel C 11-Regime Generalization + Ablations ({len(f_gen)} jobs) in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_tim):
            rg_tag, arm_nm, sd, d = f.result()
            timing_raw[rg_tag].setdefault(arm_nm, {})[str(sd)] = d
        print(f"  [DONE] Panel B Stage-1 4-Timing ({len(f_tim)} jobs) in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_qmix_cf):
            sd, rate = f.result()
            qmix_cf_by_seed[sd] = rate
        print(f"  [DONE] QMIX_FullShell CF override audit ({len(f_qmix_cf)} seeds) in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_cpp):
            rg_nm, rows = f.result()
            by_a: Dict[str, List[dict]] = {}
            for r in rows:
                by_a.setdefault(r["arm"], []).append(r["agg"])
            agg_rg: Dict[str, dict] = {}
            for anm, al in by_a.items():
                rec = {
                    "n_seeds": len(al),
                    "met": round(sum(x["met"] for x in al) / len(al), 6),
                    "async_timely": round(sum(x["async"] for x in al) / len(al), 6),
                    "wue": round(sum(x["wue"] for x in al) / len(al), 6),
                    "prb": round(sum(x["prb"] for x in al) / len(al), 6),
                    "emp_init_bler": round(sum(x["emp_init_bler"] for x in al) / len(al), 6),
                    "pre_la_init_bler": round(sum(x.get("pre_la_init_bler", x["emp_init_bler"]) for x in al) / len(al), 6),
                }
                if "lat_p50_us" in al[0]:
                    rec["cpp_lat_batches"] = int(al[0]["lat_batches"])
                    rec["cpp_lat_p50_us"] = round(sum(x["lat_p50_us"] for x in al) / len(al), 3)
                    rec["cpp_lat_p99_us"] = round(sum(x["lat_p99_us"] for x in al) / len(al), 3)
                    rec["cpp_lat_p999_us"] = round(sum(x["lat_p999_us"] for x in al) / len(al), 3)
                    rec["cpp_lat_max_us"] = round(max(x["lat_max_us"] for x in al), 3)
                    rec["cpp_lat_gt500us_cnt"] = int(sum(x["lat_gt500us_cnt"] for x in al))
                agg_rg[anm] = rec
            cpp_results[rg_nm] = agg_rg

        _, sync_rows = f_cpp_sync.result()
        by_s: Dict[str, List[dict]] = {}
        for r in sync_rows:
            by_s.setdefault(r["arm"], []).append(r["agg"])
        cpp_sync_res = {
            anm: {
                "n_seeds": len(al),
                "cpp17_sync_sla": round(sum(x["met"] for x in al) / len(al), 6),
                "cpp17_sync_async": round(sum(x["async"] for x in al) / len(al), 6),
            }
            for anm, al in by_s.items()
        }
        print(f"  [DONE] Panel D C++17 7-Regime + Sync Variance Decomp in {time.perf_counter()-t0:.1f}s", flush=True)

    sync_path.unlink(missing_ok=True)
    for rg_nm in CPP_V8_REGIMES_7:
        (out_dir / f"tmp_cpp_c19_{rg_nm}.json").unlink(missing_ok=True)
    out_sync.unlink(missing_ok=True)

    # Aggregate Panel A (Main 16-UE + Tighten + Component Ablations)
    panel_a: Dict[str, dict] = {}
    for arm, s_list in main_arms:
        slips, tot_roll = _rollout_slip_counts_ind(ind_r_by[arm])
        panel_a[arm] = {
            "n_seeds": len(s_list),
            "nom_sla": clustered_mean_ci95(_mat_ind(ind_r_by[arm], eps, "met"), seed=201),
            "nom_violations": int(slips),
            "nom_total_rollouts": int(tot_roll),
            "nom_async": clustered_mean_ci95(_mat_ind(ind_r_by[arm], eps, "async"), seed=202),
            "nom_wue": clustered_mean_ci95(_mat_ind(ind_r_by[arm], eps, "wue"), seed=203),
            "stress3_sla": clustered_mean_ci95(_mat_stress3(sh_r_by[arm]), seed=204),
            "bler20_sla": clustered_mean_ci95(_mat_shift(sh_r_by[arm], C5_STRESS_3[0], "met"), seed=206),
            "olla_sla": clustered_mean_ci95(_mat_shift(sh_r_by[arm], C5_STRESS_3[1], "met"), seed=207),
            "recov10s_sla": clustered_mean_ci95(_mat_shift(sh_r_by[arm], C5_STRESS_3[2], "met"), seed=208),
            "tighten_sla": clustered_mean_ci95(_mat_shift(sh_r_by[arm], "ood_sla_tighten_pure", "met"), seed=209),
            "tighten_async": clustered_mean_ci95(_mat_shift(sh_r_by[arm], "ood_sla_tighten_pure", "async"), seed=210),
        }

    # Aggregate Panel C (11-Regime Generalization + Dual Boundaries)
    gen_summary: Dict[str, dict] = {}
    for sc_n in GEN_SCENARIOS_11:
        gs: Dict[str, dict] = {}
        arms_here = list(gen_arms_all11) + ([(ab, seeds) for ab in ROUTE_A_ABLATION_ARMS] if sc_n in ROUTE_A_ABLATION_GEN_REGIMES else [])
        for arm, s_list in arms_here:
            sd_strs = [str(s) for s in s_list]
            gs[arm] = {
                "sla": clustered_mean_ci95([gen_raw[sc_n][arm][ss]["sla"] for ss in sd_strs], seed=301),
                "async_timely": clustered_mean_ci95([gen_raw[sc_n][arm][ss]["async"] for ss in sd_strs], seed=302),
                "prb_util": clustered_mean_ci95([gen_raw[sc_n][arm][ss]["prb"] for ss in sd_strs], seed=303),
            }
        gen_summary[sc_n] = gs
    boundaries_dual = detect_cert19_dual_boundaries(gen_summary, "PredVQ_v9_1_Adapt")

    # Aggregate Panel B (Stage-1 4-Timing)
    timing_summary: Dict[str, dict] = {}
    sd_strs_all = [str(s) for s in seeds]
    nb_primary = 500 if smoke_mode else 10000
    nb_sec = 400 if smoke_mode else 8000
    for rg_tag in TIMING_CFGS_4:
        td: Dict[str, dict] = {}
        for arm_nm in [a[0] for a in STAGE1_V91_ARMS_5] + ["PredVQ_v8_RL"]:
            td[arm_nm] = {
                "nom_sla": clustered_mean_ci95([timing_raw[rg_tag][arm_nm][ss]["nom_sla"] for ss in sd_strs_all], seed=401),
                "nom_async": clustered_mean_ci95([timing_raw[rg_tag][arm_nm][ss]["nom_asy"] for ss in sd_strs_all], seed=402),
                "nom_wue": clustered_mean_ci95([timing_raw[rg_tag][arm_nm][ss]["nom_wue"] for ss in sd_strs_all], seed=403),
                "bler20_sla": clustered_mean_ci95([timing_raw[rg_tag][arm_nm][ss]["bler20_sla"] for ss in sd_strs_all], seed=404),
            }
        for b_nm in ("StaticContract_Alpha98", "StaticClass_CPT_Only", "HARQSlack_AnalyticTau", "Unconditional_U1", "PredVQ_v8_RL"):
            td[f"h2h_PredVQ_v9_1_vs_{b_nm}_nom_async"] = paired_dual_stats_v75(
                [timing_raw[rg_tag]["PredVQ_v9_1"][ss]["nom_asy"] for ss in sd_strs_all],
                [timing_raw[rg_tag][b_nm][ss]["nom_asy"] for ss in sd_strs_all],
                n_boot=(nb_primary if (rg_tag == "cfg4_continuous_nonaligned" and b_nm == "StaticClass_CPT_Only") else nb_sec),
                seed=412,
            )
            td[f"h2h_PredVQ_v9_1_vs_{b_nm}_bler20_sla"] = paired_dual_stats_v75(
                [timing_raw[rg_tag]["PredVQ_v9_1"][ss]["bler20_sla"] for ss in sd_strs_all],
                [timing_raw[rg_tag][b_nm][ss]["bler20_sla"] for ss in sd_strs_all],
                n_boot=nb_sec, seed=413,
            )
        timing_summary[rg_tag] = td

    # Primary Pre-Registered Confirmatory Family: Global Holm-Bonferroni (`m = 6`, `FWER <= 0.05`)
    conf_m6 = {
        "H1_VQ_Stress_Gain_vs_NoVQ6": paired_dual_stats_v75(
            _mat_stress3(sh_r_by["PredVQ_v9_1_Adapt"]),
            _mat_stress3(sh_r_by["NoVQ_v9_1_lam6.0"]),
            n_boot=nb_primary, seed=501,
        ),
        "H2_Contract_vs_StaticClass_Cfg4": dict(timing_summary["cfg4_continuous_nonaligned"]["h2h_PredVQ_v9_1_vs_StaticClass_CPT_Only_nom_async"]),
        "H3_PureRule_Gain_vs_FixedPLCPure": paired_dual_stats_v75(
            _mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"),
            _mat_ind(ind_r_by["FixedPLCPrio_PureVQDPP"], eps, "async"),
            n_boot=nb_primary, seed=503,
        ),
        "H4_MARL_Gain_vs_QMIX5s": paired_dual_stats_v75(
            _mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"),
            _mat_ind(ind_r_by["QMIX_2Tier_5s_FullShell"], eps, "async"),
            n_boot=nb_primary, seed=504,
        ),
        "H5_ExactBnB_Gain": paired_dual_stats_v75(
            _mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"),
            _mat_ind(ind_r_by["CausalExact1Batch_BnB_v2"], eps, "async"),
            n_boot=nb_primary, seed=505,
        ),
        "H6_Autonomous_vs_HardPLCHybrid_PLCHeavy": paired_dual_stats_v75(
            [gen_raw["mix_plc_heavy"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs_all],
            [gen_raw["mix_plc_heavy"]["HardPLC_PredVQ_v9_1"][ss]["async"] for ss in sd_strs_all],
            n_boot=nb_primary, seed=506,
        ),
    }
    _apply_holm_inplace(conf_m6, n_boot=nb_primary)
    n_conf_pass = sum(1 for v in conf_m6.values() if v["sig_holm_005"] and v["mean_diff"] > 0.0)

    # Secondary Paired Checks
    secondary_h2h: Dict[str, dict] = {
        "v91_adapt_vs_v91_s0_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v9_1_Adapt"]), _mat_stress3(sh_r_by["PredVQ_v9_1_s0.00"]), n_boot=nb_sec, seed=601),
        "v91_vs_v8_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"), _mat_ind(ind_r_by["PredVQ_v8_Adapt"], eps, "async"), n_boot=nb_sec, seed=602),
        "v91_vs_v8_nom_wue": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "wue"), _mat_ind(ind_r_by["PredVQ_v8_Adapt"], eps, "wue"), n_boot=nb_sec, seed=603),
        "v91_vs_v8_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v9_1_Adapt"]), _mat_stress3(sh_r_by["PredVQ_v8_Adapt"]), n_boot=nb_sec, seed=604),
        "v91_vs_v8_tighten_sla": paired_dual_stats_v75(_mat_shift(sh_r_by["PredVQ_v9_1_Adapt"], "ood_sla_tighten_pure", "met"), _mat_shift(sh_r_by["PredVQ_v8_Adapt"], "ood_sla_tighten_pure", "met"), n_boot=nb_sec, seed=605),
        "v91_vs_v8_eesm_nom_async": paired_dual_stats_v75([gen_raw["eesm_nom"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs_all], [gen_raw["eesm_nom"]["PredVQ_v8_Adapt"][ss]["async"] for ss in sd_strs_all], n_boot=nb_sec, seed=606),
        "v91_vs_v8_eesm_olla_async": paired_dual_stats_v75([gen_raw["eesm_olla"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs_all], [gen_raw["eesm_olla"]["PredVQ_v8_Adapt"][ss]["async"] for ss in sd_strs_all], n_boot=nb_sec, seed=607),
        "v91_vs_v8_eesm_bler20_sla": paired_dual_stats_v75([gen_raw["eesm_bler20"]["PredVQ_v9_1_Adapt"][ss]["sla"] for ss in sd_strs_all], [gen_raw["eesm_bler20"]["PredVQ_v8_Adapt"][ss]["sla"] for ss in sd_strs_all], n_boot=nb_sec, seed=608),
        "v91_vs_novq91_lam6_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"), _mat_ind(ind_r_by["NoVQ_v9_1_lam6.0"], eps, "async"), n_boot=nb_sec, seed=609),
        "v91_vs_lin91_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"), _mat_ind(ind_r_by["LinearIdxV91_46p"], eps, "async"), n_boot=nb_sec, seed=610),
        "v91_vs_lin91_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v9_1_Adapt"]), _mat_stress3(sh_r_by["LinearIdxV91_46p"]), n_boot=nb_sec, seed=611),
        "v91_vs_bnb_eesm_nom_async": paired_dual_stats_v75([gen_raw["eesm_nom"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs_all], [gen_raw["eesm_nom"]["CausalExact1Batch_BnB_v2"]["11"]["async"]], n_boot=nb_sec, seed=612),
        # Route-A secondary component ablation paired deltas vs Base PredVQ_v9_1_Adapt
        "v91_vs_Abl1_NoUnmaskVt_eesm_bler20_sla": paired_dual_stats_v75([gen_raw["eesm_bler20"]["PredVQ_v9_1_Adapt"][ss]["sla"] for ss in sd_strs_all], [gen_raw["eesm_bler20"]["Abl1_NoUnmaskVt"][ss]["sla"] for ss in sd_strs_all], n_boot=nb_sec, seed=613),
        "v91_vs_Abl2_FixedVmax_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v9_1_Adapt"]), _mat_stress3(sh_r_by["Abl2_FixedVmax"]), n_boot=nb_sec, seed=614),
        "v91_vs_Abl2_FixedVmax_eesm_bler20_sla": paired_dual_stats_v75([gen_raw["eesm_bler20"]["PredVQ_v9_1_Adapt"][ss]["sla"] for ss in sd_strs_all], [gen_raw["eesm_bler20"]["Abl2_FixedVmax"][ss]["sla"] for ss in sd_strs_all], n_boot=nb_sec, seed=615),
        "v91_vs_Abl4_NoLAObs_eesm_bler20_sla": paired_dual_stats_v75([gen_raw["eesm_bler20"]["PredVQ_v9_1_Adapt"][ss]["sla"] for ss in sd_strs_all], [gen_raw["eesm_bler20"]["Abl4_NoLAObs"][ss]["sla"] for ss in sd_strs_all], n_boot=nb_sec, seed=616),
        "v91_vs_Abl5_NoBudget_tighten_sla": paired_dual_stats_v75(_mat_shift(sh_r_by["PredVQ_v9_1_Adapt"], "ood_sla_tighten_pure", "met"), _mat_shift(sh_r_by["Abl5_NoBudget"], "ood_sla_tighten_pure", "met"), n_boot=nb_sec, seed=617),
        "v91_vs_Abl3_CusumMax10_mcell_async": paired_dual_stats_v75([gen_raw["multicell_ici_surge"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs_all], [gen_raw["multicell_ici_surge"]["Abl3_CusumMax10"][ss]["async"] for ss in sd_strs_all], n_boot=nb_sec, seed=618),
    }

    variance_decomp = {}
    for anm, srec in cpp_sync_res.items():
        py_sla = gen_summary["eesm_bler20"][anm]["sla"]["mean"]
        syn_sla = srec["cpp17_sync_sla"]
        ind_sla = cpp_results["cpp_16ue_eesm_bler20"][anm]["met"]
        variance_decomp[anm] = {
            "python_eesm_sla": round(py_sla, 6),
            "cpp17_sync_realization_sla": round(syn_sla, 6),
            "cpp17_indep_splitmix64_sla": round(ind_sla, 6),
            "stack_mechanics_delta_pp": round((syn_sla - py_sla) * 100.0, 2),
            "prng_realization_delta_pp": round((ind_sla - syn_sla) * 100.0, 2),
        }

    n_ep = len(eps)
    cp_bounds = {
        "n_independent_episodes": n_ep,
        "two_sided_95_lb_ep_pct": round(clopper_pearson_zero_failure_lb(n_ep, 0.05, True) * 100.0, 2),
        "one_sided_95_lb_ep_pct": round(clopper_pearson_zero_failure_lb(n_ep, 0.05, False) * 100.0, 2),
        "n_episode_subregimes_3x": 3 * n_ep,
        "two_sided_95_lb_subregime_pct": round(clopper_pearson_zero_failure_lb(3 * n_ep, 0.05, True) * 100.0, 2),
    }

    qmix_cf_rates = [qmix_cf_by_seed[sd] for sd in seeds]
    summary_doc = {
        "version": "v9_1_predvq_cert19_final_20261208",
        "slice": f"{split_nm}[{eps[0]}..{eps[-1]}]",
        "n_episodes": n_ep,
        "allow_cert": allow_cert,
        "protocol_sha256": prot_sha,
        "prior_locks_verified": locks,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "arch": asdict(V91_FROZEN_ARCH),
        "cluster_valid_clopper_pearson_bounds": cp_bounds,
        "primary_confirmatory_family_holm_m6": {
            "family_size_m": len(conf_m6),
            "n_passed": n_conf_pass,
            "ALL_V9_1_CERT19_CONFIRMATORY_PASS": (n_conf_pass == len(conf_m6)),
            "hypotheses": conf_m6,
        },
        "secondary_head_to_head": secondary_h2h,
        "qmix_5s_fullshell_cf_override_cert19": {
            "mean_pct": round(sum(qmix_cf_rates) / len(qmix_cf_rates) * 100.0, 2),
            "per_seed_pct": [round(x * 100.0, 2) for x in qmix_cf_rates],
        },
        "panel_a_cert19_16ue": panel_a,
        "panel_b_cert19_multi_timing": timing_summary,
        "panel_c_cert19_generalization_11regimes": gen_summary,
        "panel_c_dual_boundary_ledger": boundaries_dual,
        "panel_d_cpp17_7regimes": cpp_results,
        "panel_d_eesm_bler20_variance_decomposition": variance_decomp,
        "cross_language_parity_5arms": cpp_parity_res,
    }

    write_json(details_p, {"ind_r_by": ind_r_by, "sh_r_by": sh_r_by, "gen_raw": gen_raw, "timing_raw": timing_raw})
    write_json(summary_p, summary_doc)
    write_json(receipt_p, {
        "status": "COMPLETED_ONCE",
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "slice": f"{split_nm}[{eps[0]}..{eps[-1]}]",
        "n_episodes": n_ep,
        "allow_cert": allow_cert,
        "protocol_sha256": prot_sha,
        "summary_sha256": sha256_file(summary_p),
    })

    if not smoke_mode:
        lock_files = {
            p.as_posix(): sha256_file(p)
            for p in (
                Path("r20_6g_tsn/std_rl/v9_1_predvq_core.py"),
                Path("r20_6g_tsn/std_rl/v9_1_baselines_and_c99.py"),
                Path("r20_6g_tsn/std_rl/v9_1_cert19_study.py"),
                REL_C99_V9_HDR,
                REL_C99_V9_SRC,
                REL_CPP_V91_SRC,
                V91_STAGE1_BUNDLE,
                V91_STAGE2_BUNDLE,
                CERT19_PROTOCOL_PATH,
                details_p,
                summary_p,
                receipt_p,
            )
        }
        write_json(lock_p, {
            "version": "v9_1_predvq_cert19_final_20261208",
            "prior_locks_verified": locks["total_all_prior"],
            "cert19_locks": len(lock_files),
            "files": lock_files,
        })

    print(
        f"[V9.1 CERT19 {'SMOKE' if smoke_mode else 'BLIND ONE-SHOT'} COMPLETE] wall={summary_doc['wall_seconds']}s "
        f"Holm_m6={n_conf_pass}/{len(conf_m6)} ALL={n_conf_pass == len(conf_m6)} "
        f"NomSLA={panel_a['PredVQ_v9_1_Adapt']['nom_sla']['mean']*100:.2f}% "
        f"NomAsy={panel_a['PredVQ_v9_1_Adapt']['nom_async']['mean']*100:.2f}% "
        f"3Str={panel_a['PredVQ_v9_1_Adapt']['stress3_sla']['mean']*100:.2f}% "
        f"Tight={panel_a['PredVQ_v9_1_Adapt']['tighten_sla']['mean']*100:.2f}%",
        flush=True,
    )
    return summary_doc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-smoke", action="store_true")
    ap.add_argument("--freeze-protocol", action="store_true")
    ap.add_argument("--execute-cert19-once", action="store_true")
    ap.add_argument("--workers", type=int, default=56)
    args = ap.parse_args()
    if args.dry_run_smoke:
        with tempfile.TemporaryDirectory() as td:
            execute_cert19_oneshot(workers=args.workers, smoke_dir=Path(td))
            print("CERT19_DRY_RUN_SMOKE_PASS", flush=True)
    elif args.freeze_protocol:
        res = freeze_cert19_protocol()
        print(json.dumps(res, indent=2))
    elif args.execute_cert19_once:
        execute_cert19_oneshot(workers=args.workers)
    else:
        ap.error("Specify --dry-run-smoke, --freeze-protocol, or --execute-cert19-once")


if __name__ == "__main__":
    main()
