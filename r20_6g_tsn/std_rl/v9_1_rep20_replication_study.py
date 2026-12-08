r"""v9.1 Pre-Registered Fresh Independent Replication Study (`REP20 = cert[4000..4103]`, `N = 104`, `10` seeds).

Strictly zero-modification, zero-retraining independent confirmatory replication:
  1. ZERO edits to ANY locked file across `v4..v9.1-dev` (`351/351`), `CERT19` (`12/12`), and
     `DEV64` red-team fortification (`2/2`) — ALL `365/365` prior SHA-256 locks verified untouched.
  2. ZERO code, weight, or hyperparameter modifications to `PredVQ-RL v9.1` or any baseline:
     100% reuses frozen `v9_1_stage2_10seeds.json`, `v8_stage2_multiscale_pareto_10seeds.json`,
     `v7_oarc_v5_train160_tuned_rules_and_bnb_v2.json`, C99 kernel (`predvq_native_kernel_v9.c`),
     and C++17 stack (`indep_nr_tsn_stack_sim_v9_1.cpp`).
  3. Evaluates a completely fresh, disjoint episode domain `REP20 = cert[4000..4103]` (`N = 104`)
     via `SeedSplitConfig(cert_episodes=(2000, 4104))` without touching locked `config.py`.
  4. Pre-registers a fresh-slice primary confirmatory family (`Global Holm-Bonferroni m = 5, FWER <= 0.05`,
     10,000 clustered bootstrap draws) that elevates the strongest equal-pool baseline (`PredVQ-equipped
     Linear-46 CEM-RL`) into the primary confirmatory family alongside `NoVQ`, `Tight 99/95`, and `EESM-Nom`:
       - `R1_VQ_Stress3_vs_NoVQ6`: `PredVQ_v9_1_Adapt` > equal-pool `NoVQ_v9_1_lam6.0` on `3-Stress SLA`
       - `R2_Nonlinear_Async_vs_Linear46`: `PredVQ_v9_1_Adapt` > `LinearIdxV91_46p` on `Nominal Async`
       - `R3_Nonlinear_Stress3_vs_Linear46`: `PredVQ_v9_1_Adapt` > `LinearIdxV91_46p` on `3-Stress SLA`
       - `R4_Tight9995_vs_PriorGen`: `PredVQ_v9_1_Adapt` > `PredVQ_v8_Adapt` (`Prior-Gen`) on `Tight 99/95 SLA`
       - `R5_EESM_Nom_vs_PriorGen`: `PredVQ_v9_1_Adapt` > `PredVQ_v8_Adapt` (`Prior-Gen`) on Python `EESM-Nom Async`
  5. Transparently computes and records pre-registered secondary diagnostics (`Adapt vs s0`, `vs Prior-Gen`
     on Nominal Async / 3-Stress / Python `EESM-BLER20`, `vs 1-Batch B&B`, `vs PureVQDPP`, `FinalIter`,
     10-seed cross-seed SD/min, and standalone 7-regime C++17 + `EESM-BLER20` sync decomposition)
     under an irreversible ONE-SHOT execution lock (`EXECUTION_RECEIPT_REP20.json`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import (
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import _apply_holm_inplace
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, _run_c8_regime_eps
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10, IN_DIST_REGIMES
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import (
    _mat_ind,
    _mat_shift,
    _mat_stress3,
    _rollout_slip_counts_ind,
    clustered_mean_ci95,
)
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel
from r20_6g_tsn.std_rl.v7_4_core_and_baselines import FixedPLCPriorityPureVQDPPPolicy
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
    V8_STAGE2_BUNDLE,
    _run_episode_indep_eesm_v8,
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
from r20_6g_tsn.std_rl.v9_1_cert19_study import (
    CERT19_LOCK_PATH,
    REL_C99_V9_HDR,
    REL_C99_V9_SRC,
    REL_CPP_V91_SRC,
    verify_all_351_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH, V91_STAGE2_BUNDLE
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import compile_v9_c99_kernel

# Fresh disjoint blind replication slice `REP20 = cert[4000..4103]` (`N = 104`, i.i.d. SHA-256 / SplitMix64)
REP20_EPISODES: Tuple[int, ...] = tuple(range(4000, 4104))
REP20_SEED_CFG: SeedSplitConfig = SeedSplitConfig(cert_episodes=(2000, 4104))

REP20_OUT_DIR = Path("r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208")
REP20_PROTOCOL_PATH = REP20_OUT_DIR / "PROTOCOL_REP20_LOCKED.md"
REP20_DETAILS_PATH = REP20_OUT_DIR / "v9_1_rep20_full_details.json"
REP20_SUMMARY_PATH = REP20_OUT_DIR / "summary_v9_1_rep20.json"
REP20_RECEIPT_PATH = REP20_OUT_DIR / "EXECUTION_RECEIPT_REP20.json"
REP20_LOCK_PATH = REP20_OUT_DIR / "V9_1_REP20_SHA256_LOCK.json"

FORT_LOCK_PATH = Path("r20_6g_tsn/artifacts/v9_1_redteam_fortification_20261208/V9_1_FORTIFICATION_SHA256_LOCK.json")


def verify_all_365_prior_locks_untouched() -> Dict[str, int]:
    """Verify all `351` pre-CERT19 + `12` CERT19 + `2` DEV64 fortification locks (`365/365`)."""
    base = verify_all_351_prior_locks_untouched()
    out = dict(base)
    for tag, lp, exp_n in (("v9_1_cert19", CERT19_LOCK_PATH, 12), ("v9_1_fort_dev64", FORT_LOCK_PATH, 2)):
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
    out["total_all_prior"] = base["total_all_prior"] + out["v9_1_cert19"] + out["v9_1_fort_dev64"]
    if out["total_all_prior"] != 365:
        raise RuntimeError(f"Expected 365 total prior locks, got {out}")
    return out


def _required_rep20_pre_lock_inputs() -> Tuple[Path, ...]:
    return (
        Path("r20_6g_tsn/std_rl/v9_1_predvq_core.py"),
        Path("r20_6g_tsn/std_rl/v9_1_baselines_and_c99.py"),
        Path("r20_6g_tsn/std_rl/v9_1_rep20_replication_study.py"),
        REL_C99_V9_HDR,
        REL_C99_V9_SRC,
        REL_CPP_V91_SRC,
        V91_STAGE2_BUNDLE,
        V8_STAGE2_BUNDLE,
        V7_OARCV5_RULES,
    )


def freeze_rep20_protocol() -> dict:
    locks = verify_all_365_prior_locks_untouched()
    for out_p in (REP20_DETAILS_PATH, REP20_SUMMARY_PATH, REP20_RECEIPT_PATH, REP20_LOCK_PATH):
        if out_p.exists():
            raise RuntimeError(f"Pre-registration violated: {out_p} already exists before REP20 protocol freeze!")
    hashes = {p.as_posix(): sha256_file(p) for p in _required_rep20_pre_lock_inputs()}
    lines = [
        "# Pre-Registered Fresh Independent One-Shot Replication Protocol (`v9.1` — `REP20 = cert[4000..4103]`, `N = 104`)",
        "",
        f"- **UTC Timestamp Locked**: `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "- **Target Fresh Independent Slice**: `REP20 = cert[4000..4103]` (`split='cert'`, `N = 104` completely virgin orthogonal episodes; `SeedSplitConfig(cert_episodes=(2000, 4104))`; ZERO overlap with `train[0..999]`, `dev[1000..1999]`, retired `cert[2000..2999]`, or `CERT19 = cert[3000..3103]`).",
        "- **Zero-Modification & Zero-Retraining Guarantee**:",
        "  - Reuses the exact frozen `PredVQ-RL v9.1` 10-seed weights (`v9_1_stage2_10seeds.json`), frozen `Prior-Gen v8` 10-seed weights (`v8_stage2_multiscale_pareto_10seeds.json`), frozen `LinearIdxV91_46p` & `NoVQ_v9_1_lam6.0` checkpoints, frozen ISO C99 kernel (`predvq_native_kernel_v9.c`), and frozen C++17 stack (`indep_nr_tsn_stack_sim_v9_1.cpp`) with **0 code/weight/hyperparameter modifications**.",
        "  - Explicitly authorized by project owner (Option B) solely to provide an independent, zero-adaptation fresh-slice confirmatory replication controlling true fresh-slice FWER <= 0.05 without iterative selection.",
        "  - **Binding Honest-Reporting Rule**: Once executed, ALL primary (`R1..R5`) and secondary (`S1..S8`, C++17) outcomes MUST be reported transparently and permanently locked regardless of direction or significance.",
        "- **One-Shot Execution Guarantee**: Guarded by empty-receipt lock (`EXECUTION_RECEIPT_REP20.json`); ZERO re-runs or parameter changes allowed on `cert[4000..4103]`.",
        f"- **Prior Locks Verified Untouched**: `{json.dumps(locks)}`",
        f"- **Frozen Architecture (`V91_FROZEN_ARCH`)**: `{json.dumps(asdict(V91_FROZEN_ARCH))}`",
        "",
        "## Pre-Registered Primary Replication Family (`Global Holm-Bonferroni m = 5, FWER <= 0.05`, 10,000 Clustered Bootstrap Draws)",
        "",
        "1. `R1_VQ_Stress3_vs_NoVQ6`: `PredVQ_v9_1_Adapt` > equal-pool `NoVQ_v9_1_lam6.0` on `3-Stress SLA`;",
        "2. `R2_Nonlinear_Async_vs_Linear46`: `PredVQ_v9_1_Adapt` > equal-pool `PredVQ-equipped LinearIdxV91_46p` on `Nominal Async`;",
        "3. `R3_Nonlinear_Stress3_vs_Linear46`: `PredVQ_v9_1_Adapt` > equal-pool `PredVQ-equipped LinearIdxV91_46p` on `3-Stress SLA`;",
        "4. `R4_Tight9995_vs_PriorGen`: `PredVQ_v9_1_Adapt` > frozen `PredVQ_v8_Adapt` (`Prior-Gen`) on `Tight 99/95 SLA`;",
        "5. `R5_EESM_Nom_vs_PriorGen`: `PredVQ_v9_1_Adapt` > frozen `PredVQ_v8_Adapt` (`Prior-Gen`) on Python `6-Subband EESM-Nom Async`.",
        "",
        "## Pre-Registered Secondary Replication Diagnostics (Reported Unconditionally)",
        "",
        "- `S1_Adapt_vs_s0_Stress3`: `PredVQ_v9_1_Adapt` vs `PredVQ_v9_1_s0.00` on `3-Stress SLA`;",
        "- `S2_v91_vs_PriorGen_Stress3`: `PredVQ_v9_1_Adapt` vs `PredVQ_v8_Adapt` on `3-Stress SLA` (honest check of 3/4-robust incremental gain);",
        "- `S3_v91_vs_PriorGen_NomAsync`: `PredVQ_v9_1_Adapt` vs `PredVQ_v8_Adapt` on `Nominal Async` (parity check);",
        "- `S4_v91_vs_PriorGen_EESM_BLER20`: `PredVQ_v9_1_Adapt` vs `PredVQ_v8_Adapt` on Python `6-Subband EESM-BLER20` SLA & Async;",
        "- `S5_v91_vs_BnB`: `PredVQ_v9_1_Adapt` vs `CausalExact1Batch_BnB_v2` on Nominal Async, 3-Stress SLA, Tight SLA, and Python `EESM-Nom`;",
        "- `S6_v91_vs_NoVQ6_NomAsync` & `S7_v91_vs_Linear46_Tight` & `S8_v91_vs_PureVQDPP_NomAsync`;",
        "- `PredVQ_v9_1_FinalIter` (no early stopping) + 10-seed cross-seed SD/min/max on `PredVQ_v9_1_Adapt`;",
        "- Standalone C++17 `7`-regime stack (`ep_start=4000, ep_count=104`) + synchronized `EESM-BLER20` stack/PRNG split + `0/240` parity.",
        "",
        "## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)",
        "",
    ] + [f"- `{k}`: `{v}`" for k, v in hashes.items()]
    REP20_OUT_DIR.mkdir(parents=True, exist_ok=True)
    REP20_PROTOCOL_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"protocol_path": REP20_PROTOCOL_PATH.as_posix(), "protocol_sha256": sha256_file(REP20_PROTOCOL_PATH), "inputs": hashes}


def verify_rep20_pre_exec_hashes() -> str:
    txt = REP20_PROTOCOL_PATH.read_text(encoding="utf-8")
    for p in _required_rep20_pre_lock_inputs():
        cur = sha256_file(p)
        if f"- `{p.as_posix()}`: `{cur}`" not in txt:
            raise RuntimeError(f"Post-lock modification detected for {p.as_posix()} against {REP20_PROTOCOL_PATH}!")
    return sha256_file(REP20_PROTOCOL_PATH)


def _load_rep20_bundles() -> dict:
    return {
        "v91_s2": json.loads(V91_STAGE2_BUNDLE.read_text(encoding="utf-8")),
        "v8_s2": json.loads(V8_STAGE2_BUNDLE.read_text(encoding="utf-8")),
        "v7_rules": json.loads(V7_OARCV5_RULES.read_text(encoding="utf-8")),
    }


def _make_rep20_policy(arm: str, seed: int, bundles: dict):
    ss = str(seed)
    b91 = bundles["v91_s2"]["checkpoints_best_val"]
    f91 = bundles["v91_s2"]["checkpoints_final_iter"]
    v8b = bundles["v8_s2"]["checkpoints_best_val"]

    if arm == "PredVQ_v9_1_Adapt":
        return PredVQv91NativeC99Policy(b91["predvq_v9_1"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
    if arm == "PredVQ_v9_1_FinalIter":
        return PredVQv91NativeC99Policy(f91["predvq_v9_1"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
    if arm == "PredVQ_v9_1_s0.00":
        return PredVQv91NativeC99Policy(b91["predvq_v9_1"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=0.0, arch=V91_FROZEN_ARCH)
    if arm == "NoVQ_v9_1_lam6.0":
        return PredVQv91NativeC99Policy(b91["novq_v9_1_lam6.0"][ss], name=f"{arm}_s{seed}", mode="no_vq", fixed_risk_s=0.0, arch=V91_FROZEN_ARCH, enable_la_vq_term=False)
    if arm == "LinearIdxV91_46p":
        return LinearIdxV91Policy(bundles["v91_s2"]["linear_v9_1_46p_checkpoints"][ss], name=f"{arm}_s{seed}", arch=V91_FROZEN_ARCH)
    if arm == "HardPLC_PredVQ_v9_1":
        return HardPLCPredVQHybridV91Policy(b91["predvq_v9_1"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
    if arm == "PredVQ_v8_Adapt":
        return PredVQv8NativeC99Policy(v8b["predvq_ms"][ss], name=f"{arm}_s{seed}", mode="pred_vq", fixed_risk_s=None)
    if arm == "FixedPLCPrio_PureVQDPP":
        return FixedPLCPriorityPureVQDPPPolicy(bundles["v7_rules"]["best_vqdpp"]["params"], name=arm, r_stress=5)
    if arm == "CausalExact1Batch_BnB_v2":
        return CausalExact1BatchBnBv2Policy(name=arm, r_stress=5)
    raise ValueError(f"Unknown REP20 arm={arm!r}")


def _rep20_main_worker(args):
    arm, sd, pol, shift_rgs, split_nm, eps, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = REP20_SEED_CFG
    ind_rows = []
    for rg in IN_DIST_REGIMES:
        _, rows = _run_c8_regime_eps(rg, pol, split_nm, eps, allow_cert, base_cfg, seed_cfg)
        ind_rows.extend(rows)
    sh_rows: Dict[str, List[dict]] = {}
    for rg in shift_rgs:
        _, rows = _run_c8_regime_eps(rg, pol, split_nm, eps, allow_cert, base_cfg, seed_cfg)
        sh_rows[rg] = rows
    return arm, sd, ind_rows, sh_rows


def _rep20_eesm_worker(args) -> Tuple[str, str, int, List[float], List[float], List[float]]:
    scen, arm, sd, pol, split_nm, eps, allow_cert = args
    sc = REP20_SEED_CFG
    mm = {"eesm_nom": "eesm_nom", "eesm_bler20": "eesm_bler20"}
    mets, asys, prbs = [], [], []
    for ep in eps:
        ce, che = make_indep_eesm_cfg_and_channel(mm[scen], split_nm, ep)
        r = _run_episode_indep_eesm_v8(split_nm, ep, ce, pol, sc, che, allow_cert)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        asys.append(float(r.class_timely_rate["async_event"]))
        prbs.append(float(r.prb_utilization))
    return scen, arm, sd, mets, asys, prbs


def _rep20_cpp_worker(args):
    rg_nm, pol_specs, out_str, ep_s, ep_c, sync_str = args
    doc = run_standalone_cpp17_stack_v91(
        pol_specs, Path(out_str), ep_start=ep_s, ep_count=ep_c, regime=rg_nm,
        sync_episodes_path=(Path(sync_str) if sync_str else None),
    )
    return rg_nm, doc["results"]


def _make_cpp_rep20_specs(bundles: dict, seeds: Sequence[int]) -> List[dict]:
    b91 = bundles["v91_s2"]["checkpoints_best_val"]
    v8b = bundles["v8_s2"]["checkpoints_best_val"]
    hv = v91_hyper_vector(V91_FROZEN_ARCH)
    specs: List[dict] = []
    for sd in seeds:
        ss = str(sd)
        specs.append({"arm": "PredVQ_v9_1_Adapt", "seed": sd, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91["predvq_v9_1"][ss], "hyper": hv})
        specs.append({"arm": "PredVQ_v9_1_s0.00", "seed": sd, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": 0.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91["predvq_v9_1"][ss], "hyper": hv})
        specs.append({"arm": "LinearIdxV91_46p", "seed": sd, "kind": "linear_idx_v9_1", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": bundles["v91_s2"]["linear_v9_1_46p_checkpoints"][ss], "hyper": hv})
        specs.append({"arm": "HardPLC_PredVQ_v9_1", "seed": sd, "kind": "hard_plc_predvq_v9_1", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91["predvq_v9_1"][ss], "hyper": hv})
        specs.append({"arm": "NoVQ_v9_1_lam6.0", "seed": sd, "kind": "predvq_v9_1_mlp", "mode_code": 2, "mask_class_id": 1, "use_vq": False, "fixed_risk_s": 0.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": b91["novq_v9_1_lam6.0"][ss], "hyper": hv})
        specs.append({"arm": "PredVQ_v8_Adapt", "seed": sd, "kind": "predvq_v8_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": 0.15, "theta": v8b["predvq_ms"][ss]})
    specs.append({"arm": "CausalExact1Batch_BnB_v2", "seed": 11, "kind": "causal_exact_1batch_bnb", "use_vq": True, "r_min": 3, "r_stress": 5, "hyper": [24.0, 4.5, 1.10, 0.16, 0.28, 0.25, 6.5, 3.0, 2.5]})
    return specs


def _seed_dispersion_stats(vals_pct: List[float]) -> dict:
    n = len(vals_pct)
    m = sum(vals_pct) / max(1, n)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals_pct) / max(1, n - 1)) if n > 1 else 0.0
    return {
        "mean_pct": round(m, 2),
        "sd_pp": round(sd, 2),
        "min_pct": round(min(vals_pct), 2),
        "max_pct": round(max(vals_pct), 2),
        "per_seed_pct": [round(v, 2) for v in vals_pct],
    }


def _rollout_fail_counts_shift(sh_by_sd: Dict[str, dict], regimes: Sequence[str]) -> Tuple[int, int]:
    fails, tot = 0, 0
    for rows_by_rg in sh_by_sd.values():
        for rg in regimes:
            for r in rows_by_rg[rg]:
                tot += 1
                if not r.get("all_protected_slas_met", r.get("met", 0)):
                    fails += 1
    return fails, tot


def execute_rep20_oneshot(workers: int = 58, smoke_dir: Optional[Path] = None) -> dict:
    """Execute pre-registered ONE-SHOT independent replication on `REP20 = cert[4000..4103]` (`N = 104`, 10 seeds)."""
    t0 = time.perf_counter()
    smoke_mode = smoke_dir is not None
    out_dir = smoke_dir if smoke_dir is not None else REP20_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    locks = verify_all_365_prior_locks_untouched()
    prot_sha = "SMOKE_DRY_RUN" if smoke_mode else verify_rep20_pre_exec_hashes()

    receipt_p = out_dir / REP20_RECEIPT_PATH.name
    details_p = out_dir / REP20_DETAILS_PATH.name
    summary_p = out_dir / REP20_SUMMARY_PATH.name
    lock_p = out_dir / REP20_LOCK_PATH.name

    if not smoke_mode:
        if receipt_p.exists():
            raise RuntimeError(f"ONE-SHOT GUARD TRIGGERED: {receipt_p} already exists! Refusing to re-run REP20!")
        write_json(receipt_p, {
            "status": "STARTED",
            "utc_started": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "slice": "cert[4000..4103]",
            "n_episodes": len(REP20_EPISODES),
            "allow_cert": True,
            "protocol_sha256": prot_sha,
        })

    bundles = _load_rep20_bundles()
    seeds = list(E3_SEEDS_10[:2] if smoke_mode else E3_SEEDS_10)
    split_nm = "train" if smoke_mode else "cert"
    allow_cert = not smoke_mode
    eps: Tuple[int, ...] = (0, 1, 2, 3) if smoke_mode else REP20_EPISODES

    main_arms: List[Tuple[str, List[int]]] = [
        ("PredVQ_v9_1_Adapt", seeds),
        ("PredVQ_v9_1_FinalIter", seeds),
        ("PredVQ_v9_1_s0.00", seeds),
        ("PredVQ_v8_Adapt", seeds),
        ("LinearIdxV91_46p", seeds),
        ("NoVQ_v9_1_lam6.0", seeds),
        ("CausalExact1Batch_BnB_v2", [11]),
        ("FixedPLCPrio_PureVQDPP", [11]),
    ]
    eesm_arms_nom: List[Tuple[str, List[int]]] = [
        ("PredVQ_v9_1_Adapt", seeds),
        ("PredVQ_v8_Adapt", seeds),
        ("LinearIdxV91_46p", seeds),
        ("NoVQ_v9_1_lam6.0", seeds),
        ("CausalExact1Batch_BnB_v2", [11]),
    ]
    eesm_arms_bler20: List[Tuple[str, List[int]]] = [
        ("PredVQ_v9_1_Adapt", seeds),
        ("PredVQ_v8_Adapt", seeds),
        ("LinearIdxV91_46p", seeds),
        ("NoVQ_v9_1_lam6.0", seeds),
    ]

    compile_v9_c99_kernel()
    compile_v91_cpp_stack()
    cpp_specs = _make_cpp_rep20_specs(bundles, seeds)
    parity_specs = []
    for want_arm in ("PredVQ_v9_1_Adapt", "LinearIdxV91_46p", "HardPLC_PredVQ_v9_1", "NoVQ_v9_1_lam6.0", "CausalExact1Batch_BnB_v2"):
        sp = next(x for x in cpp_specs if x["arm"] == want_arm and x["seed"] == 11)
        parity_specs.append((sp, _make_rep20_policy(want_arm, 11, bundles)))
    with tempfile.TemporaryDirectory() as td_par:
        cpp_parity_res = verify_cross_language_grant_parity_v91(
            parity_specs, Path(td_par), arch=V91_FROZEN_ARCH, n_snapshots=(12 if smoke_mode else 48)
        )
    sync_path = out_dir / "tmp_sync_eesm_bler20_rep20.json"
    export_python_sync_episodes_for_cpp_v8(split_nm, eps, "eesm_bler20", sync_path, num_ues=16, allow_cert=allow_cert)

    print(
        f"[V9.1 REP20 {'SMOKE' if smoke_mode else 'FRESH REPLICATION ONE-SHOT'}] Parity verified "
        f"(mismatches={cpp_parity_res['total_mismatches']}/{cpp_parity_res['n_snapshots']*cpp_parity_res['n_arms_tested']}). "
        f"Launching eval on {split_nm}[{eps[0]}..{eps[-1]}] (N={len(eps)}) across {workers} workers...",
        flush=True,
    )

    ind_r_by: Dict[str, Dict[str, list]] = {}
    sh_r_by: Dict[str, Dict[str, dict]] = {}
    eesm_raw: Dict[str, Dict[str, Dict[str, dict]]] = {"eesm_nom": {}, "eesm_bler20": {}}
    cpp_results: Dict[str, dict] = {}
    cpp_sync_res: dict = {}

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        f_main = {}
        for arm, s_list in main_arms:
            for sd in s_list:
                pol = _make_rep20_policy(arm, sd, bundles)
                f_main[pool.submit(_rep20_main_worker, (arm, sd, pol, C8_SHIFTS, split_nm, eps, allow_cert))] = (arm, sd)

        f_eesm = {}
        for scen, arm_list in (("eesm_nom", eesm_arms_nom), ("eesm_bler20", eesm_arms_bler20)):
            for arm, s_list in arm_list:
                for sd in s_list:
                    pol = _make_rep20_policy(arm, sd, bundles)
                    f_eesm[pool.submit(_rep20_eesm_worker, (scen, arm, sd, pol, split_nm, eps, allow_cert))] = (scen, arm, sd)

        f_cpp = {}
        for rg_nm in CPP_V8_REGIMES_7:
            out_p = out_dir / f"tmp_cpp_r20_{rg_nm}.json"
            f_cpp[pool.submit(_rep20_cpp_worker, (rg_nm, cpp_specs, str(out_p), int(eps[0]), len(eps), None))] = rg_nm
        out_sync = out_dir / "tmp_cpp_r20_sync_eesm_bler20.json"
        sync_specs = [
            c for c in cpp_specs
            if c["arm"] in ("PredVQ_v9_1_Adapt", "PredVQ_v8_Adapt", "LinearIdxV91_46p", "HardPLC_PredVQ_v9_1", "NoVQ_v9_1_lam6.0")
        ]
        f_cpp_sync = pool.submit(_rep20_cpp_worker, ("cpp_16ue_eesm_bler20", sync_specs, str(out_sync), int(eps[0]), len(eps), str(sync_path)))

        for f in as_completed(f_main):
            arm, sd, ir, sr = f.result()
            ind_r_by.setdefault(arm, {})[str(sd)] = ir
            sh_r_by.setdefault(arm, {})[str(sd)] = sr
        print(f"  [DONE] Main 16-UE + 3-Stress + Tight ({len(f_main)} jobs) in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_eesm):
            scen, arm, sd, ms, asys, prbs = f.result()
            eesm_raw[scen].setdefault(arm, {})[str(sd)] = {"sla": ms, "async": asys, "prb": prbs}
        print(f"  [DONE] 6-Subband Python EESM ({len(f_eesm)} jobs) in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_cpp):
            rg_nm, rows = f.result()
            by_a: Dict[str, List[dict]] = {}
            for r in rows:
                by_a.setdefault(r["arm"], []).append(r["agg"])
            agg_rg: Dict[str, dict] = {}
            for anm, al in by_a.items():
                agg_rg[anm] = {
                    "n_seeds": len(al),
                    "met": round(sum(x["met"] for x in al) / len(al), 6),
                    "async_timely": round(sum(x["async"] for x in al) / len(al), 6),
                    "wue": round(sum(x["wue"] for x in al) / len(al), 6),
                    "prb": round(sum(x["prb"] for x in al) / len(al), 6),
                    "emp_init_bler": round(sum(x["emp_init_bler"] for x in al) / len(al), 6),
                    "pre_la_init_bler": round(sum(x.get("pre_la_init_bler", x["emp_init_bler"]) for x in al) / len(al), 6),
                }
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
        print(f"  [DONE] Standalone C++17 7-Regime + Sync Split in {time.perf_counter()-t0:.1f}s", flush=True)

    sync_path.unlink(missing_ok=True)
    for rg_nm in CPP_V8_REGIMES_7:
        (out_dir / f"tmp_cpp_r20_{rg_nm}.json").unlink(missing_ok=True)
    out_sync.unlink(missing_ok=True)

    panel_a: Dict[str, dict] = {}
    for arm, s_list in main_arms:
        slips, tot_roll = _rollout_slip_counts_ind(ind_r_by[arm])
        s3_fail, s3_tot = _rollout_fail_counts_shift(sh_r_by[arm], C5_STRESS_3)
        ti_fail, ti_tot = _rollout_fail_counts_shift(sh_r_by[arm], ("ood_sla_tighten_pure",))
        panel_a[arm] = {
            "n_seeds": len(s_list),
            "nom_sla": clustered_mean_ci95(_mat_ind(ind_r_by[arm], eps, "met"), seed=1201),
            "nom_violations": int(slips),
            "nom_total_rollouts": int(tot_roll),
            "nom_async": clustered_mean_ci95(_mat_ind(ind_r_by[arm], eps, "async"), seed=1202),
            "nom_wue": clustered_mean_ci95(_mat_ind(ind_r_by[arm], eps, "wue"), seed=1203),
            "stress3_sla": clustered_mean_ci95(_mat_stress3(sh_r_by[arm]), seed=1204),
            "stress3_failures": int(s3_fail),
            "stress3_total_rollouts": int(s3_tot),
            "bler20_sla": clustered_mean_ci95(_mat_shift(sh_r_by[arm], C5_STRESS_3[0], "met"), seed=1206),
            "olla_sla": clustered_mean_ci95(_mat_shift(sh_r_by[arm], C5_STRESS_3[1], "met"), seed=1207),
            "recov10s_sla": clustered_mean_ci95(_mat_shift(sh_r_by[arm], C5_STRESS_3[2], "met"), seed=1208),
            "tighten_sla": clustered_mean_ci95(_mat_shift(sh_r_by[arm], "ood_sla_tighten_pure", "met"), seed=1209),
            "tighten_failures": int(ti_fail),
            "tighten_total_rollouts": int(ti_tot),
            "tighten_async": clustered_mean_ci95(_mat_shift(sh_r_by[arm], "ood_sla_tighten_pure", "async"), seed=1210),
        }

    # Cross-seed dispersion for PredVQ_v9_1_Adapt
    sd_strs = [str(s) for s in seeds]
    adapt_seed_disp = {
        "nom_sla": _seed_dispersion_stats([sum(r["met"] for r in ind_r_by["PredVQ_v9_1_Adapt"][ss]) / len(ind_r_by["PredVQ_v9_1_Adapt"][ss]) * 100.0 for ss in sd_strs]),
        "nom_async": _seed_dispersion_stats([sum(r["async"] for r in ind_r_by["PredVQ_v9_1_Adapt"][ss]) / len(ind_r_by["PredVQ_v9_1_Adapt"][ss]) * 100.0 for ss in sd_strs]),
        "stress3_sla": _seed_dispersion_stats([
            sum(r["met"] for rg in C5_STRESS_3 for r in sh_r_by["PredVQ_v9_1_Adapt"][ss][rg])
            / (3 * len(eps)) * 100.0
            for ss in sd_strs
        ]),
        "tighten_sla": _seed_dispersion_stats([
            sum(r["met"] for r in sh_r_by["PredVQ_v9_1_Adapt"][ss]["ood_sla_tighten_pure"])
            / len(eps) * 100.0
            for ss in sd_strs
        ]),
    }

    eesm_summary: Dict[str, dict] = {}
    for scen, arm_list in (("eesm_nom", eesm_arms_nom), ("eesm_bler20", eesm_arms_bler20)):
        gs = {}
        for arm, s_list in arm_list:
            ss_l = [str(s) for s in s_list]
            gs[arm] = {
                "n_seeds": len(s_list),
                "sla": clustered_mean_ci95([eesm_raw[scen][arm][ss]["sla"] for ss in ss_l], seed=1301),
                "async_timely": clustered_mean_ci95([eesm_raw[scen][arm][ss]["async"] for ss in ss_l], seed=1302),
                "prb_util": clustered_mean_ci95([eesm_raw[scen][arm][ss]["prb"] for ss in ss_l], seed=1303),
            }
        eesm_summary[scen] = gs

    nb_primary = 500 if smoke_mode else 10000
    nb_sec = 400 if smoke_mode else 8000

    # Pre-Registered Primary Replication Family: Global Holm-Bonferroni (`m = 5`, `FWER <= 0.05`)
    conf_m5 = {
        "R1_VQ_Stress3_vs_NoVQ6": paired_dual_stats_v75(
            _mat_stress3(sh_r_by["PredVQ_v9_1_Adapt"]),
            _mat_stress3(sh_r_by["NoVQ_v9_1_lam6.0"]),
            n_boot=nb_primary, seed=1501,
        ),
        "R2_Nonlinear_Async_vs_Linear46": paired_dual_stats_v75(
            _mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"),
            _mat_ind(ind_r_by["LinearIdxV91_46p"], eps, "async"),
            n_boot=nb_primary, seed=1502,
        ),
        "R3_Nonlinear_Stress3_vs_Linear46": paired_dual_stats_v75(
            _mat_stress3(sh_r_by["PredVQ_v9_1_Adapt"]),
            _mat_stress3(sh_r_by["LinearIdxV91_46p"]),
            n_boot=nb_primary, seed=1503,
        ),
        "R4_Tight9995_vs_PriorGen": paired_dual_stats_v75(
            _mat_shift(sh_r_by["PredVQ_v9_1_Adapt"], "ood_sla_tighten_pure", "met"),
            _mat_shift(sh_r_by["PredVQ_v8_Adapt"], "ood_sla_tighten_pure", "met"),
            n_boot=nb_primary, seed=1504,
        ),
        "R5_EESM_Nom_vs_PriorGen": paired_dual_stats_v75(
            [eesm_raw["eesm_nom"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs],
            [eesm_raw["eesm_nom"]["PredVQ_v8_Adapt"][ss]["async"] for ss in sd_strs],
            n_boot=nb_primary, seed=1505,
        ),
    }
    _apply_holm_inplace(conf_m5, n_boot=nb_primary)
    n_conf_pass = sum(1 for v in conf_m5.values() if v["sig_holm_005"] and v["mean_diff"] > 0.0)

    # Pre-Registered Secondary Replication Diagnostics (unconditional honest reporting)
    secondary_h2h = {
        "S1_Adapt_vs_s0_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v9_1_Adapt"]), _mat_stress3(sh_r_by["PredVQ_v9_1_s0.00"]), n_boot=nb_sec, seed=1601),
        "S2_v91_vs_PriorGen_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v9_1_Adapt"]), _mat_stress3(sh_r_by["PredVQ_v8_Adapt"]), n_boot=nb_sec, seed=1602),
        "S3_v91_vs_PriorGen_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"), _mat_ind(ind_r_by["PredVQ_v8_Adapt"], eps, "async"), n_boot=nb_sec, seed=1603),
        "S3b_v91_vs_PriorGen_nom_wue": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "wue"), _mat_ind(ind_r_by["PredVQ_v8_Adapt"], eps, "wue"), n_boot=nb_sec, seed=1604),
        "S4_v91_vs_PriorGen_eesm_bler20_sla": paired_dual_stats_v75([eesm_raw["eesm_bler20"]["PredVQ_v9_1_Adapt"][ss]["sla"] for ss in sd_strs], [eesm_raw["eesm_bler20"]["PredVQ_v8_Adapt"][ss]["sla"] for ss in sd_strs], n_boot=nb_sec, seed=1605),
        "S4b_v91_vs_PriorGen_eesm_bler20_async": paired_dual_stats_v75([eesm_raw["eesm_bler20"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs], [eesm_raw["eesm_bler20"]["PredVQ_v8_Adapt"][ss]["async"] for ss in sd_strs], n_boot=nb_sec, seed=1606),
        "S5_v91_vs_BnB_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"), _mat_ind(ind_r_by["CausalExact1Batch_BnB_v2"], eps, "async"), n_boot=nb_sec, seed=1607),
        "S5b_v91_vs_BnB_stress3_sla": paired_dual_stats_v75(_mat_stress3(sh_r_by["PredVQ_v9_1_Adapt"]), _mat_stress3(sh_r_by["CausalExact1Batch_BnB_v2"]), n_boot=nb_sec, seed=1608),
        "S5c_v91_vs_BnB_tighten_sla": paired_dual_stats_v75(_mat_shift(sh_r_by["PredVQ_v9_1_Adapt"], "ood_sla_tighten_pure", "met"), _mat_shift(sh_r_by["CausalExact1Batch_BnB_v2"], "ood_sla_tighten_pure", "met"), n_boot=nb_sec, seed=1609),
        "S5d_v91_vs_BnB_eesm_nom_async": paired_dual_stats_v75([eesm_raw["eesm_nom"]["PredVQ_v9_1_Adapt"][ss]["async"] for ss in sd_strs], [eesm_raw["eesm_nom"]["CausalExact1Batch_BnB_v2"]["11"]["async"]], n_boot=nb_sec, seed=1610),
        "S6_v91_vs_NoVQ6_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"), _mat_ind(ind_r_by["NoVQ_v9_1_lam6.0"], eps, "async"), n_boot=nb_sec, seed=1611),
        "S7_v91_vs_Linear46_tighten_sla": paired_dual_stats_v75(_mat_shift(sh_r_by["PredVQ_v9_1_Adapt"], "ood_sla_tighten_pure", "met"), _mat_shift(sh_r_by["LinearIdxV91_46p"], "ood_sla_tighten_pure", "met"), n_boot=nb_sec, seed=1612),
        "S8_v91_vs_PureVQDPP_nom_async": paired_dual_stats_v75(_mat_ind(ind_r_by["PredVQ_v9_1_Adapt"], eps, "async"), _mat_ind(ind_r_by["FixedPLCPrio_PureVQDPP"], eps, "async"), n_boot=nb_sec, seed=1613),
    }

    variance_decomp = {}
    for anm, srec in cpp_sync_res.items():
        if anm not in eesm_summary["eesm_bler20"]:
            continue
        py_sla = eesm_summary["eesm_bler20"][anm]["sla"]["mean"]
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
        "combined_cert19_rep20_episodes": 2 * n_ep,
        "combined_two_sided_95_lb_ep_pct": round(clopper_pearson_zero_failure_lb(2 * n_ep, 0.05, True) * 100.0, 2),
        "combined_one_sided_95_lb_ep_pct": round(clopper_pearson_zero_failure_lb(2 * n_ep, 0.05, False) * 100.0, 2),
    }

    summary_doc = {
        "version": "v9_1_rep20_replication_20261208",
        "slice": f"{split_nm}[{eps[0]}..{eps[-1]}]",
        "n_episodes": n_ep,
        "allow_cert": allow_cert,
        "protocol_sha256": prot_sha,
        "prior_locks_verified": locks,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "arch": asdict(V91_FROZEN_ARCH),
        "cluster_valid_clopper_pearson_bounds": cp_bounds,
        "primary_replication_family_holm_m5": {
            "family_size_m": len(conf_m5),
            "n_passed": n_conf_pass,
            "ALL_V9_1_REP20_REPLICATION_PASS": (n_conf_pass == len(conf_m5)),
            "hypotheses": conf_m5,
        },
        "secondary_replication_diagnostics": secondary_h2h,
        "adapt_10seed_dispersion": adapt_seed_disp,
        "panel_a_rep20_16ue": panel_a,
        "panel_eesm_rep20_python": eesm_summary,
        "panel_d_rep20_cpp17_7regimes": cpp_results,
        "panel_d_rep20_eesm_bler20_variance_decomposition": variance_decomp,
        "cross_language_parity_5arms": cpp_parity_res,
    }

    write_json(details_p, {"ind_r_by": ind_r_by, "sh_r_by": sh_r_by, "eesm_raw": eesm_raw})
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
                Path("r20_6g_tsn/std_rl/v9_1_rep20_replication_study.py"),
                REP20_PROTOCOL_PATH,
                details_p,
                summary_p,
                receipt_p,
            )
        }
        write_json(lock_p, {
            "version": "v9_1_rep20_replication_20261208",
            "prior_locks_verified": locks["total_all_prior"],
            "rep20_locks": len(lock_files),
            "files": lock_files,
        })

    print(
        f"[V9.1 REP20 {'SMOKE' if smoke_mode else 'FRESH REPLICATION ONE-SHOT'} COMPLETE] "
        f"wall={summary_doc['wall_seconds']}s Holm_m5={n_conf_pass}/{len(conf_m5)} "
        f"ALL={n_conf_pass == len(conf_m5)} "
        f"NomSLA={panel_a['PredVQ_v9_1_Adapt']['nom_sla']['mean']*100:.2f}% "
        f"NomAsy={panel_a['PredVQ_v9_1_Adapt']['nom_async']['mean']*100:.2f}% "
        f"3Str={panel_a['PredVQ_v9_1_Adapt']['stress3_sla']['mean']*100:.2f}% "
        f"Tight={panel_a['PredVQ_v9_1_Adapt']['tighten_sla']['mean']*100:.2f}% "
        f"EESM-Nom={eesm_summary['eesm_nom']['PredVQ_v9_1_Adapt']['async_timely']['mean']*100:.2f}%",
        flush=True,
    )
    return summary_doc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-smoke", action="store_true")
    ap.add_argument("--freeze-protocol", action="store_true")
    ap.add_argument("--execute-rep20-once", action="store_true")
    ap.add_argument("--workers", type=int, default=58)
    args = ap.parse_args()
    if args.dry_run_smoke:
        with tempfile.TemporaryDirectory() as td:
            execute_rep20_oneshot(workers=args.workers, smoke_dir=Path(td))
            print("REP20_DRY_RUN_SMOKE_PASS", flush=True)
    elif args.freeze_protocol:
        res = freeze_rep20_protocol()
        print(json.dumps(res, indent=2))
    elif args.execute_rep20_once:
        execute_rep20_oneshot(workers=args.workers)
    else:
        ap.error("Specify --dry-run-smoke, --freeze-protocol, or --execute-rep20-once")


if __name__ == "__main__":
    main()
