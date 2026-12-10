r"""Read-Only Supplementary Blind Disjoint-Seed Retraining Replication Study (`CERT19` + `REP20`).

Evaluates the ALREADY-LOCKED, from-scratch 10-disjoint-seed (`101..1010`, per-seed permuted
training episode order, `allow_cert=False`, `10/10` 100% 5s validation SLA, `0.00%` override)
`PredVQ-RL` checkpoints (`v9_1_dev64_indep_retrain_10seeds.json`, locked inside `387/387`)
in a strictly ONE-SHOT, read-only pass on BOTH frozen 104-episode blind slices:
  - Primary blind set:      `CERT19 = cert[3000..3103]` (`N = 104`, 10 disjoint seeds)
  - Disjoint replication:   `REP20  = cert[4000..4103]` (`N = 104`, 10 disjoint seeds)

Scientific & cryptographic discipline:
  1. ZERO new blind slices opened (`CERT19` and `REP20` only; NO `CERT21`).
  2. ZERO modifications to ANY of the `387/387` prior SHA-256 locked files.
  3. ZERO retroactive modifications to the frozen primary Holm-Bonferroni confirmatory
     families (`CERT19 m = 6`, `REP20 m = 5`) or Table I/II locked main-arm entries.
  4. ZERO retraining or seed cherry-picking: reuses the exact pre-existing SHA-256 locked
     `v9_1_dev64_indep_retrain_10seeds.json` trained strictly on `TRAIN [0..911]` (`allow_cert=False`).
  5. Pre-registered protocol (`PROTOCOL_BLIND_INDEP_RETRAIN_LOCKED.md`) + irreversible
     ONE-SHOT execution receipt (`EXECUTION_RECEIPT_BLIND_INDEP_RETRAIN.json`) enforcing
     transparent reporting of BOTH `Adapt` (`Val-Sel.`) and `FinalIter` across Python/C99
     and standalone C++17 (`7` regimes + sync `EESM-BLER20` split), whether higher or lower.
  6. Permanently locks all `5` new files (`387 + 5 = 392` total SHA-256 locks).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, _run_c8_regime_eps
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10 as ORIG_SEEDS_10, IN_DIST_REGIMES
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import (
    _mat_ind,
    _mat_shift,
    _mat_stress3,
    _rollout_slip_counts_ind,
    clustered_mean_ci95,
)
from r20_6g_tsn.std_rl.v7_1_core_and_eesm import make_indep_eesm_cfg_and_channel
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import paired_dual_stats_v75
from r20_6g_tsn.std_rl.v8_baselines_and_c99 import export_python_sync_episodes_for_cpp_v8
from r20_6g_tsn.std_rl.v8_cert18_core_and_study import CPP_V8_REGIMES_7, _run_episode_indep_eesm_v8
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import (
    PredVQv91NativeC99Policy,
    compile_v91_cpp_stack,
    run_standalone_cpp17_stack_v91,
    v91_hyper_vector,
    verify_cross_language_grant_parity_v91,
)
from r20_6g_tsn.std_rl.v9_1_cert19_study import (
    CERT19_DETAILS_PATH,
    CERT19_EPISODES,
    CERT19_SUMMARY_PATH,
    REL_C99_V9_HDR,
    REL_C99_V9_SRC,
    REL_CPP_V91_SRC,
)
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH, V91_STAGE2_BUNDLE
from r20_6g_tsn.std_rl.v9_1_dev64_indep_retrain_and_joint64 import (
    INDEP_RETRAIN_LOCK_PATH,
    INDEP_RETRAIN_SEEDS_10,
    INDEP_RETRAIN_WEIGHTS_PATH,
    verify_all_384_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.v9_1_ext_lyap_cppo_study import (
    EXT_BLIND_DETAILS_PATH,
    EXT_BLIND_SUMMARY_PATH,
    _aggregate_cpp_rows,
    _aggregate_panel_a_arm,
    _load_json_or_gz,
)
from r20_6g_tsn.std_rl.v9_1_predvq_core import PredVQv91CausalPolicy
from r20_6g_tsn.std_rl.v9_1_rep20_replication_study import (
    REP20_DETAILS_PATH,
    REP20_EPISODES,
    REP20_SUMMARY_PATH,
    _seed_dispersion_stats,
)
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import compile_v9_c99_kernel

BLIND_INDEP_OUT_DIR = Path("r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210")
BLIND_INDEP_PROTOCOL_PATH = BLIND_INDEP_OUT_DIR / "PROTOCOL_BLIND_INDEP_RETRAIN_LOCKED.md"
BLIND_INDEP_RECEIPT_PATH = BLIND_INDEP_OUT_DIR / "EXECUTION_RECEIPT_BLIND_INDEP_RETRAIN.json"
BLIND_INDEP_SUMMARY_PATH = BLIND_INDEP_OUT_DIR / "summary_v9_1_blind_indep_retrain.json"
BLIND_INDEP_DETAILS_PATH = BLIND_INDEP_OUT_DIR / "v9_1_blind_indep_retrain_details.json"
BLIND_INDEP_LOCK_PATH = BLIND_INDEP_OUT_DIR / "V9_1_BLIND_INDEP_RETRAIN_SHA256_LOCK.json"

REL_BLIND_INDEP_STUDY = Path("r20_6g_tsn/std_rl/v9_1_blind_indep_retrain_study.py")


def clopper_pearson_lower_pct(k_success: int, n_trials: int, alpha_tail: float) -> float:
    """Exact binomial Clopper-Pearson lower bound in percent (pure-stdlib bisection)."""
    if n_trials <= 0 or k_success <= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        tail = sum(
            math.comb(n_trials, i) * (mid ** i) * ((1.0 - mid) ** (n_trials - i))
            for i in range(k_success, n_trials + 1)
        )
        if tail < alpha_tail:
            lo = mid
        else:
            hi = mid
    return 50.0 * (lo + hi)


def verify_all_387_prior_locks_untouched() -> Dict[str, int]:
    """Verify all `384/384` pre-indep locks PLUS `3/3` DEV64 indep-retrain locks = `387/387` untouched."""
    prior384 = verify_all_384_prior_locks_untouched()
    assert prior384["total_all_prior"] == 384
    indep_doc = json.loads(INDEP_RETRAIN_LOCK_PATH.read_text(encoding="utf-8"))
    indep_files = indep_doc["files"]
    assert len(indep_files) == 3
    for rel_p, exp_h in indep_files.items():
        cur_h = sha256_file(ROOT / rel_p)
        if cur_h != exp_h:
            raise AssertionError(
                f"SHA-256 mismatch on locked DEV64 indep-retrain file {rel_p}: expected {exp_h}, got {cur_h}"
            )
    out = dict(prior384)
    out["v9_1_dev64_indep_retrain_joint64"] = len(indep_files)
    out["total_all_prior"] = 384 + len(indep_files)
    assert out["total_all_prior"] == 387
    return out


def _required_blind_indep_pre_lock_inputs() -> Tuple[Path, ...]:
    return (
        REL_BLIND_INDEP_STUDY,
        INDEP_RETRAIN_WEIGHTS_PATH.relative_to(ROOT),
        V91_STAGE2_BUNDLE,
        CERT19_SUMMARY_PATH,
        REP20_SUMMARY_PATH,
        EXT_BLIND_SUMMARY_PATH,
        REL_C99_V9_HDR,
        REL_C99_V9_SRC,
        REL_CPP_V91_SRC,
    )


def _load_and_verify_indep_weights() -> dict:
    w_doc = json.loads(INDEP_RETRAIN_WEIGHTS_PATH.read_text(encoding="utf-8"))
    assert w_doc["allow_cert"] is False, "Retrained weights must have been trained with allow_cert=False!"
    assert str(w_doc["train_split"]).startswith("train[0..911]")
    assert w_doc["batches_per_seed"] == 355200
    assert list(w_doc["seeds"]) == list(INDEP_RETRAIN_SEEDS_10)
    assert set(w_doc["seeds"]).isdisjoint(set(ORIG_SEEDS_10))
    for sd in INDEP_RETRAIN_SEEDS_10:
        sk = str(sd)
        md = w_doc["train_metadata"][sk]
        assert md["zero_fallback_verified"] is True
        assert float(md["val5s_met"]) >= 0.9999
        assert len(w_doc["checkpoints_best_val"]["predvq_v9_1_indep"][sk]) == 256
        assert len(w_doc["checkpoints_final_iter"]["predvq_v9_1_indep"][sk]) == 256
    return w_doc


def _single_regime_c99_worker(args):
    arm, sd, theta, rg_kind, rg, split_nm, eps, allow_cert, cert_hi = args
    pol = PredVQv91NativeC99Policy(theta, name=f"{arm}_s{sd}", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig(cert_episodes=(2000, cert_hi)) if allow_cert else SeedSplitConfig()
    _, rows = _run_c8_regime_eps(rg, pol, split_nm, eps, allow_cert, base_cfg, seed_cfg)
    return arm, sd, rg_kind, rg, rows


def _sync_export_worker(args) -> str:
    split_nm, eps, sync_str, allow_cert = args
    export_python_sync_episodes_for_cpp_v8(split_nm, eps, "eesm_bler20", Path(sync_str), num_ues=16, allow_cert=allow_cert)
    return sync_str


def _eesm_c99_worker(args) -> Tuple[str, str, int, List[float], List[float], List[float]]:
    scen, arm, sd, theta, split_nm, eps, allow_cert, cert_hi = args
    pol = PredVQv91NativeC99Policy(theta, name=f"{arm}_{scen}_s{sd}", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
    sc = SeedSplitConfig(cert_episodes=(2000, cert_hi)) if allow_cert else SeedSplitConfig()
    mm = {"eesm_nom": "eesm_nom", "eesm_bler20": "eesm_bler20"}
    mets, asys, prbs = [], [], []
    for ep in eps:
        ce, che = make_indep_eesm_cfg_and_channel(mm[scen], split_nm, ep)
        r = _run_episode_indep_eesm_v8(split_nm, ep, ce, pol, sc, che, allow_cert)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        asys.append(float(r.class_timely_rate["async_event"]))
        prbs.append(float(r.prb_utilization))
    return scen, arm, sd, mets, asys, prbs


def _cpp_v91_worker(args):
    rg_nm, pol_specs, out_str, ep_s, ep_c, sync_str = args
    doc = run_standalone_cpp17_stack_v91(
        pol_specs,
        Path(out_str),
        ep_start=ep_s,
        ep_count=ep_c,
        regime=rg_nm,
        sync_episodes_path=(Path(sync_str) if sync_str else None),
    )
    return rg_nm, doc["results"]


def _episode_cluster_clean_stats(
    ind_by_sd: Dict[str, list], eps: Sequence[int]
) -> dict:
    """Compute exact episode-cluster clean count (all seeds & all 3 nominal regimes clean) and CP bounds."""
    mat = _mat_ind(ind_by_sd, eps, "met")  # shape (n_seeds, n_ep), mean across 3 nominal regimes
    n_seeds = len(mat)
    n_ep = len(eps)
    clean_eps = sum(1 for e in range(n_ep) if all(mat[s][e] >= 1.0 - 1e-12 for s in range(n_seeds)))
    slips, tot_roll = _rollout_slip_counts_ind(ind_by_sd)
    clean_seeds = sum(1 for s in range(n_seeds) if all(mat[s][e] >= 1.0 - 1e-12 for e in range(n_ep)))
    return {
        "n_episodes": int(n_ep),
        "clean_episodes": int(clean_eps),
        "violated_episodes": int(n_ep - clean_eps),
        "n_seeds": int(n_seeds),
        "zero_viol_seeds": int(clean_seeds),
        "nom_violations": int(slips),
        "nom_total_rollouts": int(tot_roll),
        "two_sided_95_cp_lb_pct": round(clopper_pearson_lower_pct(clean_eps, n_ep, 0.025), 2),
        "one_sided_95_cp_lb_pct": round(clopper_pearson_lower_pct(clean_eps, n_ep, 0.05), 2),
    }


def _failure_reduction_pct(fail_a: int, fail_b: int) -> float:
    if fail_b <= 0:
        return 0.0
    return round((1.0 - float(fail_a) / float(fail_b)) * 100.0, 2)


# ---------------------------------------------------------------------------
# Phase 1: Pre-Register Read-Only Blind Evaluation Protocol
# ---------------------------------------------------------------------------

def freeze_blind_indep_retrain_protocol() -> dict:
    locks = verify_all_387_prior_locks_untouched()
    _load_and_verify_indep_weights()
    for out_p in (BLIND_INDEP_RECEIPT_PATH, BLIND_INDEP_SUMMARY_PATH, BLIND_INDEP_DETAILS_PATH, BLIND_INDEP_LOCK_PATH):
        if (ROOT / out_p).exists():
            raise RuntimeError(f"Pre-registration violated: {out_p} already exists before protocol freeze!")

    hashes = {p.as_posix(): sha256_file(ROOT / p) for p in _required_blind_indep_pre_lock_inputs()}
    lines = [
        "# Pre-Registered Read-Only Blind Disjoint-Seed Retraining Replication Protocol (`CERT19` + `REP20`)",
        "",
        f"- **UTC Timestamp Locked**: `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "- **Scientific Objective**:",
        "  - Closes peer-review concern `S1-2` (training-seed reproducibility on blind sets) without opening a new blind slice (`NO CERT21`) and without retraining or seed cherry-picking.",
        "  - Reuses the ALREADY-LOCKED, from-scratch 10-disjoint-seed (`101, 202, ..., 1010`, disjoint from `{11..110}`), permuted-order `PredVQ-RL` checkpoints (`v9_1_dev64_indep_retrain_10seeds.json`, trained strictly on `TRAIN [0..911]` with `allow_cert=False`, `10/10` 100% 5s validation SLA, `0.00%` runtime override).",
        "  - Evaluates BOTH `IndepRetrain_Adapt` (`Val-Sel.`) and `IndepRetrain_FinalIter` (`Last-Iter.`) in a single read-only pass across BOTH frozen 104-episode blind sets (`CERT19 = cert[3000..3103]` and `REP20 = cert[4000..4103]`) over Python/C99 Panel A (`Nominal`, `3-Stress`, `Tight 99/95`), Python 6-subband EESM (`EESM-Nom`, `EESM-BLER20`), and standalone C++17 (`7` regimes + synchronized `EESM-BLER20` split).",
        "- **Strict Non-Modification, Epistemic Tiering, & Honest-Reporting Discipline**:",
        "  - **Epistemic Status**: Read-only supplementary disjoint-seed retraining replication (`non-confirmatory`, distinct from the frozen `CERT19 m = 6` and `REP20 m = 5` primary Holm families and NOT claimed as third-party independent implementation).",
        "  - **ZERO edits to `387/387` locked files** and **ZERO changes** to Table I/II main-arm locked numbers or primary Holm families.",
        "  - **Binding One-Shot Honest-Reporting Rule**: Guarded by irreversible receipt (`EXECUTION_RECEIPT_BLIND_INDEP_RETRAIN.json`). Once executed, ALL empirical metrics, exact episode-cluster Clopper-Pearson bounds, cross-seed dispersion, and paired dual-p comparisons (whether higher or lower than the original frozen 10-seed checkpoints) MUST be reported transparently and permanently SHA-256 locked (`387 + 5 = 392`).",
        f"- **Prior Locks Verified Untouched**: `{json.dumps(locks)}`",
        "",
        "## Pre-Execution Input SHA-256 Hashes (`0` Post-Lock Edits Enforced)",
        "",
    ] + [f"- `{k}`: `{v}`" for k, v in hashes.items()]

    (ROOT / BLIND_INDEP_OUT_DIR).mkdir(parents=True, exist_ok=True)
    (ROOT / BLIND_INDEP_PROTOCOL_PATH).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "protocol_path": BLIND_INDEP_PROTOCOL_PATH.as_posix(),
        "protocol_sha256": sha256_file(ROOT / BLIND_INDEP_PROTOCOL_PATH),
        "inputs": hashes,
    }


def verify_blind_indep_pre_exec_hashes() -> str:
    txt = (ROOT / BLIND_INDEP_PROTOCOL_PATH).read_text(encoding="utf-8")
    for p in _required_blind_indep_pre_lock_inputs():
        cur = sha256_file(ROOT / p)
        if f"- `{p.as_posix()}`: `{cur}`" not in txt:
            raise RuntimeError(f"Post-lock modification detected for {p.as_posix()} against {BLIND_INDEP_PROTOCOL_PATH}!")
    return sha256_file(ROOT / BLIND_INDEP_PROTOCOL_PATH)


# ---------------------------------------------------------------------------
# Phase 2: One-Shot Read-Only Evaluation on Frozen `CERT19` + `REP20`
# ---------------------------------------------------------------------------

def execute_blind_indep_retrain_once(workers: int = 56, smoke_dir: Optional[Path] = None) -> dict:
    t0 = time.perf_counter()
    smoke_mode = smoke_dir is not None
    out_dir = smoke_dir if smoke_dir is not None else (ROOT / BLIND_INDEP_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    locks = verify_all_387_prior_locks_untouched()
    w_indep = _load_and_verify_indep_weights()
    prot_sha = "SMOKE_DRY_RUN" if smoke_mode else verify_blind_indep_pre_exec_hashes()

    receipt_p = out_dir / BLIND_INDEP_RECEIPT_PATH.name
    details_p = out_dir / BLIND_INDEP_DETAILS_PATH.name
    summary_p = out_dir / BLIND_INDEP_SUMMARY_PATH.name
    lock_p = out_dir / BLIND_INDEP_LOCK_PATH.name

    if not smoke_mode:
        if receipt_p.exists():
            raise RuntimeError(f"ONE-SHOT GUARD TRIGGERED: {receipt_p} already exists! Refusing to re-run!")
        write_json(receipt_p, {
            "status": "STARTED",
            "utc_started": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "slices": ["cert[3000..3103]", "cert[4000..4103]"],
            "n_episodes_per_slice": 104,
            "indep_retrain_seeds": list(INDEP_RETRAIN_SEEDS_10),
            "allow_cert": True,
            "protocol_sha256": prot_sha,
        })

    compile_v9_c99_kernel()
    compile_v91_cpp_stack()

    v91_s2 = json.loads((ROOT / V91_STAGE2_BUNDLE).read_text(encoding="utf-8"))
    orig_b91 = v91_s2["checkpoints_best_val"]["predvq_v9_1"]
    indep_best = w_indep["checkpoints_best_val"]["predvq_v9_1_indep"]
    indep_final = w_indep["checkpoints_final_iter"]["predvq_v9_1_indep"]
    hv = v91_hyper_vector(V91_FROZEN_ARCH)

    seeds_indep = list(INDEP_RETRAIN_SEEDS_10[:2] if smoke_mode else INDEP_RETRAIN_SEEDS_10)
    seeds_orig = list(ORIG_SEEDS_10[:2] if smoke_mode else ORIG_SEEDS_10)
    sd_strs = [str(s) for s in seeds_indep]

    # Verify cross-language Python/C99 <-> C++17 grant parity on IndepRetrain seed 101 & Orig seed 11
    n_snap = 12 if smoke_mode else 48
    parity_specs = [
        (
            {"arm": "IndepRetrain_Adapt", "seed": 101, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": indep_best["101"], "hyper": hv},
            PredVQv91NativeC99Policy(indep_best["101"], name="par_indep_101", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH),
        ),
        (
            {"arm": "PredVQ_v9_1_Orig_Adapt", "seed": 11, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": orig_b91["11"], "hyper": hv},
            PredVQv91NativeC99Policy(orig_b91["11"], name="par_orig_11", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH),
        ),
    ]
    with tempfile.TemporaryDirectory() as td_par:
        cpp_parity = verify_cross_language_grant_parity_v91(
            parity_specs, Path(td_par), arch=V91_FROZEN_ARCH, n_snapshots=n_snap
        )
    assert int(cpp_parity["total_mismatches"]) == 0, f"C++17 grant parity failed: {cpp_parity}"
    print(
        f"[BLIND INDEP RETRAIN {'SMOKE' if smoke_mode else 'ONE-SHOT'}] C++17 parity verified: "
        f"0/{cpp_parity['n_snapshots'] * cpp_parity['n_arms_tested']} mismatches.",
        flush=True,
    )

    split_nm = "train" if smoke_mode else "cert"
    allow_cert = not smoke_mode
    c19_eps: Tuple[int, ...] = (0, 1, 2, 3) if smoke_mode else CERT19_EPISODES
    r20_eps: Tuple[int, ...] = (4, 5, 6, 7) if smoke_mode else REP20_EPISODES

    sync_c19 = out_dir / "tmp_sync_eesm_bler20_c19_indep.json"
    sync_r20 = out_dir / "tmp_sync_eesm_bler20_r20_indep.json"
    with ProcessPoolExecutor(max_workers=2) as sync_pool:
        fs1 = sync_pool.submit(_sync_export_worker, (split_nm, c19_eps, str(sync_c19), allow_cert))
        fs2 = sync_pool.submit(_sync_export_worker, (split_nm, r20_eps, str(sync_r20), allow_cert))
        fs1.result()
        fs2.result()
    print(f"  [DONE] Exported synchronized 6-subband EESM-BLER20 episodes in {time.perf_counter()-t0:.1f}s", flush=True)

    cpp_specs: List[dict] = []
    for sd in seeds_indep:
        ss = str(sd)
        cpp_specs.append({"arm": "IndepRetrain_Adapt", "seed": sd, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": indep_best[ss], "hyper": hv})
        cpp_specs.append({"arm": "IndepRetrain_FinalIter", "seed": sd, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": indep_final[ss], "hyper": hv})
    for sd in seeds_orig:
        ss = str(sd)
        cpp_specs.append({"arm": "PredVQ_v9_1_Orig_Adapt", "seed": sd, "kind": "predvq_v9_1_mlp", "mode_code": 0, "mask_class_id": 1, "use_vq": True, "fixed_risk_s": -1.0, "eta_pred": V91_FROZEN_ARCH.eta_pred, "theta": orig_b91[ss], "hyper": hv})

    c19_ind_by_rg: Dict[str, Dict[str, Dict[str, list]]] = {}
    c19_sh: Dict[str, Dict[str, dict]] = {}
    r20_ind_by_rg: Dict[str, Dict[str, Dict[str, list]]] = {}
    r20_sh: Dict[str, Dict[str, dict]] = {}
    c19_eesm_raw: Dict[str, Dict[str, Dict[str, dict]]] = {"eesm_nom": {}, "eesm_bler20": {}}
    r20_eesm_raw: Dict[str, Dict[str, Dict[str, dict]]] = {"eesm_nom": {}, "eesm_bler20": {}}
    c19_cpp_res: Dict[str, dict] = {}
    c19_cpp_ep: Dict[str, Dict[str, Dict[str, dict]]] = {}
    r20_cpp_res: Dict[str, dict] = {}
    r20_cpp_ep: Dict[str, Dict[str, Dict[str, dict]]] = {}

    arm_ckpt_pairs = (
        ("IndepRetrain_Adapt", indep_best),
        ("IndepRetrain_FinalIter", indep_final),
    )

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        f_c19_main = {}
        f_r20_main = {}
        f_c19_eesm = {}
        f_r20_eesm = {}
        for arm_nm, ck_map in arm_ckpt_pairs:
            for sd in seeds_indep:
                th = ck_map[str(sd)]
                for rg in IN_DIST_REGIMES:
                    f_c19_main[pool.submit(_single_regime_c99_worker, (arm_nm, sd, th, "ind", rg, split_nm, c19_eps, allow_cert, 3104))] = (arm_nm, sd, "ind", rg)
                    f_r20_main[pool.submit(_single_regime_c99_worker, (arm_nm, sd, th, "ind", rg, split_nm, r20_eps, allow_cert, 4104))] = (arm_nm, sd, "ind", rg)
                for rg in C8_SHIFTS:
                    f_c19_main[pool.submit(_single_regime_c99_worker, (arm_nm, sd, th, "sh", rg, split_nm, c19_eps, allow_cert, 3104))] = (arm_nm, sd, "sh", rg)
                    f_r20_main[pool.submit(_single_regime_c99_worker, (arm_nm, sd, th, "sh", rg, split_nm, r20_eps, allow_cert, 4104))] = (arm_nm, sd, "sh", rg)
                for scen in ("eesm_nom", "eesm_bler20"):
                    f_c19_eesm[pool.submit(_eesm_c99_worker, (scen, arm_nm, sd, th, split_nm, c19_eps, allow_cert, 3104))] = (scen, arm_nm, sd)
                    f_r20_eesm[pool.submit(_eesm_c99_worker, (scen, arm_nm, sd, th, split_nm, r20_eps, allow_cert, 4104))] = (scen, arm_nm, sd)

        f_c19_cpp = {}
        f_r20_cpp = {}
        for rg_nm in CPP_V8_REGIMES_7:
            p19 = out_dir / f"tmp_cpp_indep_c19_{rg_nm}.json"
            p20 = out_dir / f"tmp_cpp_indep_r20_{rg_nm}.json"
            f_c19_cpp[pool.submit(_cpp_v91_worker, (rg_nm, cpp_specs, str(p19), int(c19_eps[0]), len(c19_eps), None))] = rg_nm
            f_r20_cpp[pool.submit(_cpp_v91_worker, (rg_nm, cpp_specs, str(p20), int(r20_eps[0]), len(r20_eps), None))] = rg_nm
        p19_sync = out_dir / "tmp_cpp_indep_c19_sync.json"
        p20_sync = out_dir / "tmp_cpp_indep_r20_sync.json"
        f_c19_sync = pool.submit(_cpp_v91_worker, ("cpp_16ue_eesm_bler20", cpp_specs, str(p19_sync), int(c19_eps[0]), len(c19_eps), str(sync_c19)))
        f_r20_sync = pool.submit(_cpp_v91_worker, ("cpp_16ue_eesm_bler20", cpp_specs, str(p20_sync), int(r20_eps[0]), len(r20_eps), str(sync_r20)))

        # Smoke-mode reference runs for Orig_Adapt on train[0..3] & train[4..7]
        f_smoke_orig_main = {}
        f_smoke_orig_eesm = {}
        if smoke_mode:
            for sd in seeds_orig:
                th_o = orig_b91[str(sd)]
                for rg in IN_DIST_REGIMES:
                    f_smoke_orig_main[pool.submit(_single_regime_c99_worker, ("Orig_C19", sd, th_o, "ind", rg, split_nm, c19_eps, False, 3104))] = ("c19", sd, "ind", rg)
                    f_smoke_orig_main[pool.submit(_single_regime_c99_worker, ("Orig_R20", sd, th_o, "ind", rg, split_nm, r20_eps, False, 4104))] = ("r20", sd, "ind", rg)
                for rg in C8_SHIFTS:
                    f_smoke_orig_main[pool.submit(_single_regime_c99_worker, ("Orig_C19", sd, th_o, "sh", rg, split_nm, c19_eps, False, 3104))] = ("c19", sd, "sh", rg)
                    f_smoke_orig_main[pool.submit(_single_regime_c99_worker, ("Orig_R20", sd, th_o, "sh", rg, split_nm, r20_eps, False, 4104))] = ("r20", sd, "sh", rg)
                for scen in ("eesm_nom", "eesm_bler20"):
                    f_smoke_orig_eesm[pool.submit(_eesm_c99_worker, (scen, "Orig_C19", sd, th_o, split_nm, c19_eps, False, 3104))] = ("c19", scen, sd)
                    f_smoke_orig_eesm[pool.submit(_eesm_c99_worker, (scen, "Orig_R20", sd, th_o, split_nm, r20_eps, False, 4104))] = ("r20", scen, sd)

        for f in as_completed(f_c19_main):
            arm_nm, sd, rg_kind, rg, rows = f.result()
            if rg_kind == "ind":
                c19_ind_by_rg.setdefault(arm_nm, {}).setdefault(str(sd), {})[rg] = rows
            else:
                c19_sh.setdefault(arm_nm, {}).setdefault(str(sd), {})[rg] = rows
        for f in as_completed(f_r20_main):
            arm_nm, sd, rg_kind, rg, rows = f.result()
            if rg_kind == "ind":
                r20_ind_by_rg.setdefault(arm_nm, {}).setdefault(str(sd), {})[rg] = rows
            else:
                r20_sh.setdefault(arm_nm, {}).setdefault(str(sd), {})[rg] = rows
        c19_ind: Dict[str, Dict[str, list]] = {
            arm_nm: {ss: [r for rg in IN_DIST_REGIMES for r in rg_map[rg]] for ss, rg_map in sd_map.items()}
            for arm_nm, sd_map in c19_ind_by_rg.items()
        }
        r20_ind: Dict[str, Dict[str, list]] = {
            arm_nm: {ss: [r for rg in IN_DIST_REGIMES for r in rg_map[rg]] for ss, rg_map in sd_map.items()}
            for arm_nm, sd_map in r20_ind_by_rg.items()
        }
        print(f"  [DONE] CERT19 + REP20 Panel A (Adapt & FinalIter) in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_c19_eesm):
            scen, arm_nm, sd, ms, asys, prbs = f.result()
            c19_eesm_raw[scen].setdefault(arm_nm, {})[str(sd)] = {"sla": ms, "async": asys, "prb": prbs}
        for f in as_completed(f_r20_eesm):
            scen, arm_nm, sd, ms, asys, prbs = f.result()
            r20_eesm_raw[scen].setdefault(arm_nm, {})[str(sd)] = {"sla": ms, "async": asys, "prb": prbs}
        print(f"  [DONE] CERT19 + REP20 Python 6-Subband EESM in {time.perf_counter()-t0:.1f}s", flush=True)

        for f in as_completed(f_c19_cpp):
            rg_nm, rows = f.result()
            agg_rg, ep_rg = _aggregate_cpp_rows(rows)
            c19_cpp_res[rg_nm] = agg_rg
            c19_cpp_ep[rg_nm] = ep_rg
        for f in as_completed(f_r20_cpp):
            rg_nm, rows = f.result()
            agg_rg, ep_rg = _aggregate_cpp_rows(rows)
            r20_cpp_res[rg_nm] = agg_rg
            r20_cpp_ep[rg_nm] = ep_rg
        _, c19_sync_rows = f_c19_sync.result()
        _, r20_sync_rows = f_r20_sync.result()
        c19_sync_agg, _ = _aggregate_cpp_rows(c19_sync_rows)
        r20_sync_agg, _ = _aggregate_cpp_rows(r20_sync_rows)
        print(f"  [DONE] CERT19 + REP20 Standalone C++17 7-Regime + Sync Split in {time.perf_counter()-t0:.1f}s", flush=True)

        smoke_orig_ind = {"c19": {}, "r20": {}}
        smoke_orig_sh = {"c19": {}, "r20": {}}
        smoke_orig_eesm = {"c19": {"eesm_nom": {}, "eesm_bler20": {}}, "r20": {"eesm_nom": {}, "eesm_bler20": {}}}
        if smoke_mode:
            sm_ind_rg: Dict[str, Dict[str, Dict[str, list]]] = {"c19": {}, "r20": {}}
            for f in as_completed(f_smoke_orig_main):
                sl_tag, sd, rg_kind, rg = f_smoke_orig_main[f]
                _, _, _, _, rows = f.result()
                if rg_kind == "ind":
                    sm_ind_rg[sl_tag].setdefault(str(sd), {})[rg] = rows
                else:
                    smoke_orig_sh[sl_tag].setdefault(str(sd), {})[rg] = rows
            for sl_tag in ("c19", "r20"):
                smoke_orig_ind[sl_tag] = {
                    ss: [r for rg in IN_DIST_REGIMES for r in rg_map[rg]]
                    for ss, rg_map in sm_ind_rg[sl_tag].items()
                }
            for f in as_completed(f_smoke_orig_eesm):
                sl_tag, scen, sd = f_smoke_orig_eesm[f]
                _, _, _, ms, asys, prbs = f.result()
                smoke_orig_eesm[sl_tag][scen][str(sd)] = {"sla": ms, "async": asys, "prb": prbs}

    for p_tmp in (sync_c19, sync_r20, p19_sync, p20_sync):
        p_tmp.unlink(missing_ok=True)
    for rg_nm in CPP_V8_REGIMES_7:
        (out_dir / f"tmp_cpp_indep_c19_{rg_nm}.json").unlink(missing_ok=True)
        (out_dir / f"tmp_cpp_indep_r20_{rg_nm}.json").unlink(missing_ok=True)

    # Verify exact C++17 regression against locked CERT19 & REP20 summaries (non-smoke)
    cpp17_regression_verified = False
    if not smoke_mode:
        s19_locked = json.loads((ROOT / CERT19_SUMMARY_PATH).read_text(encoding="utf-8"))
        r20_locked = json.loads((ROOT / REP20_SUMMARY_PATH).read_text(encoding="utf-8"))
        for rg_nm in CPP_V8_REGIMES_7:
            for mk in ("met", "async_timely", "wue"):
                v_c19_cur = float(c19_cpp_res[rg_nm]["PredVQ_v9_1_Orig_Adapt"][mk])
                v_c19_ref = float(s19_locked["panel_d_cpp17_7regimes"][rg_nm]["PredVQ_v9_1_Adapt"][mk])
                if abs(v_c19_cur - v_c19_ref) > 2e-6:
                    raise AssertionError(f"C++17 CERT19 regression drift on {rg_nm}.{mk}: cur={v_c19_cur} vs locked={v_c19_ref}")
                v_r20_cur = float(r20_cpp_res[rg_nm]["PredVQ_v9_1_Orig_Adapt"][mk])
                v_r20_ref = float(r20_locked["panel_d_rep20_cpp17_7regimes"][rg_nm]["PredVQ_v9_1_Adapt"][mk])
                if abs(v_r20_cur - v_r20_ref) > 2e-6:
                    raise AssertionError(f"C++17 REP20 regression drift on {rg_nm}.{mk}: cur={v_r20_cur} vs locked={v_r20_ref}")
        cpp17_regression_verified = True

    c19_panel_a = {
        arm_nm: _aggregate_panel_a_arm(c19_ind[arm_nm], c19_sh[arm_nm], c19_eps, len(seeds_indep), seed_base=300 + 20 * idx)
        for idx, (arm_nm, _) in enumerate(arm_ckpt_pairs)
    }
    r20_panel_a = {
        arm_nm: _aggregate_panel_a_arm(r20_ind[arm_nm], r20_sh[arm_nm], r20_eps, len(seeds_indep), seed_base=1300 + 20 * idx)
        for idx, (arm_nm, _) in enumerate(arm_ckpt_pairs)
    }

    c19_eesm_sum: Dict[str, Dict[str, dict]] = {}
    r20_eesm_sum: Dict[str, Dict[str, dict]] = {}
    for scen in ("eesm_nom", "eesm_bler20"):
        c19_eesm_sum[scen] = {}
        r20_eesm_sum[scen] = {}
        for idx, (arm_nm, _) in enumerate(arm_ckpt_pairs):
            c19_eesm_sum[scen][arm_nm] = {
                "n_seeds": len(seeds_indep),
                "sla": clustered_mean_ci95([c19_eesm_raw[scen][arm_nm][ss]["sla"] for ss in sd_strs], seed=400 + 10 * idx),
                "async_timely": clustered_mean_ci95([c19_eesm_raw[scen][arm_nm][ss]["async"] for ss in sd_strs], seed=401 + 10 * idx),
                "prb_util": clustered_mean_ci95([c19_eesm_raw[scen][arm_nm][ss]["prb"] for ss in sd_strs], seed=402 + 10 * idx),
            }
            r20_eesm_sum[scen][arm_nm] = {
                "n_seeds": len(seeds_indep),
                "sla": clustered_mean_ci95([r20_eesm_raw[scen][arm_nm][ss]["sla"] for ss in sd_strs], seed=1400 + 10 * idx),
                "async_timely": clustered_mean_ci95([r20_eesm_raw[scen][arm_nm][ss]["async"] for ss in sd_strs], seed=1401 + 10 * idx),
                "prb_util": clustered_mean_ci95([r20_eesm_raw[scen][arm_nm][ss]["prb"] for ss in sd_strs], seed=1402 + 10 * idx),
            }

    # Exact episode-cluster Clopper-Pearson bounds per slice and combined (208 episodes)
    cp_c19_adapt = _episode_cluster_clean_stats(c19_ind["IndepRetrain_Adapt"], c19_eps)
    cp_r20_adapt = _episode_cluster_clean_stats(r20_ind["IndepRetrain_Adapt"], r20_eps)
    cp_c19_final = _episode_cluster_clean_stats(c19_ind["IndepRetrain_FinalIter"], c19_eps)
    cp_r20_final = _episode_cluster_clean_stats(r20_ind["IndepRetrain_FinalIter"], r20_eps)

    def _combine_cp(a: dict, b: dict) -> dict:
        n_ep = a["n_episodes"] + b["n_episodes"]
        clean_ep = a["clean_episodes"] + b["clean_episodes"]
        viol = a["nom_violations"] + b["nom_violations"]
        tot = a["nom_total_rollouts"] + b["nom_total_rollouts"]
        return {
            "n_episodes": int(n_ep),
            "clean_episodes": int(clean_ep),
            "violated_episodes": int(n_ep - clean_ep),
            "nom_violations": int(viol),
            "nom_total_rollouts": int(tot),
            "combined_nom_sla_pct": round((1.0 - viol / max(1, tot)) * 100.0, 2),
            "two_sided_95_cp_lb_pct": round(clopper_pearson_lower_pct(clean_ep, n_ep, 0.025), 2),
            "one_sided_95_cp_lb_pct": round(clopper_pearson_lower_pct(clean_ep, n_ep, 0.05), 2),
        }

    comb_cp = {
        "IndepRetrain_Adapt": _combine_cp(cp_c19_adapt, cp_r20_adapt),
        "IndepRetrain_FinalIter": _combine_cp(cp_c19_final, cp_r20_final),
    }

    # 10-seed cross-seed dispersion on both blind slices
    def _build_disp(ind_d: dict, sh_d: dict, eps_seq: Sequence[int]) -> dict:
        return {
            "nom_sla": _seed_dispersion_stats([sum(r["met"] for r in ind_d[ss]) / len(ind_d[ss]) * 100.0 for ss in sd_strs]),
            "nom_async": _seed_dispersion_stats([sum(r["async"] for r in ind_d[ss]) / len(ind_d[ss]) * 100.0 for ss in sd_strs]),
            "stress3_sla": _seed_dispersion_stats([sum(r["met"] for rg in C5_STRESS_3 for r in sh_d[ss][rg]) / (3 * len(eps_seq)) * 100.0 for ss in sd_strs]),
            "tighten_sla": _seed_dispersion_stats([sum(r["met"] for r in sh_d[ss]["ood_sla_tighten_pure"]) / len(eps_seq) * 100.0 for ss in sd_strs]),
        }

    c19_disp = {arm_nm: _build_disp(c19_ind[arm_nm], c19_sh[arm_nm], c19_eps) for arm_nm, _ in arm_ckpt_pairs}
    r20_disp = {arm_nm: _build_disp(r20_ind[arm_nm], r20_sh[arm_nm], r20_eps) for arm_nm, _ in arm_ckpt_pairs}

    # Synchronized EESM-BLER20 stack/PRNG split
    c19_var_decomp = {}
    r20_var_decomp = {}
    for arm_nm, _ in arm_ckpt_pairs:
        c19_py = float(c19_eesm_sum["eesm_bler20"][arm_nm]["sla"]["mean"])
        c19_sy = float(c19_sync_agg[arm_nm]["met"])
        c19_cp = float(c19_cpp_res["cpp_16ue_eesm_bler20"][arm_nm]["met"])
        c19_var_decomp[arm_nm] = {
            "python_eesm_sla": round(c19_py, 6),
            "cpp17_sync_realization_sla": round(c19_sy, 6),
            "cpp17_indep_splitmix64_sla": round(c19_cp, 6),
            "stack_mechanics_delta_pp": round((c19_sy - c19_py) * 100.0, 2),
            "prng_realization_delta_pp": round((c19_cp - c19_sy) * 100.0, 2),
        }
        r20_py = float(r20_eesm_sum["eesm_bler20"][arm_nm]["sla"]["mean"])
        r20_sy = float(r20_sync_agg[arm_nm]["met"])
        r20_cp = float(r20_cpp_res["cpp_16ue_eesm_bler20"][arm_nm]["met"])
        r20_var_decomp[arm_nm] = {
            "python_eesm_sla": round(r20_py, 6),
            "cpp17_sync_realization_sla": round(r20_sy, 6),
            "cpp17_indep_splitmix64_sla": round(r20_cp, 6),
            "stack_mechanics_delta_pp": round((r20_sy - r20_py) * 100.0, 2),
            "prng_realization_delta_pp": round((r20_cp - r20_sy) * 100.0, 2),
        }

    # Exact 10,000-draw paired dual-p comparisons against locked frozen PredVQ-RL & comparators
    nb_h2h = 500 if smoke_mode else 10000
    c19_h2h: Dict[str, dict] = {}
    r20_h2h: Dict[str, dict] = {}
    c19_fail_red: Dict[str, dict] = {}
    r20_fail_red: Dict[str, dict] = {}

    if smoke_mode:
        c19_h2h["indep_adapt_vs_orig_adapt_nom_async"] = paired_dual_stats_v75(
            _mat_ind(c19_ind["IndepRetrain_Adapt"], c19_eps, "async"),
            _mat_ind(smoke_orig_ind["c19"], c19_eps, "async"),
            n_boot=nb_h2h, seed=801,
        )
        r20_h2h["indep_adapt_vs_orig_adapt_nom_async"] = paired_dual_stats_v75(
            _mat_ind(r20_ind["IndepRetrain_Adapt"], r20_eps, "async"),
            _mat_ind(smoke_orig_ind["r20"], r20_eps, "async"),
            n_boot=nb_h2h, seed=1801,
        )
    else:
        c19_det = _load_json_or_gz(ROOT / CERT19_DETAILS_PATH)
        r20_det = _load_json_or_gz(ROOT / REP20_DETAILS_PATH)
        ext_det = _load_json_or_gz(ROOT / EXT_BLIND_DETAILS_PATH)
        s19_locked = json.loads((ROOT / CERT19_SUMMARY_PATH).read_text(encoding="utf-8"))
        r20_locked = json.loads((ROOT / REP20_SUMMARY_PATH).read_text(encoding="utf-8"))
        ext_locked = json.loads((ROOT / EXT_BLIND_SUMMARY_PATH).read_text(encoding="utf-8"))

        orig_sd_strs = [str(s) for s in ORIG_SEEDS_10]

        def _eesm_mat(raw_map: dict, arm_key: str, metric_key: str, s_list: List[str]) -> List[List[float]]:
            return [[float(x) for x in raw_map[arm_key][ss][metric_key]] for ss in s_list]

        # 1) IndepRetrain_Adapt & FinalIter vs Frozen Original 10 Seeds (`CERT19` + `REP20`)
        for sl_nm, ind_new, sh_new, eesm_new, det_ref, eesm_ref_root, ext_ref, eps_sl, h2h_out, f_out, s_lock, ext_lock_sl, sbase in (
            ("cert19", c19_ind, c19_sh, c19_eesm_raw, c19_det, c19_det["gen_raw"], ext_det["cert19"], c19_eps, c19_h2h, c19_fail_red, s19_locked["panel_a_cert19_16ue"], ext_locked["cert19"]["panel_a_16ue"], 800),
            ("rep20", r20_ind, r20_sh, r20_eesm_raw, r20_det, r20_det["eesm_raw"], ext_det["rep20"], r20_eps, r20_h2h, r20_fail_red, r20_locked["panel_a_rep20_16ue"], ext_locked["rep20"]["panel_a_16ue"], 1800),
        ):
            ia = "IndepRetrain_Adapt"
            ifi = "IndepRetrain_FinalIter"
            oa = "PredVQ_v9_1_Adapt"
            ofi = "PredVQ_v9_1_FinalIter"

            h2h_out["indep_adapt_vs_orig_adapt_nom_sla"] = paired_dual_stats_v75(_mat_ind(ind_new[ia], eps_sl, "met"), _mat_ind(det_ref["ind_r_by"][oa], eps_sl, "met"), n_boot=nb_h2h, seed=sbase + 1)
            h2h_out["indep_adapt_vs_orig_adapt_nom_async"] = paired_dual_stats_v75(_mat_ind(ind_new[ia], eps_sl, "async"), _mat_ind(det_ref["ind_r_by"][oa], eps_sl, "async"), n_boot=nb_h2h, seed=sbase + 2)
            h2h_out["indep_adapt_vs_orig_adapt_stress3_sla"] = paired_dual_stats_v75(_mat_stress3(sh_new[ia]), _mat_stress3(det_ref["sh_r_by"][oa]), n_boot=nb_h2h, seed=sbase + 3)
            h2h_out["indep_adapt_vs_orig_adapt_tighten_sla"] = paired_dual_stats_v75(_mat_shift(sh_new[ia], "ood_sla_tighten_pure", "met"), _mat_shift(det_ref["sh_r_by"][oa], "ood_sla_tighten_pure", "met"), n_boot=nb_h2h, seed=sbase + 4)
            h2h_out["indep_adapt_vs_orig_adapt_eesm_nom_async"] = paired_dual_stats_v75(_eesm_mat(eesm_new["eesm_nom"], ia, "async", sd_strs), _eesm_mat(eesm_ref_root["eesm_nom"], oa, "async", orig_sd_strs), n_boot=nb_h2h, seed=sbase + 5)
            h2h_out["indep_adapt_vs_orig_adapt_eesm_bler20_sla"] = paired_dual_stats_v75(_eesm_mat(eesm_new["eesm_bler20"], ia, "sla", sd_strs), _eesm_mat(eesm_ref_root["eesm_bler20"], oa, "sla", orig_sd_strs), n_boot=nb_h2h, seed=sbase + 6)

            h2h_out["indep_final_vs_orig_final_nom_sla"] = paired_dual_stats_v75(_mat_ind(ind_new[ifi], eps_sl, "met"), _mat_ind(det_ref["ind_r_by"][ofi], eps_sl, "met"), n_boot=nb_h2h, seed=sbase + 11)
            h2h_out["indep_final_vs_orig_final_nom_async"] = paired_dual_stats_v75(_mat_ind(ind_new[ifi], eps_sl, "async"), _mat_ind(det_ref["ind_r_by"][ofi], eps_sl, "async"), n_boot=nb_h2h, seed=sbase + 12)
            h2h_out["indep_final_vs_orig_final_stress3_sla"] = paired_dual_stats_v75(_mat_stress3(sh_new[ifi]), _mat_stress3(det_ref["sh_r_by"][ofi]), n_boot=nb_h2h, seed=sbase + 13)
            h2h_out["indep_final_vs_orig_final_tighten_sla"] = paired_dual_stats_v75(_mat_shift(sh_new[ifi], "ood_sla_tighten_pure", "met"), _mat_shift(det_ref["sh_r_by"][ofi], "ood_sla_tighten_pure", "met"), n_boot=nb_h2h, seed=sbase + 14)

            # 2) IndepRetrain_Adapt vs Core Locked Comparators (reproducing the 5 core mechanism checks + Lyap)
            h2h_out["indep_adapt_vs_novq6_stress3_sla"] = paired_dual_stats_v75(_mat_stress3(sh_new[ia]), _mat_stress3(det_ref["sh_r_by"]["NoVQ_v9_1_lam6.0"]), n_boot=nb_h2h, seed=sbase + 21)
            if "NoVQ_v9_1_lam8.0" in det_ref["sh_r_by"]:
                h2h_out["indep_adapt_vs_novq8_stress3_sla"] = paired_dual_stats_v75(_mat_stress3(sh_new[ia]), _mat_stress3(det_ref["sh_r_by"]["NoVQ_v9_1_lam8.0"]), n_boot=nb_h2h, seed=sbase + 22)
            h2h_out["indep_adapt_vs_lin46_nom_async"] = paired_dual_stats_v75(_mat_ind(ind_new[ia], eps_sl, "async"), _mat_ind(det_ref["ind_r_by"]["LinearIdxV91_46p"], eps_sl, "async"), n_boot=nb_h2h, seed=sbase + 23)
            h2h_out["indep_adapt_vs_lin46_stress3_sla"] = paired_dual_stats_v75(_mat_stress3(sh_new[ia]), _mat_stress3(det_ref["sh_r_by"]["LinearIdxV91_46p"]), n_boot=nb_h2h, seed=sbase + 24)
            h2h_out["indep_adapt_vs_lin46_tighten_sla"] = paired_dual_stats_v75(_mat_shift(sh_new[ia], "ood_sla_tighten_pure", "met"), _mat_shift(det_ref["sh_r_by"]["LinearIdxV91_46p"], "ood_sla_tighten_pure", "met"), n_boot=nb_h2h, seed=sbase + 25)
            h2h_out["indep_adapt_vs_v8_tighten_sla"] = paired_dual_stats_v75(_mat_shift(sh_new[ia], "ood_sla_tighten_pure", "met"), _mat_shift(det_ref["sh_r_by"]["PredVQ_v8_Adapt"], "ood_sla_tighten_pure", "met"), n_boot=nb_h2h, seed=sbase + 26)
            h2h_out["indep_adapt_vs_v8_eesm_nom_async"] = paired_dual_stats_v75(_eesm_mat(eesm_new["eesm_nom"], ia, "async", sd_strs), _eesm_mat(eesm_ref_root["eesm_nom"], "PredVQ_v8_Adapt", "async", orig_sd_strs), n_boot=nb_h2h, seed=sbase + 27)
            h2h_out["indep_adapt_vs_v8_stress3_sla"] = paired_dual_stats_v75(_mat_stress3(sh_new[ia]), _mat_stress3(det_ref["sh_r_by"]["PredVQ_v8_Adapt"]), n_boot=nb_h2h, seed=sbase + 28)
            h2h_out["indep_adapt_vs_v8_nom_async"] = paired_dual_stats_v75(_mat_ind(ind_new[ia], eps_sl, "async"), _mat_ind(det_ref["ind_r_by"]["PredVQ_v8_Adapt"], eps_sl, "async"), n_boot=nb_h2h, seed=sbase + 29)
            h2h_out["indep_adapt_vs_v8_eesm_bler20_sla"] = paired_dual_stats_v75(_eesm_mat(eesm_new["eesm_bler20"], ia, "sla", sd_strs), _eesm_mat(eesm_ref_root["eesm_bler20"], "PredVQ_v8_Adapt", "sla", orig_sd_strs), n_boot=nb_h2h, seed=sbase + 30)
            h2h_out["indep_adapt_vs_lyap_final_nom_async"] = paired_dual_stats_v75(_mat_ind(ind_new[ia], eps_sl, "async"), _mat_ind(ext_ref["ind_r_by"]["Lyap_CPPO_PID_FinalIter"], eps_sl, "async"), n_boot=nb_h2h, seed=sbase + 31)
            h2h_out["indep_adapt_vs_lyap_final_stress3_sla"] = paired_dual_stats_v75(_mat_stress3(sh_new[ia]), _mat_stress3(ext_ref["sh_r_by"]["Lyap_CPPO_PID_FinalIter"]), n_boot=nb_h2h, seed=sbase + 32)
            h2h_out["indep_adapt_vs_lyap_final_tighten_sla"] = paired_dual_stats_v75(_mat_shift(sh_new[ia], "ood_sla_tighten_pure", "met"), _mat_shift(ext_ref["sh_r_by"]["Lyap_CPPO_PID_FinalIter"], "ood_sla_tighten_pure", "met"), n_boot=nb_h2h, seed=sbase + 33)
            h2h_out["indep_adapt_vs_lyap_val_stress3_sla"] = paired_dual_stats_v75(_mat_stress3(sh_new[ia]), _mat_stress3(ext_ref["sh_r_by"]["Lyap_CPPO_PID"]), n_boot=nb_h2h, seed=sbase + 34)
            h2h_out["indep_adapt_vs_lyap_val_tighten_sla"] = paired_dual_stats_v75(_mat_shift(sh_new[ia], "ood_sla_tighten_pure", "met"), _mat_shift(ext_ref["sh_r_by"]["Lyap_CPPO_PID"], "ood_sla_tighten_pure", "met"), n_boot=nb_h2h, seed=sbase + 35)

            # Operational rollout failure counts & reductions
            pa_cur = c19_panel_a[ia] if sl_nm == "cert19" else r20_panel_a[ia]
            lin_s3_fail = int(round((1.0 - float(s_lock["LinearIdxV91_46p"]["stress3_sla"]["mean"])) * pa_cur["stress3_total_rollouts"]))
            lyf_s3_fail = int(ext_lock_sl["Lyap_CPPO_PID_FinalIter"]["stress3_failures"])
            lyf_ti_fail = int(ext_lock_sl["Lyap_CPPO_PID_FinalIter"]["tighten_failures"])
            lyv_s3_fail = int(ext_lock_sl["Lyap_CPPO_PID"]["stress3_failures"])
            lyv_ti_fail = int(ext_lock_sl["Lyap_CPPO_PID"]["tighten_failures"])
            f_out["vs_Linear46_CEM"] = {
                "indep_stress3_failures": int(pa_cur["stress3_failures"]),
                "comp_stress3_failures": lin_s3_fail,
                "stress3_failure_reduction_pct": _failure_reduction_pct(int(pa_cur["stress3_failures"]), lin_s3_fail),
            }
            f_out["vs_Lyap_CPPO_PID_FinalIter"] = {
                "indep_stress3_failures": int(pa_cur["stress3_failures"]),
                "comp_stress3_failures": lyf_s3_fail,
                "stress3_failure_reduction_pct": _failure_reduction_pct(int(pa_cur["stress3_failures"]), lyf_s3_fail),
                "indep_tighten_failures": int(pa_cur["tighten_failures"]),
                "comp_tighten_failures": lyf_ti_fail,
                "tighten_failure_reduction_pct": _failure_reduction_pct(int(pa_cur["tighten_failures"]), lyf_ti_fail),
            }
            f_out["vs_Lyap_CPPO_PID_ValSel"] = {
                "indep_stress3_failures": int(pa_cur["stress3_failures"]),
                "comp_stress3_failures": lyv_s3_fail,
                "stress3_failure_reduction_pct": _failure_reduction_pct(int(pa_cur["stress3_failures"]), lyv_s3_fail),
                "indep_tighten_failures": int(pa_cur["tighten_failures"]),
                "comp_tighten_failures": lyv_ti_fail,
                "tighten_failure_reduction_pct": _failure_reduction_pct(int(pa_cur["tighten_failures"]), lyv_ti_fail),
            }

    details_doc = {
        "version": "v9_1_blind_indep_retrain_20261210",
        "smoke_mode": smoke_mode,
        "indep_retrain_seeds": seeds_indep,
        "cert19": {
            "ind_r_by": c19_ind,
            "sh_r_by": c19_sh,
            "eesm_raw": c19_eesm_raw,
            "cpp_ep": c19_cpp_ep,
        },
        "rep20": {
            "ind_r_by": r20_ind,
            "sh_r_by": r20_sh,
            "eesm_raw": r20_eesm_raw,
            "cpp_ep": r20_cpp_ep,
        },
    }
    write_json(details_p, details_doc)

    summary_doc = {
        "version": "v9_1_blind_indep_retrain_20261210",
        "smoke_mode": smoke_mode,
        "epistemic_status": "read_only_supplementary_disjoint_seed_retrain_replication_non_confirmatory",
        "allow_cert": allow_cert,
        "slices": [f"{split_nm}[{c19_eps[0]}..{c19_eps[-1]}]", f"{split_nm}[{r20_eps[0]}..{r20_eps[-1]}]"],
        "n_episodes_per_slice": len(c19_eps),
        "orig_seeds": seeds_orig,
        "indep_retrain_seeds": seeds_indep,
        "seeds_disjoint": set(seeds_orig).isdisjoint(set(seeds_indep)),
        "per_seed_permuted_train_episode_order": True,
        "weights_source": INDEP_RETRAIN_WEIGHTS_PATH.relative_to(ROOT).as_posix(),
        "weights_sha256": sha256_file(INDEP_RETRAIN_WEIGHTS_PATH),
        "protocol_sha256": prot_sha,
        "prior_locks_verified": locks,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "cross_language_parity_cpp17": {
            "n_arms_tested": int(cpp_parity["n_arms_tested"]),
            "n_snapshots": int(cpp_parity["n_snapshots"]),
            "total_snapshot_checks": int(cpp_parity["n_arms_tested"]) * int(cpp_parity["n_snapshots"]),
            "total_mismatches": int(cpp_parity["total_mismatches"]),
        },
        "cpp17_regression_vs_locked_v91_verified": cpp17_regression_verified,
        "combined_cert19_rep20_clopper_pearson": comb_cp,
        "cert19": {
            "slice": f"{split_nm}[{c19_eps[0]}..{c19_eps[-1]}]",
            "panel_a_16ue": c19_panel_a,
            "clopper_pearson_cluster": {"IndepRetrain_Adapt": cp_c19_adapt, "IndepRetrain_FinalIter": cp_c19_final},
            "seed_dispersion_10seeds": c19_disp,
            "panel_eesm_python": c19_eesm_sum,
            "panel_d_cpp17_7regimes": c19_cpp_res,
            "panel_d_eesm_bler20_variance_decomposition": c19_var_decomp,
            "paired_h2h": c19_h2h,
            "failure_reductions": c19_fail_red,
        },
        "rep20": {
            "slice": f"{split_nm}[{r20_eps[0]}..{r20_eps[-1]}]",
            "panel_a_16ue": r20_panel_a,
            "clopper_pearson_cluster": {"IndepRetrain_Adapt": cp_r20_adapt, "IndepRetrain_FinalIter": cp_r20_final},
            "seed_dispersion_10seeds": r20_disp,
            "panel_eesm_python": r20_eesm_sum,
            "panel_d_cpp17_7regimes": r20_cpp_res,
            "panel_d_eesm_bler20_variance_decomposition": r20_var_decomp,
            "paired_h2h": r20_h2h,
            "failure_reductions": r20_fail_red,
        },
    }
    write_json(summary_p, summary_doc)

    if not smoke_mode:
        write_json(receipt_p, {
            "status": "COMPLETED_ONCE",
            "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "slices": ["cert[3000..3103]", "cert[4000..4103]"],
            "n_episodes_per_slice": 104,
            "indep_retrain_seeds": list(INDEP_RETRAIN_SEEDS_10),
            "allow_cert": True,
            "protocol_sha256": prot_sha,
            "summary_sha256": sha256_file(summary_p),
            "details_sha256": sha256_file(details_p),
            "wall_seconds": summary_doc["wall_seconds"],
        })
        lock_files = {
            REL_BLIND_INDEP_STUDY.as_posix(): sha256_file(ROOT / REL_BLIND_INDEP_STUDY),
            BLIND_INDEP_PROTOCOL_PATH.as_posix(): sha256_file(ROOT / BLIND_INDEP_PROTOCOL_PATH),
            BLIND_INDEP_RECEIPT_PATH.as_posix(): sha256_file(receipt_p),
            BLIND_INDEP_SUMMARY_PATH.as_posix(): sha256_file(summary_p),
            BLIND_INDEP_DETAILS_PATH.as_posix(): sha256_file(details_p),
        }
        write_json(lock_p, {
            "version": "v9_1_blind_indep_retrain_20261210",
            "prior_locks_verified": 387,
            "new_locks": len(lock_files),
            "total_locks": 387 + len(lock_files),
            "files": lock_files,
        })

    c19a = c19_panel_a["IndepRetrain_Adapt"]
    r20a = r20_panel_a["IndepRetrain_Adapt"]
    print(
        f"[BLIND INDEP RETRAIN {'SMOKE' if smoke_mode else 'COMPLETE'}] wall={summary_doc['wall_seconds']}s | "
        f"CERT19 Adapt: SLA={c19a['nom_sla']['mean']*100:.2f}% ({c19a['nom_violations']} viol) "
        f"Asy={c19a['nom_async']['mean']*100:.2f}% 3Str={c19a['stress3_sla']['mean']*100:.2f}% Tight={c19a['tighten_sla']['mean']*100:.2f}% | "
        f"REP20 Adapt: SLA={r20a['nom_sla']['mean']*100:.2f}% ({r20a['nom_violations']} viol) "
        f"Asy={r20a['nom_async']['mean']*100:.2f}% 3Str={r20a['stress3_sla']['mean']*100:.2f}% Tight={r20a['tighten_sla']['mean']*100:.2f}% | "
        f"Combined CP 2-sided={comb_cp['IndepRetrain_Adapt']['two_sided_95_cp_lb_pct']:.2f}% "
        f"({comb_cp['IndepRetrain_Adapt']['clean_episodes']}/{comb_cp['IndepRetrain_Adapt']['n_episodes']})",
        flush=True,
    )
    return summary_doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only blind disjoint-seed retraining replication on CERT19 + REP20.")
    ap.add_argument("--freeze-protocol", action="store_true", help="Lock pre-execution SHA-256 protocol before running.")
    ap.add_argument("--execute-blind-once", action="store_true", help="Execute irreversible ONE-SHOT read-only blind eval.")
    ap.add_argument("--dry-run-smoke", action="store_true", help="Run non-blind train[0..7] 2-seed dry-run smoke test.")
    ap.add_argument("--workers", type=int, default=56, help="Parallel CPU workers.")
    args = ap.parse_args()

    if args.dry_run_smoke:
        with tempfile.TemporaryDirectory(prefix="v91_blind_indep_smoke_") as td:
            execute_blind_indep_retrain_once(workers=min(args.workers, 8), smoke_dir=Path(td))
        return
    if args.freeze_protocol:
        res = freeze_blind_indep_retrain_protocol()
        print(f"FROZEN PROTOCOL: {res['protocol_path']} | sha256={res['protocol_sha256']}")
        return
    if args.execute_blind_once:
        execute_blind_indep_retrain_once(workers=args.workers, smoke_dir=None)
        return
    ap.error("Specify one of --dry-run-smoke, --freeze-protocol, or --execute-blind-once.")


if __name__ == "__main__":
    main()
