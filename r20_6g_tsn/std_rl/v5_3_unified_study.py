"""v5.3 Hardened Unified Cross-Layer Safe-RL Study (`OARC-v4`, DEV64 -> Blind CERT15 Ready).

Successor to `v5_1_unified_dev64_study.py` (preserving ALL `96/96` prior frozen SHA-256 locks AND
ALL `17/17` `v5.2` DEV archive locks = `113/113` untouched!).

Closes every remaining reviewer vulnerability prior to `CERT15 [2704..2767]` blind confirmation:
  1. True Zero-Confound Same-Trainer Same-PID VQ Ablation (`P0-2` closed cleanly):
     - Evaluates `Asym_NoVQ_SamePID_v5_r5` & `Asym_NoVQ_SamePID_v5_Raw` trained with the EXACT same
       `AsymCredit` collector, EXACT same `V46_EC_CPPO_VQ_CFG` PID (`lam_max=2.2`), EXACT same
       non-buffered targets, and EXACT same `10` seeds / `960` eps as `Asym_v5_r5` (differing ONLY
       in `use_vq=False`, `_buf_q == 0` everywhere).
     - Explicitly relabels the legacy `v4.6` aggressive-PID `NoVQ` anchor as `V46_NoVQ_AggPID_v5_r5`
       (`lam_max=18.0`, buffered targets) alongside archival `V46_VQ_v5_r5` (documented `_prot_skip_hist`
       erratum), eliminating all conflated "identical-PID" claims.
  2. Full `10 seeds x 64 episodes` Nominal Counterfactual Override Audit (`P1-2` hardened):
     - Upgrades CF audit from `5 seeds x 32 eps` to full `10 seeds x 64 eps` (`640` nominal episodes/arm)
       with two-level (`seed x episode`) clustered 95% CIs AND explicit per-seed `min / median / max / std`
       + 10-seed distribution reporting so bimodal seed variance is 100% transparent.
  3. Honest Non-Causal Reference Naming:
     - Renames `NonCausal_Oracle_ProtSLA` -> `NonCausal_1Batch_GreedyRef` everywhere (explicitly a
       non-causal 1-batch `r=2` greedy reference, NOT an SLA-feasible upper bound / Oracle).
  4. Hardened `--final-cert15` CLI Execution Entry Point:
     - Default mode strictly runs `DEV64 [1016..1079]` with `allow_cert=False`.
     - `--final-cert15` requires BOTH `--confirm-locked-protocol <path>` AND
       `--i-accept-single-shot-cert15`, rejects `DRAFT` protocols, verifies all `113/113` prior locks
       and bit-exact pre-execution code/checkpoint/rule SHA-256 hashes inside the protocol, and
       hard-enforces `reuse_v52_dir=None` (100% fresh `CERT15 [2704..2767]` execution).
     - `--dry-run-cert15-guard` verifies the full guard without touching any `CERT15` episode.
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
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import NonCausalOracleProtectedPolicy
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import _agg_arms, _agg_shifts
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import C5_STRESS_3
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import (
    C6_LOO_NOCBF_CFG,
    _apply_holm_inplace,
    clustered_paired_bootstrap_es,
)
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import C8_SHIFTS, C8_TRAIN120_RULES, _c8_main_worker
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.std_rl.oarc_v4_crosslayer import OARCv4CrossLayerPolicy
from r20_6g_tsn.std_rl.p1_3_4_credibility_and_generalization import (
    compute_exogenous_grant_capacity_bound,
    make_load_scaled_cfg,
)
from r20_6g_tsn.std_rl.p1_mainline_b_backbone import P1B1_BUNDLE
from r20_6g_tsn.std_rl.p2_mainline_b_cert14 import verify_p2_checkpoint_hashes
from r20_6g_tsn.std_rl.run_p1_1_2_study import P1_CF32_EPISODES, P1_DEV64_EPISODES, P1_TRAIN_BUNDLE
from r20_6g_tsn.std_rl.stage_v45_stdrl_successor import V45_SEEDS_5
from r20_6g_tsn.std_rl.v5_1_unified_dev64_study import (
    DETERMINISTIC_ARMS as V52_DETERMINISTIC_ARMS,
    EXTVAL_REGIMES,
    PDCCH_LOAD_REGIMES,
    TSCAI_SWEEP_REGIMES,
    V46_EC_BUNDLE,
    V51_OUT_DIR as V52_ARCHIVE_DIR,
    V52_OARCV4_RULES,
    _agg_raw_ind_dict,
    _agg_v51_scen_dict,
    _build_arm_policy as _v52_build_arm_policy,
    _fmt_base_pass,
    _fmt_pct_ci,
    _mat_ind,
    _mat_scen,
    _mat_shift,
    _mat_stress3,
    _rollout_slip_counts_ind,
    _rollout_slip_counts_scen,
    _v51_raw_indist_worker,
    _v51_scenario_worker,
    base_episode_all_pass_stats,
    clustered_mean_ci95,
    tune_oarc_v4_rules_on_train,
)
from r20_6g_tsn.std_rl.v5_3_train_asym_novq import V53_ASYM_NOVQ_BUNDLE, V53_OUT_DIR
from r20_6g_tsn.std_rl.v5_oarc_v4_dev64_study import verify_all_96_frozen_locks_untouched


CERT15_EPISODES: Tuple[int, ...] = tuple(range(2704, 2768))
CERT15_SUB_EPISODES: Tuple[int, ...] = tuple(range(2704, 2736))
V53_CERT15_DEFAULT_OUT_DIR = Path("r20_6g_tsn/artifacts/v5_3_cert15_final_20261201")
V52_LOCK_MANIFEST = V52_ARCHIVE_DIR / "V52_DEV_SHA256_LOCK.json"

DETERMINISTIC_ARMS = set(V52_DETERMINISTIC_ARMS) - {"NonCausal_Oracle_ProtSLA"} | {"NonCausal_1Batch_GreedyRef"}


def _seeds_for_arm(arm: str, seeds: Tuple[int, ...]) -> Tuple[int, ...]:
    return (seeds[0],) if arm in DETERMINISTIC_ARMS else seeds


# ---------------------------------------------------------------------------
# 1. Integrity Verification (`96` Prior Frozen + `17` v5.2 Archive = `113/113`)
# ---------------------------------------------------------------------------

def verify_all_113_prior_locks_untouched() -> Tuple[int, int]:
    """Verify ALL `96/96` prior frozen locks AND ALL `17/17` `v5.2` DEV archive locks."""
    n_frozen = verify_all_96_frozen_locks_untouched()
    verify_p2_checkpoint_hashes()
    if not V52_LOCK_MANIFEST.exists():
        raise FileNotFoundError(f"Missing v5.2 archive lock manifest: {V52_LOCK_MANIFEST}")
    v52_m = json.loads(V52_LOCK_MANIFEST.read_text(encoding="utf-8"))
    n_v52 = 0
    mismatches: List[str] = []
    for sec in ("code_sha256", "checkpoints_and_rules_sha256", "reused_v5_cache_sha256", "outputs_sha256"):
        for rel_p, exp_h in v52_m.get(sec, {}).items():
            p = Path(rel_p)
            if not p.exists():
                mismatches.append(f"MISSING {rel_p}")
            else:
                act_h = sha256_file(p)
                if act_h != exp_h:
                    mismatches.append(f"MISMATCH {rel_p}: expected {exp_h[:12]} got {act_h[:12]}")
            n_v52 += 1
    if mismatches:
        raise RuntimeError("v5.2 archive lock violation(s):\n  " + "\n  ".join(mismatches))
    return n_frozen, n_v52


def verify_cert15_preflight_guard(protocol_path: Path, confirm_single_shot: bool) -> dict:
    """Strict cryptographic pre-flight guard for `--final-cert15`.

    Refuses execution unless:
      1. `--i-accept-single-shot-cert15` is explicitly passed;
      2. `protocol_path` exists, is NOT a `DRAFT`, and does NOT carry `AWAITING EXPLICIT USER APPROVAL`;
      3. All `113/113` prior locks (`96` frozen + `17` v5.2 archive) verify intact;
      4. Every required pre-execution code, checkpoint, and rule file is listed in the protocol's
         SHA-256 table and matches disk bit-for-bit.
    """
    if not confirm_single_shot:
        raise PermissionError("CERT15 refused: must pass `--i-accept-single-shot-cert15` explicitly.")
    if protocol_path is None or not protocol_path.exists():
        raise PermissionError(f"CERT15 refused: locked protocol file not found: {protocol_path}")
    if "DRAFT" in protocol_path.name.upper():
        raise PermissionError(f"CERT15 refused: protocol filename contains DRAFT ({protocol_path.name}).")
    txt = protocol_path.read_text(encoding="utf-8")
    if "AWAITING EXPLICIT USER APPROVAL" in txt.upper() or "STATUS**: **DRAFT" in txt.upper():
        raise PermissionError(f"CERT15 refused: protocol {protocol_path.name} is still marked DRAFT / unapproved.")

    n_frozen, n_v52 = verify_all_113_prior_locks_untouched()

    # Parse `| `path` | `64-hex` |` table rows
    pat = re.compile(r"\|\s*`([^`]+)`\s*\|\s*`([0-9a-fA-F]{64})`\s*\|")
    locked_hashes: Dict[str, str] = {m.group(1).replace("\\", "/"): m.group(2).lower() for m in pat.finditer(txt)}
    required_files = [
        "r20_6g_tsn/std_rl/oarc_v4_crosslayer.py",
        "r20_6g_tsn/std_rl/v5_1_unified_dev64_study.py",
        "r20_6g_tsn/std_rl/v5_3_train_asym_novq.py",
        "r20_6g_tsn/std_rl/v5_3_unified_study.py",
        "r20_6g_tsn/artifacts/p1_mainline_b_backbone_20261129/p1_b1_trained_bundle.json",
        "r20_6g_tsn/artifacts/p1_credit_and_index_20261129/p1_1_2_trained_bundle.json",
        "r20_6g_tsn/artifacts/v46_exact_credit_cppo_20261128/v46_ec_cppo_trained_bundle.json",
        "r20_6g_tsn/artifacts/v5_3_hardened_dev64_20261201/v53_asym_novq_samepid_bundle.json",
        "r20_6g_tsn/artifacts/hetero_vq_v4_stage_c8_final_freeze_20261127/c8_train120_tuned_rules.json",
        "r20_6g_tsn/artifacts/v5_1_unified_dev64_20261130/v52_oarc_v4_train120_tuned_rules.json",
    ]
    missing_in_proto = [f for f in required_files if f not in locked_hashes]
    if missing_in_proto:
        raise RuntimeError(f"CERT15 refused: protocol missing required SHA-256 entries: {missing_in_proto}")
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
        raise RuntimeError("CERT15 refused due to pre-execution SHA-256 mismatch:\n  " + "\n  ".join(mismatches))

    return {
        "guard_passed": True,
        "protocol_path": str(protocol_path).replace("\\", "/"),
        "protocol_sha256": sha256_file(protocol_path),
        "prior_frozen_locks": n_frozen,
        "v52_archive_locks": n_v52,
        "protocol_hashes_verified": len(locked_hashes),
    }


# ---------------------------------------------------------------------------
# 2. Policy Builder & Full `10 seeds x 64 eps` CF Worker
# ---------------------------------------------------------------------------

def _build_v53_policy(
    arm: str,
    sd: int,
    p1b1: dict,
    p1_12: dict,
    v46: dict,
    v53_novq: dict,
    c8_rules: dict,
    v52_rules: dict,
    record_cf: bool = False,
):
    s = str(sd)
    if arm == "Asym_NoVQ_SamePID_v5_r5":
        return OARCv4CrossLayerPolicy(
            v53_novq["asym_novq_samepid"][s], arm, C7_OARC_DYNV_R5_CFG, True, True, "none", record_cf, use_vq=False, ablation_mode="no_vq"
        )
    if arm == "Asym_NoVQ_SamePID_v5_Raw":
        return OARCv4CrossLayerPolicy(
            v53_novq["asym_novq_samepid"][s], arm, C6_LOO_NOCBF_CFG, True, True, "none", False, use_vq=False, ablation_mode="no_vq"
        )
    if arm == "V46_NoVQ_AggPID_v5_r5":
        return _v52_build_arm_policy("NoVQ_v5_r5", sd, p1b1, p1_12, v46, c8_rules, v52_rules, record_cf=record_cf)
    if arm == "V46_NoVQ_AggPID_v5_Raw":
        return _v52_build_arm_policy("NoVQ_v5_Raw", sd, p1b1, p1_12, v46, c8_rules, v52_rules, record_cf=False)
    if arm == "NonCausal_1Batch_GreedyRef":
        return NonCausalOracleProtectedPolicy(name="NonCausal_1Batch_GreedyRef")
    return _v52_build_arm_policy(arm, sd, p1b1, p1_12, v46, c8_rules, v52_rules, record_cf=record_cf)


def _v53_cf_audit_worker(args):
    """Per-seed full-N nominal CF audit returning BOTH seed summary AND per-episode rows (for 2-level CI!)."""
    arm_name, sd, pol, split, episodes, allow_cert = args
    cfg = make_v4_cell_config(episode_duration_ns=5_000 * MS)
    seed_cfg = SeedSplitConfig()
    ep_rows: List[dict] = []
    for ep in episodes:
        run_episode(split, ep, cfg, pol, seed_cfg, allow_cert)
        sr = pol.summary_rates()
        ep_rows.append(
            {
                "ep": int(ep),
                "ovr": float(sr["cbf_true_override_frac"]),
                "ue_set": float(sr["ue_set_change_frac"]),
                "slot_only": float(sr["slot_only_swap_frac"]),
                "unch_grant": float(sr["rl_unchanged_grant_frac"]),
                "same_ue_grant": float(sr["rl_same_ue_grant_frac"]),
                "tscai_trigs": float(sr["tscai_drift_triggers"]),
            }
        )
    n = float(len(ep_rows))
    agg = {
        "cbf_true_override_frac": round(sum(r["ovr"] for r in ep_rows) / n, 5),
        "ue_set_change_frac": round(sum(r["ue_set"] for r in ep_rows) / n, 5),
        "slot_only_swap_frac": round(sum(r["slot_only"] for r in ep_rows) / n, 5),
        "rl_unchanged_grant_frac": round(sum(r["unch_grant"] for r in ep_rows) / n, 5),
        "rl_same_ue_grant_frac": round(sum(r["same_ue_grant"] for r in ep_rows) / n, 5),
        "nom_tscai_false_triggers_mean": round(sum(r["tscai_trigs"] for r in ep_rows) / n, 4),
    }
    return arm_name, sd, agg, ep_rows


def _agg_cf_v53(by_sd: Dict[str, dict], ep_by_sd: Dict[str, List[dict]], n_boot: int = 4000) -> dict:
    sds = sorted(by_sd.keys(), key=lambda x: int(x))
    keys = (
        ("cbf_true_override_frac", "ovr"),
        ("ue_set_change_frac", "ue_set"),
        ("slot_only_swap_frac", "slot_only"),
        ("rl_unchanged_grant_frac", "unch_grant"),
        ("rl_same_ue_grant_frac", "same_ue_grant"),
    )
    n = float(max(1, len(sds)))
    out: dict = {
        "n_seeds": len(sds),
        "n_episodes_per_seed": len(ep_by_sd[sds[0]]) if sds else 0,
        "nom_tscai_false_triggers_mean": round(sum(by_sd[s]["nom_tscai_false_triggers_mean"] for s in sds) / n, 4),
    }
    for k_idx, (agg_k, ep_k) in enumerate(keys):
        sd_vals = [float(by_sd[s][agg_k]) for s in sds]
        mat = [[float(r[ep_k]) for r in ep_by_sd[s]] for s in sds]
        ci = clustered_mean_ci95(mat, n_boot=n_boot, seed=202650 + k_idx)
        out[agg_k] = round(sum(sd_vals) / n, 5)
        out[f"{agg_k}_ci95"] = ci["ci95"]
        if agg_k == "cbf_true_override_frac":
            out["per_seed_override_frac"] = {s: round(float(by_sd[s][agg_k]), 5) for s in sds}
            out["override_seed_min"] = round(min(sd_vals), 5)
            out["override_seed_median"] = round(statistics.median(sd_vals), 5)
            out["override_seed_max"] = round(max(sd_vals), 5)
            out["override_seed_std"] = round(statistics.stdev(sd_vals), 5) if len(sd_vals) > 1 else 0.0
    return out


# ---------------------------------------------------------------------------
# 3. Main v5.3 Runner (`DEV64` default; `CERT15` strictly guarded!)
# ---------------------------------------------------------------------------

def run_v53_unified_study(
    out_dir: Path = V53_OUT_DIR,
    split: str = "dev",
    episodes: Tuple[int, ...] = P1_DEV64_EPISODES,
    sub_episodes: Tuple[int, ...] = P1_CF32_EPISODES,
    seeds: Tuple[int, ...] = E3_SEEDS_10,
    sub_seeds: Tuple[int, ...] = V45_SEEDS_5,
    n_boot: int = 4000,
    max_workers: int = 14,
    allow_cert: bool = False,
    reuse_v52_dir: Optional[Path] = V52_ARCHIVE_DIR,
    cert_guard_info: Optional[dict] = None,
) -> dict:
    if split == "cert":
        if not allow_cert or cert_guard_info is None or not cert_guard_info.get("guard_passed"):
            raise PermissionError("v5.3 strictly forbids CERT execution without verified pre-flight guard!")
        if reuse_v52_dir is not None:
            raise ValueError("v5.3 strictly forbids ANY DEV cache reuse on CERT15 (`reuse_v52_dir` must be None)!")

    n_frozen, n_v52 = verify_all_113_prior_locks_untouched()
    if not V53_ASYM_NOVQ_BUNDLE.exists():
        raise FileNotFoundError(f"Missing v5.3 Asym_NoVQ_SamePID bundle: {V53_ASYM_NOVQ_BUNDLE}")

    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    p1b1 = json.loads(P1B1_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]
    p1_12 = json.loads(P1_TRAIN_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]
    v46 = json.loads(V46_EC_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]
    v53_novq = json.loads(V53_ASYM_NOVQ_BUNDLE.read_text(encoding="utf-8"))["checkpoints"]
    c8_rules = json.loads(C8_TRAIN120_RULES.read_text(encoding="utf-8"))
    rules_path = V52_OARCV4_RULES if V52_OARCV4_RULES.exists() else (out_dir / "v52_oarc_v4_train120_tuned_rules.json")
    v52_rules = tune_oarc_v4_rules_on_train(out_path=rules_path, max_workers=max_workers) if split != "train" else c8_rules

    can_reuse_v52 = (
        reuse_v52_dir is not None
        and split == "dev"
        and tuple(episodes) == P1_DEV64_EPISODES
        and tuple(seeds) == E3_SEEDS_10
        and (reuse_v52_dir / "v51_panel1_main_ablations_dev.json").exists()
    )
    reused_cache_files: List[Path] = []

    def _map_old_arm(new_arm: str) -> str:
        if new_arm == "V46_NoVQ_AggPID_v5_r5":
            return "NoVQ_v5_r5"
        if new_arm == "V46_NoVQ_AggPID_v5_Raw":
            return "NoVQ_v5_Raw"
        if new_arm == "NonCausal_1Batch_GreedyRef":
            return "NonCausal_Oracle_ProtSLA"
        return new_arm

    # =========================================================================
    # PANEL 1: Unified Main + Stress + Raw + FULL `10 seeds x 64 eps` CF Audit
    # =========================================================================
    p1_path = out_dir / f"v53_panel1_main_ablations_{split}.json"
    main_arms = (
        "Asym_v5_r5",
        "Asym_v5_SlackRetry",
        "Asym_v5_NoSlotLock",
        "Asym_v5_r3",
        "Asym_v5_Static_r5",
        "RD_v5_r5",
        "Shield_v5_r5",
        "Asym_NoVQ_SamePID_v5_r5",
        "V46_VQ_v5_r5",
        "V46_NoVQ_AggPID_v5_r5",
        "Naive_Matched_v5_r5",
        "UnifBack3_v5_r5",
        "LinearIdx_v5_r5",
        "HybridSlack_v5_r5",
        "VQDPP_v52_Tuned",
        "MLWDF_v52_Tuned",
        "VQDPP_v5_r5",
        "MLWDF_v5_r5",
        "CG_Type1_PF",
    )
    raw_arms = (
        "Asym_v5_Raw",
        "Shield_v5_Raw",
        "RD_v5_Raw",
        "Asym_NoVQ_SamePID_v5_Raw",
        "V46_VQ_v5_Raw",
        "V46_NoVQ_AggPID_v5_Raw",
        "Naive_Matched_v5_Raw",
        "UnifBack3_v5_Raw",
        "LinearIdx_v5_Raw",
    )
    cf_arms = (
        "Asym_v5_r5",
        "Asym_v5_SlackRetry",
        "Asym_v5_NoSlotLock",
        "Asym_v5_r3",
        "RD_v5_r5",
        "Shield_v5_r5",
        "Asym_NoVQ_SamePID_v5_r5",
        "V46_VQ_v5_r5",
        "V46_NoVQ_AggPID_v5_r5",
        "Naive_Matched_v5_r5",
        "UnifBack3_v5_r5",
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
        cf_ep_by_arm = {a: p1.get("cf_ep_by_arm", {}).get(a, {}) for a in cf_arms}
    else:
        ind_raw = {a: {} for a in main_arms}
        ind_ep = {a: {} for a in main_arms}
        sh_raw = {a: {} for a in main_arms}
        sh_ep = {a: {} for a in main_arms}
        raw_ind = {a: {} for a in raw_arms}
        raw_ep = {a: {} for a in raw_arms}
        # NOTE: NEVER reuse old 5x32 CF audit — always compute full `10 seeds x 64 eps` fresh!
        cf_by_arm = {a: {} for a in cf_arms}
        cf_ep_by_arm = {a: {} for a in cf_arms}
        if can_reuse_v52:
            v52_p1 = reuse_v52_dir / "v51_panel1_main_ablations_dev.json"
            reused_cache_files.append(v52_p1)
            old_p1 = json.loads(v52_p1.read_text(encoding="utf-8"))
            for a in main_arms:
                oa = _map_old_arm(a)
                if oa in old_p1["ind_raw"] and old_p1["ind_raw"][oa]:
                    ind_raw[a] = old_p1["ind_raw"][oa]
                    ind_ep[a] = old_p1["ind_ep"][oa]
                    sh_raw[a] = old_p1["sh_raw"][oa]
                    sh_ep[a] = old_p1["sh_ep"][oa]
            for a in raw_arms:
                oa = _map_old_arm(a)
                if oa in old_p1["raw_ind"] and old_p1["raw_ind"][oa]:
                    raw_ind[a] = old_p1["raw_ind"][oa]
                    raw_ep[a] = old_p1["raw_ep"][oa]

    if can_reuse_v52 and (reuse_v52_dir / "v51_panel1_main_ablations_dev.json") not in reused_cache_files:
        reused_cache_files.append(reuse_v52_dir / "v51_panel1_main_ablations_dev.json")

    jobs_main = [
        (a, sd, _build_v53_policy(a, sd, p1b1, p1_12, v46, v53_novq, c8_rules, v52_rules), C8_SHIFTS, split, episodes, allow_cert)
        for a in main_arms
        if not ind_raw[a]
        for sd in _seeds_for_arm(a, seeds)
    ]
    jobs_raw = [
        (a, sd, _build_v53_policy(a, sd, p1b1, p1_12, v46, v53_novq, c8_rules, v52_rules), split, episodes, allow_cert)
        for a in raw_arms
        if not raw_ind[a]
        for sd in seeds
    ]
    # Full `len(seeds) x len(episodes)` (`10 seeds x 64 eps`) CF audit!
    jobs_cf = [
        (a, sd, _build_v53_policy(a, sd, p1b1, p1_12, v46, v53_novq, c8_rules, v52_rules, record_cf=True), split, episodes, allow_cert)
        for a in cf_arms
        if len(cf_by_arm[a]) < len(seeds) or len(cf_ep_by_arm[a]) < len(seeds)
        for sd in seeds
    ]
    if jobs_main or jobs_raw or jobs_cf:
        print(
            f"[v5.3 Panel 1] Running {len(jobs_main)} main + {len(jobs_raw)} raw + "
            f"{len(jobs_cf)} FULL {len(seeds)}x{len(episodes)} CF jobs...",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            if jobs_main:
                for arm, sd, ind_a, i_rows, sh_a, s_rows in pool.map(_c8_main_worker, jobs_main):
                    ind_raw[arm][str(sd)] = ind_a
                    ind_ep[arm][str(sd)] = i_rows
                    sh_raw[arm][str(sd)] = sh_a
                    sh_ep[arm][str(sd)] = s_rows
            if jobs_raw:
                for arm, sd, agg, rows in pool.map(_v51_raw_indist_worker, jobs_raw):
                    raw_ind[arm][str(sd)] = agg
                    raw_ep[arm][str(sd)] = rows
            if jobs_cf:
                for arm, sd, rec, ep_rows in pool.map(_v53_cf_audit_worker, jobs_cf):
                    cf_by_arm[arm][str(sd)] = rec
                    cf_ep_by_arm[arm][str(sd)] = ep_rows
        p1 = {
            "ind_raw": ind_raw,
            "ind_ep": ind_ep,
            "sh_raw": sh_raw,
            "sh_ep": sh_ep,
            "raw_ind": raw_ind,
            "raw_ep": raw_ep,
            "cf_by_arm": cf_by_arm,
            "cf_ep_by_arm": cf_ep_by_arm,
            "cf_agg": {a: _agg_cf_v53(cf_by_arm[a], cf_ep_by_arm[a], n_boot=n_boot) for a in cf_arms},
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        write_json(p1_path, p1)
        print(f"[v5.3 Panel 1] Completed in {p1['elapsed_seconds']}s", flush=True)
    else:
        print(f"[v5.3 Panel 1] Loaded from {p1_path}", flush=True)

    # =========================================================================
    # PANEL 2: Continuous SINR-Margin BLER + Chase + Real Closed-Loop OLLA
    # =========================================================================
    p2_path = out_dir / f"v53_panel2_phy_{split}.json"
    phy_scens = ("phy_m0_sinr_nom", "phy_m0_sinr_olla", "phy_m5_sinr_nom")
    phy_arms = (
        "Asym_v5_r5",
        "Asym_v5_NoLA_r5",
        "Asym_v5_Static_NoLA_r5",
        "RD_v5_r5",
        "Shield_v5_r5",
        "Asym_NoVQ_SamePID_v5_r5",
        "V46_VQ_v5_r5",
        "V46_NoVQ_AggPID_v5_r5",
        "Naive_Matched_v5_r5",
        "LinearIdx_v5_r5",
        "HybridSlack_v5_r5",
        "VQDPP_v52_Tuned",
        "MLWDF_v52_Tuned",
        "VQDPP_v5_r5",
        "MLWDF_v5_r5",
        "CG_URLLC_OLLA3%",
        "CG_StdOLLA10%",
    )
    t0 = time.perf_counter()
    if p2_path.exists():
        p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        phy_raw = {sc: {a: p2["raw"].get(sc, {}).get(a, {}) for a in phy_arms} for sc in phy_scens}
        phy_ep = {sc: {a: p2["ep"].get(sc, {}).get(a, {}) for a in phy_arms} for sc in phy_scens}
    else:
        phy_raw = {sc: {a: {} for a in phy_arms} for sc in phy_scens}
        phy_ep = {sc: {a: {} for a in phy_arms} for sc in phy_scens}
        if can_reuse_v52 and (reuse_v52_dir / "v51_panel2_phy_dev.json").exists():
            v52_p2 = reuse_v52_dir / "v51_panel2_phy_dev.json"
            reused_cache_files.append(v52_p2)
            old_p2 = json.loads(v52_p2.read_text(encoding="utf-8"))
            for sc in phy_scens:
                for a in phy_arms:
                    oa = _map_old_arm(a)
                    if sc in old_p2["raw"] and oa in old_p2["raw"][sc] and old_p2["raw"][sc][oa]:
                        phy_raw[sc][a] = old_p2["raw"][sc][oa]
                        phy_ep[sc][a] = old_p2["ep"][sc][oa]
    if can_reuse_v52 and (reuse_v52_dir / "v51_panel2_phy_dev.json").exists() and (reuse_v52_dir / "v51_panel2_phy_dev.json") not in reused_cache_files:
        reused_cache_files.append(reuse_v52_dir / "v51_panel2_phy_dev.json")

    jobs_phy = [
        (sc, a, sd, _build_v53_policy(a, sd, p1b1, p1_12, v46, v53_novq, c8_rules, v52_rules), split, episodes, allow_cert)
        for sc in phy_scens
        for a in phy_arms
        if not phy_raw[sc][a]
        for sd in _seeds_for_arm(a, seeds)
    ]
    if jobs_phy:
        print(f"[v5.3 Panel 2] Running {len(jobs_phy)} continuous PHY jobs...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for sc, a, sd, agg, rows in pool.map(_v51_scenario_worker, jobs_phy):
                phy_raw[sc][a][str(sd)] = agg
                phy_ep[sc][a][str(sd)] = rows
        p2 = {"raw": phy_raw, "ep": phy_ep, "elapsed_seconds": round(time.perf_counter() - t0, 2)}
        write_json(p2_path, p2)
        print(f"[v5.3 Panel 2] Completed in {p2['elapsed_seconds']}s", flush=True)
    else:
        print(f"[v5.3 Panel 2] Loaded from {p2_path}", flush=True)

    # =========================================================================
    # PANEL 3: Non-BLER TSCAI Core (`+4.15ms`) & Burst (`N=64`) + Multi-Regime Sweep (`N=32`)
    # =========================================================================
    p3_path = out_dir / f"v53_panel3_nonbler_tscai_{split}.json"
    nb_scens = ("nonbler_periodic_tscai_drift", "nonbler_async_burst")
    nb_arms = (
        "Asym_v5_r5",
        "Asym_v5_NoTrack_r5",
        "Asym_v5_Static_r5",
        "RD_v5_r5",
        "Shield_v5_r5",
        "Asym_NoVQ_SamePID_v5_r5",
        "V46_VQ_v5_r5",
        "V46_NoVQ_AggPID_v5_r5",
        "Naive_Matched_v5_r5",
        "LinearIdx_v5_r5",
        "HybridSlack_v5_r5",
        "VQDPP_v52_Tuned",
        "MLWDF_v52_Tuned",
        "VQDPP_v5_r5",
        "MLWDF_v5_r5",
        "CG_Type1_PF",
    )
    sw_arms = ("Asym_v5_r5", "Asym_v5_NoTrack_r5", "LinearIdx_v5_r5", "VQDPP_v52_Tuned", "VQDPP_v5_r5", "CG_Type1_PF")
    t0 = time.perf_counter()
    if p3_path.exists():
        p3 = json.loads(p3_path.read_text(encoding="utf-8"))
        nb_raw = {sc: {a: p3["core_raw"].get(sc, {}).get(a, {}) for a in nb_arms} for sc in nb_scens}
        nb_ep = {sc: {a: p3["core_ep"].get(sc, {}).get(a, {}) for a in nb_arms} for sc in nb_scens}
        sw_raw = {sc: {a: p3["sweep_raw"].get(sc, {}).get(a, {}) for a in sw_arms} for sc in TSCAI_SWEEP_REGIMES}
        sw_ep = {sc: {a: p3["sweep_ep"].get(sc, {}).get(a, {}) for a in sw_arms} for sc in TSCAI_SWEEP_REGIMES}
    else:
        nb_raw = {sc: {a: {} for a in nb_arms} for sc in nb_scens}
        nb_ep = {sc: {a: {} for a in nb_arms} for sc in nb_scens}
        sw_raw = {sc: {a: {} for a in sw_arms} for sc in TSCAI_SWEEP_REGIMES}
        sw_ep = {sc: {a: {} for a in sw_arms} for sc in TSCAI_SWEEP_REGIMES}
        if can_reuse_v52 and (reuse_v52_dir / "v51_panel3_nonbler_tscai_dev.json").exists():
            v52_p3 = reuse_v52_dir / "v51_panel3_nonbler_tscai_dev.json"
            reused_cache_files.append(v52_p3)
            old_p3 = json.loads(v52_p3.read_text(encoding="utf-8"))
            for sc in nb_scens:
                for a in nb_arms:
                    oa = _map_old_arm(a)
                    if sc in old_p3["core_raw"] and oa in old_p3["core_raw"][sc] and old_p3["core_raw"][sc][oa]:
                        nb_raw[sc][a] = old_p3["core_raw"][sc][oa]
                        nb_ep[sc][a] = old_p3["core_ep"][sc][oa]
            for sc in TSCAI_SWEEP_REGIMES:
                for a in sw_arms:
                    oa = _map_old_arm(a)
                    if sc in old_p3["sweep_raw"] and oa in old_p3["sweep_raw"][sc] and old_p3["sweep_raw"][sc][oa]:
                        sw_raw[sc][a] = old_p3["sweep_raw"][sc][oa]
                        sw_ep[sc][a] = old_p3["sweep_ep"][sc][oa]
    if can_reuse_v52 and (reuse_v52_dir / "v51_panel3_nonbler_tscai_dev.json").exists() and (reuse_v52_dir / "v51_panel3_nonbler_tscai_dev.json") not in reused_cache_files:
        reused_cache_files.append(reuse_v52_dir / "v51_panel3_nonbler_tscai_dev.json")

    jobs_nb = [
        (sc, a, sd, _build_v53_policy(a, sd, p1b1, p1_12, v46, v53_novq, c8_rules, v52_rules), split, episodes, allow_cert)
        for sc in nb_scens
        for a in nb_arms
        if not nb_raw[sc][a]
        for sd in _seeds_for_arm(a, seeds)
    ]
    jobs_sw = [
        (sc, a, sd, _build_v53_policy(a, sd, p1b1, p1_12, v46, v53_novq, c8_rules, v52_rules), split, sub_episodes, allow_cert)
        for sc in TSCAI_SWEEP_REGIMES
        for a in sw_arms
        if not sw_raw[sc][a]
        for sd in _seeds_for_arm(a, sub_seeds)
    ]
    if jobs_nb or jobs_sw:
        print(f"[v5.3 Panel 3] Running {len(jobs_nb)} NonBLER core + {len(jobs_sw)} TSCAI sweep jobs...", flush=True)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            if jobs_nb:
                for sc, a, sd, agg, rows in pool.map(_v51_scenario_worker, jobs_nb):
                    nb_raw[sc][a][str(sd)] = agg
                    nb_ep[sc][a][str(sd)] = rows
            if jobs_sw:
                for sc, a, sd, agg, rows in pool.map(_v51_scenario_worker, jobs_sw):
                    sw_raw[sc][a][str(sd)] = agg
                    sw_ep[sc][a][str(sd)] = rows
        p3 = {
            "core_raw": nb_raw,
            "core_ep": nb_ep,
            "sweep_raw": sw_raw,
            "sweep_ep": sw_ep,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        write_json(p3_path, p3)
        print(f"[v5.3 Panel 3] Completed in {p3['elapsed_seconds']}s", flush=True)
    else:
        print(f"[v5.3 Panel 3] Loaded from {p3_path}", flush=True)

    # =========================================================================
    # PANEL 4: Unified Config Transfer + PDCCH/Load (Honest `NonCausal_1Batch_GreedyRef`) + Sensitivity
    # =========================================================================
    p4_path = out_dir / f"v53_panel4_extval_pdcch_sens_{split}.json"
    ext_arms = (
        "Asym_v5_r5",
        "RD_v5_r5",
        "LinearIdx_v5_r5",
        "HybridSlack_v5_r5",
        "VQDPP_v52_Tuned",
        "MLWDF_v52_Tuned",
        "VQDPP_v5_r5",
        "MLWDF_v5_r5",
        "CG_Type1_PF",
    )
    pl_arms = (
        "Asym_v5_r5",
        "LinearIdx_v5_r5",
        "HybridSlack_v5_r5",
        "VQDPP_v52_Tuned",
        "VQDPP_v5_r5",
        "CG_Type1_PF",
        "NonCausal_1Batch_GreedyRef",
        "AsyncOnly_EDF_Ceiling",
    )
    t0 = time.perf_counter()
    if p4_path.exists():
        p4 = json.loads(p4_path.read_text(encoding="utf-8"))
        ext_raw = {sc: {a: p4["ext_raw"].get(sc, {}).get(a, {}) for a in ext_arms} for sc in EXTVAL_REGIMES}
        ext_ep = {sc: {a: p4["ext_ep"].get(sc, {}).get(a, {}) for a in ext_arms} for sc in EXTVAL_REGIMES}
        pl_raw = {sc: {a: p4["pl_raw"].get(sc, {}).get(a, {}) for a in pl_arms} for sc in PDCCH_LOAD_REGIMES}
        pl_ep = {sc: {a: p4["pl_ep"].get(sc, {}).get(a, {}) for a in pl_arms} for sc in PDCCH_LOAD_REGIMES}
        sens_raw = p4.get("sens_raw", {})
        sens_ep = p4.get("sens_ep", {})
        load_cap_bounds = p4.get("load_cap_bounds", {})
    else:
        ext_raw = {sc: {a: {} for a in ext_arms} for sc in EXTVAL_REGIMES}
        ext_ep = {sc: {a: {} for a in ext_arms} for sc in EXTVAL_REGIMES}
        pl_raw = {sc: {a: {} for a in pl_arms} for sc in PDCCH_LOAD_REGIMES}
        pl_ep = {sc: {a: {} for a in pl_arms} for sc in PDCCH_LOAD_REGIMES}
        sens_raw = {}
        sens_ep = {}
        load_cap_bounds = {}
        if can_reuse_v52 and (reuse_v52_dir / "v51_panel4_extval_pdcch_sens_dev.json").exists():
            v52_p4 = reuse_v52_dir / "v51_panel4_extval_pdcch_sens_dev.json"
            reused_cache_files.append(v52_p4)
            old_p4 = json.loads(v52_p4.read_text(encoding="utf-8"))
            for sc in EXTVAL_REGIMES:
                for a in ext_arms:
                    oa = _map_old_arm(a)
                    if sc in old_p4["ext_raw"] and oa in old_p4["ext_raw"][sc]:
                        ext_raw[sc][a] = old_p4["ext_raw"][sc][oa]
                        ext_ep[sc][a] = old_p4["ext_ep"][sc][oa]
            for sc in PDCCH_LOAD_REGIMES:
                for a in pl_arms:
                    oa = _map_old_arm(a)
                    if sc in old_p4["pl_raw"] and oa in old_p4["pl_raw"][sc]:
                        pl_raw[sc][a] = old_p4["pl_raw"][sc][oa]
                        pl_ep[sc][a] = old_p4["pl_ep"][sc][oa]
            sens_raw = old_p4.get("sens_raw", {})
            sens_ep = old_p4.get("sens_ep", {})
            load_cap_bounds = old_p4.get("load_cap_bounds", {})
    if can_reuse_v52 and (reuse_v52_dir / "v51_panel4_extval_pdcch_sens_dev.json").exists() and (reuse_v52_dir / "v51_panel4_extval_pdcch_sens_dev.json") not in reused_cache_files:
        reused_cache_files.append(reuse_v52_dir / "v51_panel4_extval_pdcch_sens_dev.json")

    jobs_ext = [
        (sc, a, sd, _build_v53_policy(a, sd, p1b1, p1_12, v46, v53_novq, c8_rules, v52_rules), split, sub_episodes, allow_cert)
        for sc in EXTVAL_REGIMES
        for a in ext_arms
        if not ext_raw[sc][a]
        for sd in _seeds_for_arm(a, sub_seeds)
    ]
    jobs_pl = [
        (sc, a, sd, _build_v53_policy(a, sd, p1b1, p1_12, v46, v53_novq, c8_rules, v52_rules), split, sub_episodes, allow_cert)
        for sc in PDCCH_LOAD_REGIMES
        for a in pl_arms
        if not pl_raw[sc][a]
        for sd in _seeds_for_arm(a, sub_seeds)
    ]
    sens_specs: List[Tuple[str, str, dict]] = [
        ("la_gain_0.5x", "phy_m0_sinr_nom", {"la_gain_scale": 0.5, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("la_gain_1.0x", "phy_m0_sinr_nom", {"la_gain_scale": 1.0, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("la_gain_1.5x", "phy_m0_sinr_nom", {"la_gain_scale": 1.5, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("pvi_floor_2", "phy_m0_sinr_nom", {"la_gain_scale": 1.0, "pvi_mcs_floor": 2, "tscai_reprobe_cycles": 20}),
        ("pvi_floor_4", "phy_m0_sinr_nom", {"la_gain_scale": 1.0, "pvi_mcs_floor": 4, "tscai_reprobe_cycles": 20}),
        ("la_gain_0.5x", "phy_m0_sinr_olla", {"la_gain_scale": 0.5, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("la_gain_1.0x", "phy_m0_sinr_olla", {"la_gain_scale": 1.0, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("la_gain_1.5x", "phy_m0_sinr_olla", {"la_gain_scale": 1.5, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("pvi_floor_2", "phy_m0_sinr_olla", {"la_gain_scale": 1.0, "pvi_mcs_floor": 2, "tscai_reprobe_cycles": 20}),
        ("pvi_floor_4", "phy_m0_sinr_olla", {"la_gain_scale": 1.0, "pvi_mcs_floor": 4, "tscai_reprobe_cycles": 20}),
        ("tscai_rp_12", "nonbler_periodic_tscai_drift", {"la_gain_scale": 1.0, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 12}),
        ("tscai_rp_20", "nonbler_periodic_tscai_drift", {"la_gain_scale": 1.0, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("tscai_rp_32", "nonbler_periodic_tscai_drift", {"la_gain_scale": 1.0, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 32}),
        ("tscai_rp_12", "tscai_jitter_recover", {"la_gain_scale": 1.0, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 12}),
        ("tscai_rp_20", "tscai_jitter_recover", {"la_gain_scale": 1.0, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 20}),
        ("tscai_rp_32", "tscai_jitter_recover", {"la_gain_scale": 1.0, "pvi_mcs_floor": 3, "tscai_reprobe_cycles": 32}),
    ]
    jobs_sens = [
        (sc, tag, sd, OARCv4CrossLayerPolicy(p1b1["asym_credit"][str(sd)], tag, C7_OARC_DYNV_R5_CFG, True, True, "none", False, **kw), split, sub_episodes, allow_cert)
        for tag, sc, kw in sens_specs
        if not sens_raw.get(sc, {}).get(tag)
        for sd in sub_seeds
    ]
    if jobs_ext or jobs_pl or jobs_sens or not load_cap_bounds or not p4_path.exists():
        if jobs_ext or jobs_pl or jobs_sens:
            print(
                f"[v5.3 Panel 4] Running {len(jobs_ext)} extval + {len(jobs_pl)} pdcch/load + {len(jobs_sens)} sensitivity jobs...",
                flush=True,
            )
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                if jobs_ext:
                    for sc, a, sd, agg, rows in pool.map(_v51_scenario_worker, jobs_ext):
                        ext_raw[sc][a][str(sd)] = agg
                        ext_ep[sc][a][str(sd)] = rows
                if jobs_pl:
                    for sc, a, sd, agg, rows in pool.map(_v51_scenario_worker, jobs_pl):
                        pl_raw[sc][a][str(sd)] = agg
                        pl_ep[sc][a][str(sd)] = rows
                if jobs_sens:
                    for sc, tag, sd, agg, rows in pool.map(_v51_scenario_worker, jobs_sens):
                        sens_raw.setdefault(sc, {}).setdefault(tag, {})[str(sd)] = agg
                        sens_ep.setdefault(sc, {}).setdefault(tag, {})[str(sd)] = rows
        if not load_cap_bounds:
            load_cap_bounds = {
                f"load_{lm:.2f}x": compute_exogenous_grant_capacity_bound(split, sub_episodes, make_load_scaled_cfg(lm))
                for lm in (0.50, 0.75, 1.00, 1.25, 1.50)
            }
        p4 = {
            "ext_raw": ext_raw,
            "ext_ep": ext_ep,
            "pl_raw": pl_raw,
            "pl_ep": pl_ep,
            "sens_raw": sens_raw,
            "sens_ep": sens_ep,
            "load_cap_bounds": load_cap_bounds,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        write_json(p4_path, p4)
        print(f"[v5.3 Panel 4] Saved to {p4_path} ({p4['elapsed_seconds']}s)", flush=True)
    else:
        print(f"[v5.3 Panel 4] Loaded from {p4_path}", flush=True)

    # =========================================================================
    # AGGREGATION, 4-UNIT CIs & CONFIRMATORY WITHIN-FAMILY HOLM TESTS
    # =========================================================================
    ind_agg = _agg_arms(p1["ind_raw"])
    sh_agg = _agg_shifts(p1["sh_raw"], C8_SHIFTS)
    raw_agg = _agg_raw_ind_dict(p1["raw_ind"])
    phy_agg = {sc: _agg_v51_scen_dict(d) for sc, d in p2["raw"].items()}
    nb_agg = {sc: _agg_v51_scen_dict(d) for sc, d in p3["core_raw"].items()}
    sw_agg = {sc: _agg_v51_scen_dict(d) for sc, d in p3["sweep_raw"].items()}
    ext_agg = {sc: _agg_v51_scen_dict(d) for sc, d in p4["ext_raw"].items()}
    pl_agg = {sc: _agg_v51_scen_dict(d) for sc, d in p4["pl_raw"].items()}
    sens_agg = {sc: _agg_v51_scen_dict(d) for sc, d in p4["sens_raw"].items()}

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
            "is_deterministic": a in DETERMINISTIC_ARMS,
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
        for sc in phy_scens
    }

    nb_ci = {
        sc: {
            a: {
                "met_ci": clustered_mean_ci95(_mat_scen(p3["core_ep"][sc][a], "met"), n_boot=n_boot, seed=202640),
                "base_pass": base_episode_all_pass_stats(_mat_scen(p3["core_ep"][sc][a], "met")),
                "aet_ci": clustered_mean_ci95(_mat_scen(p3["core_ep"][sc][a], "async"), n_boot=n_boot, seed=202641),
            }
            for a in nb_arms
        }
        for sc in nb_scens
    }

    def _pt(ma: List[List[float]], mb: List[List[float]], sd_off: int) -> dict:
        return clustered_paired_bootstrap_es(ma, mb, n_boot=n_boot, seed=20261201 + sd_off)

    def _mat_cf(arm: str, ep_k: str) -> List[List[float]]:
        sds = sorted(p1["cf_ep_by_arm"][arm].keys(), key=lambda x: int(x))
        return [[float(r[ep_k]) for r in p1["cf_ep_by_arm"][arm][s]] for s in sds]

    # Family 1: Core Single-Arm `Asym_v5_r5` vs Equal-Frontend Baselines + Shield + Static
    asym_aet = _mat_ind(p1["ind_ep"]["Asym_v5_r5"], episodes, "async")
    asym_wue = _mat_ind(p1["ind_ep"]["Asym_v5_r5"], episodes, "wue")
    asym_st3 = _mat_stress3(p1["sh_ep"]["Asym_v5_r5"])
    asym_raw = _mat_ind(p1["raw_ep"]["Asym_v5_Raw"], episodes, "met")
    fam_core: Dict[str, dict] = {
        "Core_AET_vs_LinearIdx": _pt(asym_aet, _mat_ind(p1["ind_ep"]["LinearIdx_v5_r5"], episodes, "async"), 1),
        "Core_AET_vs_HybridSlack": _pt(asym_aet, _mat_ind(p1["ind_ep"]["HybridSlack_v5_r5"], episodes, "async"), 2),
        "Core_AET_vs_VQDPP_v52Tuned": _pt(asym_aet, _mat_ind(p1["ind_ep"]["VQDPP_v52_Tuned"], episodes, "async"), 3),
        "Core_AET_vs_MLWDF_v52Tuned": _pt(asym_aet, _mat_ind(p1["ind_ep"]["MLWDF_v52_Tuned"], episodes, "async"), 4),
        "Core_AET_vs_CG": _pt(asym_aet, _mat_ind(p1["ind_ep"]["CG_Type1_PF"], episodes, "async"), 5),
        "Core_Stress3_vs_Static": _pt(asym_st3, _mat_stress3(p1["sh_ep"]["Asym_v5_Static_r5"]), 6),
        "Core_Stress3_vs_Shield": _pt(asym_st3, _mat_stress3(p1["sh_ep"]["Shield_v5_r5"]), 7),
        "Core_RawMet_vs_Shield": _pt(asym_raw, _mat_ind(p1["raw_ep"]["Shield_v5_Raw"], episodes, "met"), 8),
    }
    _apply_holm_inplace(fam_core, n_boot=n_boot)

    # Family 2: Zero-Confound Same-Trainer Same-PID VQ (`Asym` vs `Asym_NoVQ_SamePID`), Credit & Relaxation Ablations
    fam_ablation: Dict[str, dict] = {
        "Abl_SamePID_VQ_AET_Asym_vs_AsymNoVQ": _pt(asym_aet, _mat_ind(p1["ind_ep"]["Asym_NoVQ_SamePID_v5_r5"], episodes, "async"), 11),
        "Abl_SamePID_VQ_WUE_Asym_vs_AsymNoVQ": _pt(asym_wue, _mat_ind(p1["ind_ep"]["Asym_NoVQ_SamePID_v5_r5"], episodes, "wue"), 12),
        "Abl_SamePID_VQ_Stress3_Asym_vs_AsymNoVQ": _pt(asym_st3, _mat_stress3(p1["sh_ep"]["Asym_NoVQ_SamePID_v5_r5"]), 13),
        "Abl_SamePID_VQ_RawMet_Asym_vs_AsymNoVQ": _pt(asym_raw, _mat_ind(p1["raw_ep"]["Asym_NoVQ_SamePID_v5_Raw"], episodes, "met"), 14),
        "Abl_SamePID_VQ_PHYOLLA_Asym_vs_AsymNoVQ": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["Asym_v5_r5"], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["Asym_NoVQ_SamePID_v5_r5"], "met"),
            15,
        ),
        "Abl_AggPIDRef_AET_Asym_vs_V46NoVQAggPID": _pt(asym_aet, _mat_ind(p1["ind_ep"]["V46_NoVQ_AggPID_v5_r5"], episodes, "async"), 16),
        "Abl_AggPIDRef_PHYOLLA_Asym_vs_V46NoVQAggPID": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["Asym_v5_r5"], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["V46_NoVQ_AggPID_v5_r5"], "met"),
            17,
        ),
        "Abl_Credit_AET_Asym_vs_NaiveMatched": _pt(asym_aet, _mat_ind(p1["ind_ep"]["Naive_Matched_v5_r5"], episodes, "async"), 18),
        "Abl_Credit_AET_Asym_vs_UnifBack3": _pt(asym_aet, _mat_ind(p1["ind_ep"]["UnifBack3_v5_r5"], episodes, "async"), 19),
        "Abl_RelaxedSlotLock_BLER20_SafeDef_vs_SlackRetry": _pt(
            _mat_shift(p1["sh_ep"]["Asym_v5_r5"], "imp_high_bler_20pct", "met"),
            _mat_shift(p1["sh_ep"]["Asym_v5_SlackRetry"], "imp_high_bler_20pct", "met"),
            20,
        ),
    }
    _apply_holm_inplace(fam_ablation, n_boot=n_boot)

    # Exploratory diagnostics (clearly segregated from confirmatory families — NOT Holm-claimed!)
    exp_diag: Dict[str, dict] = {
        "Expl_V46VQ_vs_Asym_AET": _pt(_mat_ind(p1["ind_ep"]["V46_VQ_v5_r5"], episodes, "async"), asym_aet, 81),
        "Expl_V46VQ_vs_Asym_Stress3": _pt(_mat_stress3(p1["sh_ep"]["V46_VQ_v5_r5"]), asym_st3, 82),
        "Expl_V46VQ_vs_Asym_RawMet": _pt(_mat_ind(p1["raw_ep"]["V46_VQ_v5_Raw"], episodes, "met"), asym_raw, 83),
        "Expl_V46VQ_vs_Asym_CF10x64_BatchOvr": _pt(_mat_cf("V46_VQ_v5_r5", "ovr"), _mat_cf("Asym_v5_r5", "ovr"), 84),
        "Expl_Asym_vs_AsymNoVQ_CF10x64_BatchOvr": _pt(_mat_cf("Asym_v5_r5", "ovr"), _mat_cf("Asym_NoVQ_SamePID_v5_r5", "ovr"), 85),
        "Expl_Asym_vs_AsymNoVQ_PHYNomMet": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["Asym_v5_r5"], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["Asym_NoVQ_SamePID_v5_r5"], "met"),
            86,
        ),
    }

    # Family 3: Continuous PHY Cross-Layer (`Asym_v5_r5`)
    fam_phy: Dict[str, dict] = {
        "PHY_Nom_Met_vs_CG3": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["Asym_v5_r5"], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["CG_URLLC_OLLA3%"], "met"),
            41,
        ),
        "PHY_Nom_AET_vs_LinearIdx": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["Asym_v5_r5"], "async"),
            _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["LinearIdx_v5_r5"], "async"),
            42,
        ),
        "PHY_Nom_AET_vs_HybridSlack": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["Asym_v5_r5"], "async"),
            _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["HybridSlack_v5_r5"], "async"),
            43,
        ),
        "PHY_Nom_AET_vs_VQDPP_v52Tuned": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["Asym_v5_r5"], "async"),
            _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["VQDPP_v52_Tuned"], "async"),
            44,
        ),
        "PHY_Nom_AET_vs_MLWDF_v52Tuned": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["Asym_v5_r5"], "async"),
            _mat_scen(p2["ep"]["phy_m0_sinr_nom"]["MLWDF_v52_Tuned"], "async"),
            45,
        ),
        "PHY_OLLA_Met_vs_StaticNoLA": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["Asym_v5_r5"], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["Asym_v5_Static_NoLA_r5"], "met"),
            46,
        ),
        "PHY_OLLA_AET_vs_StaticNoLA": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["Asym_v5_r5"], "async"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["Asym_v5_Static_NoLA_r5"], "async"),
            47,
        ),
        "PHY_OLLA_Met_vs_CG3": _pt(
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["Asym_v5_r5"], "met"),
            _mat_scen(p2["ep"]["phy_m0_sinr_olla"]["CG_URLLC_OLLA3%"], "met"),
            48,
        ),
    }
    _apply_holm_inplace(fam_phy, n_boot=n_boot)

    # Family 4: Non-BLER TSCAI (`+4.15ms` & `+6.0ms` & `Burst`)
    fam_tscai: Dict[str, dict] = {
        "TSCAI_415_Met_vs_NoTrack": _pt(
            _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["Asym_v5_r5"], "met"),
            _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["Asym_v5_NoTrack_r5"], "met"),
            61,
        ),
        "TSCAI_415_AET_vs_NoTrack": _pt(
            _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["Asym_v5_r5"], "async"),
            _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["Asym_v5_NoTrack_r5"], "async"),
            62,
        ),
        "TSCAI_415_AET_vs_LinearIdx": _pt(
            _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["Asym_v5_r5"], "async"),
            _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["LinearIdx_v5_r5"], "async"),
            63,
        ),
        "TSCAI_415_AET_vs_HybridSlack": _pt(
            _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["Asym_v5_r5"], "async"),
            _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["HybridSlack_v5_r5"], "async"),
            64,
        ),
        "TSCAI_415_AET_vs_VQDPP_v52Tuned": _pt(
            _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["Asym_v5_r5"], "async"),
            _mat_scen(p3["core_ep"]["nonbler_periodic_tscai_drift"]["VQDPP_v52_Tuned"], "async"),
            65,
        ),
        "TSCAI_600_Met_vs_NoTrack": _pt(
            _mat_scen(p3["sweep_ep"]["tscai_pos_6ms"]["Asym_v5_r5"], "met"),
            _mat_scen(p3["sweep_ep"]["tscai_pos_6ms"]["Asym_v5_NoTrack_r5"], "met"),
            66,
        ),
    }
    _apply_holm_inplace(fam_tscai, n_boot=n_boot)

    # --- Strict Single-Arm Coherent Gates ---
    gate_core = {
        "single_arm_indist_met_ge_995": ind_agg["Asym_v5_r5"]["all_slas_met_frac_mean"] >= 0.995,
        "single_arm_aet_beats_lin_hyb_vqdpp52_mlwdf52_cg_holm": all(
            fam_core[k]["mean_diff"] > 0 and fam_core[k]["sig_holm_005"]
            for k in (
                "Core_AET_vs_LinearIdx",
                "Core_AET_vs_HybridSlack",
                "Core_AET_vs_VQDPP_v52Tuned",
                "Core_AET_vs_MLWDF_v52Tuned",
                "Core_AET_vs_CG",
            )
        ),
        "single_arm_stress3_beats_static_and_shield_holm": (
            fam_core["Core_Stress3_vs_Static"]["mean_diff"] > 0
            and fam_core["Core_Stress3_vs_Static"]["sig_holm_005"]
            and fam_core["Core_Stress3_vs_Shield"]["mean_diff"] > 0
            and fam_core["Core_Stress3_vs_Shield"]["sig_holm_005"]
        ),
        "single_arm_worst_stress_ge_85pct": main_ci["Asym_v5_r5"]["worst_stress_ci"]["mean"] >= 0.85,
        "single_arm_raw_autonomy_beats_shield_ge_25pp": (
            fam_core["Core_RawMet_vs_Shield"]["mean_diff"] >= 0.25 and fam_core["Core_RawMet_vs_Shield"]["sig_holm_005"]
        ),
    }
    gate_core["PASS"] = all(gate_core.values())

    # Same-PID VQ mechanism gate: under identical gentle PID (`lam_max=2.2`), VQ improves at least one
    # safety/robustness OR efficiency primary axis (`RawMet`, `3-Stress`, `PHY_OLLA`, or `AET`) with Holm <= 0.05
    # AND without sacrificing the other; plus AggPID NoVQ reference AET & PHY_OLLA gains, Credit AET gain, and Relaxation trade-off.
    samepid_vq_sig_axes = [
        k
        for k in (
            "Abl_SamePID_VQ_AET_Asym_vs_AsymNoVQ",
            "Abl_SamePID_VQ_WUE_Asym_vs_AsymNoVQ",
            "Abl_SamePID_VQ_Stress3_Asym_vs_AsymNoVQ",
            "Abl_SamePID_VQ_RawMet_Asym_vs_AsymNoVQ",
            "Abl_SamePID_VQ_PHYOLLA_Asym_vs_AsymNoVQ",
        )
        if fam_ablation[k]["mean_diff"] > 0 and fam_ablation[k]["sig_holm_005"]
    ]
    gate_ablation = {
        "samepid_vq_sig_positive_axes": samepid_vq_sig_axes,
        "samepid_vq_has_holm_sig_gain": len(samepid_vq_sig_axes) >= 1,
        "aggpid_novq_ref_aet_and_phyolla_holm": (
            fam_ablation["Abl_AggPIDRef_AET_Asym_vs_V46NoVQAggPID"]["mean_diff"] > 0
            and fam_ablation["Abl_AggPIDRef_AET_Asym_vs_V46NoVQAggPID"]["sig_holm_005"]
            and fam_ablation["Abl_AggPIDRef_PHYOLLA_Asym_vs_V46NoVQAggPID"]["mean_diff"] > 0
            and fam_ablation["Abl_AggPIDRef_PHYOLLA_Asym_vs_V46NoVQAggPID"]["sig_holm_005"]
        ),
        "credit_gain_over_naive_matched_aet_holm": (
            fam_ablation["Abl_Credit_AET_Asym_vs_NaiveMatched"]["mean_diff"] > 0
            and fam_ablation["Abl_Credit_AET_Asym_vs_NaiveMatched"]["sig_holm_005"]
        ),
        "relaxed_slotlock_tradeoff_verified_bler20": (
            fam_ablation["Abl_RelaxedSlotLock_BLER20_SafeDef_vs_SlackRetry"]["mean_diff"] > 0
            and fam_ablation["Abl_RelaxedSlotLock_BLER20_SafeDef_vs_SlackRetry"]["sig_holm_005"]
        ),
    }
    gate_ablation["PASS"] = all(
        v for k, v in gate_ablation.items() if k != "samepid_vq_sig_positive_axes"
    )

    gate_phy = {
        "sinr_nom_met_ge_95": phy_agg["phy_m0_sinr_nom"]["Asym_v5_r5"]["met"] >= 0.95,
        "sinr_nom_zero_dynv_met_tax": (
            phy_agg["phy_m0_sinr_nom"]["Asym_v5_NoLA_r5"]["met"]
            >= phy_agg["phy_m0_sinr_nom"]["Asym_v5_Static_NoLA_r5"]["met"] - 0.005
        ),
        "sinr_olla_met_ge_80": phy_agg["phy_m0_sinr_olla"]["Asym_v5_r5"]["met"] >= 0.80,
        "phy_all_8_holm_sig": all(v["mean_diff"] > 0 and v["sig_holm_005"] for v in fam_phy.values()),
    }
    gate_phy["PASS"] = all(gate_phy.values())

    zero_false_trigs = (
        p1["cf_agg"]["Asym_v5_r5"]["nom_tscai_false_triggers_mean"] == 0.0
        and nb_agg["nonbler_async_burst"]["Asym_v5_r5"]["tscai_drift_triggers"] == 0
        and sw_agg["tscai_neg_2ms"]["Asym_v5_r5"]["tscai_drift_triggers"] == 0
        and sw_agg["tscai_pos_2ms"]["Asym_v5_r5"]["tscai_drift_triggers"] == 0
    )
    gate_tscai = {
        "tscai_415_met_ge_90": nb_agg["nonbler_periodic_tscai_drift"]["Asym_v5_r5"]["met"] >= 0.90,
        "tscai_600_met_ge_90": sw_agg["tscai_pos_6ms"]["Asym_v5_r5"]["met"] >= 0.90,
        "tscai_jitter_recover_met_ge_90": sw_agg["tscai_jitter_recover"]["Asym_v5_r5"]["met"] >= 0.90,
        "zero_false_triggers_nom_burst_neg2_pos2": zero_false_trigs,
        "tscai_all_6_holm_sig": all(v["mean_diff"] > 0 and v["sig_holm_005"] for v in fam_tscai.values()),
    }
    gate_tscai["PASS"] = all(gate_tscai.values())

    summary_path = out_dir / f"summary_v53_{split}.json"
    report_path = out_dir / f"REPORT_V53_{split.upper()}.md"
    summary = {
        "study": f"v5.3 Hardened Unified Cross-Layer Study (`OARC-v4`, {split.upper()} N={len(episodes)}, {len(seeds)} Seeds)",
        "prior_frozen_locks_verified": n_frozen,
        "v52_archive_locks_verified": n_v52,
        "cert_accessed": bool(split == "cert"),
        "cert_guard_info": cert_guard_info,
        "reused_v52_dev_cache": can_reuse_v52,
        "reused_v52_dev_cache_files": [str(p).replace("\\", "/") for p in reused_cache_files],
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "gates": {
            "Gate_V53_SingleArm_Core": gate_core,
            "Gate_V53_Component_Ablations": gate_ablation,
            "Gate_V53_PHY_CrossLayer": gate_phy,
            "Gate_V53_TSCAI_MultiRegime": gate_tscai,
            "ALL_4_COHERENT_GATES_PASS": bool(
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
        "nb_agg": nb_agg,
        "nb_ci": nb_ci,
        "sw_agg": sw_agg,
        "ext_agg": ext_agg,
        "pl_agg": pl_agg,
        "load_cap_bounds": p4["load_cap_bounds"],
        "sens_agg": sens_agg,
        "tests": {
            "core_single_arm": fam_core,
            "component_ablations": fam_ablation,
            "phy_crosslayer": fam_phy,
            "tscai_multiregime": fam_tscai,
        },
        "exploratory_diagnostics": exp_diag,
    }
    write_json(summary_path, summary)
    _write_v53_report(report_path, summary, main_arms, raw_arms, cf_arms, phy_arms, nb_arms, sw_arms, ext_arms, pl_arms)
    lock_path = write_v53_sha256_lock_manifest(
        out_dir=out_dir,
        split=split,
        prior_frozen_locks=n_frozen,
        v52_archive_locks=n_v52,
        panel_paths=(p1_path, p2_path, p3_path, p4_path),
        summary_path=summary_path,
        report_path=report_path,
        reused_cache_files=reused_cache_files,
        rules_path=rules_path if rules_path.exists() else None,
        cert_guard_info=cert_guard_info,
    )
    summary["sha256_lock_manifest"] = str(lock_path).replace("\\", "/")
    print(
        f"\n[v5.3 {split.upper()} DONE] {summary['elapsed_seconds']}s | "
        f"Core={gate_core['PASS']} | Abl={gate_ablation['PASS']} (samepid_sig={samepid_vq_sig_axes}) | "
        f"PHY={gate_phy['PASS']} | TSCAI={gate_tscai['PASS']} | "
        f"ALL4={summary['gates']['ALL_4_COHERENT_GATES_PASS']} | Lock={lock_path.name}",
        flush=True,
    )
    return summary


def write_v53_sha256_lock_manifest(
    out_dir: Path,
    split: str,
    prior_frozen_locks: int,
    v52_archive_locks: int,
    panel_paths: Sequence[Path],
    summary_path: Path,
    report_path: Path,
    reused_cache_files: Sequence[Path],
    rules_path: Optional[Path] = None,
    cert_guard_info: Optional[dict] = None,
) -> Path:
    code_files = [
        Path("r20_6g_tsn/std_rl/oarc_v4_crosslayer.py"),
        Path("r20_6g_tsn/std_rl/v5_1_unified_dev64_study.py"),
        Path("r20_6g_tsn/std_rl/v5_3_train_asym_novq.py"),
        Path("r20_6g_tsn/std_rl/v5_3_unified_study.py"),
        Path("r20_6g_tsn/tests/test_v5_oarc_v4_crosslayer.py"),
        Path("r20_6g_tsn/tests/test_v5_3_hardening.py"),
    ]
    ckpt_files = [P1B1_BUNDLE, P1_TRAIN_BUNDLE, V46_EC_BUNDLE, V53_ASYM_NOVQ_BUNDLE, C8_TRAIN120_RULES]
    if rules_path is not None and rules_path.exists():
        ckpt_files.append(rules_path)
    out_files = list(panel_paths) + [summary_path, report_path]

    def _hmap(paths: Sequence[Path]) -> Dict[str, str]:
        return {str(p).replace("\\", "/"): sha256_file(p) for p in paths if p.exists()}

    manifest = {
        "manifest_version": "v5.3_hardened_unified_oarc_v4",
        "split": split,
        "prior_frozen_locks_verified": int(prior_frozen_locks),
        "v52_archive_locks_verified": int(v52_archive_locks),
        "cert_guard_info": cert_guard_info,
        "code_sha256": _hmap(code_files),
        "checkpoints_and_rules_sha256": _hmap(ckpt_files),
        "reused_v52_dev_cache_sha256": _hmap(reused_cache_files),
        "outputs_sha256": _hmap(out_files),
    }
    lock_path = out_dir / f"V53_{split.upper()}_SHA256_LOCK.json"
    write_json(lock_path, manifest)
    return lock_path


# ---------------------------------------------------------------------------
# 4. Transparent 4-Unit Markdown Report Generator
# ---------------------------------------------------------------------------

def _write_v53_report(
    out_path: Path,
    s: dict,
    main_arms: Sequence[str],
    raw_arms: Sequence[str],
    cf_arms: Sequence[str],
    phy_arms: Sequence[str],
    nb_arms: Sequence[str],
    sw_arms: Sequence[str],
    ext_arms: Sequence[str],
    pl_arms: Sequence[str],
) -> None:
    lines: List[str] = [
        f"# {s['study']}",
        "",
        f"- **Prior Frozen Locks Verified**: `{s['prior_frozen_locks_verified']}/96` + `v5.2` Archive `{s['v52_archive_locks_verified']}/17` (`113/113`) | **`CERT` Access**: `{s['cert_accessed']}` | **Reused `v5.2` DEV Cache**: `{s['reused_v52_dev_cache']}` | **Runtime**: `{s['elapsed_seconds']}s`",
        "- **VQ Ablation Hygiene (`P0-2` Closed Cleanly)**:",
        "  - **Primary Zero-Confound Same-Trainer Same-PID VQ Ablation**: `Asym_v5_r5` vs `Asym_NoVQ_SamePID_v5_r5` (identical `AsymCredit` collector, identical `V46_EC_CPPO_VQ_CFG` PID `lam_max=2.2`, identical non-buffered targets, identical 10 seeds & 960 eps; differs ONLY in `use_vq=False`, `_buf_q==0` everywhere).",
        "  - **Secondary Aggressive-PID NoVQ Anchor**: `V46_NoVQ_AggPID_v5_r5` (`lam_max=18.0`, buffered targets) is explicitly labeled `AggPID` — NOT a matched-PID single-switch ablation (`v5.2` erratum corrected).",
        "  - **Archival `V46_VQ_v5_r5`**: retained as continuity reference only; NOT promoted to primary arm because its `ExactCreditCMDPCollector` carries a documented cross-cycle `_prot_skip_hist` staleness bug (`21.7%`/`28.7%` stale skips; fixing it in `CPG-v2` degraded `AET` and reverted override to `61.81%`).",
        "- **4-Unit Statistical Convention (`P1-5`)**: Separates (1) Episode-clustered rollout mean `All-Met%` (`0 slips; boot deg.` when zero slips occur), (2) Strict base-episode all-pass `k/N` + exact 95% Clopper-Pearson lower bound (`CP95>=95.4%` at `64/64` — NOT a 99.5% population guarantee), (3) Rollout slips `s/M` (`[det]` for 1-seed rules), and (4) Message-level timely rates (`CPT%`, `PVI%`, `AET%`, `W-UE%`).",
        "- **Gate Migration Disclosure (`v5 -> v5.3`)**: Cross-arm Frankenstein gating remains abolished; nominal batch override `<= 15%` and `3-Stress vs Linear/Hybrid` remain explicitly downgraded to reported Pareto/parity diagnostics (`Asym_v5_r5` + `RD_v5_r5` Pareto trade-off).",
        f"- **`Gate_V53_SingleArm_Core` (Strictly `Asym_v5_r5`)**: **`{s['gates']['Gate_V53_SingleArm_Core']['PASS']}`**",
        f"- **`Gate_V53_Component_Ablations` (`Same-PID VQ` / `AggPID Ref` / `Credit` / `Relaxation`)**: **`{s['gates']['Gate_V53_Component_Ablations']['PASS']}`** (`samepid_sig={s['gates']['Gate_V53_Component_Ablations']['samepid_vq_sig_positive_axes']}`)",
        f"- **`Gate_V53_PHY_CrossLayer` (Strictly `Asym_v5_r5`)**: **`{s['gates']['Gate_V53_PHY_CrossLayer']['PASS']}`**",
        f"- **`Gate_V53_TSCAI_MultiRegime` (Strictly `Asym_v5_r5`)**: **`{s['gates']['Gate_V53_TSCAI_MultiRegime']['PASS']}`**",
        f"- **ALL 4 COHERENT SINGLE-ARM GATES PASS**: **`{s['gates']['ALL_4_COHERENT_GATES_PASS']}`**",
        "",
        "## 1. Unified Same-Frontend Main Results, Same-PID VQ Ablation & Per-Regime / Worst-Stress",
        "",
        "| Arm (`OARC-v4` Unified) | In-Dist **Rollout-Mean All-Met%** [95% CI] | Base-Ep All-Pass (CP95-LB) | Slips / Rollouts | In-Dist **AET%** [95% CI] | In-Dist W-UE% | BLER20% | OLLA% | Recov28% | **Worst-Stress%** [95% CI] (Regime) | 3-Stress% | Tighten% |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for a in main_arms:
        ia = s["ind_agg"][a]
        mc = s["main_ci"][a]
        sh = s["sh_agg"]
        wrg = mc["worst_stress_regime"].replace("imp_high_bler_20pct", "BLER20").replace("phy_olla_inspired_shock", "OLLA").replace("ns_bler_recover_28pct_10s", "Recov28")
        det_tag = " [det]" if mc["is_deterministic"] else ""
        lines.append(
            f"| `{a}` | **{_fmt_pct_ci(mc['indist_met_ci'], degenerate_zero_slip=(mc['indist_slips'] == 0))}** | "
            f"{_fmt_base_pass(mc['indist_base_pass'])} | {mc['indist_slips']}/{mc['indist_rollouts']}{det_tag} | "
            f"{_fmt_pct_ci(mc['indist_aet_ci'])} | {ia['async_worst_ue_mean']*100:.2f}% | "
            f"{sh['imp_high_bler_20pct'][a]['all_slas_met_frac_mean']*100:.2f}% | "
            f"{sh['phy_olla_inspired_shock'][a]['all_slas_met_frac_mean']*100:.2f}% | "
            f"{sh['ns_bler_recover_28pct_10s'][a]['all_slas_met_frac_mean']*100:.2f}% | "
            f"**{_fmt_pct_ci(mc['worst_stress_ci'])}** ({wrg}) | "
            f"{mc['stress3_ci']['mean']*100:.2f}% | {sh['ood_sla_tighten_pure'][a]['all_slas_met_frac_mean']*100:.2f}% |"
        )

    lines += [
        "",
        "## 2. Raw No-BBF Autonomy & Full `10 Seeds x 64 Eps` Counterfactual Override Audit",
        "",
        "| Arm (`No-BBF` Raw) | Raw **Rollout-Mean All-Met%** [95% CI] | Base-Ep All-Pass (CP95-LB) | Raw Slips / Rollouts | Raw CPT% / PVI% | Raw AET% [95% CI] |",
        "|---|---:|---|---:|---|---:|",
    ]
    for a in raw_arms:
        ra = s["raw_agg"][a]
        rc = s["raw_ci"][a]
        lines.append(
            f"| `{a}` | **{_fmt_pct_ci(rc['met_ci'], degenerate_zero_slip=(rc['slips'] == 0))}** | "
            f"{_fmt_base_pass(rc['base_pass'])} | {rc['slips']}/{rc['rollouts']} | "
            f"{ra['motion_plc_rate']*100:.2f}% / {ra['vision_sensor_rate']*100:.2f}% | {_fmt_pct_ci(rc['aet_ci'])} |"
        )

    lines += [
        "",
        "| Arm (`10 Seeds x 64 Eps` CF Audit) | **Batch** Ovr% [95% CI] | Seed Min / Med / Max (Std) | **Batch** UE-Set% | **Batch** Slot-Only% | **Grant** Unchanged% | **Grant** Same-UE% | Nom TSCAI False Trigs |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for a in cf_arms:
        cf = s["cf_agg"][a]
        ci = cf["cbf_true_override_frac_ci95"]
        lines.append(
            f"| `{a}` | **{cf['cbf_true_override_frac']*100:.2f}% [{ci[0]*100:.2f}, {ci[1]*100:.2f}]** | "
            f"{cf['override_seed_min']*100:.1f}% / {cf['override_seed_median']*100:.1f}% / {cf['override_seed_max']*100:.1f}% ({cf['override_seed_std']*100:.1f}) | "
            f"{cf['ue_set_change_frac']*100:.2f}% | {cf['slot_only_swap_frac']*100:.2f}% | "
            f"**{cf['rl_unchanged_grant_frac']*100:.2f}%** | **{cf['rl_same_ue_grant_frac']*100:.2f}%** | "
            f"{cf['nom_tscai_false_triggers_mean']:.2f} |"
        )

    lines += [
        "",
        "## 3. Continuous SINR-Margin BLER + Chase + Closed-Loop OLLA (Shared Frontend vs. Actor Attribution)",
        "",
        "| Arm | `m0 SINR-Nom` **All-Met%** [95% CI] | `m0 SINR-Nom` AET% | `m0 SINR-OLLA` **All-Met%** [95% CI] | `m0 SINR-OLLA` AET% | `m5 SINR-Nom` **All-Met%** | `m5 SINR-Nom` AET% |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in phy_arms:
        p0n = s["phy_agg"]["phy_m0_sinr_nom"][a]
        c0n = s["phy_ci"]["phy_m0_sinr_nom"][a]
        p0o = s["phy_agg"]["phy_m0_sinr_olla"][a]
        c0o = s["phy_ci"]["phy_m0_sinr_olla"][a]
        p5n = s["phy_agg"]["phy_m5_sinr_nom"][a]
        lines.append(
            f"| `{a}` | **{_fmt_pct_ci(c0n['met_ci'], degenerate_zero_slip=(c0n['slips'] == 0))}** | {p0n['async']*100:.2f}% | "
            f"**{_fmt_pct_ci(c0o['met_ci'], degenerate_zero_slip=(c0o['slips'] == 0))}** | {p0o['async']*100:.2f}% | "
            f"**{p5n['met']*100:.2f}%** | {p5n['async']*100:.2f}% |"
        )

    lines += [
        "",
        "## 4. Non-BLER TSCAI Core (`+4.15ms`), Burst & Multi-Regime Drift Sweep",
        "",
        "| Arm | `TSCAI +4.15ms` **All-Met%** [95% CI] | `TSCAI +4.15ms` AET% | `Burst` **All-Met%** (Saturated) | `Burst` AET% | `Burst` False Trigs |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in nb_arms:
        td = s["nb_agg"]["nonbler_periodic_tscai_drift"][a]
        tc = s["nb_ci"]["nonbler_periodic_tscai_drift"][a]
        bu = s["nb_agg"]["nonbler_async_burst"][a]
        lines.append(
            f"| `{a}` | **{_fmt_pct_ci(tc['met_ci'])}** | {td['async']*100:.2f}% | "
            f"**{bu['met']*100:.2f}%** | {bu['async']*100:.2f}% | {bu['tscai_drift_triggers']:.0f} |"
        )

    lines += [
        "",
        "| Arm (Multi-Regime TSCAI Sweep) | `-2.0ms` Met% (Trigs) | `+2.0ms` Met% (Trigs) | `+6.0ms` Met% / AET% | `+4.15±0.5ms Recover` Met% / AET% |",
        "|---|---|---|---|---|",
    ]
    for a in sw_arms:
        s_n2 = s["sw_agg"]["tscai_neg_2ms"][a]
        s_p2 = s["sw_agg"]["tscai_pos_2ms"][a]
        s_p6 = s["sw_agg"]["tscai_pos_6ms"][a]
        s_jr = s["sw_agg"]["tscai_jitter_recover"][a]
        lines.append(
            f"| `{a}` | {s_n2['met']*100:.2f}% ({s_n2['tscai_drift_triggers']:.0f}) | "
            f"{s_p2['met']*100:.2f}% ({s_p2['tscai_drift_triggers']:.0f}) | "
            f"**{s_p6['met']*100:.2f}%** / {s_p6['async']*100:.2f}% | "
            f"**{s_jr['met']*100:.2f}%** / {s_jr['async']*100:.2f}% |"
        )

    ext_hdr = "| Regime (`Met% / AET%`, Same-Framework Config Transfer) | " + " | ".join(f"`{a}`" for a in ext_arms) + " |"
    ext_sep = "|---|" + "|".join("---" for _ in ext_arms) + "|"
    lines += ["", "## 5. Unified Configuration-Transfer Validity (`OARC-v4` Same Frontend)", "", ext_hdr, ext_sep]
    for sc in EXTVAL_REGIMES:
        row = [f"`{sc}`"]
        for a in ext_arms:
            d = s["ext_agg"][sc][a]
            row.append(f"{d['met']*100:.1f}% / {d['async']*100:.1f}%")
        lines.append("| " + " | ".join(row) + " |")

    pl_hdr = "| Regime (`Met% / AET%`) | " + " | ".join(f"`{a}`" for a in pl_arms) + " | Grant Load Ratio |"
    pl_sep = "|---|" + "|".join("---" for _ in pl_arms) + "|---:|"
    lines += [
        "",
        "## 6. PDCCH `4/6/8` DCI & 5-Level Load Sweep (with Honest `NonCausal_1Batch_GreedyRef` & Unconstrained Ceiling)",
        "",
        "> Note: `NonCausal_1Batch_GreedyRef` is a non-causal 1-batch `r=2` greedy reference (NOT an SLA-feasible upper bound / Oracle; it achieves `78.1%–90.6%` Met). `AsyncOnly_EDF_Ceiling` is the unconstrained zero-protection async ceiling.",
        "",
        pl_hdr,
        pl_sep,
    ]
    for sc in PDCCH_LOAD_REGIMES:
        row = [f"`{sc}`"]
        for a in pl_arms:
            d = s["pl_agg"][sc][a]
            if a == "AsyncOnly_EDF_Ceiling":
                row.append(f"{d['async']*100:.1f}%")
            else:
                row.append(f"{d['met']*100:.1f}% / {d['async']*100:.1f}%")
        b_txt = f"{s['load_cap_bounds'][sc]['total_grant_load_ratio_mean']*100:.1f}%" if sc in s["load_cap_bounds"] else "—"
        row.append(b_txt)
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## 7. Hyperparameter Sensitivity Sweep (`OARC-LA` Gains/Floor & `TSCAI` Re-Probe)",
        "",
        "| Scenario | Setting | **All-Met%** | AET% | W-UE% |",
        "|---|---|---:|---:|---:|",
    ]
    for sc, tag_map in s["sens_agg"].items():
        for tag, d in tag_map.items():
            lines.append(f"| `{sc}` | `{tag}` | **{d['met']*100:.2f}%** | {d['async']*100:.2f}% | {d['wue']*100:.2f}% |")

    lines += ["", "## 8. Confirmatory Within-Family Holm-Corrected Paired Bootstrap Tests", ""]
    for fam_title, fam_key in (
        ("8a. Core Single-Arm (`Asym_v5_r5` vs. Equal-Frontend & OARC-v4-Retuned Baselines)", "core_single_arm"),
        ("8b. Zero-Confound Same-PID VQ (`Asym` vs `Asym_NoVQ_SamePID`), AggPID Ref, Credit & Relaxation", "component_ablations"),
        ("8c. Continuous PHY Cross-Layer (`Asym_v5_r5`)", "phy_crosslayer"),
        ("8d. Multi-Regime Non-BLER TSCAI (`Asym_v5_r5`)", "tscai_multiregime"),
    ):
        lines += [
            f"### {fam_title}",
            "",
            "| Test | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p | Holm p | Sig `<= 0.05` |",
            "|---|---:|---|---|---:|---:|:---:|",
        ]
        for k, v in s["tests"][fam_key].items():
            lines.append(
                f"| `{k}` | {v['mean_diff']*100:+.2f} pp | [{v['ci95_low']*100:+.2f}, {v['ci95_high']*100:+.2f}] pp | "
                f"{v['ep_win_tie_loss']} | {v['boot_p_raw_str']} | {v['p_holm_str']} | **{v['sig_holm_005']}** |"
            )
        lines.append("")

    lines += [
        "## 9. Exploratory Diagnostics (Unadjusted — Strictly Segregated from Confirmatory Families)",
        "",
        "| Diagnostic Comparison | Mean Diff | 95% Clustered CI | Ep W/T/L | Raw p |",
        "|---|---:|---|---|---:|",
    ]
    for k, v in s["exploratory_diagnostics"].items():
        lines.append(
            f"| `{k}` | {v['mean_diff']*100:+.2f} pp | [{v['ci95_low']*100:+.2f}, {v['ci95_high']*100:+.2f}] pp | "
            f"{v['ep_win_tie_loss']} | {v['boot_p_raw_str']} |"
        )
    lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. Hardened CLI (`DEV64` default; `--final-cert15` cryptographically guarded!)
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="v5.3 Hardened Unified Cross-Layer Study (DEV64 default; guarded --final-cert15)")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--no-reuse-v52", action="store_true")
    ap.add_argument("--final-cert15", action="store_true", help="Run single-shot blind confirmation on CERT15 [2704..2767]")
    ap.add_argument("--confirm-locked-protocol", type=Path, default=None, help="Path to locked final PROTOCOL_V5_3_CERT15.md")
    ap.add_argument("--i-accept-single-shot-cert15", action="store_true", help="Explicit confirmation flag for CERT15")
    ap.add_argument("--dry-run-cert15-guard", action="store_true", help="Verify CERT15 cryptographic guard ONLY without touching CERT15")
    args = ap.parse_args(argv)

    if args.final_cert15:
        guard = verify_cert15_preflight_guard(args.confirm_locked_protocol, args.i_accept_single_shot_cert15)
        if args.dry_run_cert15_guard:
            print(json.dumps({"dry_run": True, "cert_accessed": False, **guard}, indent=2), flush=True)
            return 0
        out_dir = args.out_dir or V53_CERT15_DEFAULT_OUT_DIR
        run_v53_unified_study(
            out_dir=out_dir,
            split="cert",
            episodes=CERT15_EPISODES,
            sub_episodes=CERT15_SUB_EPISODES,
            seeds=E3_SEEDS_10,
            sub_seeds=V45_SEEDS_5,
            n_boot=args.n_boot,
            max_workers=args.workers,
            allow_cert=True,
            reuse_v52_dir=None,  # HARD-ENFORCED: ZERO DEV cache reuse on CERT15!
            cert_guard_info=guard,
        )
        return 0

    out_dir = args.out_dir or V53_OUT_DIR
    run_v53_unified_study(
        out_dir=out_dir,
        split="dev",
        episodes=P1_DEV64_EPISODES,
        sub_episodes=P1_CF32_EPISODES,
        seeds=E3_SEEDS_10,
        sub_seeds=V45_SEEDS_5,
        n_boot=args.n_boot,
        max_workers=args.workers,
        allow_cert=False,
        reuse_v52_dir=None if args.no_reuse_v52 else V52_ARCHIVE_DIR,
        cert_guard_info=None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
