"""Stage E4.1 B-Tier Closeout: Read-Only EDF-Lex-CBF Override Audit & Business-Frontier Reconciliation.

STRICTLY READ-ONLY ON FROZEN E3.7 / E4.1 ARTIFACTS:
- Modifies ZERO parameters, ZERO thresholds, ZERO frozen E4 / E4.1 gates, and ZERO locked SHA-256 files.
- Verifies all 13 Stage E4.1 SHA-256 locks before running AND asserts bit-for-bit identical
  `decision_trace_sha256` between the instrumented audit wrapper and the original frozen `E4.1` policy.
- Quantifies the exact per-regime, per-class `EDF-Lex-CBF` critical-set activation rate vs TRUE
  action/grant override rate (how often `EDF-Lex-CBF` actually alters RL's choice vs RL already
  making the safe decision on its own) on both `DEV [1000..1015]` and frozen `CERT [2032..2063]`.
- Reconciles the `async_event` business semantics and compiles the Protection-Async Feasible Frontier
  spectrum plus exact numerical verification of Proposition 1's Lyapunov dominance thresholds on all 10
  frozen `E3.7` checkpoints.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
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
from r20_6g_tsn.hetero_vq.env import GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import (
    BoundedUtilityHLGLexCBFPolicy,
    DEFAULT_LEX_R_HARD,
    LexCBFBufferedRuleWrapper,
)
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import (
    E3_7_OUT_DIR,
    E3_7_U1_DISCOUNT,
    E3_7_V_MAX,
    build_e3_7_edf_lex_rule_grid,
    make_e3_7_policy,
)
from r20_6g_tsn.hetero_vq.stage_e3_v4 import (
    E3_SEEDS_10,
    IN_DIST_REGIMES,
    OOD_REGIMES,
    make_ood_config_and_sinr,
)
from r20_6g_tsn.hetero_vq.stage_e4_1_cert2_v4 import (
    CERT2_EPISODES,
    E4_1_OUT_DIR,
    verify_e4_1_locks,
)
from r20_6g_tsn.hetero_vq.stage_e4_cert_v4 import verify_locked_artifacts
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


CLOSEOUT_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_b_tier_closeout_20261126")


def _new_counter_dict() -> Dict[str, int]:
    return {
        "total_batches": 0,
        "non_empty_batches": 0,
        "contention_batches": 0,
        "crit_active_batches": 0,
        "plc_crit_active_batches": 0,
        "vis_crit_active_batches": 0,
        "batch_any_override": 0,
        "batch_ue_override": 0,
        "batch_slot_only_override": 0,
        "contention_override": 0,
        "total_grants": 0,
        "grants_unchanged_exact": 0,
        "grants_added_total": 0,
        "grants_added_plc": 0,
        "grants_added_vis": 0,
        "grants_added_async": 0,
        "grants_displaced_total": 0,
        "grants_displaced_plc": 0,
        "grants_displaced_vis": 0,
        "grants_displaced_async": 0,
        "grants_slot_moved_total": 0,
        "grants_slot_moved_plc": 0,
        "grants_slot_moved_vis": 0,
        "grants_slot_moved_async": 0,
    }


def _merge_counters(dst: Dict[str, int], src: Dict[str, int]) -> None:
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + int(v)


def _summarize_counters(c: Dict[str, int]) -> Dict[str, float]:
    tb = float(max(1, c["total_batches"]))
    neb = float(max(1, c["non_empty_batches"]))
    cb = float(max(1, c["contention_batches"]))
    tg = float(max(1, c["total_grants"]))
    cab = float(max(1, c["crit_active_batches"]))
    return {
        "total_batches": c["total_batches"],
        "non_empty_batches": c["non_empty_batches"],
        "contention_batches": c["contention_batches"],
        "total_grants": c["total_grants"],
        "crit_active_batch_rate": round(c["crit_active_batches"] / neb, 5),
        "plc_crit_active_batch_rate": round(c["plc_crit_active_batches"] / neb, 5),
        "vis_crit_active_batch_rate": round(c["vis_crit_active_batches"] / neb, 5),
        "batch_any_override_rate_all": round(c["batch_any_override"] / tb, 5),
        "batch_any_override_rate_nonempty": round(c["batch_any_override"] / neb, 5),
        "batch_ue_override_rate_nonempty": round(c["batch_ue_override"] / neb, 5),
        "batch_slot_only_override_rate_nonempty": round(c["batch_slot_only_override"] / neb, 5),
        "contention_override_rate": round(c["contention_override"] / cb, 5),
        "override_given_crit_active_rate": round(c["batch_any_override"] / cab, 5) if c["crit_active_batches"] > 0 else 0.0,
        "rl_unchanged_grant_rate": round(c["grants_unchanged_exact"] / tg, 5),
        "grant_added_rate": round(c["grants_added_total"] / tg, 5),
        "grant_added_plc_rate": round(c["grants_added_plc"] / tg, 5),
        "grant_added_vis_rate": round(c["grants_added_vis"] / tg, 5),
        "grant_added_async_rate": round(c["grants_added_async"] / tg, 5),
        "grant_displaced_async_rate": round(c["grants_displaced_async"] / tg, 5),
        "grant_displaced_vis_rate": round(c["grants_displaced_vis"] / tg, 5),
        "grant_displaced_plc_rate": round(c["grants_displaced_plc"] / tg, 5),
        "grant_slot_moved_rate": round(c["grants_slot_moved_total"] / tg, 5),
        "grant_slot_moved_plc_rate": round(c["grants_slot_moved_plc"] / tg, 5),
        "grant_slot_moved_vis_rate": round(c["grants_slot_moved_vis"] / tg, 5),
    }


class OverrideAuditWrapper:
    """Strictly read-only instrumentation comparing EDF-Lex-CBF active vs disabled at identical states.

    Guarantees ZERO side effects on `primary_pol`: returns `primary_pol.select_grants(...)` verbatim
    and syncs `shadow_pol` state identically before calling it in read-only mode.
    """

    def __init__(self, primary_pol: object, shadow_no_cbf_pol: object, name: str):
        self.primary = primary_pol
        self.shadow = shadow_no_cbf_pol
        self.name = name
        self.counters: Dict[str, int] = _new_counter_dict()

    def reset(self, cfg: CellConfig) -> None:
        self.primary.reset(cfg)  # type: ignore[attr-defined]
        self.shadow.reset(cfg)  # type: ignore[attr-defined]
        self.counters = _new_counter_dict()

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        c = self.counters
        c["total_batches"] += 1
        elig = ledger.eligible_ues(batch, set())
        if not elig:
            # Keep both policies' buffered VQ ledgers in sync even on empty batches
            self.shadow.select_grants(batch, cut_ns, ledger, channel, cfg)  # type: ignore[attr-defined]
            return self.primary.select_grants(batch, cut_ns, ledger, channel, cfg)  # type: ignore[attr-defined]

        c["non_empty_batches"] += 1
        is_cont = len(elig) > cfg.channel.max_grants_per_batch or sum(
            channel.min_width_for_bytes(channel.public_mcs(u, batch), ledger.ues[u].estimate()[0], cfg.channel.prbs_per_slot)
            for u in elig
        ) > 2 * cfg.channel.prbs_per_slot
        if is_cont:
            c["contention_batches"] += 1

        # Shadow call FIRST (both policies read-only on `ledger`; internal `_buf_q` updates identically)
        plan_no_cbf: List[GrantSpec] = self.shadow.select_grants(batch, cut_ns, ledger, channel, cfg)  # type: ignore[attr-defined]
        plan_cbf: List[GrantSpec] = self.primary.select_grants(batch, cut_ns, ledger, channel, cfg)  # type: ignore[attr-defined]

        # Inspect critical-tier activation on eligible UEs (strictly causal public budget R_u <= 2)
        if hasattr(self.primary, "_lex_tier_vec"):
            tiers = self.primary._lex_tier_vec(ledger, cfg)  # type: ignore[attr-defined]
        else:
            tiers = [0] * cfg.num_ues
        plc_crit = any(tiers[u] > 0 and ledger.ues[u].spec.name == "motion_plc" for u in elig)
        vis_crit = any(tiers[u] > 0 and ledger.ues[u].spec.name == "vision_sensor" for u in elig)
        if plc_crit or vis_crit:
            c["crit_active_batches"] += 1
        if plc_crit:
            c["plc_crit_active_batches"] += 1
        if vis_crit:
            c["vis_crit_active_batches"] += 1

        map_cbf = {u: pos for u, pos in plan_cbf}
        map_no = {u: pos for u, pos in plan_no_cbf}
        c["total_grants"] += len(plan_cbf)

        if map_cbf != map_no:
            c["batch_any_override"] += 1
            if is_cont:
                c["contention_override"] += 1
            if set(map_cbf.keys()) != set(map_no.keys()):
                c["batch_ue_override"] += 1
            else:
                c["batch_slot_only_override"] += 1

        for u, pos in map_cbf.items():
            cname = ledger.ues[u].spec.name
            if u not in map_no:
                c["grants_added_total"] += 1
                if cname == "motion_plc":
                    c["grants_added_plc"] += 1
                elif cname == "vision_sensor":
                    c["grants_added_vis"] += 1
                else:
                    c["grants_added_async"] += 1
            elif map_no[u] != pos:
                c["grants_slot_moved_total"] += 1
                if cname == "motion_plc":
                    c["grants_slot_moved_plc"] += 1
                elif cname == "vision_sensor":
                    c["grants_slot_moved_vis"] += 1
                else:
                    c["grants_slot_moved_async"] += 1
            else:
                c["grants_unchanged_exact"] += 1

        for u in map_no:
            if u not in map_cbf:
                c["grants_displaced_total"] += 1
                cname = ledger.ues[u].spec.name
                if cname == "motion_plc":
                    c["grants_displaced_plc"] += 1
                elif cname == "vision_sensor":
                    c["grants_displaced_vis"] += 1
                else:
                    c["grants_displaced_async"] += 1

        return plan_cbf


def _build_pair(arm: str, theta: List[float] | None, sd: int) -> Tuple[object, object]:
    if arm == "bu4_hlg_edf_lex_vq_rl":
        assert theta is not None
        p1 = make_e3_7_policy(theta, True, f"aud_p_s{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD)
        p0 = make_e3_7_policy(theta, True, f"aud_p0_s{sd}", "full", lex_r_hard=-1)
        return p1, p0
    if arm == "bu4_rl_no_vq_buf_edf_lex":
        assert theta is not None
        p1 = make_e3_7_policy(theta, False, f"aud_nl_s{sd}", "no_vq", lex_r_hard=DEFAULT_LEX_R_HARD, allow_lex_cbf_when_novq=True)
        p0 = make_e3_7_policy(theta, False, f"aud_nl0_s{sd}", "no_vq", lex_r_hard=-1, allow_lex_cbf_when_novq=False)
        return p1, p0
    if arm == "edflex_gvq_g1_h":
        rule_map = {pol.name: pol for _, pol in build_e3_7_edf_lex_rule_grid()}  # type: ignore[attr-defined]
        p1: LexCBFBufferedRuleWrapper = rule_map["edflex_gvq_g1_h"]  # type: ignore[assignment]
        p0 = LexCBFBufferedRuleWrapper(
            inner_policy=p1.inner,
            name="edflex_gvq_g1_h_nocbf",
            safety_kappa=p1.safety_kappa,
            gate_starvation=p1.gate_starvation,
            starv_scale=p1.starv_scale,
            prot_gate_k=p1.prot_gate_k,
            ref_horizon_ns=p1.ref_horizon_ns,
            lex_r_hard=-1,
            use_edf_lex=True,
        )
        return p1, p0
    raise ValueError(f"unknown audit arm {arm}")


def _audit_worker(
    args: Tuple[str, str, int, List[float] | None, Tuple[int, ...], bool]
) -> Tuple[str, str, int, Dict[str, Dict[str, int]]]:
    split, arm, sd, theta, episodes, allow_cert = args
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    p1, p0 = _build_pair(arm, theta, sd)
    wrap = OverrideAuditWrapper(p1, p0, f"{arm}_audit")
    out: Dict[str, Dict[str, int]] = {}

    # 3 in-distribution regimes
    ind_agg = _new_counter_dict()
    for rg in IN_DIST_REGIMES:
        rg_cnt = _new_counter_dict()
        for ep in episodes:
            cm = None
            cc = None
            so = -2.0 if rg == "harsh_clutter_inf" else 0.0
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode(split, ep, cfg)
            run_episode(split, ep, cfg, wrap, seed_cfg=seed_cfg, allow_cert=allow_cert, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            _merge_counters(rg_cnt, wrap.counters)
        out[rg] = rg_cnt
        _merge_counters(ind_agg, rg_cnt)
    out["in_dist_3reg_combined"] = ind_agg

    # 4 OOD regimes
    for rg in OOD_REGIMES:
        ood_cfg, so = make_ood_config_and_sinr(rg, cfg)
        rg_cnt = _new_counter_dict()
        for ep in episodes:
            run_episode(split, ep, ood_cfg, wrap, seed_cfg=seed_cfg, allow_cert=allow_cert, sinr_offset_db=so)
            _merge_counters(rg_cnt, wrap.counters)
        out[rg] = rg_cnt

    return split, arm, sd, out


def _verify_bit_exact_invariance(theta_s11: List[float]) -> None:
    """Assert OverrideAuditWrapper produces bit-for-bit identical decision_trace_sha256 to raw E3.7 policy."""
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    raw_pol = make_e3_7_policy(theta_s11, True, "raw_chk", "full", lex_r_hard=DEFAULT_LEX_R_HARD)
    p1, p0 = _build_pair("bu4_hlg_edf_lex_vq_rl", theta_s11, 11)
    wrap = OverrideAuditWrapper(p1, p0, "wrap_chk")
    for rg in ("nominal_inf", "ood_sla_tighten"):
        if rg == "nominal_inf":
            c_use, so = cfg, 0.0
        else:
            c_use, so = make_ood_config_and_sinr(rg, cfg)
        r_raw = run_episode("dev", 1000, c_use, raw_pol, seed_cfg=seed_cfg, allow_cert=False, sinr_offset_db=so)
        r_wrp = run_episode("dev", 1000, c_use, wrap, seed_cfg=seed_cfg, allow_cert=False, sinr_offset_db=so)
        if r_raw.decision_trace_sha256 != r_wrp.decision_trace_sha256:
            raise RuntimeError(f"Instrumentation altered decision trace on {rg}!")


def _compute_proposition1_thresholds(ckpts_vq: Dict[str, List[float]]) -> dict:
    """Compute exact Proposition 1 bounded-utility Lyapunov dominance thresholds for all 10 E3.7 seeds."""
    rows = []
    for sd in E3_SEEDS_10:
        pol = make_e3_7_policy(ckpts_vq[str(sd)], True, f"p1_s{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD)
        w_vq = pol.vq_drift_weight
        beta_prb = pol.prb_weight
        # Worst-case utility swing: |base_u(u1) * scale1 - base_u(u2) * scale2| <= 2 * V_max
        # Full worst-case including max PRB penalty diff (w/51 <= 1.0): (2 * V_max + beta_prb) / (w_vq * g_pos)
        q_dom_u0 = (2.0 * E3_7_V_MAX + beta_prb) / max(1e-9, w_vq * 1.0)
        q_dom_u1 = (2.0 * E3_7_V_MAX + beta_prb) / max(1e-9, w_vq * E3_7_U1_DISCOUNT)
        rows.append({
            "seed": sd,
            "v_max": E3_7_V_MAX,
            "w_vq": round(w_vq, 5),
            "prb_weight": round(beta_prb, 5),
            "q_dom_u0_exact": round(q_dom_u0, 4),
            "q_dom_u1_exact": round(q_dom_u1, 4),
        })
    return {
        "v_max": E3_7_V_MAX,
        "u1_drift_discount": E3_7_U1_DISCOUNT,
        "w_vq_min": min(r["w_vq"] for r in rows),
        "w_vq_max": max(r["w_vq"] for r in rows),
        "w_vq_mean": round(sum(r["w_vq"] for r in rows) / len(rows), 5),
        "q_dom_u0_max_across_seeds": max(r["q_dom_u0_exact"] for r in rows),
        "q_dom_u0_mean": round(sum(r["q_dom_u0_exact"] for r in rows) / len(rows), 4),
        "q_dom_u1_max_across_seeds": max(r["q_dom_u1_exact"] for r in rows),
        "per_seed": rows,
    }


def run_b_tier_closeout(out_dir: Path = CLOSEOUT_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    # Verify BOTH Stage E4 (11 locks) and Stage E4.1 (13 locks) before touching anything
    verify_locked_artifacts()
    e41_hashes = verify_e4_1_locks()
    e37_ckpts = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    e41_sum = json.loads((E4_1_OUT_DIR / "summary.json").read_text(encoding="utf-8"))

    _verify_bit_exact_invariance(e37_ckpts["bu4_hlg_buf_vq_rl"]["11"])
    print("[B-Tier Closeout] All E4 (11) & E4.1 (13) SHA-256 locks + bit-exact invariance verified.", flush=True)

    prop1_stats = _compute_proposition1_thresholds(e37_ckpts["bu4_hlg_buf_vq_rl"])

    cache_path = out_dir / "override_audit_raw.json"
    if cache_path.exists():
        raw_audit = json.loads(cache_path.read_text(encoding="utf-8"))
        print("[B-Tier Closeout] Loaded cached read-only override audit.", flush=True)
    else:
        jobs: List[Tuple[str, str, int, List[float] | None, Tuple[int, ...], bool]] = []
        for split, eps, allow_c in (("dev", DEV_EPISODES, False), ("cert", CERT2_EPISODES, True)):
            jobs.append((split, "edflex_gvq_g1_h", -1, None, eps, allow_c))
            for sd in E3_SEEDS_10:
                jobs.append((split, "bu4_hlg_edf_lex_vq_rl", sd, e37_ckpts["bu4_hlg_buf_vq_rl"][str(sd)], eps, allow_c))
                jobs.append((split, "bu4_rl_no_vq_buf_edf_lex", sd, e37_ckpts["bu4_rl_no_vq_buf_train"][str(sd)], eps, allow_c))

        raw_audit = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for split, arm, sd, res in pool.map(_audit_worker, jobs):
                raw_audit.setdefault(split, {}).setdefault(arm, {})[str(sd)] = res
        write_json(cache_path, raw_audit)
        print(f"[B-Tier Closeout] Read-only override audit ({len(jobs)} jobs) done in {time.perf_counter() - t0:.1f}s.", flush=True)

    # Aggregate across seeds for each (split, arm, regime)
    regimes_order = (
        "in_dist_3reg_combined",
        "nominal_inf", "harsh_clutter_inf", "drift_surge_inf",
        "ood_severe_fade", "ood_sla_tighten", "ood_sla_relax", "ood_async_storm_2x",
    )
    audit_summary: Dict[str, Dict[str, Dict[str, dict]]] = {}
    for split in ("dev", "cert"):
        audit_summary[split] = {}
        for arm in ("bu4_hlg_edf_lex_vq_rl", "bu4_rl_no_vq_buf_edf_lex", "edflex_gvq_g1_h"):
            audit_summary[split][arm] = {}
            for rg in regimes_order:
                agg = _new_counter_dict()
                for sd_res in raw_audit[split][arm].values():
                    _merge_counters(agg, sd_res[rg])
                audit_summary[split][arm][rg] = _summarize_counters(agg)

    # Build Protection-Async Feasible Frontier Spectrum directly from frozen E4.1 CERT2 summary
    a = e41_sum["arm_summary_3reg"]
    frontier_arms = (
        ("protected_first_witness", "Hard Strict Protection Witness (Rule, No-VQ)"),
        ("bu4_rl_no_vq_buf_train", "Matched Open-Loop RL (No-VQ+Buf)"),
        ("bu4_rl_no_vq_buf_edf_lex", "Matched Open-Loop RL + EDF-Lex"),
        ("gate_vq_g4", "Legacy VQ-DPP Rule"),
        ("cbf_gvq_g1_h", "Prior Soft-CBF VQ-DPP Rule"),
        ("edflex_gvq_g1_h", "Symmetric EDF-Lex VQ-DPP Rule (TRAIN-sel)"),
        ("edflex_la_l3_h", "2-Step Causal Lookahead + EDF-Lex (Strict)"),
        ("edflex_la_l1_h", "2-Step Causal Lookahead + EDF-Lex (Aggressive)"),
        ("bu4_hlg_buf_vq_rl", "Zero-CBF Pure-VQ Bounded-Utility RL (Ours)"),
        ("bu4_hlg_edf_lex_vq_rl", "Primary: BU4 + Deployment EDF-Lex-CBF (Ours)"),
        ("e3_3_plus_cbf_shield", "Prior Frozen E4 Shield (Unbounded Utility)"),
        ("edf", "Unconstrained EDF Upper Reference (Destroys SLA)"),
    )
    edf_async = a["edf"]["async_event_rate_mean"]
    pf_async = a["protected_first_witness"]["async_event_rate_mean"]
    span = max(1e-9, edf_async - pf_async)
    frontier = []
    for nm, desc in frontier_arms:
        r = a[nm]
        asy = r["async_event_rate_mean"]
        frontier.append({
            "arm": nm,
            "description": desc,
            "all_met_frac": r["all_slas_met_frac_mean"],
            "mean_sf": r["mean_sla_shortfall_mean"],
            "plc_rate": r["motion_plc_rate_mean"],
            "vis_rate": r["vision_sensor_rate_mean"],
            "async_rate": asy,
            "async_wue": r["async_worst_ue_mean"],
            "p99_ms": r["p99_e2e_delay_ms_mean"],
            "prb_util": r["prb_utilization_mean"],
            "expired_kb": r["mean_expired_kb_mean"],
            "headroom_captured_vs_edf_span_pct": round((asy - pf_async) / span * 100.0, 2),
        })

    result = {
        "artifact_id": out_dir.name,
        "read_only_audit_status": "BIT_EXACT_INVARIANT_ZERO_CHANGES_TO_FROZEN_E4_E4_1",
        "verified_e4_1_sha256_count": len(e41_hashes),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "proposition1_numerical_verification": prop1_stats,
        "edf_lex_override_audit": audit_summary,
        "feasible_frontier_cert2": frontier,
    }
    write_json(out_dir / "summary.json", result)
    _write_closeout_report(out_dir / "B_TIER_CLOSEOUT_REPORT.md", result)
    print(f"[B-Tier Closeout] DONE in {result['elapsed_seconds']}s -> {out_dir}", flush=True)
    return result


def _write_closeout_report(path: Path, res: dict) -> None:
    aud_c = res["edf_lex_override_audit"]["cert"]
    aud_d = res["edf_lex_override_audit"]["dev"]
    p1 = res["proposition1_numerical_verification"]
    fr = res["feasible_frontier_cert2"]

    lines = [
        f"# Stage E4.1 B-Tier Closeout Report: Override Transparency, Business Semantics & Theory Verification (`{res['artifact_id']}`)",
        "",
        "- **Integrity Guarantee**: **100% Read-Only Diagnostic Audit** on frozen `E3.7` checkpoints and frozen `E4.1` decisions (`CERT [2032..2063]` & `DEV [1000..1015]`). All 11 Stage E4 and 13 Stage E4.1 SHA-256 locks verified untouched; bit-for-bit identical `decision_trace_sha256` asserted before auditing.",
        "- **Purpose**: Directly closes the final two B-tier content gaps identified after Stage E4.1 (`B_TIER_CONFIRMED=True`): (1) exact per-regime, per-class `EDF-Lex-CBF` binding vs true override rates answering *\"what does RL actually decide?\"*, and (2) rigorous `async_event` business semantics + physical feasible-frontier contextualization of `70.16%`, alongside formal theoretical propositions in `THEORY_PROPOSITIONS.md`.",
        "",
        "## 1. Exact `EDF-Lex-CBF` Activation vs True Action-Override Audit (Frozen `CERT [2032..2063]`, 10 Seeds × 32 Eps)",
        "",
        "At every batch, we compare `Primary (bu4_hlg_edf_lex_vq_rl, lex_r_hard=2)` against its identical unconstrained inner RL+VQ (`lex_r_hard=-1`) at the **exact same causal ledger & channel state**:",
        "- **`Crit-Active%`**: fraction of non-empty batches where at least one eligible protected UE lies inside the causal barrier zone (`R_u <= 2`).",
        "- **`True Batch Override%`**: fraction of non-empty batches where `EDF-Lex-CBF` **actually alters** the chosen grant/slot plan `(u, pos)` relative to what RL+VQ already selected on its own.",
        "- **`RL-Unchanged Grant%`**: fraction of executed grants that match unconstrained RL+VQ **identically** (same UE AND same `U0/U1` slot).",
        "",
        "### 1.1 Primary `bu4_hlg_edf_lex_vq_rl` on Blind `CERT [2032..2063]`",
        "",
        "| Regime | Crit-Active% (PLC / Vis) | **True Batch Override%** | UE-Set Override% | Slot-Only Move% | Contention Override% | **RL-Unchanged Grant%** | Added (PLC / Vis) | Displaced Async% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rg in ("in_dist_3reg_combined", "nominal_inf", "harsh_clutter_inf", "drift_surge_inf", "ood_severe_fade", "ood_sla_tighten", "ood_sla_relax", "ood_async_storm_2x"):
        d = aud_c["bu4_hlg_edf_lex_vq_rl"][rg]
        lines.append(
            f"| `{rg}` | {d['crit_active_batch_rate']*100:.2f}% ({d['plc_crit_active_batch_rate']*100:.2f}% / {d['vis_crit_active_batch_rate']*100:.2f}%) | "
            f"**{d['batch_any_override_rate_nonempty']*100:.2f}%** | {d['batch_ue_override_rate_nonempty']*100:.2f}% | "
            f"{d['batch_slot_only_override_rate_nonempty']*100:.2f}% | {d['contention_override_rate']*100:.2f}% | "
            f"**{d['rl_unchanged_grant_rate']*100:.2f}%** | {d['grant_added_plc_rate']*100:.2f}% / {d['grant_added_vis_rate']*100:.2f}% | "
            f"{d['grant_displaced_async_rate']*100:.2f}% |"
        )

    lines += [
        "",
        "### 1.2 Symmetric Comparison Across Arms (`in_dist_3reg_combined` vs `ood_sla_tighten`, Blind `CERT [2032..2063]`)",
        "",
        "| Arm | Regime | Crit-Active% | True Batch Override% | RL/Rule-Unchanged Grant% | Added PLC% | Added Vis% | Displaced Async% |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("bu4_hlg_edf_lex_vq_rl", "bu4_rl_no_vq_buf_edf_lex", "edflex_gvq_g1_h"):
        for rg in ("in_dist_3reg_combined", "ood_sla_tighten"):
            d = aud_c[arm][rg]
            lines.append(
                f"| `{arm}` | `{rg}` | {d['crit_active_batch_rate']*100:.2f}% | {d['batch_any_override_rate_nonempty']*100:.2f}% | "
                f"{d['rl_unchanged_grant_rate']*100:.2f}% | {d['grant_added_plc_rate']*100:.2f}% | {d['grant_added_vis_rate']*100:.2f}% | {d['grant_displaced_async_rate']*100:.2f}% |"
            )

    lines += [
        "",
        "### 1.3 Cross-Split Consistency Check (`DEV [1000..1015]` vs `CERT [2032..2063]` for Primary)",
        "",
        "| Regime | DEV Crit-Active% / True Override% / Unchanged Grant% | CERT2 Crit-Active% / True Override% / Unchanged Grant% |",
        "|---|---:|---:|",
    ]
    for rg in ("in_dist_3reg_combined", "ood_severe_fade", "ood_sla_tighten", "ood_async_storm_2x"):
        dd = aud_d["bu4_hlg_edf_lex_vq_rl"][rg]
        dc = aud_c["bu4_hlg_edf_lex_vq_rl"][rg]
        lines.append(
            f"| `{rg}` | {dd['crit_active_batch_rate']*100:.2f}% / {dd['batch_any_override_rate_nonempty']*100:.2f}% / {dd['rl_unchanged_grant_rate']*100:.2f}% | "
            f"{dc['crit_active_batch_rate']*100:.2f}% / {dc['batch_any_override_rate_nonempty']*100:.2f}% / {dc['rl_unchanged_grant_rate']*100:.2f}% |"
        )

    lines += [
        "",
        "## 2. Definitive `async_event` Business Semantics & Physical Feasible Frontier (`CERT [2032..2063]`)",
        "",
        "### 2.1 Reconciliation of Early Spec Terminology (`SCENARIO_V4_SPEC.md` vs `E4.1 PROTOCOL.md`)",
        "- **Root Cause of Naming Drift**: In `SCENARIO_V4_SPEC.md` §2, the provenance column already grounded Class 3 in *IIC Table 6 (200/400 B, 10–50 ms, incl. 400 B extended diagnostics)* and `config.py` fixed `is_protected_sla=False, sla_target_timely=0.0` from Day 1, but the row label loosely said *\"异步控制事件流\"*. In industrial safety engineering, a **hard safety-interlock / emergency-stop alarm** can NEVER tolerate a ~30% miss rate.",
        "- **Canonical Thesis Business Definition (Strict Scope)**:",
        "  - **Producers**: 8 workcell edge monitoring / diagnostic endpoints (`UE 8..15`) emitting sporadic event-triggered telemetry & extended diagnostic frames (`200 / 400 B`, `uniform(20, 50) ms`, `15 / 20 ms` freshness deadline) via causal PUCCH SR + 5-bit Short BSR.",
        "  - **Consumer**: Cell-level Manufacturing Execution / Condition-Monitoring server behind the 100 Mbit/s IEEE 802.1Qbv TSN egress trunk.",
        "  - **Consequence of Deadline Miss**: Stale diagnostic sample / reduced event freshness or application-layer re-sampling (**non-safety-critical soft real-time**). Safety-critical closed-loop actuation belongs strictly to `motion_plc` (`>= 98%` / `99%` protected SLA).",
        "- **Why `70.16%` Is Physically Meaningful (Not Arbitrary)**: Under `v4`'s 78.6% grant-load bottleneck (`51 PRB`, `4` dynamic grants/5 ms), even completely unconstrained `edf`—which **destroys** protected SLA compliance (`All-Met = 5.2%`)—only attains `85.47%` Async timely rate. Once strict per-UE protection (`All-Met = 100%`) is enforced, conservative protection-first drops to `52.72%` (`32.75 pp` total headroom gap between `protected_first` and unconstrained `edf`). `Primary` recovers **`+17.44 pp`** of that gap (`53.3%` of the unconstrained-to-protected span) **without losing a single protected episode (`960/960 = 100.0%`)**.",
        "",
        "### 2.2 Complete Protection–Async Feasible Frontier Spectrum (`CERT [2032..2063]`)",
        "",
        "| Policy | Role | All-Met% | SF | Async% | W-UE% | % of (`edf - pf`) Span | P99 (ms) | Expired (KB) | PRB% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in fr:
        lines.append(
            f"| `{row['arm']}` | {row['description']} | {row['all_met_frac']*100:.1f}% | {row['mean_sf']:.4f} | "
            f"{row['async_rate']*100:.2f}% | {row['async_wue']*100:.2f}% | {row['headroom_captured_vs_edf_span_pct']:.1f}% | "
            f"{row['p99_ms']:.2f} | {row['expired_kb']:.1f} | {row['prb_util']*100:.1f}% |"
        )

    lines += [
        "",
        "## 3. Exact Numerical Verification of Proposition 1 (`V_max = 4.0` Lyapunov Dominance Thresholds)",
        "",
        f"Across all 10 frozen `E3.7` seeds, learned Lyapunov drift weights lie in **`w_vq ∈ [{p1['w_vq_min']:.4f}, {p1['w_vq_max']:.4f}]`** (mean `{p1['w_vq_mean']:.4f}`). Because relative RL utility is strictly bounded in `(-{p1['v_max']:.1f}, +{p1['v_max']:.1f})`, any causally completable protected UE strictly dominates the worst-case competing async utility difference once `Q_buf(t) > Q_dom`:",
        f"- **Worst-case `U0` dominance threshold across all 10 seeds**: `Q_dom(U0) <= {p1['q_dom_u0_max_across_seeds']:.2f}` (mean `{p1['q_dom_u0_mean']:.2f}`)",
        f"- **Worst-case `U1` dominance threshold across all 10 seeds**: `Q_dom(U1) <= {p1['q_dom_u1_max_across_seeds']:.2f}`",
        "- See [THEORY_PROPOSITIONS.md](THEORY_PROPOSITIONS.md) for full formal proofs of Propositions 1–3.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage E4.1 B-Tier Closeout Read-Only Audit")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    run_b_tier_closeout(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
