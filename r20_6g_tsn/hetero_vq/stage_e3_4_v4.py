"""Stage E3.4 (Authorized Method Successor): Finite-Horizon Safety-Buffered + Remaining-Miss-Budget CBF HLG-VQ-RL.

Pre-registered method successor explicitly authorized by the user after Stage E3.3's read-only
`ood_sla_tighten` (`PLC 98% -> 99%`, `All-Met = 35.6%`) mechanistic diagnosis, while preserving
ALL frozen E1–E3.3 artifacts untouched and keeping `CERT [2000..2999]` HARD-LOCKED (`allow_cert=False`).

Core Mechanism Added (Canonical Unit-Gain, Zero Special-Case Branching):
- Causal discrete-time Remaining-Miss-Budget Control Barrier (`CBF`) on exact episode miss allowance
  `B_u = floor((T_ep / P_u) * (1 - tau_u))`:
      R_u(t) = B_u - M_u^pub(t),
      bar_u(t) = cbf_gain * (guard_r + 1 - R_u(t)) / max(0.25, R_u(t))  if R_u(t) <= guard_r else 0.0
  with canonical `cbf_gain = 1.0`, `guard_r = 3`, urgency modulation `min(2.4, 15.0 / max(4.5, rem_ms))`,
  and TSN gate feasibility (`0.0` bonus in `U1` when `needs_u0_gate == 1`).
- Symmetric Fair Controls:
  1. Non-learning VQ rules (`buffered_gate_vq` 18 configs, `buffered_lookahead` 6 configs) receive the
     EXACT SAME `safety_kappa = 1.28, cbf_gain = 1.0, cbf_guard_r = 3` barrier and equal-opportunity
     `TRAIN [0..7]` champion selection (zero DEV peeking!).
  2. Matched 10-seed `cem_rl_no_vq_buf_train` (buffer-matched open-loop RL without online VQ/CBF)
     loaded from frozen verified checkpoints for exact paired 2x2 & hierarchical `(seed x episode)` bootstrap.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.baselines import EDFPolicy, TwoStepCausalLookaheadPolicy
from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    DECISION_OFFSET_NS,
    MS,
    PERIOD_NS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.constrained_e2_v4 import _run_regime_episode
from r20_6g_tsn.hetero_vq.env import EpisodeResult, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import ProtectedFirstPolicy
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    HierarchicalLyapunovVQPolicy,
    episode_allowed_miss_budget,
    num_hlg_policy_params,
)
from r20_6g_tsn.hetero_vq.pareto_v4 import TRAIN_TUNE_EPISODES, TunableVQDPPPolicy
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES, _aggregate
from r20_6g_tsn.hetero_vq.stage_e3_1_v4 import (
    StrictPrimalDualConfig,
    _avg_multidim_3reg,
    _strict_primal_score,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_controls_v4 import (
    CONTROLS_OUT_DIR,
    BufferedVQRuleWrapper,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_fair_rules_and_diag_v4 import (
    _diag_tighten_worker,
    hierarchical_paired_bootstrap,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import E3_3_OUT_DIR, SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_v4 import (
    E3_SEEDS_10,
    IN_DIST_REGIMES,
    OOD_REGIMES,
    _benchmark_latency_us,
    _mean_std,
    exact_paired_stats,
    make_ood_config_and_sinr,
)
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


E3_4_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_4_20261125")
CBF_GAIN: float = 1.0
CBF_GUARD_R: int = 3


def build_e3_4_cbf_rule_grid() -> List[Tuple[str, object]]:
    """Equal-opportunity TRAIN [0..7] grid for CBF+Buffer-equipped non-learning VQ rules."""
    grid: List[Tuple[str, object]] = []
    # 18 gate_vq_dpp configs equipped with EXACT same kappa=1.28 + cbf_gain=1.0, guard_r=3
    buf_dpp_specs = [
        ("cbf_gvq_g3_h",      1.3, 3.2, 2.2, 20.0, 16.0, 0.80, 0.014, 0.00, 0.0, True),
        ("cbf_gvq_g1_h",      2.6, 1.6, 1.0, 12.0, 10.0, 0.80, 0.014, 0.00, 0.0, True),
        ("cbf_gvq_low1_h",    3.5, 0.6, 0.3, 30.0, 25.0, 0.80, 0.014, 0.00, 0.0, True),
        ("cbf_gvq_low2_h",    5.0, 0.3, 0.15, 45.0, 40.0, 0.80, 0.014, 0.00, 0.0, True),
        ("cbf_gvq_low3_h",    7.5, 0.15, 0.08, 65.0, 60.0, 0.80, 0.014, 0.00, 0.0, True),
        ("cbf_gvq_low4_h",   10.0, 0.05, 0.05, 90.0, 85.0, 0.80, 0.014, 0.00, 0.0, True),
        ("cbf_gvq_low2_raw",  5.0, 0.3, 0.15, 45.0, 40.0, 0.80, 0.014, 0.00, 0.0, False),
        ("cbf_gvq_low3_raw",  7.5, 0.15, 0.08, 65.0, 60.0, 0.80, 0.014, 0.00, 0.0, False),
        ("cbf_gvq_skip1_h",   3.5, 0.6, 0.3, 35.0, 30.0, 0.85, 0.012, 0.00, 3.2, True),
        ("cbf_gvq_skip2_h",   6.0, 0.2, 0.1, 55.0, 50.0, 0.85, 0.012, 0.00, 3.2, True),
        ("cbf_gvq_skip3_h",   8.5, 0.1, 0.05, 80.0, 75.0, 0.85, 0.012, 0.00, 3.2, True),
        ("cbf_gvq_skip4_h",   6.0, 0.2, 0.1, 55.0, 50.0, 0.85, 0.012, 0.00, 4.5, True),
        ("cbf_gvq_pack1_h",   4.0, 0.5, 0.25, 40.0, 35.0, 0.85, 0.010, 0.30, 3.2, True),
        ("cbf_gvq_pack2_h",   6.5, 0.2, 0.1, 60.0, 55.0, 0.85, 0.010, 0.30, 3.2, True),
        ("cbf_gvq_pack3_h",   6.5, 0.2, 0.1, 60.0, 55.0, 0.85, 0.010, 0.45, 3.2, True),
        ("cbf_gvq_fair1_h",   5.0, 0.2, 0.1, 55.0, 50.0, 1.60, 0.012, 0.00, 3.2, True),
        ("cbf_gvq_fair2_h",   7.0, 0.1, 0.05, 75.0, 70.0, 1.80, 0.012, 0.00, 3.2, True),
        ("cbf_gvq_g4_h",      0.9, 4.5, 3.2, 24.0, 20.0, 0.80, 0.014, 0.00, 0.0, True),
    ]
    for nm, va, bp, bv, wp, wv, wf, pp, pn, sk, hg in buf_dpp_specs:
        inner = TunableVQDPPPolicy(True, va, bp, bv, wp, wv, wf, pp, pn, sk, nm)
        grid.append((
            "cbf_gate_vq",
            BufferedVQRuleWrapper(
                inner, nm, SAFETY_KAPPA, gate_starvation=hg, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R
            ),
        ))

    # 6 two-step lookahead configs equipped with EXACT same kappa=1.28 + cbf_gain=1.0, guard_r=3
    buf_la_specs = [
        ("cbf_la_l1_h", 1.8, 12.0, 10.0, True),
        ("cbf_la_l3_h", 0.8, 24.0, 18.0, True),
        ("cbf_la_ag1_h", 3.2, 35.0, 30.0, True),
        ("cbf_la_ag2_h", 5.0, 55.0, 48.0, True),
        ("cbf_la_ag3_h", 7.0, 75.0, 65.0, True),
        ("cbf_la_ag2_raw", 5.0, 55.0, 48.0, False),
    ]
    for nm, va, wp, wv, hg in buf_la_specs:
        inner = TwoStepCausalLookaheadPolicy(va, wp, wv, 0.80, 0.014, 0.98, nm)
        grid.append((
            "cbf_lookahead",
            BufferedVQRuleWrapper(
                inner, nm, SAFETY_KAPPA, gate_starvation=hg, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R
            ),
        ))
    return grid


def build_fixed_reference_rules() -> List[Tuple[str, object]]:
    """Frozen reference rules for direct continuity with E3/E3.3 and unconstrained EDF."""
    return [
        ("ref_non_vq", ProtectedFirstPolicy()),
        ("ref_unconstrained", EDFPolicy()),
        ("ref_legacy_vq", TunableVQDPPPolicy(True, 0.9, 4.5, 3.2, 24.0, 20.0, 0.80, 0.014, 0.0, 0.0, "gate_vq_g4")),
        ("ref_legacy_vq", TunableVQDPPPolicy(True, 2.4, 3.2, 2.2, 22.0, 18.0, 0.85, 0.010, 0.45, 3.2, "gate_vq_pack_p3")),
        ("ref_buf_vq", BufferedVQRuleWrapper(
            TunableVQDPPPolicy(True, 2.6, 1.6, 1.0, 12.0, 10.0, 0.80, 0.014, 0.0, 0.0, "bgvq_g1_h"),
            "bgvq_g1_h", SAFETY_KAPPA, gate_starvation=True, cbf_gain=0.0,
        )),
    ]


def train_cem_e3_4_seed(
    seed: int,
    pcfg: StrictPrimalDualConfig,
    seed_cfg: SeedSplitConfig,
    safety_kappa: float = SAFETY_KAPPA,
    cbf_gain: float = CBF_GAIN,
    cbf_guard_r: int = CBF_GUARD_R,
) -> Tuple[HierarchicalLyapunovVQPolicy, List[dict], dict]:
    """Train one HLG-VQ-CBF-RL seed strictly on TRAIN [0..911] (zero DEV/CERT access)."""
    dim = num_hlg_policy_params()
    ns = f"e3_4_hlgcbf_s{seed}_full"
    train_cfg = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=pcfg.val_episode_ms * MS)

    mean = [0.08 * keyed_normal(ns, 0, "init", d) for d in range(dim)]
    mean[-3] = -0.55
    mean[-1] = 0.65  # softplus(0.65) = 1.07 initial w_vq_drift, learned end-to-end on TRAIN
    sigma = [pcfg.init_sigma] * dim
    lam_sla = pcfg.lambda_init
    lam_met = pcfg.lam_met_init

    n_elite = max(2, int(round(pcfg.pop_size * pcfg.elite_frac)))
    half_pop = pcfg.pop_size // 2
    history: List[dict] = []
    val_records: List[dict] = []
    train_eps_count = 0
    val_eps_count = 0

    val_pairs = (
        (900, "nominal_inf"), (901, "nominal_inf"), (902, "nominal_inf"), (903, "nominal_inf"),
        (904, "harsh_clutter_inf"), (905, "harsh_clutter_inf"), (906, "harsh_clutter_inf"), (907, "harsh_clutter_inf"),
        (908, "drift_surge_inf"), (909, "drift_surge_inf"), (910, "drift_surge_inf"), (911, "drift_surge_inf"),
    )
    val_gens = {15, 19, 21, 23, 25, pcfg.generations - 1}

    for gen in range(pcfg.generations):
        ep0 = (gen * 2) % 900
        ep1 = (gen * 2 + 1) % 900
        rg0 = "nominal_inf" if (gen % 3 != 2) else "harsh_clutter_inf"
        rg1 = "harsh_clutter_inf" if (gen % 2 == 0) else "drift_surge_inf"
        gen_tasks = ((ep0, rg0), (ep1, rg1))

        candidates: List[List[float]] = []
        for p_idx in range(half_pop):
            eps_vec = [keyed_normal(ns, gen + 1, p_idx, d) for d in range(dim)]
            candidates.append([mean[d] + sigma[d] * eps_vec[d] for d in range(dim)])
            candidates.append([mean[d] - sigma[d] * eps_vec[d] for d in range(dim)])

        scored: List[Tuple[float, float, float, float, List[float]]] = []
        for cand in candidates:
            pol = HierarchicalLyapunovVQPolicy(
                cand, use_vq=True, ablation_mode="full",
                safety_kappa=safety_kappa, cbf_gain=cbf_gain, cbf_guard_r=cbf_guard_r,
            )
            objs, sfs, misses, asys = [], [], [], []
            for ep_id, rg in gen_tasks:
                r = _run_regime_episode("train", ep_id, rg, train_cfg, pol, seed_cfg)  # type: ignore[arg-type]
                train_eps_count += 1
                objs.append(_strict_primal_score(r, lam_sla, lam_met, pcfg))
                sfs.append(r.sla_shortfall_sum)
                misses.append(0.0 if r.all_protected_slas_met else 1.0)
                asys.append(r.class_timely_rate["async_event"])
            scored.append((
                sum(objs) / len(objs),
                sum(sfs) / len(sfs),
                sum(misses) / len(misses),
                sum(asys) / len(asys),
                cand,
            ))

        scored.sort(key=lambda x: -x[0])
        elites = scored[:n_elite]
        new_mean = [sum(e[4][d] for e in elites) / float(n_elite) for d in range(dim)]
        for d in range(dim):
            var_d = sum((e[4][d] - new_mean[d]) ** 2 for e in elites) / float(n_elite)
            target_sig = max(pcfg.min_sigma, math.sqrt(var_d + 1e-6))
            sigma[d] = 0.68 * sigma[d] + 0.32 * target_sig
            mean[d] = (1.0 - pcfg.lr_mean) * mean[d] + pcfg.lr_mean * new_mean[d]

        elite_sf = sum(e[1] for e in elites) / float(n_elite)
        elite_miss = sum(e[2] for e in elites) / float(n_elite)
        elite_asy = sum(e[3] for e in elites) / float(n_elite)

        lam_sla = max(
            pcfg.lambda_min,
            min(pcfg.lambda_max, lam_sla + pcfg.lambda_lr * (elite_sf - pcfg.sla_tol)),
        )
        lam_met = max(
            pcfg.lam_met_min,
            min(pcfg.lam_met_max, lam_met + pcfg.lam_met_lr * (elite_miss - pcfg.miss_tol)),
        )

        val_info: dict = {}
        if gen in val_gens:
            mean_pol = HierarchicalLyapunovVQPolicy(
                mean, use_vq=True, ablation_mode="full",
                safety_kappa=safety_kappa, cbf_gain=cbf_gain, cbf_guard_r=cbf_guard_r,
            )
            v_sfs, v_mets, v_asys, v_wues = [], [], [], []
            for v_ep, v_rg in val_pairs:
                rv = _run_regime_episode("train", v_ep, v_rg, val_cfg, mean_pol, seed_cfg)  # type: ignore[arg-type]
                val_eps_count += 1
                v_sfs.append(rv.sla_shortfall_sum)
                v_mets.append(1.0 if rv.all_protected_slas_met else 0.0)
                v_asys.append(rv.class_timely_rate["async_event"])
                v_wues.append(rv.class_worst_ue_rate["async_event"])
            m_sf = sum(v_sfs) / len(v_sfs)
            m_met = sum(v_mets) / len(v_mets)
            m_asy = sum(v_asys) / len(v_asys)
            m_wue = sum(v_wues) / len(v_wues)
            val_records.append({
                "gen": gen,
                "val_sf": m_sf,
                "val_all_met": m_met,
                "val_async": m_asy,
                "val_wue": m_wue,
                "val_score": m_asy + pcfg.fair_weight * m_wue,
                "w_vq_drift": round(mean_pol.vq_drift_weight, 4),
                "theta": list(mean),
            })
            val_info = {
                "val_sf_3reg": round(m_sf, 5),
                "val_all_met_3reg": round(m_met, 4),
                "val_async_3reg": round(m_asy, 5),
                "val_worst_ue_3reg": round(m_wue, 5),
                "w_vq_drift": round(mean_pol.vq_drift_weight, 4),
            }

        history.append({
            "generation": gen,
            "lam_sla": round(lam_sla, 4),
            "lam_met": round(lam_met, 4),
            "elite_sf": round(elite_sf, 5),
            "elite_miss": round(elite_miss, 4),
            "elite_async": round(elite_asy, 5),
            **val_info,
        })

    perfect_feas = [
        r for r in val_records
        if r["val_all_met"] >= pcfg.val_strict_perfect and r["val_sf"] <= 1e-9
    ]
    strict_feas = [
        r for r in val_records
        if r["val_all_met"] >= pcfg.val_strict_all_met and r["val_sf"] <= pcfg.val_strict_sf
    ]
    s0_feas = [r for r in val_records if r["val_sf"] <= pcfg.val_s0_sf]

    if perfect_feas:
        chosen = max(perfect_feas, key=lambda r: (r["val_score"], -r["val_sf"]))
        sel_tier = "Strict_100pct_train_val"
    elif strict_feas:
        chosen = max(strict_feas, key=lambda r: (r["val_score"], r["val_all_met"], -r["val_sf"]))
        sel_tier = "Strict_AllMet_91p7_train_val"
    elif s0_feas:
        chosen = max(s0_feas, key=lambda r: (r["val_all_met"], r["val_score"], -r["val_sf"]))
        sel_tier = "S0_max_all_met_fallback"
    else:
        chosen = min(val_records, key=lambda r: (r["val_sf"], -r["val_all_met"], -r["val_score"]))
        sel_tier = "min_shortfall_fallback"

    pname = f"e3_4_hlg_cbf_vq_rl_s{seed}"
    pol = HierarchicalLyapunovVQPolicy(
        chosen["theta"], use_vq=True, name=pname, ablation_mode="full",
        safety_kappa=safety_kappa, cbf_gain=cbf_gain, cbf_guard_r=cbf_guard_r,
    )
    meta = {
        "seed": seed,
        "algo": "cem_hlg_cbf_strict_primal_dual",
        "safety_kappa": safety_kappa,
        "cbf_gain": cbf_gain,
        "cbf_guard_r": cbf_guard_r,
        "train_episodes_run": train_eps_count,
        "val_episodes_run": val_eps_count,
        "selected_gen": chosen["gen"],
        "selection_tier": sel_tier,
        "learned_w_vq_drift": round(pol.vq_drift_weight, 4),
        "train_val_sf_3reg": round(chosen["val_sf"], 5),
        "train_val_all_met_3reg": round(chosen["val_all_met"], 4),
        "train_val_async_3reg": round(chosen["val_async"], 5),
        "train_val_worst_ue_3reg": round(chosen["val_wue"], 5),
        "final_lam_sla": round(lam_sla, 4),
        "final_lam_met": round(lam_met, 4),
    }
    return pol, history, meta


def run_clean_same_state_vq_and_cbf_audit(
    ckpts: Dict[str, List[float]],
    cfg: CellConfig,
    safety_kappa: float = SAFETY_KAPPA,
    cbf_gain: float = CBF_GAIN,
    cbf_guard_r: int = CBF_GUARD_R,
) -> dict:
    """Clean 10-seed same-state counterfactual audit for BOTH VQ debt (0->1.5) and CBF barrier (R_u -> 1)."""
    snapshots = []
    for ep in (1000, 1001, 1002, 1003):
        ch = InFCorrelatedChannel("dev", ep, cfg.num_ues, cfg.total_batches, cfg.channel)
        for batch in (40, 120, 200, 320, 440, 560, 680, 800):
            snapshots.append((ep, batch, ch))

    budgets = [
        episode_allowed_miss_budget(cfg.class_of_ue(u).sla_target_timely, cfg.class_of_ue(u).period_ns, cfg.episode_duration_ns)
        if (cfg.class_of_ue(u).is_periodic and cfg.class_of_ue(u).is_protected_sla)
        else 0
        for u in range(cfg.num_ues)
    ]

    per_seed = []
    for sd in E3_SEEDS_10:
        pol = HierarchicalLyapunovVQPolicy(
            ckpts[str(sd)], True, f"e3_4_cbf_s{sd}", "full",
            safety_kappa=safety_kappa, cbf_gain=cbf_gain, cbf_guard_r=cbf_guard_r,
        )
        pt = pp_vq = pu0_vq = pp_cbf = pu0_cbf = at = ap = 0
        for _, batch, ch in snapshots:
            cut_ns = batch * PERIOD_NS + DECISION_OFFSET_NS
            ledger = HeteroVQLedger(cfg)
            for u in range(8, 14):
                ledger.ues[u].observe_sr(cut_ns - 500_000, cut_ns - 1_000_000, 0)
                ledger.ues[u].since_ns = cut_ns - 6_000_000
            ledger.sync_all(cut_ns)
            for st in ledger.ues:
                st.vq_sla_debt = 0.0
                st.vq_starvation = 0.0
                st.public_completed_periods = 0
                st.public_missed_periods = 0
            pol.reset(cfg)
            base_map = {u: pos for u, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}

            for u in range(0, 8):
                if ledger.ues[u].estimate()[0] <= 0 or base_map.get(u) == 0:
                    continue
                pt += 1
                old_pos = base_map.get(u, -1)

                # Test 1: Pure VQ debt injection (0 -> 1.5), with R_u = B_u > 3 so CBF == 0
                ledger.ues[u].vq_sla_debt = 1.5
                pol.reset(cfg)
                new_map_vq = {ue: pos for ue, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}
                ledger.ues[u].vq_sla_debt = 0.0
                np_vq = new_map_vq.get(u, -1)
                if (old_pos == -1 and np_vq in (0, 1)) or (old_pos == 1 and np_vq == 0):
                    pp_vq += 1
                if np_vq == 0:
                    pu0_vq += 1

                # Test 2: Pure CBF remaining-budget barrier injection (R_u = 1, Q_raw = 0)
                # Keep public_completed_periods == 0 so Q_buf stays 0.0 and ONLY CBF triggers!
                ledger.ues[u].public_missed_periods = max(0, budgets[u] - 1)
                pol.reset(cfg)
                new_map_cbf = {ue: pos for ue, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}
                ledger.ues[u].public_missed_periods = 0
                np_cbf = new_map_cbf.get(u, -1)
                if (old_pos == -1 and np_cbf in (0, 1)) or (old_pos == 1 and np_cbf == 0):
                    pp_cbf += 1
                if np_cbf == 0:
                    pu0_cbf += 1

            for u in range(8, 14):
                if u in base_map:
                    continue
                at += 1
                ledger.ues[u].vq_starvation = 4.5
                pol.reset(cfg)
                new_map = {ue: pos for ue, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}
                ledger.ues[u].vq_starvation = 0.0
                if u in new_map:
                    ap += 1

        per_seed.append({
            "seed": sd,
            "prot_states_tested": pt,
            "vq_prot_promoted_rate": round(pp_vq / float(max(1, pt)), 4),
            "vq_prot_to_u0_rate": round(pu0_vq / float(max(1, pt)), 4),
            "cbf_prot_promoted_rate": round(pp_cbf / float(max(1, pt)), 4),
            "cbf_prot_to_u0_rate": round(pu0_cbf / float(max(1, pt)), 4),
            "async_states_tested": at,
            "async_promoted_rate": round(ap / float(max(1, at)), 4),
        })

    n = float(len(per_seed))
    return {
        "mean_vq_prot_promoted_rate": round(sum(r["vq_prot_promoted_rate"] for r in per_seed) / n, 4),
        "mean_vq_prot_to_u0_rate": round(sum(r["vq_prot_to_u0_rate"] for r in per_seed) / n, 4),
        "mean_cbf_prot_promoted_rate": round(sum(r["cbf_prot_promoted_rate"] for r in per_seed) / n, 4),
        "mean_cbf_prot_to_u0_rate": round(sum(r["cbf_prot_to_u0_rate"] for r in per_seed) / n, 4),
        "mean_async_promoted_rate": round(sum(r["async_promoted_rate"] for r in per_seed) / n, 4),
        "per_seed": per_seed,
    }


# Top-level picklable workers
def _train_worker(args: Tuple[int, StrictPrimalDualConfig, SeedSplitConfig, float, float, int]) -> Tuple[int, List[float], str, List[dict], dict]:
    sd, pcfg, seed_cfg, kappa, cbf_g, guard_r = args
    t0 = time.perf_counter()
    pol, hist, meta = train_cem_e3_4_seed(sd, pcfg, seed_cfg, kappa, cbf_g, guard_r)
    meta["train_wall_seconds"] = round(time.perf_counter() - t0, 2)
    return sd, list(pol.theta), pol.name, hist, meta


def _eval_rule_split_worker(args: Tuple[str, object, str, Tuple[int, ...], CellConfig, SeedSplitConfig]) -> Tuple[str, str, dict, List[dict]]:
    fam, pol, split, ep_ids, cfg, seed_cfg = args
    by_rg: Dict[str, dict] = {}
    flat_eps: List[dict] = []
    for rg in IN_DIST_REGIMES:
        eps: List[EpisodeResult] = [_run_regime_episode(split, ep, rg, cfg, pol, seed_cfg) for ep in ep_ids]  # type: ignore[arg-type]
        by_rg[rg] = _aggregate(eps, cfg.total_batches)
        for r in eps:
            flat_eps.append({
                "rg": rg, "ep": r.episode_id,
                "sf": r.sla_shortfall_sum,
                "met": 1.0 if r.all_protected_slas_met else 0.0,
                "async": r.class_timely_rate["async_event"],
                "wue": r.class_worst_ue_rate["async_event"],
                "overall": r.overall_timely_rate,
                "p99": r.p99_e2e_delay_ms,
                "prb": r.prb_utilization,
                "exp_kb": r.costs["expired_ip_bytes"] / 1024.0,
            })
    return fam, pol.name, {"three_regime": _avg_multidim_3reg(by_rg), "by_regime": by_rg}, flat_eps  # type: ignore[attr-defined]


def _eval_indist_ep_worker(args: Tuple[str, int, object, CellConfig, SeedSplitConfig]) -> Tuple[str, int, dict, List[dict]]:
    arm, sd, pol, cfg, seed_cfg = args
    by_rg: Dict[str, dict] = {}
    flat_eps: List[dict] = []
    for rg in IN_DIST_REGIMES:
        eps: List[EpisodeResult] = [_run_regime_episode("dev", ep, rg, cfg, pol, seed_cfg) for ep in DEV_EPISODES]  # type: ignore[arg-type]
        by_rg[rg] = _aggregate(eps, cfg.total_batches)
        for r in eps:
            flat_eps.append({
                "rg": rg, "ep": r.episode_id,
                "sf": r.sla_shortfall_sum,
                "met": 1.0 if r.all_protected_slas_met else 0.0,
                "async": r.class_timely_rate["async_event"],
                "wue": r.class_worst_ue_rate["async_event"],
                "overall": r.overall_timely_rate,
                "p99": r.p99_e2e_delay_ms,
                "prb": r.prb_utilization,
                "exp_kb": r.costs["expired_ip_bytes"] / 1024.0,
            })
    return arm, sd, {"three_regime": _avg_multidim_3reg(by_rg), "by_regime": by_rg}, flat_eps


def _eval_ood_ep_worker(args: Tuple[str, int, object, CellConfig, SeedSplitConfig]) -> Tuple[str, int, dict, Dict[str, List[dict]]]:
    arm, sd, pol, base_cfg, seed_cfg = args
    by_rg: Dict[str, dict] = {}
    ep_by_rg: Dict[str, List[dict]] = {}
    for rg in OOD_REGIMES:
        ood_cfg, sinr_off = make_ood_config_and_sinr(rg, base_cfg)
        eps: List[EpisodeResult] = [
            run_episode("dev", ep, ood_cfg, pol, seed_cfg=seed_cfg, allow_cert=False, sinr_offset_db=sinr_off)  # type: ignore[arg-type]
            for ep in DEV_EPISODES
        ]
        by_rg[rg] = _aggregate(eps, ood_cfg.total_batches)
        ep_by_rg[rg] = [
            {
                "ep": r.episode_id,
                "sf": r.sla_shortfall_sum,
                "met": 1.0 if r.all_protected_slas_met else 0.0,
                "async": r.class_timely_rate["async_event"],
                "wue": r.class_worst_ue_rate["async_event"],
                "p99": r.p99_e2e_delay_ms,
                "prb": r.prb_utilization,
            }
            for r in eps
        ]
    return arm, sd, by_rg, ep_by_rg


def _write_e3_4_protocol(out_dir: Path, pcfg: StrictPrimalDualConfig) -> Path:
    path = out_dir / "PROTOCOL.md"
    text = f"""# Stage E3.4 Pre-Registered Protocol (Authorized Method Successor): Finite-Horizon Buffered + Remaining-Miss-Budget CBF HLG-VQ-RL (`{out_dir.name}`)

## 1. Reconsideration Record & Scientific Basis (`THESIS_GOALS.md` §6)
- **Why E3.4 Was Explicitly Authorized**: Frozen Stage E3.3 (`hetero_vq_v4_stage_e3_3_20261125/`) passed `E3.3-G1` and `E3.3-G2` (`All-Met = 100.0%`, `SF = 0.0000`, `Async = 71.29%`) and verified clean additive VQ (`+11.46 pp`) and RL (`+7.36 pp`) gains under buffer-matched controls, **but** failed `E3.3-G3` due to a diagnosed structural boundary under `ood_sla_tighten` (`motion_plc 98% -> 99%`, `All-Met = 35.6%`, `SF = 0.0034`, while `vision_sensor 90% -> 95%` already reached `94.4%`). Per `THESIS_GOALS.md` §6, the user explicitly authorized Stage E3.4 ("执行选项 2") as a **new method successor**, keeping ALL frozen E1–E3.3 artifacts untouched (no retroactive re-grading).
- **Exact Mechanism Added (Canonical Unit-Gain, Zero Regime-Specific Special Cases)**:
  - Strictly causal discrete-time Control Barrier (`CBF`) on exact episode remaining miss budget `R_u(t) = floor(N_ep * (1 - tau_u)) - M_u^pub(t)`:
    `bar_u(t) = cbf_gain * (guard_r + 1 - R_u(t)) / max(0.25, R_u(t))` for `R_u(t) <= guard_r` else `0.0`,
    with canonical `safety_kappa = {SAFETY_KAPPA}`, `cbf_gain = {CBF_GAIN}`, `cbf_guard_r = {CBF_GUARD_R}`, deadline urgency modulation `min(2.4, 15.0 / max(4.5, rem_ms))`, and TSN gate feasibility (`0.0` drift/barrier bonus in `U1` when `needs_u0_gate == 1`).
- **Symmetric Fairness Guarantee**:
  - Every non-learning VQ rule family (`18` `gate_vq_dpp` + `6` `two_step_lookahead`) receives the **identical** `safety_kappa = {SAFETY_KAPPA}, cbf_gain = {CBF_GAIN}, cbf_guard_r = {CBF_GUARD_R}` barrier and equal-opportunity `TRAIN [0..7]` champion selection (zero `DEV` peeking!).
  - Matched 10-seed `cem_rl_no_vq_buf_train` is compared via two-level hierarchical `(seed x episode)` paired bootstrap (`B = 4000`).
- **Data Isolation**: Trained & selected strictly on `TRAIN [0..911]`; evaluated on `DEV [1000..1015]`; **`CERT [2000..2999]` remains HARD-LOCKED (`allow_cert = False`)**.

## 2. Pre-Registered Stage E3.4 Gates (Hierarchical Bootstrap `B = 4000`, Matched Controls)
- **`E3.4-G1` (Strict Protection + Beats CBF-Matched Non-Learning Champions on 3-Regime `DEV`)**:
  - 10-seed `cem_hlg_cbf_vq_rl` achieves **`All-Met >= 90.0%`** AND **`SF <= 0.005`** on 3-regime `DEV`;
  - Beats `TRAIN`-selected CBF-matched `cbf_gate_vq` champion AND `cbf_lookahead` champion AND legacy `gate_vq_g4` / `gate_vq_pack_p3` on 3-regime `Async` (`hierarchical boot_p < 0.01`, 95% CI strictly `> 0`), AND beats `cbf_gate_vq` champion and `gate_vq_pack_p3` on `Async W-UE` (`boot_p < 0.05`, 95% CI `> 0`).
- **`E3.4-G2` (Strict Matched-Protection 10-Seed VQ+CBF Attribution vs `cem_rl_no_vq_buf_train`)**:
  - Both `cem_hlg_cbf_vq_rl` and `cem_rl_no_vq_buf_train` satisfy `All-Met >= 90.0%` & `SF <= 0.005`;
  - `cem_hlg_cbf_vq_rl` beats `cem_rl_no_vq_buf_train` on 3-regime `Async` and `Async W-UE` (`hierarchical boot_p < 0.01`, 95% CI strictly `> 0`).
- **`E3.4-G3` (Complete 4-Regime Zero-Retraining OOD Protection Non-Inferiority + Adaptability + Clean Causal Attribution)**:
  - `ood_severe_fade`: `SF <= 0.005` AND `All-Met >= 90.0%` AND `Async > no_vq_buf_train` (`hierarchical boot_p < 0.05`);
  - `ood_async_storm_2x`: `SF <= 0.005` AND `All-Met >= 90.0%` AND `Async > no_vq_buf_train` (`hierarchical boot_p < 0.05`);
  - `ood_sla_relax`: `SF <= 0.005` AND `All-Met >= 90.0%` AND `Async > no_vq_buf_train` (`hierarchical boot_p < 0.01`);
  - `ood_sla_tighten` (Resolved Boundary): `SF <= 0.005` AND **`All-Met >= 80.0%`** AND `Async > no_vq_buf_train` (`hierarchical boot_p < 0.05`);
  - Clean 10-seed causal attribution: frozen VQ+CBF zeroing degrades shortfall on `10/10` seeds (`exact_perm_p < 0.01`), clean same-state VQ injection promotes protected UEs `>= 80%`, AND clean same-state CBF injection (`R_u = 1`) promotes protected UEs `>= 80%`.
- **`Ready to Draft Stage E4 Blind CERT Protocol`** = `E3.4-G1 AND E3.4-G2 AND E3.4-G3` (CERT still requires explicit user approval!).
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def run_train_smoke() -> None:
    t0 = time.perf_counter()
    seed_cfg = SeedSplitConfig()
    pcfg = StrictPrimalDualConfig()
    print(f"[E3.4 smoke] Starting 1-seed (seed=11) TRAIN-only check (kappa={SAFETY_KAPPA}, cbf_gain={CBF_GAIN}, guard_r={CBF_GUARD_R})...", flush=True)
    _, _, pname, hist, meta = _train_worker((11, pcfg, seed_cfg, SAFETY_KAPPA, CBF_GAIN, CBF_GUARD_R))
    print(
        f"[E3.4 smoke] {pname} ({meta['train_wall_seconds']}s) | tier={meta['selection_tier']} g={meta['selected_gen']} | "
        f"w_vq={meta['learned_w_vq_drift']} | TRAIN-val Met={meta['train_val_all_met_3reg']*100:.1f}% "
        f"SF={meta['train_val_sf_3reg']:.5f} Async={meta['train_val_async_3reg']*100:.2f}% "
        f"WUE={meta['train_val_worst_ue_3reg']*100:.2f}% | lam=({meta['final_lam_sla']},{meta['final_lam_met']})",
        flush=True,
    )
    val_trace = [
        f"g{h['generation']}:met={h['val_all_met_3reg']*100:.0f}%,as={h['val_async_3reg']*100:.1f}%,w={h['w_vq_drift']}"
        for h in hist
        if "val_sf_3reg" in h
    ]
    print(f"  val trace: {' | '.join(val_trace)}", flush=True)
    print(f"[E3.4 smoke] Finished in {time.perf_counter() - t0:.2f}s (ZERO DEV/CERT access).", flush=True)


def run_stage_e3_4(out_dir: Path = E3_4_OUT_DIR, max_workers: int = 8, resume_from_checkpoints: bool = False) -> dict:
    t0 = time.perf_counter()
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    pcfg = StrictPrimalDualConfig()

    nvb_ckpt_path = CONTROLS_OUT_DIR / "novq_buf_train_checkpoints.json"
    e33_ckpt_path = E3_3_OUT_DIR / "e3_3_checkpoints.json"
    nvb_ckpts = json.loads(nvb_ckpt_path.read_text(encoding="utf-8"))["checkpoints"]
    e33_nv_ckpts = json.loads(e33_ckpt_path.read_text(encoding="utf-8"))["checkpoints"]["cem_rl_no_vq"]
    e33_buf_ckpts = json.loads(e33_ckpt_path.read_text(encoding="utf-8"))["checkpoints"]["cem_hlg_buf_vq_rl"]

    proto_path = _write_e3_4_protocol(out_dir, pcfg)
    reg = {
        "stage": "Stage_E3_4_v4_buffered_cbf_hlg_vq_rl",
        "artifact_id": out_dir.name,
        "safety_kappa": SAFETY_KAPPA,
        "cbf_gain": CBF_GAIN,
        "cbf_guard_r": CBF_GUARD_R,
        "protocol_sha256": sha256_file(proto_path),
        "code_sha256": {
            name: sha256_file(Path("r20_6g_tsn/hetero_vq") / name)
            for name in ("config.py", "physics.py", "vq_ledger.py", "env.py", "hlg_vq_rl.py", "stage_e3_3_controls_v4.py", "stage_e3_4_v4.py")
        },
        "verified_frozen_control_sha256": {
            "novq_buf_train_checkpoints": sha256_file(nvb_ckpt_path),
            "e3_3_checkpoints": sha256_file(e33_ckpt_path),
        },
        "strict_primal_dual_config": asdict(pcfg),
        "seeds_10": list(E3_SEEDS_10),
        "train_rule_sweep_episodes": list(TRAIN_TUNE_EPISODES),
        "dev_episodes": list(DEV_EPISODES),
        "cert_locked": True,
    }
    write_json(out_dir / "registration.json", reg)
    print(f"[E3.4] Protocol & registration frozen in {out_dir} (kappa={SAFETY_KAPPA}, cbf_gain={CBF_GAIN}, guard_r={CBF_GUARD_R})", flush=True)

    # 1. Equal-opportunity TRAIN [0..7] sweep of CBF-equipped non-learning rules (zero DEV peeking!)
    t_rs0 = time.perf_counter()
    cbf_rule_grid = build_e3_4_cbf_rule_grid()
    rule_fam: Dict[str, str] = {}
    rule_pol: Dict[str, object] = {}
    for fam, pol in cbf_rule_grid:
        rule_fam[pol.name] = fam  # type: ignore[attr-defined]
        rule_pol[pol.name] = pol  # type: ignore[attr-defined]

    train_rule_res: Dict[str, dict] = {}
    sweep_csv = out_dir / "train_cbf_rule_sweep.csv"
    if resume_from_checkpoints and sweep_csv.exists():
        with sweep_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                nm = row["policy"]
                train_rule_res[nm] = {
                    "family": row["family"],
                    "three_regime": {k: float(v) for k, v in row.items() if k not in ("policy", "family")},
                }
        t_rs_s = 0.0
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            jobs = [(fam, pol, "train", TRAIN_TUNE_EPISODES, cfg, seed_cfg) for fam, pol in cbf_rule_grid]
            for fam, nm, rec, _ in pool.map(_eval_rule_split_worker, jobs):
                train_rule_res[nm] = {"family": fam, **rec}
        t_rs_s = time.perf_counter() - t_rs0

    rule_sel_log: Dict[str, dict] = {}
    selected_cbf_rules: List[str] = []
    for fam in ("cbf_gate_vq", "cbf_lookahead"):
        members = [nm for nm, f in rule_fam.items() if f == fam]
        strict90 = [
            nm for nm in members
            if train_rule_res[nm]["three_regime"]["all_slas_met_frac"] >= 0.90
            and train_rule_res[nm]["three_regime"]["mean_sla_shortfall"] <= 0.005
        ]
        champ = (
            max(strict90, key=lambda nm: (train_rule_res[nm]["three_regime"]["async_event_rate"], -train_rule_res[nm]["three_regime"]["mean_sla_shortfall"]))
            if strict90 else min(members, key=lambda nm: train_rule_res[nm]["three_regime"]["mean_sla_shortfall"])
        )
        strict100 = [
            nm for nm in members
            if train_rule_res[nm]["three_regime"]["all_slas_met_frac"] >= 0.999
            and train_rule_res[nm]["three_regime"]["mean_sla_shortfall"] <= 1e-9
        ]
        champ100 = (
            max(strict100, key=lambda nm: train_rule_res[nm]["three_regime"]["async_event_rate"])
            if strict100 else champ
        )
        rule_sel_log[fam] = {
            "n_candidates": len(members),
            "n_strict90_train": len(strict90),
            "n_strict100_train": len(strict100),
            "champ_strict90_async": champ,
            "champ_strict100_async": champ100,
        }
        for nm in (champ, champ100):
            if nm not in selected_cbf_rules:
                selected_cbf_rules.append(nm)
    # Also ensure canonical `cbf_gvq_g1_h` and `cbf_la_l3_h` are present for direct comparison with E3.3 champions
    for extra in ("cbf_gvq_g1_h", "cbf_la_l3_h"):
        if extra not in selected_cbf_rules:
            selected_cbf_rules.append(extra)

    cbf_gvq_champ = rule_sel_log["cbf_gate_vq"]["champ_strict90_async"]
    cbf_la_champ = rule_sel_log["cbf_lookahead"]["champ_strict90_async"]
    print(
        f"[E3.4 Step 1] CBF rule TRAIN [0..7] sweep ({len(cbf_rule_grid)} rules) done in {t_rs_s:.1f}s | "
        f"cbf_gate_vq champ={cbf_gvq_champ}, cbf_lookahead champ={cbf_la_champ}",
        flush=True,
    )

    if not (resume_from_checkpoints and sweep_csv.exists()):
        tr_rows = []
        for nm, rec in train_rule_res.items():
            row = {"policy": nm, "family": rec["family"]}
            row.update({k: round(v, 5) for k, v in rec["three_regime"].items()})
            tr_rows.append(row)
        with sweep_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(tr_rows[0].keys()))
            w.writeheader()
            w.writerows(tr_rows)

    # 2. Train 10 independent seeds of `cem_hlg_cbf_vq_rl` strictly on TRAIN [0..911] (or load saved frozen checkpoints)
    ckpt_file = out_dir / "e3_4_checkpoints.json"
    if resume_from_checkpoints and ckpt_file.exists():
        saved = json.loads(ckpt_file.read_text(encoding="utf-8"))
        ckpts = saved["checkpoints"]["cem_hlg_cbf_vq_rl"]
        metas = saved["train_meta"]
        t_train_s = float(saved["train_seconds"])
        print(f"[E3.4 Step 2] Loaded saved 10-seed checkpoints ({ckpt_file}, sha256={sha256_file(ckpt_file)[:12]}...). Evaluating held-out DEV...", flush=True)
    else:
        t_tr0 = time.perf_counter()
        train_jobs = [(sd, pcfg, seed_cfg, SAFETY_KAPPA, CBF_GAIN, CBF_GUARD_R) for sd in E3_SEEDS_10]
        ckpts = {}
        metas = {}
        curves: Dict[str, List[dict]] = {}
        done_cnt = 0
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_train_worker, j): j for j in train_jobs}
            for fut in as_completed(futs):
                sd, theta, pname, hist, meta = fut.result()
                ckpts[str(sd)] = theta
                metas[str(sd)] = meta
                curves[str(sd)] = hist
                done_cnt += 1
                print(
                    f"[E3.4 train {done_cnt:02d}/10] {pname} ({meta['train_wall_seconds']}s) | "
                    f"tier={meta['selection_tier']} g={meta['selected_gen']} w_vq={meta['learned_w_vq_drift']} | "
                    f"TRAIN-val Met={meta['train_val_all_met_3reg']*100:.1f}% SF={meta['train_val_sf_3reg']:.4f} "
                    f"Async={meta['train_val_async_3reg']*100:.2f}%",
                    flush=True,
                )
        t_train_s = time.perf_counter() - t_tr0
        write_json(ckpt_file, {
            "checkpoints": {"cem_hlg_cbf_vq_rl": ckpts},
            "train_meta": metas,
            "safety_kappa": SAFETY_KAPPA,
            "cbf_gain": CBF_GAIN,
            "cbf_guard_r": CBF_GUARD_R,
            "train_seconds": round(t_train_s, 3),
            "total_train_episodes_10seeds": sum(m["train_episodes_run"] for m in metas.values()),
            "total_val_episodes_10seeds": sum(m["val_episodes_run"] for m in metas.values()),
        })
        write_json(out_dir / "e3_4_learning_curves.json", curves)
        print(f"[E3.4 Step 2] 10-seed training finished in {t_train_s:.1f}s. Evaluating held-out DEV [1000..1015]...", flush=True)

    # 3. Held-out DEV [1000..1015] 3-regime in-dist evaluation (capturing full per-episode arrays!)
    t_ev0 = time.perf_counter()
    fixed_refs = build_fixed_reference_rules()
    eval_rules: List[Tuple[str, object]] = [(nm, rule_pol[nm]) for nm in selected_cbf_rules] + [
        (pol.name, pol) for _, pol in fixed_refs  # type: ignore[attr-defined]
    ]

    ind_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = []
    for nm, pol in eval_rules:
        ind_jobs.append((nm, -1, pol, cfg, seed_cfg))
    for sd in E3_SEEDS_10:
        ind_jobs.append(("cem_hlg_cbf_vq_rl", sd, HierarchicalLyapunovVQPolicy(ckpts[str(sd)], True, f"e3_4_cbf_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R), cfg, seed_cfg))
        ind_jobs.append(("cem_hlg_cbf_vq_rl_zeroed", sd, HierarchicalLyapunovVQPolicy(ckpts[str(sd)], False, f"e3_4_zr_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
        ind_jobs.append(("cem_rl_no_vq_buf_train", sd, HierarchicalLyapunovVQPolicy(nvb_ckpts[str(sd)], False, f"nvb_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
        ind_jobs.append(("cem_rl_no_vq", sd, HierarchicalLyapunovVQPolicy(e33_nv_ckpts[str(sd)], False, f"e33_nv_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
        ind_jobs.append(("e3_3_hlg_buf_ref", sd, HierarchicalLyapunovVQPolicy(e33_buf_ckpts[str(sd)], True, f"e33_ref_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=0.0), cfg, seed_cfg))

    raw_dev: Dict[str, Dict[str, dict]] = {}
    ep_dev: Dict[str, Dict[str, List[dict]]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, rec, flat_eps in pool.map(_eval_indist_ep_worker, ind_jobs):
            raw_dev.setdefault(arm, {})[str(sd)] = rec
            ep_dev.setdefault(arm, {})[str(sd)] = flat_eps
    t_ind_s = time.perf_counter() - t_ev0
    print(f"[E3.4 Step 3] Held-out DEV in-dist eval finished in {t_ind_s:.1f}s. Running 4-regime OOD eval...", flush=True)

    # 4. Held-out DEV [1000..1015] 4-regime OOD evaluation (zero retraining)
    t_ood0 = time.perf_counter()
    ood_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = []
    for nm, pol in eval_rules:
        ood_jobs.append((nm, -1, pol, cfg, seed_cfg))
    for sd in E3_SEEDS_10:
        ood_jobs.append(("cem_hlg_cbf_vq_rl", sd, HierarchicalLyapunovVQPolicy(ckpts[str(sd)], True, f"e3_4_cbf_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R), cfg, seed_cfg))
        ood_jobs.append(("cem_rl_no_vq_buf_train", sd, HierarchicalLyapunovVQPolicy(nvb_ckpts[str(sd)], False, f"nvb_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
        ood_jobs.append(("e3_3_hlg_buf_ref", sd, HierarchicalLyapunovVQPolicy(e33_buf_ckpts[str(sd)], True, f"e33_ref_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=0.0), cfg, seed_cfg))

    raw_ood: Dict[str, Dict[str, dict]] = {}
    ep_ood: Dict[str, Dict[str, Dict[str, List[dict]]]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, by_rg, ep_by_rg in pool.map(_eval_ood_ep_worker, ood_jobs):
            raw_ood.setdefault(arm, {})[str(sd)] = by_rg
            ep_ood.setdefault(arm, {})[str(sd)] = ep_by_rg
    t_ood_s = time.perf_counter() - t_ood0
    print(f"[E3.4 Step 4] Held-out DEV 4-regime OOD eval finished in {t_ood_s:.1f}s. Running tighten diag, causal audit & latency...", flush=True)

    # 5. Per-class `ood_sla_tighten` breakdown, clean 10-seed VQ+CBF causal audit & pure decision latency
    tight_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = []
    for sd in E3_SEEDS_10:
        tight_jobs.append(("cem_hlg_cbf_vq_rl", sd, HierarchicalLyapunovVQPolicy(ckpts[str(sd)], True, f"e3_4_cbf_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R), cfg, seed_cfg))
        tight_jobs.append(("cem_rl_no_vq_buf_train", sd, HierarchicalLyapunovVQPolicy(nvb_ckpts[str(sd)], False, f"nvb_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
        tight_jobs.append(("e3_3_hlg_buf_ref", sd, HierarchicalLyapunovVQPolicy(e33_buf_ckpts[str(sd)], True, f"e33_ref_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=0.0), cfg, seed_cfg))
    for nm, pol in eval_rules:
        if nm in (cbf_gvq_champ, cbf_la_champ, "bgvq_g1_h", "protected_first_witness"):
            tight_jobs.append((nm, -1, pol, cfg, seed_cfg))

    tight_raw: Dict[str, List[dict]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, _, drec in pool.map(_diag_tighten_worker, tight_jobs):
            tight_raw.setdefault(arm, []).append(drec)

    tight_breakdown: Dict[str, dict] = {}
    for arm, recs in tight_raw.items():
        n = float(len(recs))
        tight_breakdown[arm] = {
            k: round(sum(r[k] for r in recs) / n, 5)
            for k in (
                "all_met_frac", "plc_all_met_frac", "vis_all_met_frac", "both_fail_frac",
                "mean_total_sf", "mean_plc_sf", "mean_vis_sf", "mean_plc_rate", "mean_vis_rate",
                "mean_plc_wue", "mean_vis_wue", "mean_async_rate",
            )
        }

    clean_causal = run_clean_same_state_vq_and_cbf_audit(ckpts, cfg, SAFETY_KAPPA, CBF_GAIN, CBF_GUARD_R)
    pol_lat = HierarchicalLyapunovVQPolicy(ckpts[str(E3_SEEDS_10[0])], True, "cem_hlg_cbf_vq_rl", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R)
    lat_rl_map = _benchmark_latency_us(cfg, pol_lat)  # type: ignore[arg-type]
    lat_gvq_map = _benchmark_latency_us(cfg, rule_pol[cbf_gvq_champ])  # type: ignore[arg-type]
    lat_la_map = _benchmark_latency_us(cfg, rule_pol[cbf_la_champ])  # type: ignore[arg-type]
    lat_rl_us = float(lat_rl_map["cem_hlg_cbf_vq_rl"])
    lat_gvq_us = float(lat_gvq_map[cbf_gvq_champ])
    lat_la_us = float(lat_la_map[cbf_la_champ])

    # 6. Aggregate multi-dimensional stats + hierarchical (seed x episode) bootstrap (B=4000) + exact 10-seed stats
    metric_keys = (
        "mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "motion_plc_worst_ue",
        "vision_sensor_rate", "vision_sensor_worst_ue", "async_event_rate", "async_worst_ue",
        "overall_timely_rate", "mean_e2e_delay_ms", "p99_e2e_delay_ms", "mean_expired_kb",
        "gate_flips", "prb_utilization",
    )
    arm_summary: Dict[str, dict] = {}
    for arm, sd_map in raw_dev.items():
        recs = list(sd_map.values())
        arm_summary[arm] = {}
        for k in metric_keys:
            m, s = _mean_std([r["three_regime"][k] for r in recs])
            arm_summary[arm][f"{k}_mean"] = round(m, 5)
            arm_summary[arm][f"{k}_std"] = round(s, 5)

    ood_summary: Dict[str, Dict[str, dict]] = {rg: {} for rg in OOD_REGIMES}
    for rg in OOD_REGIMES:
        for arm, sd_map in raw_ood.items():
            recs = [v[rg] for v in sd_map.values()]
            ood_summary[rg][arm] = {}
            for k in (
                "mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "vision_sensor_rate",
                "async_event_rate", "async_event_worst_ue", "overall_timely_rate", "p99_e2e_delay_ms", "prb_utilization",
            ):
                m, s = _mean_std([r[k] for r in recs])
                ood_summary[rg][arm][f"{k}_mean"] = round(m, 5)
                ood_summary[rg][arm][f"{k}_std"] = round(s, 5)

    def _mat_ind(arm: str, key: str) -> List[List[float]]:
        if "-1" in ep_dev[arm]:
            vals = [row[key] for row in ep_dev[arm]["-1"]]
            return [vals for _ in E3_SEEDS_10]
        return [[row[key] for row in ep_dev[arm][str(sd)]] for sd in E3_SEEDS_10]

    def _mat_ood(arm: str, rg: str, key: str) -> List[List[float]]:
        if "-1" in ep_ood[arm]:
            vals = [row[key] for row in ep_ood[arm]["-1"][rg]]
            return [vals for _ in E3_SEEDS_10]
        return [[row[key] for row in ep_ood[arm][str(sd)][rg]] for sd in E3_SEEDS_10]

    def _s10_ind(arm: str, key: str) -> List[float]:
        return [raw_dev[arm][str(sd)]["three_regime"][key] for sd in E3_SEEDS_10]

    boot_ind: Dict[str, dict] = {
        "e34_vs_novq_buf_async": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_cbf_vq_rl", "async"), _mat_ind("cem_rl_no_vq_buf_train", "async")),
        "e34_vs_novq_buf_wue": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_cbf_vq_rl", "wue"), _mat_ind("cem_rl_no_vq_buf_train", "wue")),
        "e34_vs_novq_buf_met": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_cbf_vq_rl", "met"), _mat_ind("cem_rl_no_vq_buf_train", "met")),
        "e34_vs_novq_buf_p99": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_cbf_vq_rl", "p99"), _mat_ind("cem_rl_no_vq_buf_train", "p99")),
        "e34_vs_novq_buf_exp_kb": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_cbf_vq_rl", "exp_kb"), _mat_ind("cem_rl_no_vq_buf_train", "exp_kb")),
        "e34_vs_cbf_gvq_champ_async": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_cbf_vq_rl", "async"), _mat_ind(cbf_gvq_champ, "async")),
        "e34_vs_cbf_gvq_champ_wue": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_cbf_vq_rl", "wue"), _mat_ind(cbf_gvq_champ, "wue")),
        "e34_vs_cbf_la_champ_async": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_cbf_vq_rl", "async"), _mat_ind(cbf_la_champ, "async")),
        "e34_vs_cbf_la_champ_wue": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_cbf_vq_rl", "wue"), _mat_ind(cbf_la_champ, "wue")),
        "e34_vs_gate_vq_g4_async": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_cbf_vq_rl", "async"), _mat_ind("gate_vq_g4", "async")),
        "e34_vs_gate_vq_pack_p3_async": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_cbf_vq_rl", "async"), _mat_ind("gate_vq_pack_p3", "async")),
        "e34_vs_gate_vq_pack_p3_wue": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_cbf_vq_rl", "wue"), _mat_ind("gate_vq_pack_p3", "wue")),
        "e34_vs_e33_ref_async": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_cbf_vq_rl", "async"), _mat_ind("e3_3_hlg_buf_ref", "async")),
        "interaction_2x2_async": hierarchical_paired_bootstrap(
            [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(_mat_ind("cem_hlg_cbf_vq_rl", "async"), _mat_ind("cem_rl_no_vq_buf_train", "async"))],
            [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(_mat_ind(cbf_gvq_champ, "async"), _mat_ind("protected_first_witness", "async"))],
        ),
    }

    zeroed_paired = exact_paired_stats(
        _s10_ind("cem_hlg_cbf_vq_rl_zeroed", "mean_sla_shortfall"),
        _s10_ind("cem_hlg_cbf_vq_rl", "mean_sla_shortfall"),
    )

    boot_ood: Dict[str, dict] = {}
    for rg in OOD_REGIMES:
        boot_ood[rg] = {
            "e34_vs_novq_buf_sf": hierarchical_paired_bootstrap(_mat_ood("cem_hlg_cbf_vq_rl", rg, "sf"), _mat_ood("cem_rl_no_vq_buf_train", rg, "sf")),
            "e34_vs_novq_buf_met": hierarchical_paired_bootstrap(_mat_ood("cem_hlg_cbf_vq_rl", rg, "met"), _mat_ood("cem_rl_no_vq_buf_train", rg, "met")),
            "e34_vs_novq_buf_async": hierarchical_paired_bootstrap(_mat_ood("cem_hlg_cbf_vq_rl", rg, "async"), _mat_ood("cem_rl_no_vq_buf_train", rg, "async")),
            "e34_vs_cbf_gvq_champ_async": hierarchical_paired_bootstrap(_mat_ood("cem_hlg_cbf_vq_rl", rg, "async"), _mat_ood(cbf_gvq_champ, rg, "async")),
            "e34_vs_e33_ref_met": hierarchical_paired_bootstrap(_mat_ood("cem_hlg_cbf_vq_rl", rg, "met"), _mat_ood("e3_3_hlg_buf_ref", rg, "met")),
        }

    # 7. Evaluate Pre-Registered Stage E3.4 Gates
    e34_s = arm_summary["cem_hlg_cbf_vq_rl"]
    nvb_s = arm_summary["cem_rl_no_vq_buf_train"]

    def _sig_pos(b: dict, alpha: float) -> bool:
        return b["mean_diff"] > 0.0 and b["ci95_low"] > 0.0 and b["boot_p_two_sided"] < alpha

    g1_strict_prot = e34_s["all_slas_met_frac_mean"] >= 0.90 and e34_s["mean_sla_shortfall_mean"] <= 0.005
    g1_beats_cbf_gvq = _sig_pos(boot_ind["e34_vs_cbf_gvq_champ_async"], 0.01) and _sig_pos(boot_ind["e34_vs_cbf_gvq_champ_wue"], 0.05)
    g1_beats_cbf_la = _sig_pos(boot_ind["e34_vs_cbf_la_champ_async"], 0.01)
    g1_beats_legacy = (
        _sig_pos(boot_ind["e34_vs_gate_vq_g4_async"], 0.01)
        and _sig_pos(boot_ind["e34_vs_gate_vq_pack_p3_async"], 0.01)
        and _sig_pos(boot_ind["e34_vs_gate_vq_pack_p3_wue"], 0.05)
    )
    g1_ok = bool(g1_strict_prot and g1_beats_cbf_gvq and g1_beats_cbf_la and g1_beats_legacy)

    g2_both_strict = g1_strict_prot and nvb_s["all_slas_met_frac_mean"] >= 0.90 and nvb_s["mean_sla_shortfall_mean"] <= 0.005
    g2_vq_sig = _sig_pos(boot_ind["e34_vs_novq_buf_async"], 0.01) and _sig_pos(boot_ind["e34_vs_novq_buf_wue"], 0.01)
    g2_ok = bool(g2_both_strict and g2_vq_sig)

    g3_fade = (
        ood_summary["ood_severe_fade"]["cem_hlg_cbf_vq_rl"]["mean_sla_shortfall_mean"] <= 0.005
        and ood_summary["ood_severe_fade"]["cem_hlg_cbf_vq_rl"]["all_slas_met_frac_mean"] >= 0.90
        and _sig_pos(boot_ood["ood_severe_fade"]["e34_vs_novq_buf_async"], 0.05)
    )
    g3_storm = (
        ood_summary["ood_async_storm_2x"]["cem_hlg_cbf_vq_rl"]["mean_sla_shortfall_mean"] <= 0.005
        and ood_summary["ood_async_storm_2x"]["cem_hlg_cbf_vq_rl"]["all_slas_met_frac_mean"] >= 0.90
        and _sig_pos(boot_ood["ood_async_storm_2x"]["e34_vs_novq_buf_async"], 0.05)
    )
    g3_relax = (
        ood_summary["ood_sla_relax"]["cem_hlg_cbf_vq_rl"]["mean_sla_shortfall_mean"] <= 0.005
        and ood_summary["ood_sla_relax"]["cem_hlg_cbf_vq_rl"]["all_slas_met_frac_mean"] >= 0.90
        and _sig_pos(boot_ood["ood_sla_relax"]["e34_vs_novq_buf_async"], 0.01)
    )
    g3_tighten = (
        ood_summary["ood_sla_tighten"]["cem_hlg_cbf_vq_rl"]["mean_sla_shortfall_mean"] <= 0.005
        and ood_summary["ood_sla_tighten"]["cem_hlg_cbf_vq_rl"]["all_slas_met_frac_mean"] >= 0.80
        and _sig_pos(boot_ood["ood_sla_tighten"]["e34_vs_novq_buf_async"], 0.05)
    )
    g3_causal = (
        zeroed_paired["wins"] == len(E3_SEEDS_10)
        and zeroed_paired["exact_perm_p"] < 0.01
        and clean_causal["mean_vq_prot_promoted_rate"] >= 0.80
        and clean_causal["mean_cbf_prot_promoted_rate"] >= 0.80
    )
    g3_ok = bool(g3_fade and g3_storm and g3_relax and g3_tighten and g3_causal)

    per_seed_rows: List[dict] = []
    for arm in ("cem_hlg_cbf_vq_rl", "cem_rl_no_vq_buf_train", "cem_hlg_cbf_vq_rl_zeroed", "e3_3_hlg_buf_ref"):
        for sd in E3_SEEDS_10:
            row = {"arm": arm, "seed": sd}
            row.update({k: round(v, 5) for k, v in raw_dev[arm][str(sd)]["three_regime"].items()})
            per_seed_rows.append(row)
    with (out_dir / "dev_per_seed_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)

    learned_ws = [metas[str(sd)]["learned_w_vq_drift"] for sd in E3_SEEDS_10]
    w_mean, w_std = _mean_std(learned_ws)

    summary = {
        "artifact_id": out_dir.name,
        "safety_kappa": SAFETY_KAPPA,
        "cbf_gain": CBF_GAIN,
        "cbf_guard_r": CBF_GUARD_R,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "rule_sweep_seconds": round(t_rs_s, 3),
        "train_seconds": round(t_train_s, 3),
        "dev_indist_seconds": round(t_ind_s, 3),
        "dev_ood_seconds": round(t_ood_s, 3),
        "cert_locked": True,
        "train_cost": {
            "seeds": len(E3_SEEDS_10),
            "train_episodes_per_seed_2s": metas[str(E3_SEEDS_10[0])]["train_episodes_run"],
            "val_episodes_per_seed_4s": metas[str(E3_SEEDS_10[0])]["val_episodes_run"],
            "total_episodes_10seeds": sum(m["train_episodes_run"] + m["val_episodes_run"] for m in metas.values()),
            "wall_seconds_8workers": round(t_train_s, 2),
        },
        "learned_w_vq_drift_summary": {
            "mean": round(w_mean, 4),
            "std": round(w_std, 4),
            "per_seed": {str(sd): metas[str(sd)]["learned_w_vq_drift"] for sd in E3_SEEDS_10},
        },
        "cbf_rule_selection_log": rule_sel_log,
        "e3_4_gates": {
            "E3_4_G1_beats_cbf_matched_and_legacy_rules": g1_ok,
            "E3_4_G1_strict_prot_met90_sf005": g1_strict_prot,
            "E3_4_G1_beats_cbf_gvq_champ": g1_beats_cbf_gvq,
            "E3_4_G1_beats_cbf_la_champ": g1_beats_cbf_la,
            "E3_4_G1_beats_legacy_g4_and_pack": g1_beats_legacy,
            "E3_4_G2_matched_strict_vq_ablation_sig": g2_ok,
            "E3_4_G2_both_arms_strict_prot": g2_both_strict,
            "E3_4_G2_vq_async_and_wue_sig": g2_vq_sig,
            "E3_4_G3_complete_ood_and_clean_causal": g3_ok,
            "E3_4_G3_ood_severe_fade": g3_fade,
            "E3_4_G3_ood_async_storm_2x": g3_storm,
            "E3_4_G3_ood_sla_relax": g3_relax,
            "E3_4_G3_ood_sla_tighten_met80": g3_tighten,
            "E3_4_G3_clean_causal_vq_and_cbf": g3_causal,
            "ready_to_draft_stage_e4_cert_protocol": bool(g1_ok and g2_ok and g3_ok),
        },
        "arm_summary_3reg": arm_summary,
        "hierarchical_bootstrap_indist_4000": boot_ind,
        "zeroed_shortfall_exact_paired_10seed": zeroed_paired,
        "ood_summary": ood_summary,
        "hierarchical_bootstrap_ood_4000": boot_ood,
        "ood_sla_tighten_per_class_breakdown": tight_breakdown,
        "clean_same_state_vq_and_cbf_audit_10seed": clean_causal,
        "pure_decision_latency_us": {
            "cem_hlg_cbf_vq_rl": lat_rl_us,
            "cbf_gvq_champ": lat_gvq_us,
            "cbf_la_champ": lat_la_us,
            "lookahead_l3": float(lat_rl_map["lookahead_l3"]),
            "edf": float(lat_rl_map["edf"]),
            "speedup_vs_cbf_lookahead": round(lat_la_us / max(1e-6, lat_rl_us), 2),
        },
        "train_meta": metas,
    }
    write_json(out_dir / "summary.json", summary)
    _write_e3_4_report(out_dir / "REPORT.md", summary)

    g = summary["e3_4_gates"]
    print(
        f"[E3.4] DONE in {summary['elapsed_seconds']}s | w_vq={w_mean:.3f}±{w_std:.3f} | "
        f"G1={g['E3_4_G1_beats_cbf_matched_and_legacy_rules']} "
        f"G2={g['E3_4_G2_matched_strict_vq_ablation_sig']} "
        f"G3={g['E3_4_G3_complete_ood_and_clean_causal']} | "
        f"Ready_to_Draft_E4={g['ready_to_draft_stage_e4_cert_protocol']}",
        flush=True,
    )
    return summary


def _write_e3_4_report(path: Path, s: dict) -> None:
    g = s["e3_4_gates"]
    a = s["arm_summary_3reg"]
    bi = s["hierarchical_bootstrap_indist_4000"]
    os_ = s["ood_summary"]
    bo = s["hierarchical_bootstrap_ood_4000"]
    tb = s["ood_sla_tighten_per_class_breakdown"]
    ca = s["clean_same_state_vq_and_cbf_audit_10seed"]
    zp = s["zeroed_shortfall_exact_paired_10seed"]
    lat = s["pure_decision_latency_us"]
    ws = s["learned_w_vq_drift_summary"]
    sel = s["cbf_rule_selection_log"]
    tc = s["train_cost"]

    cbf_gvq = sel["cbf_gate_vq"]["champ_strict90_async"]
    cbf_la = sel["cbf_lookahead"]["champ_strict90_async"]

    lines = [
        f"# Stage E3.4 Report: Finite-Horizon Buffered + Remaining-Miss-Budget CBF HLG-VQ-RL (`{s['artifact_id']}`)",
        "",
        f"- **Elapsed Time**: `{s['elapsed_seconds']} s` (CBF rule TRAIN sweep: `{s['rule_sweep_seconds']} s`; 10-seed Train: `{s['train_seconds']} s`; DEV in-dist: `{s['dev_indist_seconds']} s`; DEV OOD: `{s['dev_ood_seconds']} s`)",
        f"- **Mechanism Parameters (Canonical, Zero Regime-Specific Tuning)**: `kappa = {s['safety_kappa']}`, `cbf_gain = {s['cbf_gain']}`, `cbf_guard_r = {s['cbf_guard_r']}` | **Learned `w_vq_drift`**: **`{ws['mean']:.3f} ± {ws['std']:.3f}`**",
        f"- **Training Sample & Wall Cost**: `{tc['train_episodes_per_seed_2s']} (2s) + {tc['val_episodes_per_seed_4s']} (4s) = {tc['train_episodes_per_seed_2s'] + tc['val_episodes_per_seed_4s']}` episodes/seed (`{tc['total_episodes_10seeds']}` total across 10 seeds, `{tc['wall_seconds_8workers']} s` on 8 workers)",
        f"- **Pure Decision Latency**: `cem_hlg_cbf_vq_rl = {lat['cem_hlg_cbf_vq_rl']:.1f} us/batch` vs `{cbf_la} = {lat['cbf_la_champ']:.1f} us/batch` (**`{lat['speedup_vs_cbf_lookahead']:.2f}x`** faster) and `{cbf_gvq} = {lat['cbf_gvq_champ']:.1f} us/batch` (budget: `5000 us/batch`)",
        "- **Data Isolation**: Trained & selected strictly on `TRAIN [0..911]`; CBF rules swept strictly on `TRAIN [0..7]`; evaluated on `DEV [1000..1015]`; **`CERT [2000..2999]` HARD-LOCKED (`allow_cert=False`)**",
        "",
        "## Pre-Registered Stage E3.4 Gate Summary",
        "",
        f"- **`E3.4-G1` (Strict Protection + Beats CBF-Matched & Legacy Rules, Hierarchical Bootstrap)**: **`{g['E3_4_G1_beats_cbf_matched_and_legacy_rules']}`** (`strict_prot={g['E3_4_G1_strict_prot_met90_sf005']}`, `vs_{cbf_gvq}={g['E3_4_G1_beats_cbf_gvq_champ']}`, `vs_{cbf_la}={g['E3_4_G1_beats_cbf_la_champ']}`, `vs_legacy={g['E3_4_G1_beats_legacy_g4_and_pack']}`)",
        f"- **`E3.4-G2` (Matched Strict-Protection 10-Seed VQ+CBF Ablation vs `cem_rl_no_vq_buf_train`)**: **`{g['E3_4_G2_matched_strict_vq_ablation_sig']}`**",
        f"- **`E3.4-G3` (Complete 4-Regime OOD Non-Inferiority + `tighten >= 80%` + Clean Causal Audit)**: **`{g['E3_4_G3_complete_ood_and_clean_causal']}`** (`fade={g['E3_4_G3_ood_severe_fade']}`, `storm={g['E3_4_G3_ood_async_storm_2x']}`, `relax={g['E3_4_G3_ood_sla_relax']}`, `tighten={g['E3_4_G3_ood_sla_tighten_met80']}`, `causal={g['E3_4_G3_clean_causal_vq_and_cbf']}`)",
        f"- **Ready to Draft Stage E4 Blind `CERT` Protocol (Requires User Approval)**: **`{g['ready_to_draft_stage_e4_cert_protocol']}`**",
        "",
        "## 1. Held-Out `DEV [1000..1015]` 3-Regime Full Multi-Dimensional Comparison (All Cost Columns Included)",
        "",
        "| Method | Role | SF | All-Met% | PLC% | Vision% | Async% | W-UE% | Overall% | P99 (ms) | Expired (KB) | Flips | PRB% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordered_arms = [
        ("edf", "Unconstrained Ref"),
        ("protected_first_witness", "(Rule, No-VQ)"),
        ("gate_vq_g4", "Legacy Rule"),
        ("gate_vq_pack_p3", "Legacy Pack Rule"),
        ("bgvq_g1_h", "E3.3 Buf Rule"),
        (cbf_gvq, "(Rule, Buf+CBF, TRAIN-sel)"),
        (cbf_la, "(Lookahead, Buf+CBF, TRAIN-sel)"),
        ("cem_rl_no_vq", "RL No-VQ (10s)"),
        ("cem_rl_no_vq_buf_train", "(RL, No-VQ+BufTrain, 10s)"),
        ("e3_3_hlg_buf_ref", "Frozen E3.3 Ref (10s)"),
        ("cem_hlg_cbf_vq_rl", "**(RL, HLG-Buf+CBF, 10s)**"),
        ("cem_hlg_cbf_vq_rl_zeroed", "E3.4 Zeroed Causal (10s)"),
    ]
    seen = set()
    for nm, role in ordered_arms:
        if nm not in a or nm in seen:
            continue
        seen.add(nm)
        r = a[nm]
        lines.append(
            f"| `{nm}` | {role} | {r['mean_sla_shortfall_mean']:.4f} | {r['all_slas_met_frac_mean']*100:.1f}% | "
            f"{r['motion_plc_rate_mean']*100:.2f}% | {r['vision_sensor_rate_mean']*100:.2f}% | "
            f"{r['async_event_rate_mean']*100:.2f}% | {r['async_worst_ue_mean']*100:.2f}% | "
            f"{r['overall_timely_rate_mean']*100:.2f}% | {r['p99_e2e_delay_ms_mean']:.2f} | "
            f"{r['mean_expired_kb_mean']:.1f} | {r['gate_flips_mean']:.1f} | {r['prb_utilization_mean']*100:.1f}% |"
        )

    lines += [
        "",
        "## 2. Two-Level Hierarchical `(Seed × Episode)` Paired Bootstrap (`B = 4000`, 10 Seeds × 48 `DEV` Episodes)",
        "",
        "| Comparison | Mean Diff | 95% Bootstrap CI | Two-Sided Boot p |",
        "|---|---:|---|---:|",
    ]
    for k, st in bi.items():
        if k.endswith("_p99"):
            sc, unit = 1.0, " ms"
        elif k.endswith("_exp_kb"):
            sc, unit = 1.0, " KB"
        else:
            sc, unit = 100.0, " pp"
        lines.append(
            f"| `{k}` | {st['mean_diff']*sc:+.3f}{unit} | [{st['ci95_low']*sc:+.3f}, {st['ci95_high']*sc:+.3f}]{unit} | {st['boot_p_two_sided']:.5f} |"
        )

    lines += [
        "",
        "## 3. Complete 4-Regime Zero-Retraining OOD Comparison (`DEV [1000..1015]`)",
        "",
        f"| OOD Regime | `E3.4 CBF` SF (Met) / Async | `no_vq_buf` SF (Met) / Async | `{cbf_gvq}` SF (Met) / Async | `E3.3 ref` SF (Met) / Async | Δ Async `E3.4 - no_vq_buf` (95% Boot CI, p) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for rg in OOD_REGIMES:
        r34 = os_[rg]["cem_hlg_cbf_vq_rl"]
        rnv = os_[rg]["cem_rl_no_vq_buf_train"]
        rru = os_[rg][cbf_gvq]
        r33 = os_[rg]["e3_3_hlg_buf_ref"]
        ba = bo[rg]["e34_vs_novq_buf_async"]
        lines.append(
            f"| `{rg}` | {r34['mean_sla_shortfall_mean']:.4f} ({r34['all_slas_met_frac_mean']*100:.1f}%) / {r34['async_event_rate_mean']*100:.2f}% | "
            f"{rnv['mean_sla_shortfall_mean']:.4f} ({rnv['all_slas_met_frac_mean']*100:.1f}%) / {rnv['async_event_rate_mean']*100:.2f}% | "
            f"{rru['mean_sla_shortfall_mean']:.4f} ({rru['all_slas_met_frac_mean']*100:.1f}%) / {rru['async_event_rate_mean']*100:.2f}% | "
            f"{r33['mean_sla_shortfall_mean']:.4f} ({r33['all_slas_met_frac_mean']*100:.1f}%) / {r33['async_event_rate_mean']*100:.2f}% | "
            f"{ba['mean_diff']*100:+.2f} pp ([{ba['ci95_low']*100:+.2f}, {ba['ci95_high']*100:+.2f}], p={ba['boot_p_two_sided']:.4f}) |"
        )

    lines += [
        "",
        "## 4. `ood_sla_tighten` (`PLC>=99%, Vis>=95%, -1.5 dB`) Per-Class Resolution Breakdown",
        "",
        "| Policy | All-Met% | PLC All-Met% | Vis All-Met% | Total SF | PLC SF | Vis SF | PLC Rate (W-UE) | Vis Rate (W-UE) | Async% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm in ("cem_hlg_cbf_vq_rl", "e3_3_hlg_buf_ref", "cem_rl_no_vq_buf_train", cbf_gvq, cbf_la, "bgvq_g1_h", "protected_first_witness"):
        if nm not in tb:
            continue
        d = tb[nm]
        lines.append(
            f"| `{nm}` | {d['all_met_frac']*100:.1f}% | {d['plc_all_met_frac']*100:.1f}% | {d['vis_all_met_frac']*100:.1f}% | "
            f"{d['mean_total_sf']:.4f} | {d['mean_plc_sf']:.4f} | {d['mean_vis_sf']:.4f} | "
            f"{d['mean_plc_rate']*100:.2f}% ({d['mean_plc_wue']*100:.2f}%) | "
            f"{d['mean_vis_rate']*100:.2f}% ({d['mean_vis_wue']*100:.2f}%) | {d['mean_async_rate']*100:.2f}% |"
        )

    lines += [
        "",
        "## 5. Clean 10-Seed Causal Attribution (Zeroing + Same-State VQ & CBF Counterfactuals)",
        "",
        f"- **Frozen VQ+CBF Zeroing Shortfall Degradation**: `{zp['mean_diff']:+.4f}` (`wins = {zp['wins']}/10`, `exact_perm_p = {zp['exact_perm_p']:.5f}`)",
        f"- **Same-State VQ Debt Injection (`vq_sla_debt: 0 -> 1.5`, `CBF == 0`)**: **`{ca['mean_vq_prot_promoted_rate']*100:.1f}%`** protected UEs promoted (`to U0: {ca['mean_vq_prot_to_u0_rate']*100:.1f}%`)",
        f"- **Same-State CBF Barrier Injection (`R_u -> 1`, `Q_raw == Q_buf == 0`)**: **`{ca['mean_cbf_prot_promoted_rate']*100:.1f}%`** protected UEs promoted (`to U0: {ca['mean_cbf_prot_to_u0_rate']*100:.1f}%`)",
        f"- **Same-State Async Starvation Injection (`vq_starvation: 0 -> 4.5`)**: **`{ca['mean_async_promoted_rate']*100:.1f}%`** async UEs promoted",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage E3.4 Buffered + Remaining-Miss-Budget CBF HLG-VQ-RL")
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed TRAIN-only smoke check (zero DEV/CERT)")
    parser.add_argument("--resume-from-checkpoints", action="store_true", help="Reuse already-trained e3_4_checkpoints.json and run DEV/OOD eval + report")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    if args.smoke:
        run_train_smoke()
    else:
        run_stage_e3_4(max_workers=args.max_workers, resume_from_checkpoints=args.resume_from_checkpoints)


if __name__ == "__main__":
    main()
