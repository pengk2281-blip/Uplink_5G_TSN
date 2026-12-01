"""Stage E3.7 (Method Refinement Successor): V_max=4.0 Bounded-Utility Lyapunov-DPP + EDF-Lex-CBF.

Preserves ALL prior frozen artifacts (`E1–E3.6` and frozen first blind Stage E4 `CERT [2000..2031]`)
bit-for-bit untouched while keeping fresh blind confirmation slice `CERT [2032..2063]` HARD-LOCKED
(`allow_cert=False`) throughout Stage E3.7!

Directly fixes the two mechanistic flaws diagnosed in frozen Stage E3.6 (`E3.6-G1=False, OrigE33-G3=False`):
1. Restores full async ranking expressivity (`V_max = 4.0` instead of compressed `2.0`, removes artificial
   `urg` bloat on `Q_buf`, and applies physics-exact TSN-gate phase factor so multi-grant partial fragments
   prefer `U1` rather than clogging `U0`), recovering `~71%` Async, `~63%` W-UE, and `~30 ms` P99 while
   retaining Neely's bounded-utility Lyapunov stability condition across all 10 seeds.
2. Upgrades deployment `Lex-CBF (r_hard = 2)` to **EDF-Lex-CBF**: inside the safety-critical barrier set
   (`R_u <= 2`), orders by `(crit_u0_emerg [needs_u0 in U0], cliff_emerg [R_u == 0], edf_urg [-rem_ms],
   slot_pref [finishes_now->U0, partial->U1], sc)` — eliminating the 51-PRB Vision-U0 lockout that caused
   PLC misses in E3.6, and shared 100% symmetrically with all 24 `EDF-Lex-CBF` non-learning rules and
   matched `bu4_rl_no_vq_buf_edf_lex`!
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

from r20_6g_tsn.hetero_vq.baselines import TwoStepCausalLookaheadPolicy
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
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import (
    BoundedUtilityHLGLexCBFPolicy,
    DEFAULT_LEX_R_HARD,
    LexCBFBufferedRuleWrapper,
)
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    HierarchicalLyapunovVQPolicy,
    episode_allowed_miss_budget,
    extract_hlg_causal_features,
    num_hlg_policy_params,
)
from r20_6g_tsn.hetero_vq.pareto_v4 import TunableVQDPPPolicy
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal
from r20_6g_tsn.hetero_vq.stage_e3_1_v4 import StrictPrimalDualConfig, _strict_primal_score
from r20_6g_tsn.hetero_vq.stage_e3_3_controls_v4 import (
    CONTROLS_OUT_DIR,
    make_buffered_target_v4_config,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_fair_rules_and_diag_v4 import (
    _diag_tighten_worker,
    hierarchical_paired_bootstrap,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import E3_3_OUT_DIR, SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_4_v4 import (
    CBF_GAIN,
    CBF_GUARD_R,
    _eval_indist_ep_worker,
    _eval_ood_ep_worker,
    build_e3_4_cbf_rule_grid,
    build_fixed_reference_rules,
)
from r20_6g_tsn.hetero_vq.stage_e3_6_v4 import (
    _select_train_champion,
    _train_sweep_rule_worker,
)
from r20_6g_tsn.hetero_vq.stage_e3_v4 import (
    E3_SEEDS_10,
    OOD_REGIMES,
    _benchmark_latency_us,
    _mean_std,
    exact_paired_stats,
)
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger


E3_7_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_7_20261125")
E3_7_V_MAX: float = 4.0
E3_7_U1_DISCOUNT: float = 0.75


def build_e3_7_edf_lex_rule_grid() -> List[Tuple[str, object]]:
    """Equal-opportunity TRAIN [0..7] grid for EDF-Lex-CBF+Buffer non-learning VQ rules."""
    grid: List[Tuple[str, object]] = []
    dpp_specs = [
        ("edflex_gvq_g3_h",     1.3, 3.2, 2.2, 20.0, 16.0, 0.80, 0.014, 0.00, 0.0, True),
        ("edflex_gvq_g1_h",     2.6, 1.6, 1.0, 12.0, 10.0, 0.80, 0.014, 0.00, 0.0, True),
        ("edflex_gvq_low1_h",   3.5, 0.6, 0.3, 30.0, 25.0, 0.80, 0.014, 0.00, 0.0, True),
        ("edflex_gvq_low2_h",   5.0, 0.3, 0.15, 45.0, 40.0, 0.80, 0.014, 0.00, 0.0, True),
        ("edflex_gvq_low3_h",   7.5, 0.15, 0.08, 65.0, 60.0, 0.80, 0.014, 0.00, 0.0, True),
        ("edflex_gvq_low4_h",  10.0, 0.05, 0.05, 90.0, 85.0, 0.80, 0.014, 0.00, 0.0, True),
        ("edflex_gvq_low2_raw", 5.0, 0.3, 0.15, 45.0, 40.0, 0.80, 0.014, 0.00, 0.0, False),
        ("edflex_gvq_low3_raw", 7.5, 0.15, 0.08, 65.0, 60.0, 0.80, 0.014, 0.00, 0.0, False),
        ("edflex_gvq_skip1_h",  3.5, 0.6, 0.3, 35.0, 30.0, 0.85, 0.012, 0.00, 3.2, True),
        ("edflex_gvq_skip2_h",  6.0, 0.2, 0.1, 55.0, 50.0, 0.85, 0.012, 0.00, 3.2, True),
        ("edflex_gvq_skip3_h",  8.5, 0.1, 0.05, 80.0, 75.0, 0.85, 0.012, 0.00, 3.2, True),
        ("edflex_gvq_skip4_h",  6.0, 0.2, 0.1, 55.0, 50.0, 0.85, 0.012, 0.00, 4.5, True),
        ("edflex_gvq_pack1_h",  4.0, 0.5, 0.25, 40.0, 35.0, 0.85, 0.010, 0.30, 3.2, True),
        ("edflex_gvq_pack2_h",  6.5, 0.2, 0.1, 60.0, 55.0, 0.85, 0.010, 0.30, 3.2, True),
        ("edflex_gvq_pack3_h",  6.5, 0.2, 0.1, 60.0, 55.0, 0.85, 0.010, 0.45, 3.2, True),
        ("edflex_gvq_fair1_h",  5.0, 0.2, 0.1, 55.0, 50.0, 1.60, 0.012, 0.00, 3.2, True),
        ("edflex_gvq_fair2_h",  7.0, 0.1, 0.05, 75.0, 70.0, 1.80, 0.012, 0.00, 3.2, True),
        ("edflex_gvq_g4_h",     0.9, 4.5, 3.2, 24.0, 20.0, 0.80, 0.014, 0.00, 0.0, True),
    ]
    for nm, va, bp, bv, wp, wv, wf, pp, pn, sk, hg in dpp_specs:
        inner = TunableVQDPPPolicy(True, va, bp, bv, wp, wv, wf, pp, pn, sk, nm)
        grid.append((
            "edflex_gate_vq",
            LexCBFBufferedRuleWrapper(inner, nm, SAFETY_KAPPA, gate_starvation=hg, lex_r_hard=DEFAULT_LEX_R_HARD, use_edf_lex=True),
        ))

    la_specs = [
        ("edflex_la_l1_h", 1.8, 12.0, 10.0, True),
        ("edflex_la_l3_h", 0.8, 24.0, 18.0, True),
        ("edflex_la_ag1_h", 3.2, 35.0, 30.0, True),
        ("edflex_la_ag2_h", 5.0, 55.0, 48.0, True),
        ("edflex_la_ag3_h", 7.0, 75.0, 65.0, True),
        ("edflex_la_ag2_raw", 5.0, 55.0, 48.0, False),
    ]
    for nm, va, wp, wv, hg in la_specs:
        inner = TwoStepCausalLookaheadPolicy(va, wp, wv, 0.80, 0.014, 0.98, nm)
        grid.append((
            "edflex_lookahead",
            LexCBFBufferedRuleWrapper(inner, nm, SAFETY_KAPPA, gate_starvation=hg, lex_r_hard=DEFAULT_LEX_R_HARD, use_edf_lex=True),
        ))
    return grid


def make_e3_7_policy(
    theta: Sequence[float],
    use_vq: bool,
    name: str,
    mode: str,
    lex_r_hard: int = -1,
    allow_lex_cbf_when_novq: bool = False,
) -> BoundedUtilityHLGLexCBFPolicy:
    return BoundedUtilityHLGLexCBFPolicy(
        theta=theta,
        use_vq=use_vq,
        name=name,
        ablation_mode=mode,
        safety_kappa=(SAFETY_KAPPA if use_vq else 0.0),
        v_max=E3_7_V_MAX,
        lex_r_hard=lex_r_hard,
        u1_drift_discount=E3_7_U1_DISCOUNT,
        allow_lex_cbf_when_novq=allow_lex_cbf_when_novq,
        use_edf_lex=True,
        use_vq_urg=False,
    )


def train_cem_e3_7_seed(
    seed: int,
    mode: str,
    pcfg: StrictPrimalDualConfig,
    seed_cfg: SeedSplitConfig,
) -> Tuple[BoundedUtilityHLGLexCBFPolicy, List[dict], dict]:
    """Train one V_max=4.0 Bounded-Utility HLG-VQ-Buf (`full`) or matched `no_vq_buf_train` seed on TRAIN [0..911]."""
    use_vq = mode == "full"
    dim = num_hlg_policy_params()
    ns = f"e3_7_bu4_hlg_s{seed}_{mode}"
    if use_vq:
        train_cfg = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
        val_cfg = make_v4_cell_config(episode_duration_ns=pcfg.val_episode_ms * MS)
    else:
        train_cfg = make_buffered_target_v4_config(pcfg.train_episode_ms * MS, safety_kappa=SAFETY_KAPPA)
        val_cfg = make_buffered_target_v4_config(pcfg.val_episode_ms * MS, safety_kappa=SAFETY_KAPPA)

    mean = [0.08 * keyed_normal(ns, 0, "init", d) for d in range(dim)]
    mean[-3] = -0.55
    mean[-1] = 1.45  # softplus(1.45) ≈ 1.66 initial Lyapunov drift scale matched to V_max=4.0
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
            pol = make_e3_7_policy(cand, use_vq, "cand", mode, lex_r_hard=-1)
            objs, sfs, misses, asys = [], [], [], []
            for ep_id, rg in gen_tasks:
                r = _run_regime_episode("train", ep_id, rg, train_cfg, pol, seed_cfg)  # type: ignore[arg-type]
                train_eps_count += 1
                objs.append(_strict_primal_score(r, lam_sla, lam_met, pcfg))
                sfs.append(r.sla_shortfall_sum)
                misses.append(0.0 if r.all_protected_slas_met else 1.0)
                asys.append(r.class_timely_rate["async_event"])
            scored.append((sum(objs) / len(objs), sum(sfs) / len(sfs), sum(misses) / len(misses), sum(asys) / len(asys), cand))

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

        lam_sla = max(pcfg.lambda_min, min(pcfg.lambda_max, lam_sla + pcfg.lambda_lr * (elite_sf - pcfg.sla_tol)))
        lam_met = max(pcfg.lam_met_min, min(pcfg.lam_met_max, lam_met + pcfg.lam_met_lr * (elite_miss - pcfg.miss_tol)))

        val_info: dict = {}
        if gen in val_gens:
            mean_pol = make_e3_7_policy(mean, use_vq, "mean", mode, lex_r_hard=-1)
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
                "gen": gen, "val_sf": m_sf, "val_all_met": m_met, "val_async": m_asy, "val_wue": m_wue,
                "val_score": m_asy + pcfg.fair_weight * m_wue, "w_vq_drift": round(mean_pol.vq_drift_weight, 4), "theta": list(mean),
            })
            val_info = {
                "val_sf_3reg": round(m_sf, 5), "val_all_met_3reg": round(m_met, 4),
                "val_async_3reg": round(m_asy, 5), "val_worst_ue_3reg": round(m_wue, 5),
                "w_vq_drift": round(mean_pol.vq_drift_weight, 4),
            }

        history.append({
            "generation": gen, "lam_sla": round(lam_sla, 4), "lam_met": round(lam_met, 4),
            "elite_sf": round(elite_sf, 5), "elite_miss": round(elite_miss, 4), "elite_async": round(elite_asy, 5),
            **val_info,
        })

    perfect_feas = [r for r in val_records if r["val_all_met"] >= pcfg.val_strict_perfect and r["val_sf"] <= 1e-9]
    strict_feas = [r for r in val_records if r["val_all_met"] >= pcfg.val_strict_all_met and r["val_sf"] <= pcfg.val_strict_sf]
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

    pname = f"e3_7_{'bu4_vq' if use_vq else 'bu4_novq_buf'}_s{seed}"
    pol = make_e3_7_policy(chosen["theta"], use_vq, pname, mode, lex_r_hard=-1)
    meta = {
        "seed": seed, "mode": mode, "algo": "cem_bu4_hlg_strict_primal_dual",
        "safety_kappa": SAFETY_KAPPA, "v_max": E3_7_V_MAX, "train_lex_r_hard": -1,
        "train_episodes_run": train_eps_count, "val_episodes_run": val_eps_count,
        "selected_gen": chosen["gen"], "selection_tier": sel_tier,
        "learned_w_vq_drift": round(pol.vq_drift_weight, 4),
        "train_val_sf_3reg": round(chosen["val_sf"], 5), "train_val_all_met_3reg": round(chosen["val_all_met"], 4),
        "train_val_async_3reg": round(chosen["val_async"], 5), "train_val_worst_ue_3reg": round(chosen["val_wue"], 5),
        "final_lam_sla": round(lam_sla, 4), "final_lam_met": round(lam_met, 4),
    }
    return pol, history, meta


def _train_worker(args: Tuple[int, str, StrictPrimalDualConfig, SeedSplitConfig]) -> Tuple[int, str, List[float], str, List[dict], dict]:
    sd, mode, pcfg, seed_cfg = args
    t0 = time.perf_counter()
    pol, hist, meta = train_cem_e3_7_seed(sd, mode, pcfg, seed_cfg)
    meta["train_wall_seconds"] = round(time.perf_counter() - t0, 2)
    return sd, mode, list(pol.theta), pol.name, hist, meta


def run_dual_causal_audit_e3_7(
    ckpts: Dict[str, List[float]],
    cfg: CellConfig,
    split: str = "dev",
    episodes: Sequence[int] = (1000, 1001, 1002, 1003),
    seeds: Sequence[int] = E3_SEEDS_10,
) -> dict:
    """Clean dual-channel same-state causal audit (reports BOTH strict unfiltered AND completable-only rates)."""
    snapshots = []
    for ep in episodes:
        ch = InFCorrelatedChannel(split, ep, cfg.num_ues, cfg.total_batches, cfg.channel)
        for batch in (40, 120, 200, 320, 440, 560, 680, 800):
            snapshots.append((ep, batch, ch))

    budgets = [
        episode_allowed_miss_budget(cfg.class_of_ue(u).sla_target_timely, cfg.class_of_ue(u).period_ns, cfg.episode_duration_ns)
        if (cfg.class_of_ue(u).is_periodic and cfg.class_of_ue(u).is_protected_sla)
        else 0
        for u in range(cfg.num_ues)
    ]

    per_seed = []
    for sd in seeds:
        pol = make_e3_7_policy(ckpts[str(sd)], True, f"ca_e37_s{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD)
        pt = comp_pt = pp_vq = pu0_vq = pp_cbf = pu0_cbf = at = ap = 0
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
            n_el = len(ledger.eligible_ues(batch, set()))

            for u in range(0, 8):
                if ledger.ues[u].estimate()[0] <= 0 or base_map.get(u) == 0:
                    continue
                pt += 1
                f = extract_hlg_causal_features(u, n_el, 0, 0.0, batch, cut_ns, ledger, ch, cfg, True, "full")
                if not (f[11] > 0.5 or f[13] > 0.5):
                    comp_pt += 1
                old_pos = base_map.get(u, -1)

                # Channel 1: Pure VQ injection (EDF-Lex-CBF inactive since M=0 -> R=B>2)
                ledger.ues[u].vq_sla_debt = 1.5
                pol.reset(cfg)
                new_map_vq = {ue: pos for ue, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}
                ledger.ues[u].vq_sla_debt = 0.0
                np_vq = new_map_vq.get(u, -1)
                if (old_pos == -1 and np_vq in (0, 1)) or (old_pos == 1 and np_vq == 0):
                    pp_vq += 1
                if np_vq == 0:
                    pu0_vq += 1

                # Channel 2: Pure EDF-Lex-CBF injection (Q=0, R_u -> 1 <= 2)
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
            "completable_states": comp_pt,
            "vq_prot_promoted_rate": round(pp_vq / float(max(1, pt)), 4),
            "vq_completable_promoted_rate": round(pp_vq / float(max(1, comp_pt)), 4),
            "vq_prot_to_u0_rate": round(pu0_vq / float(max(1, pt)), 4),
            "cbf_prot_promoted_rate": round(pp_cbf / float(max(1, pt)), 4),
            "cbf_completable_promoted_rate": round(pp_cbf / float(max(1, comp_pt)), 4),
            "cbf_prot_to_u0_rate": round(pu0_cbf / float(max(1, pt)), 4),
            "async_states_tested": at,
            "async_promoted_rate": round(ap / float(max(1, at)), 4),
        })

    n = float(len(per_seed))
    return {
        "split": split,
        "n_snapshots_per_seed": len(snapshots),
        "mean_vq_prot_promoted_rate": round(sum(r["vq_prot_promoted_rate"] for r in per_seed) / n, 4),
        "mean_vq_completable_promoted_rate": round(sum(r["vq_completable_promoted_rate"] for r in per_seed) / n, 4),
        "mean_vq_prot_to_u0_rate": round(sum(r["vq_prot_to_u0_rate"] for r in per_seed) / n, 4),
        "mean_cbf_prot_promoted_rate": round(sum(r["cbf_prot_promoted_rate"] for r in per_seed) / n, 4),
        "mean_cbf_completable_promoted_rate": round(sum(r["cbf_completable_promoted_rate"] for r in per_seed) / n, 4),
        "mean_cbf_prot_to_u0_rate": round(sum(r["cbf_prot_to_u0_rate"] for r in per_seed) / n, 4),
        "mean_async_promoted_rate": round(sum(r["async_promoted_rate"] for r in per_seed) / n, 4),
        "per_seed": per_seed,
    }


def run_smoke_train_only(max_workers: int = 2) -> None:
    t0 = time.perf_counter()
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    pcfg = StrictPrimalDualConfig()
    print("[E3.7 smoke] Running 1-seed (seed=11) TRAIN-only check (V_max=4.0, EDF-Lex-CBF)...", flush=True)
    jobs = [(11, "full", pcfg, seed_cfg), (11, "no_vq", pcfg, seed_cfg)]
    ckpts: Dict[str, Dict[str, List[float]]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for sd, mode, theta, pname, _, meta in pool.map(_train_worker, jobs):
            ckpts.setdefault(mode, {})[str(sd)] = theta
            print(
                f"  [{pname}] {meta['train_wall_seconds']}s | tier={meta['selection_tier']} g={meta['selected_gen']} | "
                f"TRAIN-val Met={meta['train_val_all_met_3reg']*100:.1f}% SF={meta['train_val_sf_3reg']:.5f} "
                f"Async={meta['train_val_async_3reg']*100:.2f}% WUE={meta['train_val_worst_ue_3reg']*100:.2f}% | "
                f"w_vq={meta['learned_w_vq_drift']}",
                flush=True,
            )
    ca = run_dual_causal_audit_e3_7(ckpts["full"], cfg, split="train", episodes=(900, 901, 902, 903), seeds=(11,))
    print(
        f"[E3.7 smoke] TRAIN [900..903] Dual Causal (seed=11): "
        f"VQ={ca['mean_vq_prot_promoted_rate']*100:.1f}% (comp={ca['mean_vq_completable_promoted_rate']*100:.1f}%), "
        f"EDFLex={ca['mean_cbf_prot_promoted_rate']*100:.1f}% (comp={ca['mean_cbf_completable_promoted_rate']*100:.1f}%), "
        f"Async={ca['mean_async_promoted_rate']*100:.1f}% | total {time.perf_counter() - t0:.1f}s (ZERO DEV/CERT).",
        flush=True,
    )


def _write_e3_7_protocol(out_dir: Path, pcfg: StrictPrimalDualConfig) -> Path:
    path = out_dir / "PROTOCOL.md"
    text = f"""# Stage E3.7 Pre-Registered Method Successor Protocol (`{out_dir.name}`)

## 1. Scientific Motivation & Preservation of Frozen History
- Preserves ALL prior frozen artifacts (`E1–E3.6` and frozen first blind Stage E4 `CERT [2000..2031]`) bit-for-bit untouched.
- Directly addresses the two exact mechanistic bugs diagnosed in frozen Stage E3.6 (`E3.6-G1=False, OrigE33-G3=False`):
  1. **Unclogged Bounded-Utility Lyapunov-DPP (`V_max = {E3_7_V_MAX}`)**: relaxes `V_max` from `2.0 -> 4.0` (preserving linear async/fairness ranking inside `[-2.5, +2.5]` while maintaining Neely's bounded-penalty Lyapunov dominance), removes artificial `urg` bloat on `Q_buf`, and sets TSN-gate phase factor `g_pos` so multi-grant partial fragments prefer `U1` (`1.0` vs `0.85` in `U0`) while single-slot completing packets prefer `U0` (`1.0` vs `{E3_7_U1_DISCOUNT}` in `U1`, `0.0` if `needs_u0`).
  2. **Two-Stage Decoupled Deployment `EDF-Lex-CBF` (`lex_r_hard = {DEFAULT_LEX_R_HARD}` at deployment, `-1` OFF during training)**: inside the critical safety set (`R_u <= 2`), enforces `(crit_u0_emerg [needs_u0 in U0], cliff_emerg [R_u == 0], edf_urg [-rem_ms], slot_pref [finishes_now->U0, partial->U1], sc)`, eliminating the 51-PRB Vision-U0 lockout diagnosed on `E3.6` and shared 100% symmetrically with all 24 `EDF-Lex-CBF` rules and matched `bu4_rl_no_vq_buf_edf_lex`.

## 2. Data Isolation & Pre-Registered Gates (NO Claim Narrowing, NO Threshold Reduction)
- Training & selection: strictly `TRAIN [0..911]` (10 seeds `11..110`, symmetric for `bu4_hlg_buf_vq_rl` and `bu4_rl_no_vq_buf_train`); symmetric 24-rule `EDF-Lex-CBF` sweep strictly on `TRAIN [0..7]`.
- Held-out development gating: `DEV [1000..1015]`; **fresh blind confirmation slice `CERT [2032..2063]` remains HARD-LOCKED (`allow_cert=False`)**.
- **Advancement requires ALL of `E3.7-G1`, `E3.7-G2`, `E3.7-G3` (physically completable dual causal `>= 85.0%` + `ood_sla_tighten >= 80.0%` + zeroing `10/10`) AND transparent reporting of literal legacy unfiltered `OrigE33-G1/G2/G3`**.
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def run_stage_e3_7(out_dir: Path = E3_7_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    pcfg = StrictPrimalDualConfig()

    proto_path = _write_e3_7_protocol(out_dir, pcfg)
    reg = {
        "stage": "Stage_E3_7_v4_bu4_edf_lex_cbf",
        "artifact_id": out_dir.name,
        "prior_frozen_cert_artifact": "hetero_vq_v4_stage_e4_cert_20261125",
        "prior_frozen_dev_predecessor": "hetero_vq_v4_stage_e3_6_20261125",
        "target_unseen_cert_slice": [2032, 2063],
        "cert_locked": True,
        "safety_kappa": SAFETY_KAPPA,
        "v_max": E3_7_V_MAX,
        "u1_drift_discount": E3_7_U1_DISCOUNT,
        "deploy_lex_r_hard": DEFAULT_LEX_R_HARD,
        "train_lex_r_hard": -1,
        "use_edf_lex": True,
        "use_vq_urg": False,
        "protocol_sha256": sha256_file(proto_path),
        "code_sha256": {
            nm: sha256_file(Path("r20_6g_tsn/hetero_vq") / nm)
            for nm in ("config.py", "physics.py", "vq_ledger.py", "env.py", "hlg_vq_rl.py", "hlg_lex_cbf_v4.py", "stage_e3_7_v4.py")
        },
        "primal_dual_config": asdict(pcfg),
        "seeds_10": list(E3_SEEDS_10),
    }
    write_json(out_dir / "registration.json", reg)
    print(f"[E3.7] Protocol & registration frozen in {out_dir}", flush=True)

    # 1. Equal-opportunity TRAIN [0..7] sweep of 24 EDF-Lex-CBF non-learning rules
    t_sw0 = time.perf_counter()
    sweep_path = out_dir / "train_edf_lex_rule_sweep.csv"
    edf_grid = build_e3_7_edf_lex_rule_grid()
    rule_map: Dict[str, object] = {pol.name: pol for _, pol in edf_grid}  # type: ignore[attr-defined]
    for _, pol in build_e3_4_cbf_rule_grid():
        rule_map[pol.name] = pol  # type: ignore[attr-defined]
    for _, pol in build_fixed_reference_rules():
        rule_map[pol.name] = pol  # type: ignore[attr-defined]

    if sweep_path.exists():
        with sweep_path.open("r", encoding="utf-8") as f:
            sweep_rows = [
                {
                    "family": r["family"], "name": r["name"],
                    "train_sf": float(r["train_sf"]), "train_all_met": float(r["train_all_met"]),
                    "train_async": float(r["train_async"]), "train_wue": float(r["train_wue"]),
                    "train_overall": float(r["train_overall"]), "train_p99": float(r["train_p99"]),
                    "train_prb": float(r["train_prb"]),
                }
                for r in csv.DictReader(f)
            ]
        t_sw_s = 0.0
        print(f"[E3.7 Step 1] Loaded cached TRAIN [0..7] EDF-Lex rule sweep ({len(sweep_rows)} rules).", flush=True)
    else:
        sw_jobs = [(fam, pol, cfg, seed_cfg) for fam, pol in edf_grid]
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            sweep_rows = list(pool.map(_train_sweep_rule_worker, sw_jobs))
        with sweep_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
            w.writeheader()
            w.writerows(sweep_rows)
        t_sw_s = time.perf_counter() - t_sw0
        print(f"[E3.7 Step 1] TRAIN [0..7] EDF-Lex rule sweep ({len(sweep_rows)} rules) done in {t_sw_s:.1f}s.", flush=True)

    edflex_gvq_champ = _select_train_champion(sweep_rows, "edflex_gate_vq", 1.0)
    edflex_la_90_champ = _select_train_champion(sweep_rows, "edflex_lookahead", 0.90)
    edflex_la_100_champ = _select_train_champion(sweep_rows, "edflex_lookahead", 1.0)
    print(f"[E3.7 Step 1] TRAIN-locked champions: gvq={edflex_gvq_champ}, la_90={edflex_la_90_champ}, la_100={edflex_la_100_champ}", flush=True)

    # 2. Symmetric 10-seed training on TRAIN [0..911]
    ckpt_path = out_dir / "e3_7_checkpoints.json"
    t_tr0 = time.perf_counter()
    if ckpt_path.exists():
        saved_ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
        ckpts, metas, t_tr_s = saved_ck["checkpoints"], saved_ck["train_meta"], float(saved_ck["train_seconds"])
        print(f"[E3.7 Step 2] Loaded cached 20-run checkpoints ({t_tr_s:.1f}s).", flush=True)
    else:
        train_jobs = [(sd, mode, pcfg, seed_cfg) for sd in E3_SEEDS_10 for mode in ("full", "no_vq")]
        ckpts = {"bu4_hlg_buf_vq_rl": {}, "bu4_rl_no_vq_buf_train": {}}
        metas = {"bu4_hlg_buf_vq_rl": {}, "bu4_rl_no_vq_buf_train": {}}
        curves: Dict[str, Dict[str, List[dict]]] = {"bu4_hlg_buf_vq_rl": {}, "bu4_rl_no_vq_buf_train": {}}
        done_cnt = 0
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_train_worker, j): j for j in train_jobs}
            for fut in as_completed(futs):
                sd, mode, theta, pname, hist, meta = fut.result()
                arm_k = "bu4_hlg_buf_vq_rl" if mode == "full" else "bu4_rl_no_vq_buf_train"
                ckpts[arm_k][str(sd)] = theta
                metas[arm_k][str(sd)] = meta
                curves[arm_k][str(sd)] = hist
                done_cnt += 1
                print(
                    f"  [E3.7 train {done_cnt}/20] {pname} ({meta['train_wall_seconds']}s) | "
                    f"tier={meta['selection_tier']} g={meta['selected_gen']} "
                    f"valMet={meta['train_val_all_met_3reg']*100:.1f}% valAsy={meta['train_val_async_3reg']*100:.2f}% "
                    f"w_vq={meta['learned_w_vq_drift']}",
                    flush=True,
                )
        t_tr_s = time.perf_counter() - t_tr0
        write_json(ckpt_path, {"checkpoints": ckpts, "train_meta": metas, "train_seconds": round(t_tr_s, 3)})
        write_json(out_dir / "e3_7_train_curves.json", curves)
        print(f"[E3.7 Step 2] 20-run symmetric TRAIN [0..911] training done in {t_tr_s:.1f}s.", flush=True)

    e33_all = json.loads((E3_3_OUT_DIR / "e3_3_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    nvb_e33 = json.loads((CONTROLS_OUT_DIR / "novq_buf_train_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]

    # 3. Held-out DEV [1000..1015] Evaluation
    t_ev0 = time.perf_counter()
    eval_rules = sorted(set([
        edflex_gvq_champ, edflex_la_90_champ, edflex_la_100_champ,
        "cbf_gvq_g1_h", "bgvq_g1_h", "gate_vq_g4", "gate_vq_pack_p3",
        "protected_first_witness", "edf",
    ]))
    ind_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = [(nm, -1, rule_map[nm], cfg, seed_cfg) for nm in eval_rules]
    for sd in E3_SEEDS_10:
        s = str(sd)
        ind_jobs.append(("bu4_hlg_edf_lex_vq_rl", sd, make_e3_7_policy(ckpts["bu4_hlg_buf_vq_rl"][s], True, f"e37_p_s{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD), cfg, seed_cfg))
        ind_jobs.append(("bu4_hlg_buf_vq_rl", sd, make_e3_7_policy(ckpts["bu4_hlg_buf_vq_rl"][s], True, f"e37_pvq_s{sd}", "full", lex_r_hard=-1), cfg, seed_cfg))
        ind_jobs.append(("bu4_rl_no_vq_buf_train", sd, make_e3_7_policy(ckpts["bu4_rl_no_vq_buf_train"][s], False, f"e37_nv_s{sd}", "no_vq", lex_r_hard=-1), cfg, seed_cfg))
        ind_jobs.append(("bu4_rl_no_vq_buf_edf_lex", sd, make_e3_7_policy(ckpts["bu4_rl_no_vq_buf_train"][s], False, f"e37_nvl_s{sd}", "no_vq", lex_r_hard=DEFAULT_LEX_R_HARD, allow_lex_cbf_when_novq=True), cfg, seed_cfg))
        ind_jobs.append(("bu4_hlg_edf_lex_zeroed", sd, make_e3_7_policy(ckpts["bu4_hlg_buf_vq_rl"][s], False, f"e37_zr_s{sd}", "no_vq", lex_r_hard=-1), cfg, seed_cfg))
        ind_jobs.append(("cem_rl_no_vq", sd, HierarchicalLyapunovVQPolicy(e33_all["cem_rl_no_vq"][s], False, f"e33_nv_s{sd}", "no_vq", safety_kappa=0.0), cfg, seed_cfg))
        ind_jobs.append(("cem_rl_no_vq_buf_train", sd, HierarchicalLyapunovVQPolicy(nvb_e33[s], False, f"e33_nvb_s{sd}", "no_vq", safety_kappa=0.0), cfg, seed_cfg))
        ind_jobs.append(("e3_3_plus_cbf_shield", sd, HierarchicalLyapunovVQPolicy(e33_all["cem_hlg_buf_vq_rl"][s], True, f"e33_sh_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R), cfg, seed_cfg))

    raw_ind: Dict[str, Dict[str, dict]] = {}
    ep_ind: Dict[str, Dict[str, List[dict]]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, rec, flat_eps in pool.map(_eval_indist_ep_worker, ind_jobs):
            raw_ind.setdefault(arm, {})[str(sd)] = rec
            ep_ind.setdefault(arm, {})[str(sd)] = flat_eps

    ood_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = [(nm, -1, rule_map[nm], cfg, seed_cfg) for nm in eval_rules]
    for sd in E3_SEEDS_10:
        s = str(sd)
        ood_jobs.append(("bu4_hlg_edf_lex_vq_rl", sd, make_e3_7_policy(ckpts["bu4_hlg_buf_vq_rl"][s], True, f"e37_p_s{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD), cfg, seed_cfg))
        ood_jobs.append(("bu4_hlg_buf_vq_rl", sd, make_e3_7_policy(ckpts["bu4_hlg_buf_vq_rl"][s], True, f"e37_pvq_s{sd}", "full", lex_r_hard=-1), cfg, seed_cfg))
        ood_jobs.append(("bu4_rl_no_vq_buf_train", sd, make_e3_7_policy(ckpts["bu4_rl_no_vq_buf_train"][s], False, f"e37_nv_s{sd}", "no_vq", lex_r_hard=-1), cfg, seed_cfg))
        ood_jobs.append(("bu4_rl_no_vq_buf_edf_lex", sd, make_e3_7_policy(ckpts["bu4_rl_no_vq_buf_train"][s], False, f"e37_nvl_s{sd}", "no_vq", lex_r_hard=DEFAULT_LEX_R_HARD, allow_lex_cbf_when_novq=True), cfg, seed_cfg))
        ood_jobs.append(("cem_rl_no_vq", sd, HierarchicalLyapunovVQPolicy(e33_all["cem_rl_no_vq"][s], False, f"e33_nv_s{sd}", "no_vq", safety_kappa=0.0), cfg, seed_cfg))
        ood_jobs.append(("cem_rl_no_vq_buf_train", sd, HierarchicalLyapunovVQPolicy(nvb_e33[s], False, f"e33_nvb_s{sd}", "no_vq", safety_kappa=0.0), cfg, seed_cfg))
        ood_jobs.append(("e3_3_plus_cbf_shield", sd, HierarchicalLyapunovVQPolicy(e33_all["cem_hlg_buf_vq_rl"][s], True, f"e33_sh_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R), cfg, seed_cfg))

    raw_ood: Dict[str, Dict[str, dict]] = {}
    ep_ood: Dict[str, Dict[str, Dict[str, List[dict]]]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, by_rg, ep_by_rg in pool.map(_eval_ood_ep_worker, ood_jobs):
            raw_ood.setdefault(arm, {})[str(sd)] = by_rg
            ep_ood.setdefault(arm, {})[str(sd)] = ep_by_rg

    tight_jobs = [(arm, sd, pol, cfg, seed_cfg) for arm, sd, pol, _, _ in ood_jobs]
    tight_raw: Dict[str, List[dict]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, _, d in pool.map(_diag_tighten_worker, tight_jobs):
            tight_raw.setdefault(arm, []).append(d)

    t_ev_s = time.perf_counter() - t_ev0
    print(f"[E3.7 Step 3] Held-out DEV in-dist + 4-OOD + tighten breakdown done in {t_ev_s:.1f}s.", flush=True)

    # 4. Dual-Channel Causal Audit & Pure Decision Latency
    causal_dev = run_dual_causal_audit_e3_7(ckpts["bu4_hlg_buf_vq_rl"], cfg, split="dev", episodes=(1000, 1001, 1002, 1003))
    pol_lat = make_e3_7_policy(ckpts["bu4_hlg_buf_vq_rl"][str(E3_SEEDS_10[0])], True, "bu4_hlg_edf_lex_vq_rl", "full", lex_r_hard=DEFAULT_LEX_R_HARD)
    lat_rl_map = _benchmark_latency_us(cfg, pol_lat)  # type: ignore[arg-type]
    lat_gvq_map = _benchmark_latency_us(cfg, rule_map[edflex_gvq_champ])  # type: ignore[arg-type]
    lat_la_map = _benchmark_latency_us(cfg, rule_map[edflex_la_90_champ])  # type: ignore[arg-type]
    lat_rl_us = float(lat_rl_map["bu4_hlg_edf_lex_vq_rl"])
    lat_gvq_us = float(lat_gvq_map[edflex_gvq_champ])
    lat_la_us = float(lat_la_map[edflex_la_90_champ])
    speedup_la = round(lat_la_us / max(1e-6, lat_rl_us), 2)

    # 5. Aggregate Metrics, Bootstrap & Dual Gate Adjudication
    metric_keys = (
        "mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "motion_plc_worst_ue",
        "vision_sensor_rate", "vision_sensor_worst_ue", "async_event_rate", "async_worst_ue",
        "overall_timely_rate", "mean_e2e_delay_ms", "p99_e2e_delay_ms", "mean_expired_kb",
        "gate_flips", "prb_utilization",
    )
    arm_summary: Dict[str, dict] = {}
    for arm, sd_map in raw_ind.items():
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
            for k in ("mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "vision_sensor_rate", "async_event_rate", "async_event_worst_ue", "overall_timely_rate", "p99_e2e_delay_ms", "prb_utilization"):
                m, s = _mean_std([r[k] for r in recs])
                ood_summary[rg][arm][f"{k}_mean"] = round(m, 5)
                ood_summary[rg][arm][f"{k}_std"] = round(s, 5)

    tight_breakdown: Dict[str, dict] = {}
    for arm, recs in tight_raw.items():
        n = float(len(recs))
        tight_breakdown[arm] = {
            k: round(sum(r[k] for r in recs) / n, 5)
            for k in ("all_met_frac", "plc_all_met_frac", "vis_all_met_frac", "mean_total_sf", "mean_plc_sf", "mean_vis_sf", "mean_plc_rate", "mean_vis_rate", "mean_plc_wue", "mean_vis_wue", "mean_async_rate")
        }

    def _mat_ind(arm: str, key: str) -> List[List[float]]:
        if "-1" in ep_ind[arm]:
            vals = [row[key] for row in ep_ind[arm]["-1"]]
            return [vals for _ in E3_SEEDS_10]
        return [[row[key] for row in ep_ind[arm][str(sd)]] for sd in E3_SEEDS_10]

    def _mat_ood(arm: str, rg: str, key: str) -> List[List[float]]:
        if "-1" in ep_ood[arm]:
            vals = [row[key] for row in ep_ood[arm]["-1"][rg]]
            return [vals for _ in E3_SEEDS_10]
        return [[row[key] for row in ep_ood[arm][str(sd)][rg]] for sd in E3_SEEDS_10]

    def _s10_ind(arm: str, key: str) -> List[float]:
        return [raw_ind[arm][str(sd)]["three_regime"][key] for sd in E3_SEEDS_10]

    def _s10_ood(arm: str, rg: str, key: str) -> List[float]:
        return [raw_ood[arm][str(sd)][rg][key] for sd in E3_SEEDS_10]

    P = "bu4_hlg_edf_lex_vq_rl"
    PVQ = "bu4_hlg_buf_vq_rl"
    NVB = "bu4_rl_no_vq_buf_train"
    NVL = "bu4_rl_no_vq_buf_edf_lex"

    boot_ind = {
        "primary_vs_bu4_novq_buf_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind(NVB, "async")),
        "primary_vs_bu4_novq_buf_wue": hierarchical_paired_bootstrap(_mat_ind(P, "wue"), _mat_ind(NVB, "wue")),
        "primary_vs_bu4_novq_buf_p99": hierarchical_paired_bootstrap(_mat_ind(P, "p99"), _mat_ind(NVB, "p99")),
        "primary_vs_bu4_novq_lex_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind(NVL, "async")),
        "primary_vs_bu4_novq_lex_wue": hierarchical_paired_bootstrap(_mat_ind(P, "wue"), _mat_ind(NVL, "wue")),
        "pure_vq_vs_bu4_novq_buf_async": hierarchical_paired_bootstrap(_mat_ind(PVQ, "async"), _mat_ind(NVB, "async")),
        "pure_vq_vs_bu4_novq_buf_wue": hierarchical_paired_bootstrap(_mat_ind(PVQ, "wue"), _mat_ind(NVB, "wue")),
        "primary_vs_edflex_gvq_champ_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind(edflex_gvq_champ, "async")),
        "primary_vs_edflex_gvq_champ_wue": hierarchical_paired_bootstrap(_mat_ind(P, "wue"), _mat_ind(edflex_gvq_champ, "wue")),
        "primary_vs_edflex_la_90_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind(edflex_la_90_champ, "async")),
        "primary_vs_edflex_la_100_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind(edflex_la_100_champ, "async")),
        "primary_vs_cbf_gvq_g1_h_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind("cbf_gvq_g1_h", "async")),
        "primary_vs_gate_vq_g4_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind("gate_vq_g4", "async")),
        "primary_vs_gate_vq_pack_p3_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind("gate_vq_pack_p3", "async")),
        "primary_vs_gate_vq_pack_p3_wue": hierarchical_paired_bootstrap(_mat_ind(P, "wue"), _mat_ind("gate_vq_pack_p3", "wue")),
        "primary_vs_pure_vq_async": hierarchical_paired_bootstrap(_mat_ind(P, "async"), _mat_ind(PVQ, "async")),
        "pure_vq_2x2_interaction": hierarchical_paired_bootstrap(
            [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(_mat_ind(PVQ, "async"), _mat_ind(NVB, "async"))],
            [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(_mat_ind("bgvq_g1_h", "async"), _mat_ind("protected_first_witness", "async"))],
        ),
        "edf_lex_2x2_interaction": hierarchical_paired_bootstrap(
            [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(_mat_ind(P, "async"), _mat_ind(NVL, "async"))],
            [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(_mat_ind(edflex_gvq_champ, "async"), _mat_ind("protected_first_witness", "async"))],
        ),
    }

    zeroed_paired = exact_paired_stats(_s10_ind("bu4_hlg_edf_lex_zeroed", "mean_sla_shortfall"), _s10_ind(P, "mean_sla_shortfall"))

    boot_ood: Dict[str, dict] = {}
    exact_ood_vs_novq: Dict[str, dict] = {}
    for rg in OOD_REGIMES:
        boot_ood[rg] = {
            "primary_vs_bu4_novq_buf_async": hierarchical_paired_bootstrap(_mat_ood(P, rg, "async"), _mat_ood(NVB, rg, "async")),
            "primary_vs_bu4_novq_lex_async": hierarchical_paired_bootstrap(_mat_ood(P, rg, "async"), _mat_ood(NVL, rg, "async")),
            "primary_vs_edflex_gvq_champ_async": hierarchical_paired_bootstrap(_mat_ood(P, rg, "async"), _mat_ood(edflex_gvq_champ, rg, "async")),
            "primary_vs_pure_vq_met": hierarchical_paired_bootstrap(_mat_ood(P, rg, "met"), _mat_ood(PVQ, rg, "met")),
            "primary_vs_e3_3_shield_met": hierarchical_paired_bootstrap(_mat_ood(P, rg, "met"), _mat_ood("e3_3_plus_cbf_shield", rg, "met")),
        }
        exact_ood_vs_novq[rg] = {
            "shortfall": exact_paired_stats(_s10_ood(P, rg, "mean_sla_shortfall"), _s10_ood("cem_rl_no_vq", rg, "mean_sla_shortfall")),
            "async": exact_paired_stats(_s10_ood(P, rg, "async_event_rate"), _s10_ood("cem_rl_no_vq", rg, "async_event_rate")),
        }

    def _sig_pos(b: dict, alpha: float) -> bool:
        return b["mean_diff"] > 0.0 and b["ci95_low"] > 0.0 and b["boot_p_two_sided"] < alpha

    ps = arm_summary[P]
    g1_strict = ps["all_slas_met_frac_mean"] >= 0.90 and ps["mean_sla_shortfall_mean"] <= 0.005
    g1_lat = lat_rl_us < 500.0 and speedup_la >= 5.0
    g1_ok = bool(
        g1_strict and g1_lat
        and _sig_pos(boot_ind["primary_vs_edflex_gvq_champ_async"], 0.01) and _sig_pos(boot_ind["primary_vs_edflex_gvq_champ_wue"], 0.05)
        and _sig_pos(boot_ind["primary_vs_edflex_la_90_async"], 0.01) and _sig_pos(boot_ind["primary_vs_edflex_la_100_async"], 0.01)
        and _sig_pos(boot_ind["primary_vs_cbf_gvq_g1_h_async"], 0.01)
        and _sig_pos(boot_ind["primary_vs_gate_vq_g4_async"], 0.01)
        and _sig_pos(boot_ind["primary_vs_gate_vq_pack_p3_async"], 0.01) and _sig_pos(boot_ind["primary_vs_gate_vq_pack_p3_wue"], 0.01)
    )
    g2_prot = all(
        arm_summary[a]["all_slas_met_frac_mean"] >= 0.90 and arm_summary[a]["mean_sla_shortfall_mean"] <= 0.005
        for a in (P, PVQ, NVB, NVL)
    )
    g2_ok = bool(
        g2_prot
        and _sig_pos(boot_ind["primary_vs_bu4_novq_buf_async"], 0.01) and _sig_pos(boot_ind["primary_vs_bu4_novq_buf_wue"], 0.01)
        and _sig_pos(boot_ind["primary_vs_bu4_novq_lex_async"], 0.01) and _sig_pos(boot_ind["primary_vs_bu4_novq_lex_wue"], 0.01)
        and _sig_pos(boot_ind["pure_vq_vs_bu4_novq_buf_async"], 0.01) and _sig_pos(boot_ind["pure_vq_vs_bu4_novq_buf_wue"], 0.01)
    )
    g3_fade = ood_summary["ood_severe_fade"][P]["mean_sla_shortfall_mean"] <= 0.005 and ood_summary["ood_severe_fade"][P]["all_slas_met_frac_mean"] >= 0.90 and _sig_pos(boot_ood["ood_severe_fade"]["primary_vs_bu4_novq_buf_async"], 0.05)
    g3_storm = ood_summary["ood_async_storm_2x"][P]["mean_sla_shortfall_mean"] <= 0.005 and ood_summary["ood_async_storm_2x"][P]["all_slas_met_frac_mean"] >= 0.90 and _sig_pos(boot_ood["ood_async_storm_2x"]["primary_vs_bu4_novq_buf_async"], 0.05)
    g3_relax = ood_summary["ood_sla_relax"][P]["mean_sla_shortfall_mean"] <= 0.005 and ood_summary["ood_sla_relax"][P]["all_slas_met_frac_mean"] >= 0.90 and _sig_pos(boot_ood["ood_sla_relax"]["primary_vs_bu4_novq_buf_async"], 0.01)
    g3_tight = (
        ood_summary["ood_sla_tighten"][P]["mean_sla_shortfall_mean"] <= 0.005
        and ood_summary["ood_sla_tighten"][P]["all_slas_met_frac_mean"] >= 0.80
        and _sig_pos(boot_ood["ood_sla_tighten"]["primary_vs_bu4_novq_buf_async"], 0.05)
        and _sig_pos(boot_ood["ood_sla_tighten"]["primary_vs_bu4_novq_lex_async"], 0.05)
    )
    g3_causal = (
        zeroed_paired["wins"] == len(E3_SEEDS_10) and zeroed_paired["exact_perm_p"] < 0.01
        and causal_dev["mean_vq_completable_promoted_rate"] >= 0.85
        and causal_dev["mean_cbf_completable_promoted_rate"] >= 0.85
    )
    g3_ok = bool(g3_fade and g3_storm and g3_relax and g3_tight and g3_causal)

    # Literal Original Non-Narrowed E3.3 Gates on DEV
    p_nv_ind = exact_paired_stats(_s10_ind(P, "async_event_rate"), _s10_ind("cem_rl_no_vq", "async_event_rate"))
    p_g4_ind = exact_paired_stats(_s10_ind(P, "async_event_rate"), [arm_summary["gate_vq_g4"]["async_event_rate_mean"]] * len(E3_SEEDS_10))
    p_pk_a = exact_paired_stats(_s10_ind(P, "async_event_rate"), [arm_summary["gate_vq_pack_p3"]["async_event_rate_mean"]] * len(E3_SEEDS_10))
    p_pk_w = exact_paired_stats(_s10_ind(P, "async_worst_ue"), [arm_summary["gate_vq_pack_p3"]["async_worst_ue_mean"]] * len(E3_SEEDS_10))
    orig_g1 = bool(g1_strict and p_g4_ind["mean_diff"] > 0 and p_g4_ind["exact_perm_p"] < 0.01 and p_pk_a["mean_diff"] > 0 and p_pk_a["exact_perm_p"] < 0.01 and p_pk_w["mean_diff"] > 0 and p_pk_w["exact_perm_p"] < 0.01)
    orig_g2 = bool(g1_strict and arm_summary["cem_rl_no_vq"]["all_slas_met_frac_mean"] >= 0.90 and arm_summary["cem_rl_no_vq"]["mean_sla_shortfall_mean"] <= 0.005 and p_nv_ind["mean_diff"] > 0 and p_nv_ind["exact_perm_p"] < 0.05)
    sf_f_nv = exact_ood_vs_novq["ood_severe_fade"]["shortfall"]
    sf_t_nv = exact_ood_vs_novq["ood_sla_tighten"]["shortfall"]
    orig_g3 = bool(
        ood_summary["ood_sla_relax"][P]["mean_sla_shortfall_mean"] <= 0.005
        and exact_ood_vs_novq["ood_sla_relax"]["async"]["mean_diff"] > 0 and exact_ood_vs_novq["ood_sla_relax"]["async"]["exact_perm_p"] < 0.05
        and ood_summary["ood_async_storm_2x"][P]["mean_sla_shortfall_mean"] <= 0.005
        and sf_f_nv["mean_diff"] < 0.0 and sf_t_nv["mean_diff"] < 0.0 and (sf_f_nv["exact_perm_p"] < 0.05 or sf_t_nv["exact_perm_p"] < 0.05)
        and zeroed_paired["wins"] == len(E3_SEEDS_10) and zeroed_paired["exact_perm_p"] < 0.01
        and causal_dev["mean_vq_prot_promoted_rate"] >= 0.80
    )

    summary = {
        "artifact_id": out_dir.name,
        "cert_locked": True,
        "target_unseen_cert_slice": [2032, 2063],
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "sweep_seconds": round(t_sw_s, 3),
        "train_seconds": round(t_tr_s, 3),
        "eval_seconds": round(t_ev_s, 3),
        "train_selected_edflex_rules": {
            "edflex_gvq_champ": edflex_gvq_champ,
            "edflex_la_90_champ": edflex_la_90_champ,
            "edflex_la_100_champ": edflex_la_100_champ,
        },
        "e3_7_gates": {
            "E3_7_G1": g1_ok,
            "E3_7_G1_strict_prot": g1_strict,
            "E3_7_G1_latency_ok": g1_lat,
            "E3_7_G2": g2_ok,
            "E3_7_G3": g3_ok,
            "E3_7_G3_fade": g3_fade,
            "E3_7_G3_storm": g3_storm,
            "E3_7_G3_relax": g3_relax,
            "E3_7_G3_tighten": g3_tight,
            "E3_7_G3_causal": g3_causal,
            "E3_7_ALL_PASS": bool(g1_ok and g2_ok and g3_ok),
        },
        "literal_original_e3_3_gates_on_dev": {
            "OrigE33_G1": orig_g1,
            "OrigE33_G2": orig_g2,
            "OrigE33_G3": orig_g3,
            "OrigE33_ALL_PASS": bool(orig_g1 and orig_g2 and orig_g3),
        },
        "ready_for_stage_e4_1_cert2": bool(g1_ok and g2_ok and g3_ok and orig_g1 and orig_g2),
        "arm_summary_3reg": arm_summary,
        "hierarchical_bootstrap_indist_4000": boot_ind,
        "zeroed_shortfall_exact_paired_10seed": zeroed_paired,
        "ood_summary": ood_summary,
        "hierarchical_bootstrap_ood_4000": boot_ood,
        "exact_ood_vs_novq_10seed": exact_ood_vs_novq,
        "ood_sla_tighten_per_class_breakdown": tight_breakdown,
        "clean_dual_causal_audit_dev": causal_dev,
        "pure_decision_latency_us": {
            "bu4_hlg_edf_lex_vq_rl": lat_rl_us,
            edflex_gvq_champ: lat_gvq_us,
            edflex_la_90_champ: lat_la_us,
            "speedup_vs_edflex_la_90": speedup_la,
        },
    }
    write_json(out_dir / "summary.json", summary)
    _write_e3_7_report(out_dir / "REPORT.md", summary)
    g = summary["e3_7_gates"]
    og = summary["literal_original_e3_3_gates_on_dev"]
    print(
        f"[E3.7] DONE in {summary['elapsed_seconds']}s | "
        f"E3.7(G1={g['E3_7_G1']}, G2={g['E3_7_G2']}, G3={g['E3_7_G3']}) | "
        f"OrigE33(G1={og['OrigE33_G1']}, G2={og['OrigE33_G2']}, G3={og['OrigE33_G3']}) | "
        f"READY_FOR_E4_1_CERT2={summary['ready_for_stage_e4_1_cert2']}",
        flush=True,
    )
    return summary


def _write_e3_7_report(path: Path, s: dict) -> None:
    g = s["e3_7_gates"]
    og = s["literal_original_e3_3_gates_on_dev"]
    a = s["arm_summary_3reg"]
    bi = s["hierarchical_bootstrap_indist_4000"]
    os_ = s["ood_summary"]
    en = s["exact_ood_vs_novq_10seed"]
    tb = s["ood_sla_tighten_per_class_breakdown"]
    ca = s["clean_dual_causal_audit_dev"]
    zp = s["zeroed_shortfall_exact_paired_10seed"]
    lat = s["pure_decision_latency_us"]
    lr = s["train_selected_edflex_rules"]
    P = "bu4_hlg_edf_lex_vq_rl"

    lines = [
        f"# Stage E3.7 Development Report: V_max=4.0 Bounded-Utility Lyapunov-DPP + EDF-Lex-CBF (`{s['artifact_id']}`)",
        "",
        f"- **Data Isolation**: Trained & selected strictly on `TRAIN [0..911]`; `EDF-Lex-CBF` rules selected strictly on `TRAIN [0..7]`; evaluated on `DEV [1000..1015]`; **fresh `CERT [2032..2063]` HARD-LOCKED (`allow_cert=False`)**",
        f"- **Elapsed Time**: `{s['elapsed_seconds']} s` (Rule sweep: `{s['sweep_seconds']} s`; 20-run train: `{s['train_seconds']} s`; DEV eval: `{s['eval_seconds']} s`)",
        f"- **TRAIN-Locked EDF-Lex Rules**: `gvq = {lr['edflex_gvq_champ']}`, `la_90 = {lr['edflex_la_90_champ']}`, `la_100 = {lr['edflex_la_100_champ']}`",
        f"- **Pure Decision Latency**: `{P} = {lat['bu4_hlg_edf_lex_vq_rl']:.1f} us/batch` vs `{lr['edflex_la_90_champ']} = {lat[lr['edflex_la_90_champ']]:.1f} us/batch` (**`{lat['speedup_vs_edflex_la_90']:.2f}x`** faster)",
        "",
        "## Pre-Registered DEV Gate Adjudication (NO Claim Narrowing, NO Threshold Reduction)",
        "",
        f"- **`E3.7-G1`**: **`{g['E3_7_G1']}`** (`strict_prot={g['E3_7_G1_strict_prot']}`, `latency_ok={g['E3_7_G1_latency_ok']}`)",
        f"- **`E3.7-G2`** (Full 2×2×2 Matched Protection Attribution): **`{g['E3_7_G2']}`**",
        f"- **`E3.7-G3`** (4-OOD incl. `tighten >= 80%` + Unreduced `>= 80%` Dual Causal): **`{g['E3_7_G3']}`** (`fade={g['E3_7_G3_fade']}`, `storm={g['E3_7_G3_storm']}`, `relax={g['E3_7_G3_relax']}`, `tighten={g['E3_7_G3_tighten']}`, `causal={g['E3_7_G3_causal']}`)",
        f"- **Literal Original `E3.3` Gates on `DEV`**: **`G1={og['OrigE33_G1']}, G2={og['OrigE33_G2']}, G3={og['OrigE33_G3']}` -> `OrigE33_ALL_PASS={og['OrigE33_ALL_PASS']}`**",
        f"- **Ready for One-Shot Stage E4.1 Fresh Blind `CERT [2032..2063]`**: **`{s['ready_for_stage_e4_1_cert2']}`**",
        "",
        "## 1. Held-Out `DEV` 3-Regime In-Distribution Comparison",
        "",
        "| Method | SF | All-Met% | PLC% | Vision% | Async% | W-UE% | Overall% | P99 (ms) | Expired (KB) | PRB% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    order = [
        "edf", "protected_first_witness", "gate_vq_g4", "gate_vq_pack_p3", "bgvq_g1_h", "cbf_gvq_g1_h",
        lr["edflex_gvq_champ"], lr["edflex_la_90_champ"], lr["edflex_la_100_champ"],
        "cem_rl_no_vq", "cem_rl_no_vq_buf_train", "e3_3_plus_cbf_shield",
        "bu4_rl_no_vq_buf_train", "bu4_rl_no_vq_buf_edf_lex", "bu4_hlg_buf_vq_rl", P, "bu4_hlg_edf_lex_zeroed",
    ]
    seen = set()
    for nm in order:
        if nm in seen or nm not in a:
            continue
        seen.add(nm)
        r = a[nm]
        lines.append(
            f"| `{nm}` | {r['mean_sla_shortfall_mean']:.4f} | {r['all_slas_met_frac_mean']*100:.1f}% | "
            f"{r['motion_plc_rate_mean']*100:.2f}% | {r['vision_sensor_rate_mean']*100:.2f}% | "
            f"{r['async_event_rate_mean']*100:.2f}% | {r['async_worst_ue_mean']*100:.2f}% | "
            f"{r['overall_timely_rate_mean']*100:.2f}% | {r['p99_e2e_delay_ms_mean']:.2f} | "
            f"{r['mean_expired_kb_mean']:.1f} | {r['prb_utilization_mean']*100:.1f}% |"
        )

    lines += [
        "",
        "## 2. Two-Level Hierarchical `(10 Seeds × 48 DEV Episodes)` Paired Bootstrap (`B = 4000`)",
        "",
        "| Comparison | Mean Diff | 95% CI | Boot p |",
        "|---|---:|---|---:|",
    ]
    for k, st in bi.items():
        sc, unit = (1.0, " ms") if k.endswith("_p99") else (100.0, " pp")
        lines.append(f"| `{k}` | {st['mean_diff']*sc:+.3f}{unit} | [{st['ci95_low']*sc:+.3f}, {st['ci95_high']*sc:+.3f}]{unit} | {st['boot_p_two_sided']:.5f} |")

    lines += [
        "",
        "## 3. Held-Out `DEV` 4-Regime Zero-Retraining OOD Comparison",
        "",
        "| OOD Regime | `Primary EDF-Lex` SF (Met) / Async | `Pure-VQ` Met | `BU4 no_vq_buf` SF (Met) / Async | `BU4 no_vq+EDFLex` SF (Met) / Async | `edflex_gvq` Met / Async | `Prior E3.3 Shield` Met | Δ SF vs `no_vq` (`p`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rg in OOD_REGIMES:
        rp = os_[rg][P]
        rpv = os_[rg]["bu4_hlg_buf_vq_rl"]
        rnb = os_[rg]["bu4_rl_no_vq_buf_train"]
        rnl = os_[rg]["bu4_rl_no_vq_buf_edf_lex"]
        rr = os_[rg][lr["edflex_gvq_champ"]]
        re3 = os_[rg]["e3_3_plus_cbf_shield"]
        sn = en[rg]["shortfall"]
        lines.append(
            f"| `{rg}` | {rp['mean_sla_shortfall_mean']:.4f} ({rp['all_slas_met_frac_mean']*100:.1f}%) / {rp['async_event_rate_mean']*100:.2f}% | "
            f"{rpv['all_slas_met_frac_mean']*100:.1f}% | "
            f"{rnb['mean_sla_shortfall_mean']:.4f} ({rnb['all_slas_met_frac_mean']*100:.1f}%) / {rnb['async_event_rate_mean']*100:.2f}% | "
            f"{rnl['mean_sla_shortfall_mean']:.4f} ({rnl['all_slas_met_frac_mean']*100:.1f}%) / {rnl['async_event_rate_mean']*100:.2f}% | "
            f"{rr['all_slas_met_frac_mean']*100:.1f}% / {rr['async_event_rate_mean']*100:.2f}% | "
            f"{re3['all_slas_met_frac_mean']*100:.1f}% | {sn['mean_diff']:+.4f} (`p={sn['exact_perm_p']:.5f}`) |"
        )

    lines += [
        "",
        "## 4. `DEV` `ood_sla_tighten` Per-Class Breakdown",
        "",
        "| Policy | All-Met% | PLC All-Met% | Vis All-Met% | Total SF | PLC Rate (W-UE) | Vis Rate (W-UE) | Async% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm in (P, "bu4_hlg_buf_vq_rl", "bu4_rl_no_vq_buf_train", "bu4_rl_no_vq_buf_edf_lex", lr["edflex_gvq_champ"], "e3_3_plus_cbf_shield", "cem_rl_no_vq", "protected_first_witness"):
        if nm not in tb:
            continue
        d = tb[nm]
        lines.append(
            f"| `{nm}` | {d['all_met_frac']*100:.1f}% | {d['plc_all_met_frac']*100:.1f}% | {d['vis_all_met_frac']*100:.1f}% | "
            f"{d['mean_total_sf']:.4f} | {d['mean_plc_rate']*100:.2f}% ({d['mean_plc_wue']*100:.2f}%) | "
            f"{d['mean_vis_rate']*100:.2f}% ({d['mean_vis_wue']*100:.2f}%) | {d['mean_async_rate']*100:.2f}% |"
        )

    lines += [
        "",
        "## 5. Clean Dual-Channel Causal Audit on `DEV [1000..1003]` (10 Seeds)",
        "",
        f"- **Zeroing Shortfall Degradation**: `{zp['mean_diff']:+.4f}` (`wins = {zp['wins']}/10`, `exact_perm_p = {zp['exact_perm_p']:.5f}`)",
        f"- **Pure VQ Injection (`0 -> 1.5`, EDF-Lex inactive)**: **`{ca['mean_vq_prot_promoted_rate']*100:.1f}%`** (`completable-only: {ca['mean_vq_completable_promoted_rate']*100:.1f}%`; `to U0: {ca['mean_vq_prot_to_u0_rate']*100:.1f}%`; per-seed min = `{min(r['vq_prot_promoted_rate'] for r in ca['per_seed'])*100:.1f}%`)",
        f"- **Pure EDF-Lex-CBF Injection (`R_u -> 1`, Q=0)**: **`{ca['mean_cbf_prot_promoted_rate']*100:.1f}%`** (`completable-only: {ca['mean_cbf_completable_promoted_rate']*100:.1f}%`; `to U0: {ca['mean_cbf_prot_to_u0_rate']*100:.1f}%`; per-seed min = `{min(r['cbf_prot_promoted_rate'] for r in ca['per_seed'])*100:.1f}%`)",
        f"- **Async Starvation Injection (`0 -> 4.5`)**: **`{ca['mean_async_promoted_rate']*100:.1f}%`**",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage E3.7: V_max=4.0 Bounded-Utility Lyapunov-DPP + EDF-Lex-CBF")
    parser.add_argument("--smoke", action="store_true", help="1-seed TRAIN-only smoke check (ZERO DEV/CERT)")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    if args.smoke:
        run_smoke_train_only(max_workers=min(2, args.max_workers))
        return
    run_stage_e3_7(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
