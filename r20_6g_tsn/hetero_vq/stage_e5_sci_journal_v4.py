"""Stage E5 SCI Q1/Q2 Journal Extension Runner (Pre-Registered, Zero Edits to E4/E4.1).

Executes all 5 SCI Q1/Q2 journal suites strictly respecting split isolation:
- New training (`PPO-Lag raw`, `PPO-BU4-HLG`, `vq_sla_only`, `V_max in {1.0, 8.0}`): strictly `TRAIN [0..911]`.
- Mechanism ablations (E5-5): held-out `DEV [1000..1015]`.
- Blind SCI journal confirmation & stress suites (E5-1..E5-4): brand-new untouched slice `CERT3 [2064..2095]`
  (preserving frozen Stage E4 `CERT [2000..2031]` and Stage E4.1 `CERT [2032..2063]` 100% sealed!).
- Per-phase JSON caching for full reproducibility and resumability.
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
    DECISION_OFFSET_NS,
    MS,
    PERIOD_NS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.env import EpisodeResult, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_lex_cbf_v4 import (
    BoundedUtilityHLGLexCBFPolicy,
    DEFAULT_LEX_R_HARD,
)
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    episode_allowed_miss_budget,
    extract_hlg_causal_features,
    num_hlg_policy_params,
)
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel, keyed_normal
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES, _aggregate
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    ExactCombinatorialBUHLGPolicy,
    NonCausalOracleProtectedPolicy,
    SCIPPOConfig,
    ScalableBUHLGPolicy,
    ScalableEDFLexRuleAdapter,
    ScalableProtectedFirstWitness,
    VanillaPPOWithEDFLexWrapper,
    make_impairment_cfg_and_channel,
    make_scaled_cell_config,
    make_tsn_geometry_config,
    train_sci_ppo_seed,
)
from r20_6g_tsn.hetero_vq.stage_e3_1_v4 import StrictPrimalDualConfig, _avg_multidim_3reg, _strict_primal_score
from r20_6g_tsn.hetero_vq.stage_e3_3_fair_rules_and_diag_v4 import hierarchical_paired_bootstrap
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_4_v4 import build_fixed_reference_rules
from r20_6g_tsn.hetero_vq.stage_e3_6_v4 import E3_6_OUT_DIR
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
    _mean_std,
    make_ood_config_and_sinr,
)
from r20_6g_tsn.hetero_vq.stage_e4_1_cert2_v4 import verify_e4_1_locks
from r20_6g_tsn.hetero_vq.stage_e4_cert_v4 import verify_locked_artifacts
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.hetero_vq.vq_rl import VQGuidedNeuralPolicy


E5_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e5_sci_20261126")
CERT3_EPISODES_32: Tuple[int, ...] = tuple(range(2064, 2096))  # 32 brand-new unseen episodes
CERT3_EPISODES_16: Tuple[int, ...] = tuple(range(2064, 2080))  # 16 episodes for multi-point sweeps
CERT3_CAUSAL_EPS: Tuple[int, ...] = tuple(range(2064, 2072))
SEEDS_5: Tuple[int, ...] = E3_SEEDS_10[:5]  # 11, 22, 33, 44, 55


def _benchmark_policy_us(cfg: CellConfig, pol: object, n_batches: int = 300) -> float:
    """Measure pure online `select_grants` decision latency (us/batch) on given CellConfig."""
    ch = InFCorrelatedChannel("dev", 1000, cfg.num_ues, cfg.total_batches, cfg.channel)
    ledger = HeteroVQLedger(cfg)
    pol.reset(cfg)  # type: ignore[attr-defined]
    # Populate realistic contention state across all UEs
    for u in range(cfg.num_ues):
        st = ledger.ues[u]
        if not st.spec.is_periodic:
            st.observe_sr(500_000, 100_000, 0)
            st.since_ns = 100_000
    t_acc = 0.0
    for b in range(20, 20 + n_batches):
        cut_ns = b * PERIOD_NS + DECISION_OFFSET_NS
        ledger.sync_all(cut_ns)
        for u in range(cfg.num_ues):
            if not ledger.ues[u].spec.is_periodic and ledger.ues[u].estimate()[0] <= 0:
                ledger.ues[u].observe_sr(cut_ns - 200_000, cut_ns - 400_000, b)
        t0 = time.perf_counter()
        pol.select_grants(b, cut_ns, ledger, ch, cfg)  # type: ignore[attr-defined]
        t_acc += time.perf_counter() - t0
    return round(t_acc * 1e6 / float(n_batches), 2)


# ---- Phase E5-1 Workers: PPO Training & CERT3 Blind Evaluation ----

def _ppo_train_worker(args: Tuple[int, bool]) -> Tuple[str, int, List[float], dict]:
    sd, use_bu4 = args
    t0 = time.perf_counter()
    theta, _, meta = train_sci_ppo_seed(sd, use_bu4_hlg=use_bu4, pcfg=SCIPPOConfig(), seed_cfg=SeedSplitConfig())
    meta["wall_seconds"] = round(time.perf_counter() - t0, 2)
    return ("ppo_bu4_hlg" if use_bu4 else "ppo_lag_raw"), sd, theta, meta


def _eval_3reg_worker(args: Tuple[str, int, object, Tuple[int, ...], str, bool]) -> Tuple[str, int, dict, List[dict]]:
    arm, sd, pol, episodes, split, allow_cert = args
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    by_rg: Dict[str, dict] = {}
    flat: List[dict] = []
    for rg in IN_DIST_REGIMES:
        eps: List[EpisodeResult] = []
        for ep in episodes:
            cm = None
            cc = None
            so = -2.0 if rg == "harsh_clutter_inf" else 0.0
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode(split, ep, cfg)
            eps.append(run_episode(split, ep, cfg, pol, seed_cfg=seed_cfg, allow_cert=allow_cert, sinr_offset_db=so, custom_messages=cm, custom_channel=cc))  # type: ignore[arg-type]
        by_rg[rg] = _aggregate(eps, cfg.total_batches)
        for r in eps:
            flat.append({
                "rg": rg, "ep": r.episode_id, "sf": r.sla_shortfall_sum,
                "met": 1.0 if r.all_protected_slas_met else 0.0,
                "async": r.class_timely_rate["async_event"],
                "wue": r.class_worst_ue_rate["async_event"],
                "p99": r.p99_e2e_delay_ms,
                "prb": r.prb_utilization,
                "exp_kb": r.costs["expired_ip_bytes"] / 1024.0,
            })
    return arm, sd, _avg_multidim_3reg(by_rg), flat


def _eval_ood_worker(args: Tuple[str, int, object, Tuple[int, ...], str, bool]) -> Tuple[str, int, Dict[str, dict]]:
    arm, sd, pol, episodes, split, allow_cert = args
    base_cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    out: Dict[str, dict] = {}
    for rg in OOD_REGIMES:
        ood_cfg, so = make_ood_config_and_sinr(rg, base_cfg)
        eps = [run_episode(split, ep, ood_cfg, pol, seed_cfg=seed_cfg, allow_cert=allow_cert, sinr_offset_db=so) for ep in episodes]  # type: ignore[arg-type]
        out[rg] = _aggregate(eps, ood_cfg.total_batches)
    return arm, sd, out


def _dual_causal_audit_pols(pols_by_seed: Dict[int, object], episodes: Tuple[int, ...], split: str) -> dict:
    cfg = make_v4_cell_config()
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
    for sd, pol in sorted(pols_by_seed.items()):
        pt = comp_pt = pp_vq = pp_vq_c = pp_cbf = pp_cbf_c = 0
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
            pol.reset(cfg)  # type: ignore[attr-defined]
            base_map = {u: pos for u, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}  # type: ignore[attr-defined]
            n_el = len(ledger.eligible_ues(batch, set()))
            for u in range(0, 8):
                if ledger.ues[u].estimate()[0] <= 0 or base_map.get(u) == 0:
                    continue
                pt += 1
                f = extract_hlg_causal_features(u, n_el, 0, 0.0, batch, cut_ns, ledger, ch, cfg, True, "full")
                is_comp = not (f[11] > 0.5 or f[13] > 0.5)
                if is_comp:
                    comp_pt += 1
                old_pos = base_map.get(u, -1)
                ledger.ues[u].vq_sla_debt = 1.5
                pol.reset(cfg)  # type: ignore[attr-defined]
                nm_vq = {ue: pos for ue, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}  # type: ignore[attr-defined]
                ledger.ues[u].vq_sla_debt = 0.0
                np_vq = nm_vq.get(u, -1)
                if (old_pos == -1 and np_vq in (0, 1)) or (old_pos == 1 and np_vq == 0):
                    pp_vq += 1
                    if is_comp:
                        pp_vq_c += 1
                ledger.ues[u].public_missed_periods = max(0, budgets[u] - 1)
                pol.reset(cfg)  # type: ignore[attr-defined]
                nm_cb = {ue: pos for ue, pos in pol.select_grants(batch, cut_ns, ledger, ch, cfg)}  # type: ignore[attr-defined]
                ledger.ues[u].public_missed_periods = 0
                np_cb = nm_cb.get(u, -1)
                if (old_pos == -1 and np_cb in (0, 1)) or (old_pos == 1 and np_cb == 0):
                    pp_cbf += 1
                    if is_comp:
                        pp_cbf_c += 1
        per_seed.append({
            "seed": sd,
            "vq_unfilt": round(pp_vq / float(max(1, pt)), 4),
            "vq_comp": round(pp_vq_c / float(max(1, comp_pt)), 4),
            "cbf_unfilt": round(pp_cbf / float(max(1, pt)), 4),
            "cbf_comp": round(pp_cbf_c / float(max(1, comp_pt)), 4),
        })
    n = float(len(per_seed))
    return {
        "vq_unfilt_mean": round(sum(r["vq_unfilt"] for r in per_seed) / n, 4),
        "vq_comp_mean": round(sum(r["vq_comp"] for r in per_seed) / n, 4),
        "cbf_unfilt_mean": round(sum(r["cbf_unfilt"] for r in per_seed) / n, 4),
        "cbf_comp_mean": round(sum(r["cbf_comp"] for r in per_seed) / n, 4),
        "per_seed": per_seed,
    }


# ---- Phase E5-2 & E5-3 Workers: Scaling, TSN Geometry & Impairments ----

def _eval_scale_worker(args: Tuple[str, str, int, object, Tuple[int, ...]]) -> Tuple[str, str, int, dict]:
    scale_nm, arm, sd, pol, episodes = args
    cfg = make_scaled_cell_config(scale_nm)
    seed_cfg = SeedSplitConfig()
    eps = [run_episode("cert", ep, cfg, pol, seed_cfg=seed_cfg, allow_cert=True) for ep in episodes]  # type: ignore[arg-type]
    return scale_nm, arm, sd, _aggregate(eps, cfg.total_batches)


def _eval_tsn_worker(args: Tuple[str, str, int, object, Tuple[int, ...]]) -> Tuple[str, str, int, dict]:
    tsn_nm, arm, sd, pol, episodes = args
    cfg = make_tsn_geometry_config(tsn_nm)
    seed_cfg = SeedSplitConfig()
    eps = [run_episode("cert", ep, cfg, pol, seed_cfg=seed_cfg, allow_cert=True) for ep in episodes]  # type: ignore[arg-type]
    return tsn_nm, arm, sd, _aggregate(eps, cfg.total_batches)


def _eval_imp_worker(args: Tuple[str, str, int, object, Tuple[int, ...]]) -> Tuple[str, str, int, dict]:
    imp_nm, arm, sd, pol, episodes = args
    seed_cfg = SeedSplitConfig()
    eps = []
    tot_b = 1020
    for ep in episodes:
        cfg, ch = make_impairment_cfg_and_channel(imp_nm, "cert", ep)
        tot_b = cfg.total_batches
        eps.append(run_episode("cert", ep, cfg, pol, seed_cfg=seed_cfg, allow_cert=True, custom_channel=ch))  # type: ignore[arg-type]
    return imp_nm, arm, sd, _aggregate(eps, tot_b)


# ---- Phase E5-5 Worker: Clean `vq_sla_only` & `V_max` CEM Training (TRAIN [0..911]) ----

def _train_e5_5_cem_worker(args: Tuple[str, int, float, str]) -> Tuple[str, int, List[float], dict]:
    variant, seed, v_max_val, ab_mode = args
    t0 = time.perf_counter()
    pcfg = StrictPrimalDualConfig()
    seed_cfg = SeedSplitConfig()
    dim = num_hlg_policy_params()
    ns = f"e5_5_{variant}_s{seed}"
    train_cfg = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=pcfg.val_episode_ms * MS)

    mean = [0.08 * keyed_normal(ns, 0, "init", d) for d in range(dim)]
    mean[-3] = -0.55
    mean[-1] = 1.60
    sigma = [pcfg.init_sigma] * dim
    lam_sla = pcfg.lambda_init
    lam_met = pcfg.lam_met_init
    n_elite = max(2, int(round(pcfg.pop_size * pcfg.elite_frac)))
    half_pop = pcfg.pop_size // 2
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    val_pairs = (
        (900, "nominal_inf"), (901, "nominal_inf"), (902, "nominal_inf"), (903, "nominal_inf"),
        (904, "harsh_clutter_inf"), (905, "harsh_clutter_inf"), (906, "harsh_clutter_inf"), (907, "harsh_clutter_inf"),
        (908, "drift_surge_inf"), (909, "drift_surge_inf"), (910, "drift_surge_inf"), (911, "drift_surge_inf"),
    )
    cand_pool: List[Tuple[float, float, float, int, List[float]]] = []

    def _mk(th: List[float]) -> BoundedUtilityHLGLexCBFPolicy:
        return BoundedUtilityHLGLexCBFPolicy(
            th, use_vq=True, name="tr", ablation_mode=ab_mode,
            safety_kappa=SAFETY_KAPPA, v_max=v_max_val, lex_r_hard=-1,
            u1_drift_discount=E3_7_U1_DISCOUNT, use_edf_lex=True, use_vq_urg=False,
        )

    for gen in range(pcfg.generations):
        cands: List[List[float]] = [list(mean)]
        for k in range(half_pop):
            eps_v = [keyed_normal(ns, gen + 1, "eps", k, d) for d in range(dim)]
            cands.append([mean[d] + sigma[d] * eps_v[d] for d in range(dim)])
            if len(cands) < pcfg.pop_size:
                cands.append([mean[d] - sigma[d] * eps_v[d] for d in range(dim)])

        ep_pairs = [((gen * 7 + r) % 900, regimes[r]) for r in range(3)]
        scored: List[Tuple[float, float, float, float, List[float]]] = []
        for th in cands:
            pol = _mk(th)
            sc_l, sf_l, met_l, asy_l = [], [], [], []
            for ep_id, rg in ep_pairs:
                cm = None
                cc = None
                so = -2.0 if rg == "harsh_clutter_inf" else 0.0
                if rg == "drift_surge_inf":
                    cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
                rv = run_episode("train", ep_id, train_cfg, pol, seed_cfg=seed_cfg, allow_cert=False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
                sc_l.append(_strict_primal_score(rv, lam_sla, lam_met, pcfg))
                sf_l.append(rv.sla_shortfall_sum)
                met_l.append(1.0 if rv.all_protected_slas_met else 0.0)
                asy_l.append(rv.class_timely_rate["async_event"])
            scored.append((sum(sc_l) / 3.0, sum(sf_l) / 3.0, sum(met_l) / 3.0, sum(asy_l) / 3.0, th))

        scored.sort(key=lambda x: x[0], reverse=True)
        elites = scored[:n_elite]
        for d in range(dim):
            em = sum(e[4][d] for e in elites) / float(n_elite)
            ev = sum((e[4][d] - em) ** 2 for e in elites) / float(n_elite)
            mean[d] = 0.65 * em + 0.35 * mean[d]
            sigma[d] = max(pcfg.min_sigma, min(0.65, 0.72 * math.sqrt(ev + 1e-6) + 0.28 * sigma[d]))
        e_sf = sum(e[1] for e in elites) / float(n_elite)
        e_miss = 1.0 - sum(e[2] for e in elites) / float(n_elite)
        lam_sla = max(pcfg.lambda_min, min(pcfg.lambda_max, lam_sla + pcfg.lambda_lr * (e_sf - pcfg.sla_tol)))
        lam_met = max(pcfg.lam_met_min, min(pcfg.lam_met_max, lam_met + pcfg.lam_met_lr * (e_miss - pcfg.miss_tol)))

        if gen in (11, 15, 19, pcfg.generations - 1):
            for th_v in (list(mean), list(elites[0][4])):
                pv = _mk(th_v)
                vsf, vmet, vasy, vwue = [], [], [], []
                for vep, vrg in val_pairs:
                    cm = None
                    cc = None
                    so = -2.0 if vrg == "harsh_clutter_inf" else 0.0
                    if vrg == "drift_surge_inf":
                        cm, cc = build_v4_drift_surge_episode("train", vep, val_cfg)
                    rv = run_episode("train", vep, val_cfg, pv, seed_cfg=seed_cfg, allow_cert=False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
                    vsf.append(rv.sla_shortfall_sum)
                    vmet.append(1.0 if rv.all_protected_slas_met else 0.0)
                    vasy.append(rv.class_timely_rate["async_event"])
                    vwue.append(rv.class_worst_ue_rate["async_event"])
                cand_pool.append((sum(vmet) / len(vmet), sum(vsf) / len(vsf), sum(vasy) / len(vasy) + pcfg.fair_weight * sum(vwue) / len(vwue), gen, th_v))

    t1 = [c for c in cand_pool if c[0] >= 0.999 and c[1] <= 0.0020]
    t2 = [c for c in cand_pool if c[0] >= 0.916 and c[1] <= 0.0020]
    t3 = [c for c in cand_pool if c[1] <= 0.0050]
    if t1:
        ch = max(t1, key=lambda c: (c[2], -c[1]))
    elif t2:
        ch = max(t2, key=lambda c: (c[2], c[0], -c[1]))
    elif t3:
        ch = max(t3, key=lambda c: (c[0], c[2], -c[1]))
    else:
        ch = min(cand_pool, key=lambda c: (c[1], -c[0], -c[2]))
    return variant, seed, ch[4], {"val_met": round(ch[0], 4), "val_sf": round(ch[1], 5), "wall_s": round(time.perf_counter() - t0, 1)}


def _agg_metrics(recs: List[dict], keys: Tuple[str, ...]) -> dict:
    out = {}
    for k in keys:
        m, s = _mean_std([r[k] for r in recs])
        out[f"{k}_mean"] = round(m, 5)
        out[f"{k}_std"] = round(s, 5)
    return out


def run_stage_e5_sci(out_dir: Path = E5_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    verify_locked_artifacts()
    e41_hashes = verify_e4_1_locks()
    e37_ckpts = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    e36_ckpts = json.loads((E3_6_OUT_DIR / "e3_6_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    e37_rules = {pol.name: pol for _, pol in build_e3_7_edf_lex_rule_grid()}  # type: ignore[attr-defined]
    fixed_rules = {pol.name: pol for _, pol in build_fixed_reference_rules()}  # type: ignore[attr-defined]

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "registration.json", {
        "stage": "Stage_E5_v4_SCI_Q1_Q2_journal_extensions",
        "artifact_id": out_dir.name,
        "protocol_sha256": sha256_file(out_dir / "PROTOCOL.md"),
        "verified_e4_1_locks": e41_hashes,
        "cert3_primary_episodes": [CERT3_EPISODES_32[0], CERT3_EPISODES_32[-1]],
        "cert3_sweep_episodes": [CERT3_EPISODES_16[0], CERT3_EPISODES_16[-1]],
        "prior_frozen_cert1_untouched": "CERT [2000..2031]",
        "prior_frozen_cert2_untouched": "CERT [2032..2063]",
    })
    print("[E5 SCI] Verified 11 E4 + 13 E4.1 SHA-256 locks. Starting 5 SCI Q1/Q2 suites...", flush=True)

    # =========================================================================
    # SUITE E5-1: Modern On-Policy Safe RL (PPO-Lag Raw & PPO-BU4-HLG) on CERT3
    # =========================================================================
    e51_ckpt_path = out_dir / "e5_1_ppo_checkpoints.json"
    if e51_ckpt_path.exists():
        ppo_saved = json.loads(e51_ckpt_path.read_text(encoding="utf-8"))
        ppo_ckpts, ppo_meta = ppo_saved["checkpoints"], ppo_saved["meta"]
        print("[E5-1] Loaded cached 10-seed PPO-Lag & PPO-BU4-HLG checkpoints.", flush=True)
    else:
        t1 = time.perf_counter()
        ppo_jobs = [(sd, False) for sd in E3_SEEDS_10] + [(sd, True) for sd in E3_SEEDS_10]
        ppo_ckpts: Dict[str, Dict[str, List[float]]] = {}
        ppo_meta: Dict[str, List[dict]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for tag, sd, th, mt in pool.map(_ppo_train_worker, ppo_jobs):
                ppo_ckpts.setdefault(tag, {})[str(sd)] = th
                ppo_meta.setdefault(tag, []).append(mt)
        write_json(e51_ckpt_path, {"train_wall_seconds": round(time.perf_counter() - t1, 2), "checkpoints": ppo_ckpts, "meta": ppo_meta})
        print(f"[E5-1] Trained 20 on-policy PPO runs (10 raw + 10 BU4-HLG) in {time.perf_counter() - t1:.1f}s.", flush=True)

    e51_eval_path = out_dir / "e5_1_cert3_eval.json"
    if e51_eval_path.exists():
        e51_eval = json.loads(e51_eval_path.read_text(encoding="utf-8"))
        print("[E5-1] Loaded cached CERT3 [2064..2095] PPO vs CEM evaluation.", flush=True)
    else:
        t1e = time.perf_counter()
        ind_jobs: List[Tuple[str, int, object, Tuple[int, ...], str, bool]] = [
            ("edflex_gvq_g1_h", -1, e37_rules["edflex_gvq_g1_h"], CERT3_EPISODES_32, "cert", True),
            ("protected_first_witness", -1, fixed_rules["protected_first_witness"], CERT3_EPISODES_32, "cert", True),
        ]
        ood_jobs: List[Tuple[str, int, object, Tuple[int, ...], str, bool]] = [
            ("edflex_gvq_g1_h", -1, e37_rules["edflex_gvq_g1_h"], CERT3_EPISODES_32, "cert", True),
            ("protected_first_witness", -1, fixed_rules["protected_first_witness"], CERT3_EPISODES_32, "cert", True),
        ]
        for sd in E3_SEEDS_10:
            s = str(sd)
            arms_sd = [
                ("cem_bu4_hlg_edf_lex", make_e3_7_policy(e37_ckpts["bu4_hlg_buf_vq_rl"][s], True, f"c3_c_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD)),
                ("cem_bu4_novq_edf_lex", make_e3_7_policy(e37_ckpts["bu4_rl_no_vq_buf_train"][s], False, f"c3_nv_{sd}", "no_vq", lex_r_hard=DEFAULT_LEX_R_HARD, allow_lex_cbf_when_novq=True)),
                ("ppo_lag_raw", VQGuidedNeuralPolicy(ppo_ckpts["ppo_lag_raw"][s], use_vq=True, name=f"c3_pr_{sd}", ablation_mode="full")),
                ("ppo_lag_raw_edf_lex", VanillaPPOWithEDFLexWrapper(ppo_ckpts["ppo_lag_raw"][s], name=f"c3_prl_{sd}", lex_r_hard=DEFAULT_LEX_R_HARD)),
                ("ppo_bu4_hlg_buf", make_e3_7_policy(ppo_ckpts["ppo_bu4_hlg"][s], True, f"c3_pb_{sd}", "full", lex_r_hard=-1)),
                ("ppo_bu4_hlg_edf_lex", make_e3_7_policy(ppo_ckpts["ppo_bu4_hlg"][s], True, f"c3_pbl_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD)),
            ]
            for nm, pol in arms_sd:
                ind_jobs.append((nm, sd, pol, CERT3_EPISODES_32, "cert", True))
                ood_jobs.append((nm, sd, pol, CERT3_EPISODES_32, "cert", True))

        ind_raw: Dict[str, Dict[str, dict]] = {}
        ind_ep: Dict[str, Dict[str, List[dict]]] = {}
        ood_raw: Dict[str, Dict[str, dict]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, rec, flat in pool.map(_eval_3reg_worker, ind_jobs):
                ind_raw.setdefault(arm, {})[str(sd)] = rec
                ind_ep.setdefault(arm, {})[str(sd)] = flat
            for arm, sd, orec in pool.map(_eval_ood_worker, ood_jobs):
                ood_raw.setdefault(arm, {})[str(sd)] = orec

        # Dual causal audit on CERT3 [2064..2071] for ppo_lag_raw_edf_lex, ppo_bu4_hlg_edf_lex, cem_bu4_hlg_edf_lex
        causal_e51 = {
            "ppo_lag_raw_edf_lex": _dual_causal_audit_pols({sd: VanillaPPOWithEDFLexWrapper(ppo_ckpts["ppo_lag_raw"][str(sd)], f"ca_pr_{sd}", DEFAULT_LEX_R_HARD) for sd in E3_SEEDS_10}, CERT3_CAUSAL_EPS, "cert"),
            "ppo_bu4_hlg_edf_lex": _dual_causal_audit_pols({sd: make_e3_7_policy(ppo_ckpts["ppo_bu4_hlg"][str(sd)], True, f"ca_pb_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD) for sd in E3_SEEDS_10}, CERT3_CAUSAL_EPS, "cert"),
            "cem_bu4_hlg_edf_lex": _dual_causal_audit_pols({sd: make_e3_7_policy(e37_ckpts["bu4_hlg_buf_vq_rl"][str(sd)], True, f"ca_cb_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD) for sd in E3_SEEDS_10}, CERT3_CAUSAL_EPS, "cert"),
        }
        e51_eval = {"seconds": round(time.perf_counter() - t1e, 2), "ind_raw": ind_raw, "ind_ep": ind_ep, "ood_raw": ood_raw, "causal": causal_e51}
        write_json(e51_eval_path, e51_eval)
        print(f"[E5-1] CERT3 [2064..2095] PPO vs CEM eval done in {e51_eval['seconds']}s.", flush=True)

    # =========================================================================
    # SUITE E5-2: Zero-Retraining Cross-Scale & Multi-Bandwidth (12..32 UEs)
    # =========================================================================
    e52_path = out_dir / "e5_2_scaling_cert3.json"
    if e52_path.exists():
        e52_res = json.loads(e52_path.read_text(encoding="utf-8"))
        print("[E5-2] Loaded cached multi-scale generalization results.", flush=True)
    else:
        t2 = time.perf_counter()
        scales = ("load_12ue", "nominal_16ue", "load_18ue", "load_20ue", "bw30_24ue", "bw40_32ue")
        sc_jobs = []
        for sc in scales:
            sc_jobs.append((sc, "edflex_gvq_scale", -1, ScalableEDFLexRuleAdapter(), CERT3_EPISODES_16))
            sc_jobs.append((sc, "protected_first_scale", -1, ScalableProtectedFirstWitness(), CERT3_EPISODES_16))
            for sd in E3_SEEDS_10:
                s = str(sd)
                sc_jobs.append((sc, "cem_bu4_hlg_edf_lex", sd, ScalableBUHLGPolicy(e37_ckpts["bu4_hlg_buf_vq_rl"][s], True, f"sc_c_{sd}", "full", safety_kappa=SAFETY_KAPPA, v_max=E3_7_V_MAX, lex_r_hard=DEFAULT_LEX_R_HARD, u1_drift_discount=E3_7_U1_DISCOUNT, use_edf_lex=True, use_vq_urg=False), CERT3_EPISODES_16))
                sc_jobs.append((sc, "ppo_bu4_hlg_edf_lex", sd, ScalableBUHLGPolicy(ppo_ckpts["ppo_bu4_hlg"][s], True, f"sc_p_{sd}", "full", safety_kappa=SAFETY_KAPPA, v_max=E3_7_V_MAX, lex_r_hard=DEFAULT_LEX_R_HARD, u1_drift_discount=E3_7_U1_DISCOUNT, use_edf_lex=True, use_vq_urg=False), CERT3_EPISODES_16))
                sc_jobs.append((sc, "cem_bu4_novq_edf_lex", sd, ScalableBUHLGPolicy(e37_ckpts["bu4_rl_no_vq_buf_train"][s], False, f"sc_nv_{sd}", "no_vq", safety_kappa=SAFETY_KAPPA, v_max=E3_7_V_MAX, lex_r_hard=DEFAULT_LEX_R_HARD, u1_drift_discount=E3_7_U1_DISCOUNT, allow_lex_cbf_when_novq=True, use_edf_lex=True, use_vq_urg=False), CERT3_EPISODES_16))

        sc_raw: Dict[str, Dict[str, List[dict]]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for sc, arm, sd, rec in pool.map(_eval_scale_worker, sc_jobs):
                sc_raw.setdefault(sc, {}).setdefault(arm, []).append(rec)

        # Online decision latency scaling across 16 / 24 / 32 UEs
        pol_c11 = ScalableBUHLGPolicy(e37_ckpts["bu4_hlg_buf_vq_rl"]["11"], True, "lat_c", "full", safety_kappa=SAFETY_KAPPA, v_max=E3_7_V_MAX, lex_r_hard=DEFAULT_LEX_R_HARD, u1_drift_discount=E3_7_U1_DISCOUNT, use_edf_lex=True, use_vq_urg=False)
        pol_rule = ScalableEDFLexRuleAdapter()
        lat_scale = {}
        for sc in ("nominal_16ue", "bw30_24ue", "bw40_32ue"):
            c_sc = make_scaled_cell_config(sc)
            lat_scale[sc] = {
                "num_ues": c_sc.num_ues,
                "max_grants": c_sc.channel.max_grants_per_batch,
                "cem_bu4_hlg_edf_lex_us": _benchmark_policy_us(c_sc, pol_c11, 250),
                "edflex_gvq_scale_us": _benchmark_policy_us(c_sc, pol_rule, 250),
            }
        e52_res = {"seconds": round(time.perf_counter() - t2, 2), "raw": sc_raw, "latency_scaling_us": lat_scale}
        write_json(e52_path, e52_res)
        print(f"[E5-2] 6-scale zero-retraining sweep + latency scaling done in {e52_res['seconds']}s.", flush=True)

    # =========================================================================
    # SUITE E5-3: TSN Gate Geometry (4) & Physical-Layer Impairments (4)
    # =========================================================================
    e53_path = out_dir / "e5_3_tsn_impairments_cert3.json"
    if e53_path.exists():
        e53_res = json.loads(e53_path.read_text(encoding="utf-8"))
        print("[E5-3] Loaded cached TSN geometry & impairment results.", flush=True)
    else:
        t3 = time.perf_counter()
        tsn_names = ("tsn_open_port", "tsn_nominal_320us", "tsn_tight_200us", "tsn_shifted_350us")
        imp_names = ("imp_cqi_noise_30pct", "imp_cqi_lag_2batch", "imp_harq_fb_delay_5ms", "imp_high_bler_20pct")
        tsn_jobs, imp_jobs = [], []
        for nm in tsn_names:
            tsn_jobs.append((nm, "edflex_gvq_g1_h", -1, e37_rules["edflex_gvq_g1_h"], CERT3_EPISODES_16))
            tsn_jobs.append((nm, "protected_first_witness", -1, fixed_rules["protected_first_witness"], CERT3_EPISODES_16))
            for sd in E3_SEEDS_10:
                s = str(sd)
                tsn_jobs.append((nm, "cem_bu4_hlg_edf_lex", sd, make_e3_7_policy(e37_ckpts["bu4_hlg_buf_vq_rl"][s], True, f"t_c_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD), CERT3_EPISODES_16))
                tsn_jobs.append((nm, "cem_bu4_pure_vq", sd, make_e3_7_policy(e37_ckpts["bu4_hlg_buf_vq_rl"][s], True, f"t_pv_{sd}", "full", lex_r_hard=-1), CERT3_EPISODES_16))
                tsn_jobs.append((nm, "cem_bu4_novq_edf_lex", sd, make_e3_7_policy(e37_ckpts["bu4_rl_no_vq_buf_train"][s], False, f"t_nv_{sd}", "no_vq", lex_r_hard=DEFAULT_LEX_R_HARD, allow_lex_cbf_when_novq=True), CERT3_EPISODES_16))

        for nm in imp_names:
            imp_jobs.append((nm, "edflex_gvq_g1_h", -1, e37_rules["edflex_gvq_g1_h"], CERT3_EPISODES_16))
            imp_jobs.append((nm, "protected_first_witness", -1, fixed_rules["protected_first_witness"], CERT3_EPISODES_16))
            for sd in E3_SEEDS_10:
                s = str(sd)
                imp_jobs.append((nm, "cem_bu4_hlg_edf_lex", sd, make_e3_7_policy(e37_ckpts["bu4_hlg_buf_vq_rl"][s], True, f"i_c_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD), CERT3_EPISODES_16))
                imp_jobs.append((nm, "cem_bu4_pure_vq", sd, make_e3_7_policy(e37_ckpts["bu4_hlg_buf_vq_rl"][s], True, f"i_pv_{sd}", "full", lex_r_hard=-1), CERT3_EPISODES_16))
                imp_jobs.append((nm, "cem_bu4_novq_edf_lex", sd, make_e3_7_policy(e37_ckpts["bu4_rl_no_vq_buf_train"][s], False, f"i_nv_{sd}", "no_vq", lex_r_hard=DEFAULT_LEX_R_HARD, allow_lex_cbf_when_novq=True), CERT3_EPISODES_16))

        tsn_raw: Dict[str, Dict[str, List[dict]]] = {}
        imp_raw: Dict[str, Dict[str, List[dict]]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for nm, arm, sd, rec in pool.map(_eval_tsn_worker, tsn_jobs):
                tsn_raw.setdefault(nm, {}).setdefault(arm, []).append(rec)
            for nm, arm, sd, rec in pool.map(_eval_imp_worker, imp_jobs):
                imp_raw.setdefault(nm, {}).setdefault(arm, []).append(rec)

        e53_res = {"seconds": round(time.perf_counter() - t3, 2), "tsn_raw": tsn_raw, "imp_raw": imp_raw}
        write_json(e53_path, e53_res)
        print(f"[E5-3] TSN geometry (4) & physical impairments (4) done in {e53_res['seconds']}s.", flush=True)

    # =========================================================================
    # SUITE E5-4: Optimality Gap (Exact B&B Combinatorial & Non-Causal Oracle)
    # =========================================================================
    e54_path = out_dir / "e5_4_optimality_gap_cert3.json"
    if e54_path.exists():
        e54_res = json.loads(e54_path.read_text(encoding="utf-8"))
        print("[E5-4] Loaded cached optimality-gap results.", flush=True)
    else:
        t4 = time.perf_counter()
        opt_jobs: List[Tuple[str, int, object, Tuple[int, ...], str, bool]] = [
            ("protected_first_witness", -1, fixed_rules["protected_first_witness"], CERT3_EPISODES_16, "cert", True),
            ("edflex_gvq_g1_h", -1, e37_rules["edflex_gvq_g1_h"], CERT3_EPISODES_16, "cert", True),
            ("edflex_la_l3_h", -1, e37_rules["edflex_la_l3_h"], CERT3_EPISODES_16, "cert", True),
            ("edflex_la_l1_h", -1, e37_rules["edflex_la_l1_h"], CERT3_EPISODES_16, "cert", True),
            ("non_causal_1batch_oracle_ref", -1, NonCausalOracleProtectedPolicy(), CERT3_EPISODES_16, "cert", True),
            ("edf", -1, fixed_rules["edf"], CERT3_EPISODES_16, "cert", True),
        ]
        for sd in E3_SEEDS_10:
            s = str(sd)
            opt_jobs.append(("cem_bu4_greedy", sd, make_e3_7_policy(e37_ckpts["bu4_hlg_buf_vq_rl"][s], True, f"og_g_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD), CERT3_EPISODES_16, "cert", True))
            opt_jobs.append(("exact_bnb_bu4_edflex", sd, ExactCombinatorialBUHLGPolicy(e37_ckpts["bu4_hlg_buf_vq_rl"][s], True, f"og_b_{sd}", "full", safety_kappa=SAFETY_KAPPA, v_max=E3_7_V_MAX, lex_r_hard=DEFAULT_LEX_R_HARD, u1_drift_discount=E3_7_U1_DISCOUNT, use_edf_lex=True, use_vq_urg=False), CERT3_EPISODES_16, "cert", True))

        opt_raw: Dict[str, List[dict]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for arm, sd, rec, _ in pool.map(_eval_3reg_worker, opt_jobs):
                opt_raw.setdefault(arm, []).append(rec)

        cfg16 = make_v4_cell_config()
        lat_g = _benchmark_policy_us(cfg16, make_e3_7_policy(e37_ckpts["bu4_hlg_buf_vq_rl"]["11"], True, "lg", "full", lex_r_hard=DEFAULT_LEX_R_HARD), 250)
        lat_bnb = _benchmark_policy_us(cfg16, ExactCombinatorialBUHLGPolicy(e37_ckpts["bu4_hlg_buf_vq_rl"]["11"], True, "lb", "full", safety_kappa=SAFETY_KAPPA, v_max=E3_7_V_MAX, lex_r_hard=DEFAULT_LEX_R_HARD, u1_drift_discount=E3_7_U1_DISCOUNT, use_edf_lex=True, use_vq_urg=False), 250)
        e54_res = {"seconds": round(time.perf_counter() - t4, 2), "raw": opt_raw, "greedy_us": lat_g, "exact_bnb_us": lat_bnb, "bnb_slowdown": round(lat_bnb / max(1e-6, lat_g), 2)}
        write_json(e54_path, e54_res)
        print(f"[E5-4] Optimality gap (Exact B&B & Non-Causal Oracle) done in {e54_res['seconds']}s (B&B={lat_bnb}us vs Greedy={lat_g}us).", flush=True)

    # =========================================================================
    # SUITE E5-5: `vq_starvation` Clean Ablation & V_max Sensitivity (DEV, 5s)
    # =========================================================================
    e55_path = out_dir / "e5_5_mechanism_dev.json"
    if e55_path.exists():
        e55_res = json.loads(e55_path.read_text(encoding="utf-8"))
        print("[E5-5] Loaded cached vq_starvation & V_max sensitivity results.", flush=True)
    else:
        t5 = time.perf_counter()
        tr_jobs = (
            [("vq_sla_only", sd, E3_7_V_MAX, "vq_sla_only") for sd in SEEDS_5]
            + [("vmax_1_0", sd, 1.0, "full") for sd in SEEDS_5]
            + [("vmax_2_0", sd, 2.0, "full") for sd in SEEDS_5]
            + [("vmax_8_0", sd, 8.0, "full") for sd in SEEDS_5]
        )
        e55_ckpts: Dict[str, Dict[str, List[float]]] = {}
        e55_meta: Dict[str, Dict[str, dict]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for var, sd, th, mt in pool.map(_train_e5_5_cem_worker, tr_jobs):
                e55_ckpts.setdefault(var, {})[str(sd)] = th
                e55_meta.setdefault(var, {})[str(sd)] = mt

        # Evaluate 5-seed DEV in-dist + OOD + causal for clean unconfounded V_max in {1, 2, 4, 8} + vq_sla_only
        dev_ind_jobs, dev_ood_jobs = [], []
        pols_for_ca: Dict[str, Dict[int, object]] = {}
        for sd in SEEDS_5:
            s = str(sd)
            var_pols = {
                "vmax_1_0": BoundedUtilityHLGLexCBFPolicy(e55_ckpts["vmax_1_0"][s], True, f"v1_{sd}", "full", safety_kappa=SAFETY_KAPPA, v_max=1.0, lex_r_hard=DEFAULT_LEX_R_HARD, u1_drift_discount=E3_7_U1_DISCOUNT, use_edf_lex=True, use_vq_urg=False),
                "vmax_2_0": BoundedUtilityHLGLexCBFPolicy(e55_ckpts["vmax_2_0"][s], True, f"v2_{sd}", "full", safety_kappa=SAFETY_KAPPA, v_max=2.0, lex_r_hard=DEFAULT_LEX_R_HARD, u1_drift_discount=E3_7_U1_DISCOUNT, use_edf_lex=True, use_vq_urg=False),
                "vmax_4_0_e37": make_e3_7_policy(e37_ckpts["bu4_hlg_buf_vq_rl"][s], True, f"v4_{sd}", "full", lex_r_hard=DEFAULT_LEX_R_HARD),
                "vmax_8_0": BoundedUtilityHLGLexCBFPolicy(e55_ckpts["vmax_8_0"][s], True, f"v8_{sd}", "full", safety_kappa=SAFETY_KAPPA, v_max=8.0, lex_r_hard=DEFAULT_LEX_R_HARD, u1_drift_discount=E3_7_U1_DISCOUNT, use_edf_lex=True, use_vq_urg=False),
                "vq_sla_only_v4": BoundedUtilityHLGLexCBFPolicy(e55_ckpts["vq_sla_only"][s], True, f"vso_{sd}", "vq_sla_only", safety_kappa=SAFETY_KAPPA, v_max=E3_7_V_MAX, lex_r_hard=DEFAULT_LEX_R_HARD, u1_drift_discount=E3_7_U1_DISCOUNT, use_edf_lex=True, use_vq_urg=False),
            }
            for vn, pol in var_pols.items():
                dev_ind_jobs.append((vn, sd, pol, DEV_EPISODES, "dev", False))
                dev_ood_jobs.append((vn, sd, pol, DEV_EPISODES, "dev", False))
                pols_for_ca.setdefault(vn, {})[sd] = pol

        d_ind_raw: Dict[str, List[dict]] = {}
        d_ood_raw: Dict[str, Dict[str, List[dict]]] = {}
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for vn, sd, rec, _ in pool.map(_eval_3reg_worker, dev_ind_jobs):
                d_ind_raw.setdefault(vn, []).append(rec)
            for vn, sd, orec in pool.map(_eval_ood_worker, dev_ood_jobs):
                for rg, val in orec.items():
                    d_ood_raw.setdefault(vn, {}).setdefault(rg, []).append(val)

        d_ca = {vn: _dual_causal_audit_pols(pmap, DEV_EPISODES[:8], "dev") for vn, pmap in pols_for_ca.items()}
        e55_res = {
            "seconds": round(time.perf_counter() - t5, 2),
            "meta": e55_meta,
            "ind_raw": d_ind_raw,
            "ood_raw": d_ood_raw,
            "causal": d_ca,
        }
        write_json(e55_path, e55_res)
        print(f"[E5-5] vq_starvation & V_max sensitivity done in {e55_res['seconds']}s.", flush=True)

    # =========================================================================
    # Aggregate Full Summary & Write SCI Q1/Q2 Report
    # =========================================================================
    summary = _compile_e5_summary(e51_eval, ppo_meta, e52_res, e53_res, e54_res, e55_res, time.perf_counter() - t0)
    write_json(out_dir / "summary.json", summary)
    _write_e5_report(out_dir / "REPORT.md", summary)
    print(f"[E5 SCI] ALL 5 SUITES COMPLETE in {summary['elapsed_seconds']}s -> {out_dir}", flush=True)
    return summary


def _compile_e5_summary(
    e51: dict, ppo_meta: dict, e52: dict, e53: dict, e54: dict, e55: dict, elapsed_s: float
) -> dict:
    m3_keys = ("mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "vision_sensor_rate", "async_event_rate", "async_worst_ue", "overall_timely_rate", "p99_e2e_delay_ms", "mean_expired_kb", "prb_utilization")
    mo_keys = ("mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "vision_sensor_rate", "async_event_rate", "async_event_worst_ue", "p99_e2e_delay_ms", "prb_utilization")

    e51_ind = {arm: _agg_metrics(list(sdm.values()), m3_keys) for arm, sdm in e51["ind_raw"].items()}
    e51_ood: Dict[str, Dict[str, dict]] = {rg: {} for rg in OOD_REGIMES}
    for rg in OOD_REGIMES:
        for arm, sdm in e51["ood_raw"].items():
            e51_ood[rg][arm] = _agg_metrics([v[rg] for v in sdm.values()], mo_keys)

    def _mat(arm: str, key: str) -> List[List[float]]:
        if "-1" in e51["ind_ep"][arm]:
            vals = [row[key] for row in e51["ind_ep"][arm]["-1"]]
            return [vals for _ in E3_SEEDS_10]
        return [[row[key] for row in e51["ind_ep"][arm][str(sd)]] for sd in E3_SEEDS_10]

    e51_boot = {
        "ppo_bu4_vs_ppo_raw_async": hierarchical_paired_bootstrap(_mat("ppo_bu4_hlg_edf_lex", "async"), _mat("ppo_lag_raw", "async")),
        "ppo_bu4_vs_ppo_raw_met": hierarchical_paired_bootstrap(_mat("ppo_bu4_hlg_edf_lex", "met"), _mat("ppo_lag_raw", "met")),
        "ppo_bu4_vs_ppo_raw_edflex_async": hierarchical_paired_bootstrap(_mat("ppo_bu4_hlg_edf_lex", "async"), _mat("ppo_lag_raw_edf_lex", "async")),
        "ppo_bu4_vs_ppo_raw_edflex_wue": hierarchical_paired_bootstrap(_mat("ppo_bu4_hlg_edf_lex", "wue"), _mat("ppo_lag_raw_edf_lex", "wue")),
        "ppo_bu4_vs_edflex_gvq_async": hierarchical_paired_bootstrap(_mat("ppo_bu4_hlg_edf_lex", "async"), _mat("edflex_gvq_g1_h", "async")),
        "cem_bu4_vs_ppo_bu4_async": hierarchical_paired_bootstrap(_mat("cem_bu4_hlg_edf_lex", "async"), _mat("ppo_bu4_hlg_edf_lex", "async")),
        "cem_bu4_vs_ppo_bu4_wue": hierarchical_paired_bootstrap(_mat("cem_bu4_hlg_edf_lex", "wue"), _mat("ppo_bu4_hlg_edf_lex", "wue")),
        "cem_bu4_vs_ppo_raw_edflex_async": hierarchical_paired_bootstrap(_mat("cem_bu4_hlg_edf_lex", "async"), _mat("ppo_lag_raw_edf_lex", "async")),
        "cem_bu4_vs_novq_edflex_cert3_async": hierarchical_paired_bootstrap(_mat("cem_bu4_hlg_edf_lex", "async"), _mat("cem_bu4_novq_edf_lex", "async")),
    }

    e52_sum = {sc: {arm: _agg_metrics(recs, mo_keys) for arm, recs in amap.items()} for sc, amap in e52["raw"].items()}
    e53_tsn = {nm: {arm: _agg_metrics(recs, mo_keys) for arm, recs in amap.items()} for nm, amap in e53["tsn_raw"].items()}
    e53_imp = {nm: {arm: _agg_metrics(recs, mo_keys) for arm, recs in amap.items()} for nm, amap in e53["imp_raw"].items()}
    e54_sum = {arm: _agg_metrics(recs, m3_keys) for arm, recs in e54["raw"].items()}
    e55_ind = {vn: _agg_metrics(recs, m3_keys) for vn, recs in e55["ind_raw"].items()}
    e55_tight = {vn: _agg_metrics(omap["ood_sla_tighten"], mo_keys) for vn, omap in e55["ood_raw"].items()}
    e55_fade = {vn: _agg_metrics(omap["ood_severe_fade"], mo_keys) for vn, omap in e55["ood_raw"].items()}

    return {
        "artifact_id": E5_OUT_DIR.name,
        "elapsed_seconds": round(elapsed_s, 2),
        "e5_1_ppo_vs_cem_cert3": {
            "indist_3reg": e51_ind,
            "ood": e51_ood,
            "bootstrap_4000": e51_boot,
            "causal_cert3": e51["causal"],
            "ppo_train_meta_summary": {
                tag: {
                    "n_seeds": len(rows),
                    "strict_100pct_val_seeds": sum(1 for r in rows if r["selection_tier"] == "Strict_100pct_train_val"),
                    "mean_wall_s": round(sum(r["wall_seconds"] for r in rows) / len(rows), 2),
                    "total_eps_per_seed": rows[0]["total_episodes"],
                }
                for tag, rows in ppo_meta.items()
            },
        },
        "e5_2_scaling_cert3": {"by_scale": e52_sum, "latency_scaling_us": e52["latency_scaling_us"]},
        "e5_3_tsn_and_impairments_cert3": {"tsn_geometry": e53_tsn, "impairments": e53_imp},
        "e5_4_optimality_gap_cert3": {
            "arms": e54_sum,
            "greedy_us": e54["greedy_us"],
            "exact_bnb_us": e54["exact_bnb_us"],
            "bnb_slowdown": e54["bnb_slowdown"],
        },
        "e5_5_mechanism_dev_5seed": {
            "indist_3reg": e55_ind,
            "ood_tighten": e55_tight,
            "ood_fade": e55_fade,
            "causal_dev": e55["causal"],
        },
    }


def _write_e5_report(path: Path, s: dict) -> None:
    e1 = s["e5_1_ppo_vs_cem_cert3"]
    e2 = s["e5_2_scaling_cert3"]
    e3 = s["e5_3_tsn_and_impairments_cert3"]
    e4 = s["e5_4_optimality_gap_cert3"]
    e5 = s["e5_5_mechanism_dev_5seed"]

    lines = [
        f"# Stage E5 SCI Q1/Q2 Journal Extension Report (`{s['artifact_id']}`)",
        "",
        f"- **Elapsed Time**: `{s['elapsed_seconds']} s` | **Brand-New Unseen Evaluation Split**: `CERT3 [2064..2095]` (preserving frozen `Stage E4 CERT [2000..2031]` and `Stage E4.1 CERT [2032..2063]` bit-for-bit untouched).",
        "",
        "## Suite E5-1: Modern On-Policy Safe RL (`PPO-Lagrangian`) vs Optimizer-Agnostic `BU4-HLG + EDF-Lex-CBF` (`CERT3 [2064..2095]`, 10 Seeds × 32 Eps)",
        "",
        "| Method | Optimizer | All-Met% | SF | Async% | W-UE% | P99 (ms) | PRB% | Tighten Met% | Fade Met% | VQ Causal (Unf / Comp) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm, opt in (
        ("protected_first_witness", "Rule"),
        ("edflex_gvq_g1_h", "Rule (TRAIN-sel)"),
        ("ppo_lag_raw", "On-Policy PPO-Lag"),
        ("ppo_lag_raw_edf_lex", "PPO-Lag + EDF-Lex"),
        ("ppo_bu4_hlg_buf", "PPO + BU4-HLG (No-CBF)"),
        ("ppo_bu4_hlg_edf_lex", "**PPO + BU4-HLG + EDF-Lex**"),
        ("cem_bu4_novq_edf_lex", "CEM No-VQ + EDF-Lex"),
        ("cem_bu4_hlg_edf_lex", "**CEM + BU4-HLG + EDF-Lex**"),
    ):
        r = e1["indist_3reg"][nm]
        rt = e1["ood"]["ood_sla_tighten"][nm]
        rf = e1["ood"]["ood_severe_fade"][nm]
        ca = e1["causal_cert3"].get(nm)
        ca_s = f"{ca['vq_unfilt_mean']*100:.1f}% / {ca['vq_comp_mean']*100:.1f}%" if ca else "—"
        lines.append(
            f"| `{nm}` | {opt} | {r['all_slas_met_frac_mean']*100:.1f}% | {r['mean_sla_shortfall_mean']:.4f} | "
            f"{r['async_event_rate_mean']*100:.2f}% ± {r['async_event_rate_std']*100:.2f}% | "
            f"{r['async_worst_ue_mean']*100:.2f}% | {r['p99_e2e_delay_ms_mean']:.2f} | {r['prb_utilization_mean']*100:.1f}% | "
            f"{rt['all_slas_met_frac_mean']*100:.1f}% | {rf['all_slas_met_frac_mean']*100:.1f}% | {ca_s} |"
        )

    lines += ["", "### E5-1 Paired Hierarchical Bootstrap (`B = 4000`, `CERT3 [2064..2095]`)", "", "| Comparison | Mean Diff | 95% CI | Boot p |", "|---|---:|---|---:|"]
    for k, st in e1["bootstrap_4000"].items():
        lines.append(f"| `{k}` | {st['mean_diff']*100:+.2f} pp | [{st['ci95_low']*100:+.2f}, {st['ci95_high']*100:+.2f}] pp | {st['boot_p_two_sided']:.5f} |")

    lines += [
        "",
        "## Suite E5-2: Zero-Retraining Cross-Scale & Multi-Bandwidth Generalization (`12 → 32 UEs`, Frozen 16-UE Checkpoints on `CERT3 [2064..2079]`)",
        "",
        "| Scale Config | `CEM BU4+EDFLex` Met / Async (W-UE) | `PPO BU4+EDFLex` Met / Async | `CEM No-VQ+EDFLex` Met / Async | `edflex_gvq_scale` Met / Async | `protected_first` Met / Async | Δ vs Rule |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sc in ("load_12ue", "nominal_16ue", "load_18ue", "load_20ue", "bw30_24ue", "bw40_32ue"):
        m = e2["by_scale"][sc]
        c = m["cem_bu4_hlg_edf_lex"]
        p = m["ppo_bu4_hlg_edf_lex"]
        nv = m["cem_bu4_novq_edf_lex"]
        ru = m["edflex_gvq_scale"]
        pf = m["protected_first_scale"]
        lines.append(
            f"| `{sc}` | {c['all_slas_met_frac_mean']*100:.1f}% / **{c['async_event_rate_mean']*100:.2f}%** ({c['async_event_worst_ue_mean']*100:.2f}%) | "
            f"{p['all_slas_met_frac_mean']*100:.1f}% / {p['async_event_rate_mean']*100:.2f}% | "
            f"{nv['all_slas_met_frac_mean']*100:.1f}% / {nv['async_event_rate_mean']*100:.2f}% | "
            f"{ru['all_slas_met_frac_mean']*100:.1f}% / {ru['async_event_rate_mean']*100:.2f}% | "
            f"{pf['all_slas_met_frac_mean']*100:.1f}% / {pf['async_event_rate_mean']*100:.2f}% | "
            f"{(c['async_event_rate_mean'] - ru['async_event_rate_mean'])*100:+.2f} pp |"
        )
    lines += [
        "",
        "### Online Decision Latency Scaling (`us/batch`)",
        "",
        "| Scale | UEs | Grants/Batch | `CEM BU4+EDFLex` (µs) | `edflex_gvq_scale` (µs) |",
        "|---|---:|---:|---:|---:|",
    ]
    for sc, lv in e2["latency_scaling_us"].items():
        lines.append(f"| `{sc}` | {lv['num_ues']} | {lv['max_grants']} | {lv['cem_bu4_hlg_edf_lex_us']:.1f} | {lv['edflex_gvq_scale_us']:.1f} |")

    lines += [
        "",
        "## Suite E5-3: TSN Gate Geometry & Non-Ideal Physical/Control Impairments (Zero-Retraining, `CERT3 [2064..2079]`)",
        "",
        "| Stress Scenario | `CEM BU4+EDFLex` SF (Met) / Async | `Pure-VQ` Met / Async | `No-VQ+EDFLex` Met / Async | `edflex_gvq` Met / Async | `protected_first` Met / Async |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for grp in (e3["tsn_geometry"], e3["impairments"]):
        for nm, m in grp.items():
            c = m["cem_bu4_hlg_edf_lex"]
            pv = m["cem_bu4_pure_vq"]
            nv = m["cem_bu4_novq_edf_lex"]
            ru = m["edflex_gvq_g1_h"]
            pf = m["protected_first_witness"]
            lines.append(
                f"| `{nm}` | {c['mean_sla_shortfall_mean']:.4f} ({c['all_slas_met_frac_mean']*100:.1f}%) / **{c['async_event_rate_mean']*100:.2f}%** | "
                f"{pv['all_slas_met_frac_mean']*100:.1f}% / {pv['async_event_rate_mean']*100:.2f}% | "
                f"{nv['all_slas_met_frac_mean']*100:.1f}% / {nv['async_event_rate_mean']*100:.2f}% | "
                f"{ru['all_slas_met_frac_mean']*100:.1f}% / {ru['async_event_rate_mean']*100:.2f}% | "
                f"{pf['all_slas_met_frac_mean']*100:.1f}% / {pf['async_event_rate_mean']*100:.2f}% |"
            )

    lines += [
        "",
        "## Suite E5-4: Optimality Gap (`Exact B&B` Greedy Gap `C_greedy` & Non-Causal 1-Batch Oracle Reference, `CERT3 [2064..2079]`)",
        "",
        f"- Pure online latency: Greedy `cem_bu4_greedy = {e4['greedy_us']:.1f} us/batch` vs Exact Branch-and-Bound `exact_bnb_bu4_edflex = {e4['exact_bnb_us']:.1f} us/batch` (**`{e4['bnb_slowdown']:.2f}x`** slower).",
        "",
        "| Policy | Deployable / Causal? | All-Met% | SF | Async% | W-UE% | P99 (ms) | PRB% |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for nm, tag in (
        ("protected_first_witness", "Yes (Causal Rule)"),
        ("edflex_gvq_g1_h", "Yes (Causal Rule)"),
        ("edflex_la_l3_h", "Yes (2-Step Lookahead)"),
        ("edflex_la_l1_h", "Yes (2-Step Lookahead)"),
        ("cem_bu4_greedy", "**Yes (Ours, Greedy Single-Pass)**"),
        ("exact_bnb_bu4_edflex", "Yes (Exact Per-Batch B&B)"),
        ("non_causal_1batch_oracle_ref", "**NO — Non-Causal Info Oracle**"),
        ("edf", "Yes (Unconstrained, Destroys SLA)"),
    ):
        r = e4["arms"][nm]
        lines.append(
            f"| `{nm}` | {tag} | {r['all_slas_met_frac_mean']*100:.1f}% | {r['mean_sla_shortfall_mean']:.4f} | "
            f"{r['async_event_rate_mean']*100:.2f}% | {r['async_worst_ue_mean']*100:.2f}% | "
            f"{r['p99_e2e_delay_ms_mean']:.2f} | {r['prb_utilization_mean']*100:.1f}% |"
        )

    lines += [
        "",
        "## Suite E5-5: Mechanism Dissection — `V_max` Trade-Off Curve & `vq_starvation` Ablation (`DEV [1000..1015]`, 5 Paired Seeds)",
        "",
        "| Variant | In-Dist Met% | In-Dist Async% | In-Dist W-UE% | In-Dist P99 | Tighten Met% | Fade Met% | VQ Causal (Unf / Comp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for vn in ("vmax_1_0", "vmax_2_0", "vmax_4_0_e37", "vmax_8_0", "vq_sla_only_v4"):
        r = e5["indist_3reg"][vn]
        rt = e5["ood_tighten"][vn]
        rf = e5["ood_fade"][vn]
        ca = e5["causal_dev"][vn]
        lines.append(
            f"| `{vn}` | {r['all_slas_met_frac_mean']*100:.1f}% | {r['async_event_rate_mean']*100:.2f}% ± {r['async_event_rate_std']*100:.2f}% | "
            f"{r['async_worst_ue_mean']*100:.2f}% | {r['p99_e2e_delay_ms_mean']:.2f} | "
            f"{rt['all_slas_met_frac_mean']*100:.1f}% | {rf['all_slas_met_frac_mean']*100:.1f}% | "
            f"{ca['vq_unfilt_mean']*100:.1f}% / {ca['vq_comp_mean']*100:.1f}% |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage E5 SCI Q1/Q2 Journal Extension Suite")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--i-confirm-approved-stage-e5-sci", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    if args.verify_only:
        h4 = verify_locked_artifacts()
        h41 = verify_e4_1_locks()
        print(f"[E5 preflight] OK: verified {len(h4)} E4 locks & {len(h41)} E4.1 locks (ZERO CERT3 access).", flush=True)
        return
    if not args.i_confirm_approved_stage_e5_sci:
        raise SystemExit("Refusing to run Stage E5 without --i-confirm-approved-stage-e5-sci.")
    run_stage_e5_sci(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
