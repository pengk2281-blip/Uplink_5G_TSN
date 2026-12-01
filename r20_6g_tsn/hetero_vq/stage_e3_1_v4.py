"""Stage E3.1: Strict Episode-Level Matched-Protection 10-Seed Study on Frozen v4.

Pre-registered successor to frozen Stage E3 (`hetero_vq_v4_stage_e3_20261125/`, untouched).
Directly resolves the Stage E3 operating-point confound (`All-Met = 83.8% < 85%` and `-14.1 pp`
below `cem_rl_no_vq = 97.9%`) by introducing a symmetric episode-level All-Met chance-constraint
dual multiplier (`lam_met`) + tighter expected shortfall tolerance (`sla_tol = 0.0005`) +
12-episode 4.0 s TRAIN [900..911] strict-compliance checkpoint selection for BOTH arms.

Hard Isolation Guarantees:
- Training rollouts: strictly TRAIN [0..899].
- Checkpoint selection: strictly TRAIN [900..911] (12 episodes = 4/regime; zero DEV access).
- Held-out evaluation: DEV [1000..1015] across 3 in-distribution + 4 OOD regimes.
- Blind confirmation split: CERT [2000..2999] remains HARD-LOCKED (`allow_cert=False`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    SeedSplitConfig,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.constrained_e2_v4 import (
    _run_regime_episode,
    run_same_state_vq_intervention,
)
from r20_6g_tsn.hetero_vq.env import EpisodeResult, run_episode
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES, _aggregate
from r20_6g_tsn.hetero_vq.stage_e3_v4 import (
    E3_SEEDS_10,
    IN_DIST_REGIMES,
    OOD_REGIMES,
    _benchmark_latency_us,
    _mean_std,
    build_e3_non_learning_baselines,
    exact_paired_stats,
    make_ood_config_and_sinr,
)
from r20_6g_tsn.hetero_vq.vq_rl import VQGuidedNeuralPolicy, num_policy_params


E3_1_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_1_20261125")


@dataclass(frozen=True)
class StrictPrimalDualConfig:
    generations: int = 28
    pop_size: int = 16  # 8 antithetic CRN pairs
    elite_frac: float = 0.25
    train_episode_ms: int = 2_000
    val_episode_ms: int = 4_000  # 800 batches on TRAIN [900..911] for tighter DEV generalization
    init_sigma: float = 0.42
    min_sigma: float = 0.055
    lr_mean: float = 0.60
    # Dual constraint 1: expected per-UE SLA shortfall
    sla_tol: float = 0.0005
    lambda_init: float = 3.0
    lambda_lr: float = 8.0
    lambda_min: float = 1.5
    lambda_max: float = 24.0
    # Dual constraint 2: episode-level All-SLAs-Met chance constraint
    miss_tol: float = 0.02
    lam_met_init: float = 0.10
    lam_met_lr: float = 0.14
    lam_met_min: float = 0.02
    lam_met_max: float = 0.65
    # Primary multi-service reward weights
    fair_weight: float = 0.20
    prb_cost_weight: float = 0.03
    # Lexicographic TRAIN [900..911] (12 episodes) checkpoint selection thresholds
    val_strict_perfect: float = 0.999  # Tier 1: 12/12 = 100% on 4.0 s TRAIN val (prevents winner's curse)
    val_strict_all_met: float = 0.916  # Tier 2: >= 11/12 = 91.67% on 4.0 s TRAIN val
    val_strict_sf: float = 0.0020
    val_s0_sf: float = 0.0050


def _strict_primal_score(
    res: EpisodeResult,
    lam_sla: float,
    lam_met: float,
    pcfg: StrictPrimalDualConfig,
) -> float:
    """Joint expected-shortfall + episode-level All-Met Lagrangian score."""
    excess_sf = max(0.0, res.sla_shortfall_sum - 0.5 * pcfg.sla_tol)
    miss_ep = 0.0 if res.all_protected_slas_met else 1.0
    return (
        res.class_timely_rate["async_event"]
        + pcfg.fair_weight * res.class_worst_ue_rate["async_event"]
        - lam_sla * res.sla_shortfall_sum
        - 2.0 * lam_sla * (excess_sf ** 2)
        - lam_met * miss_ep
        - pcfg.prb_cost_weight * res.prb_utilization
    )


def train_cem_e3_1_seed(
    seed: int,
    ablation_mode: str,
    pcfg: StrictPrimalDualConfig,
    seed_cfg: SeedSplitConfig,
) -> Tuple[VQGuidedNeuralPolicy, List[dict], dict]:
    """Train one strict-protection CEM-ES seed strictly on TRAIN [0..911]."""
    use_vq = ablation_mode != "no_vq"
    dim = num_policy_params()
    ns = f"e3_1_cem_s{seed}_{ablation_mode}"
    train_cfg = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=pcfg.val_episode_ms * MS)

    mean = [0.08 * keyed_normal(ns, 0, "init", d) for d in range(dim)]
    mean[-2] = -0.55
    sigma = [pcfg.init_sigma] * dim
    lam_sla = pcfg.lambda_init
    lam_met = pcfg.lam_met_init

    n_elite = max(2, int(round(pcfg.pop_size * pcfg.elite_frac)))
    half_pop = pcfg.pop_size // 2
    history: List[dict] = []
    val_records: List[dict] = []

    # 12 strictly held-out TRAIN validation episodes (4 per regime, disjoint from [0..899])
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
            pol = VQGuidedNeuralPolicy(cand, use_vq=use_vq, ablation_mode=ablation_mode)
            objs, sfs, misses, asys = [], [], [], []
            for ep_id, rg in gen_tasks:
                r = _run_regime_episode("train", ep_id, rg, train_cfg, pol, seed_cfg)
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
            mean_pol = VQGuidedNeuralPolicy(mean, use_vq=use_vq, ablation_mode=ablation_mode)
            v_sfs, v_mets, v_asys, v_wues = [], [], [], []
            for v_ep, v_rg in val_pairs:
                rv = _run_regime_episode("train", v_ep, v_rg, val_cfg, mean_pol, seed_cfg)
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
                "theta": list(mean),
            })
            val_info = {
                "val_sf_3reg": round(m_sf, 5),
                "val_all_met_3reg": round(m_met, 4),
                "val_async_3reg": round(m_asy, 5),
                "val_worst_ue_3reg": round(m_wue, 5),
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

    # Symmetric lexicographic strict-compliance selection strictly on TRAIN [900..911]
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

    pname = f"e3_1_cem_{'vq_rl' if ablation_mode == 'full' else ablation_mode}_s{seed}"
    pol = VQGuidedNeuralPolicy(chosen["theta"], use_vq=use_vq, name=pname, ablation_mode=ablation_mode)
    meta = {
        "seed": seed,
        "algo": "cem_strict_primal_dual",
        "ablation_mode": ablation_mode,
        "selected_gen": chosen["gen"],
        "selection_tier": sel_tier,
        "train_val_sf_3reg": round(chosen["val_sf"], 5),
        "train_val_all_met_3reg": round(chosen["val_all_met"], 4),
        "train_val_async_3reg": round(chosen["val_async"], 5),
        "train_val_worst_ue_3reg": round(chosen["val_wue"], 5),
        "final_lam_sla": round(lam_sla, 4),
        "final_lam_met": round(lam_met, 4),
    }
    return pol, history, meta


def _train_worker(args: Tuple[int, str, StrictPrimalDualConfig, SeedSplitConfig]) -> Tuple[int, str, List[float], str, List[dict], dict]:
    sd, mode, pcfg, seed_cfg = args
    t0 = time.perf_counter()
    pol, hist, meta = train_cem_e3_1_seed(sd, mode, pcfg, seed_cfg)
    meta["train_wall_seconds"] = round(time.perf_counter() - t0, 2)
    return sd, mode, list(pol.theta), pol.name, hist, meta


def _eval_indist_worker(args: Tuple[str, int, object, CellConfig, SeedSplitConfig]) -> Tuple[str, int, dict]:
    arm, sd, pol, cfg, seed_cfg = args
    by_rg: Dict[str, dict] = {}
    for rg in IN_DIST_REGIMES:
        eps = [_run_regime_episode("dev", ep, rg, cfg, pol, seed_cfg) for ep in DEV_EPISODES]  # type: ignore[arg-type]
        by_rg[rg] = _aggregate(eps, cfg.total_batches)
    return arm, sd, by_rg


def _eval_ood_worker(args: Tuple[str, int, object, CellConfig, SeedSplitConfig]) -> Tuple[str, int, dict]:
    arm, sd, pol, base_cfg, seed_cfg = args
    by_rg: Dict[str, dict] = {}
    for rg in OOD_REGIMES:
        ood_cfg, sinr_off = make_ood_config_and_sinr(rg, base_cfg)
        eps = [
            run_episode(
                split="dev",
                episode_id=ep,
                cfg=ood_cfg,
                policy=pol,  # type: ignore[arg-type]
                seed_cfg=seed_cfg,
                allow_cert=False,
                sinr_offset_db=sinr_off,
            )
            for ep in DEV_EPISODES
        ]
        by_rg[rg] = _aggregate(eps, ood_cfg.total_batches)
    return arm, sd, by_rg


def _avg_multidim_3reg(by_rg: Dict[str, dict]) -> dict:
    n = float(len(IN_DIST_REGIMES))
    return {
        "mean_sla_shortfall": sum(by_rg[r]["mean_sla_shortfall"] for r in IN_DIST_REGIMES) / n,
        "all_slas_met_frac": sum(by_rg[r]["all_slas_met_frac"] for r in IN_DIST_REGIMES) / n,
        "motion_plc_rate": sum(by_rg[r]["motion_plc_rate"] for r in IN_DIST_REGIMES) / n,
        "motion_plc_worst_ue": sum(by_rg[r]["motion_plc_worst_ue"] for r in IN_DIST_REGIMES) / n,
        "vision_sensor_rate": sum(by_rg[r]["vision_sensor_rate"] for r in IN_DIST_REGIMES) / n,
        "vision_sensor_worst_ue": sum(by_rg[r]["vision_sensor_worst_ue"] for r in IN_DIST_REGIMES) / n,
        "async_event_rate": sum(by_rg[r]["async_event_rate"] for r in IN_DIST_REGIMES) / n,
        "async_worst_ue": sum(by_rg[r]["async_event_worst_ue"] for r in IN_DIST_REGIMES) / n,
        "overall_timely_rate": sum(by_rg[r]["overall_timely_rate"] for r in IN_DIST_REGIMES) / n,
        "mean_e2e_delay_ms": sum(by_rg[r]["mean_e2e_delay_ms"] for r in IN_DIST_REGIMES) / n,
        "p99_e2e_delay_ms": sum(by_rg[r]["p99_e2e_delay_ms"] for r in IN_DIST_REGIMES) / n,
        "mean_expired_kb": sum(by_rg[r]["mean_expired_ip_bytes"] for r in IN_DIST_REGIMES) / (n * 1024.0),
        "gate_flips": sum(by_rg[r]["mean_tsn_gate_flips"] for r in IN_DIST_REGIMES) / n,
        "prb_utilization": sum(by_rg[r]["prb_utilization"] for r in IN_DIST_REGIMES) / n,
    }


def _write_e3_1_protocol(out_dir: Path, pcfg: StrictPrimalDualConfig) -> Path:
    path = out_dir / "PROTOCOL.md"
    text = f"""# Stage E3.1 Pre-Registered Strict Matched-Protection Protocol (`{out_dir.name}`)

## 1. Scientific Motivation & Relation to Frozen Stage E3
- Frozen Stage E3 (`hetero_vq_v4_stage_e3_20261125/`, untouched) verified significant axial async/fairness gains for `cem_vq_rl` (`+5.79 pp`, `p=0.01367`), PPO replication (`+4.78 pp`, `5/5`), and causal VQ interventions, **but failed `E3-G1` (`All-Met = 83.8% < 85%`, `-14.1 pp` below `cem_rl_no_vq = 97.9%`) and `E3-G3` (no OOD protection advantage; weaker protection under `2x` async storm)**.
- Stage E3.1 locks the **strict episode-level protection definition** (`All-Met >= 90.0%` AND `mean_sla_shortfall <= 0.005` on 3-regime `DEV [1000..1015]`) and narrows the OOD claim strictly to **zero-retraining OOD async adaptability** (explicitly NOT claiming OOD protection resilience; `ood_sla_tighten` and `ood_async_storm_2x` are reported transparently as protection boundary stress tests).

## 2. Frozen Scenario, Symmetric Optimization & Data Isolation
- **Scenario**: Frozen `v4` (`make_v4_cell_config()`, identical to `hetero_vq_v4_spec_20261124`).
- **Symmetric Primal-Dual Optimization (identical for `cem_vq_rl` and `cem_rl_no_vq`)**:
  - `N=10` independent seeds `{list(E3_SEEDS_10)}`, `{num_policy_params()}`-param equivariant MLP, `{pcfg.generations}` gens × `{pcfg.pop_size}` antithetic CRN candidates.
  - Joint dual constraints on `TRAIN [0..899]`:
    1. Expected shortfall multiplier `lam_sla` (`sla_tol={pcfg.sla_tol}`, `init={pcfg.lambda_init}`, `lr={pcfg.lambda_lr}`, `range=[{pcfg.lambda_min}, {pcfg.lambda_max}]`).
    2. Episode-level `All-Met` chance-constraint multiplier `lam_met` (`miss_tol={pcfg.miss_tol}`, `init={pcfg.lam_met_init}`, `lr={pcfg.lam_met_lr}`, `range=[{pcfg.lam_met_min}, {pcfg.lam_met_max}]`).
  - `fair_weight={pcfg.fair_weight}`, `prb_cost_weight={pcfg.prb_cost_weight}`.
  - Symmetric lexicographic checkpoint selection strictly on `TRAIN [900..911]` (`12` episodes × `{pcfg.val_episode_ms} ms` = 4/regime at gens `15,19,21,23,25,27`; zero `DEV` access): Tier 1 prefers `12/12 = 100%` (`val_all_met >= {pcfg.val_strict_perfect}`, `val_sf == 0`) to prevent checkpoint winner's curse; Tier 2 falls back to `>= 11/12 = 91.7%` (`val_all_met >= {pcfg.val_strict_all_met}`, `val_sf <= {pcfg.val_strict_sf}`).
- **Held-Out Evaluation**: `DEV [1000..1015]` (`16` episodes × `5.0 s`) across `3` in-distribution regimes + `4` unseen OOD regimes.
- **Blind Confirmation Split**: **`CERT [2000..2999]` remains HARD-LOCKED (`allow_cert=False`).**

## 3. Pre-Registered Stage E3.1 Advancement Gates (Required to Unlock One-Shot Stage E4 `CERT`)
- **`E3.1-G1` (Strict Matched-Protection Dominance over Non-Learning Baselines on `DEV`)**:
  - 10-seed `cem_vq_rl` achieves **`All-Met >= 90.0%`** AND **`mean_sla_shortfall <= 0.005`** on 3-regime `DEV`, AND significantly beats BOTH strict-protection non-learning baselines `gate_vq_g4` (`91.7%` All-Met, `60.49%` Async) and `gate_vq_pack_p3` (`97.9%` All-Met, `63.74%` Async, `21.24%` W-UE) on `async_event` rate (`mean_diff > 0`, `exact_perm_p < 0.01`), while also strictly beating `gate_vq_pack_p3` on `async_worst_ue` (`exact_perm_p < 0.01`).
- **`E3.1-G2` (Strict Matched-Protection 10-Seed VQ Increment: `cem_vq_rl` vs `cem_rl_no_vq`)**:
  - BOTH 10-seed `cem_vq_rl` and `cem_rl_no_vq` satisfy **`All-Met >= 90.0%`** AND **`mean_sla_shortfall <= 0.005`** (eliminating the working-point confound), AND `cem_vq_rl` achieves statistically significant positive gain on 3-regime `async_event` rate (`mean_diff > 0`, `exact_perm_p < 0.05`) AND positive gain on `async_worst_ue` (`mean_diff > 0`).
- **`E3.1-G3` (Narrowed OOD Async Adaptability & 10-Seed Causal Attribution)**:
  - On BOTH `ood_severe_fade (-3.5 dB)` AND `ood_sla_relax (90%->80%)`, 10-seed `cem_vq_rl` beats `cem_rl_no_vq` on `async_event` rate (`mean_diff > 0`, `exact_perm_p < 0.05`) with `SF <= 0.010` (`ood_severe_fade`) and `SF <= 0.005` (`ood_sla_relax`);
  - Frozen-weight VQ zeroing degrades 3-regime `mean_sla_shortfall` on `10/10` seeds (`exact_perm_p < 0.01`), AND same-state VQ injection promotes protected UEs in `>= 60%` of contested states.
- **`Ready for Stage E4 (CERT)`** = `E3.1-G1 AND E3.1-G2 AND E3.1-G3` (no post-hoc threshold lowering).
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def run_train_smoke(max_workers: int = 2) -> None:
    """Quick 1-seed TRAIN-only smoke check (zero DEV access) to verify dual dynamics."""
    t0 = time.perf_counter()
    seed_cfg = SeedSplitConfig()
    pcfg = StrictPrimalDualConfig()
    jobs = [(11, "full", pcfg, seed_cfg), (11, "no_vq", pcfg, seed_cfg)]
    print("[E3.1 smoke] Starting 1-seed (seed=11) TRAIN-only check for full vs no_vq...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_train_worker, j): j for j in jobs}
        for fut in as_completed(futs):
            sd, mode, _, pname, hist, meta = fut.result()
            print(
                f"[E3.1 smoke] {pname} finished in {meta['train_wall_seconds']}s | "
                f"tier={meta['selection_tier']} gen={meta['selected_gen']} | "
                f"TRAIN-val All-Met={meta['train_val_all_met_3reg']*100:.1f}% "
                f"SF={meta['train_val_sf_3reg']:.5f} "
                f"Async={meta['train_val_async_3reg']*100:.2f}% "
                f"WUE={meta['train_val_worst_ue_3reg']*100:.2f}% | "
                f"lam_sla={meta['final_lam_sla']} lam_met={meta['final_lam_met']}",
                flush=True,
            )
            val_trace = [
                f"g{h['generation']}:met={h['val_all_met_3reg']*100:.0f}%,sf={h['val_sf_3reg']:.4f},as={h['val_async_3reg']*100:.1f}%"
                for h in hist
                if "val_sf_3reg" in h
            ]
            print(f"  val trace: {' | '.join(val_trace)}", flush=True)
    print(f"[E3.1 smoke] Total wall time: {time.perf_counter() - t0:.2f}s (ZERO DEV access).", flush=True)


def run_stage_e3_1(out_dir: Path = E3_1_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    pcfg = StrictPrimalDualConfig()

    # 1. Freeze pre-registered protocol & hashes BEFORE any training or evaluation
    proto_path = _write_e3_1_protocol(out_dir, pcfg)
    reg = {
        "stage": "Stage_E3_1_v4_strict_matched_protection",
        "artifact_id": out_dir.name,
        "predecessor_frozen_artifact": "hetero_vq_v4_stage_e3_20261125",
        "protocol_sha256": sha256_file(proto_path),
        "code_sha256": {
            name: sha256_file(Path("r20_6g_tsn/hetero_vq") / name)
            for name in ("config.py", "physics.py", "vq_ledger.py", "env.py", "vq_rl.py", "stage_e3_v4.py", "stage_e3_1_v4.py")
        },
        "v4_cell_config": cfg.to_dict(),
        "strict_primal_dual_config": asdict(pcfg),
        "seeds_10": list(E3_SEEDS_10),
        "cert_locked": True,
    }
    write_json(out_dir / "registration.json", reg)
    print(f"[E3.1] Protocol & registration frozen in {out_dir}", flush=True)

    # 2. Parallel 10-seed training (20 runs: 10 cem_vq_rl + 10 cem_rl_no_vq) strictly on TRAIN [0..911]
    t_tr0 = time.perf_counter()
    train_jobs = [(sd, mode, pcfg, seed_cfg) for sd in E3_SEEDS_10 for mode in ("full", "no_vq")]
    ckpts: Dict[str, Dict[str, List[float]]] = {"cem_vq_rl": {}, "cem_rl_no_vq": {}}
    metas: Dict[str, Dict[str, dict]] = {"cem_vq_rl": {}, "cem_rl_no_vq": {}}
    curves: Dict[str, Dict[str, List[dict]]] = {"cem_vq_rl": {}, "cem_rl_no_vq": {}}

    done_cnt = 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_train_worker, j): j for j in train_jobs}
        for fut in as_completed(futs):
            sd, mode, theta, pname, hist, meta = fut.result()
            key = "cem_vq_rl" if mode == "full" else "cem_rl_no_vq"
            ckpts[key][str(sd)] = theta
            metas[key][str(sd)] = meta
            curves[key][str(sd)] = hist
            done_cnt += 1
            print(
                f"[E3.1 train {done_cnt:02d}/{len(train_jobs)}] {pname} ({meta['train_wall_seconds']}s) | "
                f"tier={meta['selection_tier']} g={meta['selected_gen']} | "
                f"TRAIN-val Met={meta['train_val_all_met_3reg']*100:.1f}% SF={meta['train_val_sf_3reg']:.4f} "
                f"Async={meta['train_val_async_3reg']*100:.2f}% | lam=({meta['final_lam_sla']},{meta['final_lam_met']})",
                flush=True,
            )

    t_train_s = time.perf_counter() - t_tr0
    write_json(out_dir / "e3_1_checkpoints.json", {
        "checkpoints": ckpts,
        "train_meta": metas,
        "train_seconds": round(t_train_s, 3),
    })
    write_json(out_dir / "e3_1_learning_curves.json", curves)
    print(f"[E3.1] Training completed in {t_train_s:.1f}s. Starting held-out DEV evaluation...", flush=True)

    # 3. Held-out DEV [1000..1015] in-distribution evaluation (11 baselines + 10-seed vq/no_vq/zeroed)
    t_ev0 = time.perf_counter()
    ind_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = []
    for base_pol in build_e3_non_learning_baselines():
        ind_jobs.append((base_pol.name, -1, base_pol, cfg, seed_cfg))  # type: ignore[attr-defined]
    for sd in E3_SEEDS_10:
        ind_jobs.append(("cem_vq_rl", sd, VQGuidedNeuralPolicy(ckpts["cem_vq_rl"][str(sd)], True, f"e3_1_vq_s{sd}", "full"), cfg, seed_cfg))
        ind_jobs.append(("cem_rl_no_vq", sd, VQGuidedNeuralPolicy(ckpts["cem_rl_no_vq"][str(sd)], False, f"e3_1_nv_s{sd}", "no_vq"), cfg, seed_cfg))
        ind_jobs.append(("cem_vq_rl_zeroed", sd, VQGuidedNeuralPolicy(ckpts["cem_vq_rl"][str(sd)], False, f"e3_1_zr_s{sd}", "no_vq"), cfg, seed_cfg))

    raw_dev: Dict[str, Dict[str, dict]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, by_rg in pool.map(_eval_indist_worker, ind_jobs):
            raw_dev.setdefault(arm, {})[str(sd)] = {
                "three_regime": _avg_multidim_3reg(by_rg),
                "by_regime": by_rg,
            }
    t_ind_s = time.perf_counter() - t_ev0
    print(f"[E3.1] Held-out DEV in-distribution eval finished in {t_ind_s:.1f}s. Starting 4-regime OOD eval...", flush=True)

    # 4. Held-out DEV [1000..1015] 4-regime OOD evaluation (zero retraining)
    t_ood0 = time.perf_counter()
    ood_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = []
    for base_pol in build_e3_non_learning_baselines():
        ood_jobs.append((base_pol.name, -1, base_pol, cfg, seed_cfg))  # type: ignore[attr-defined]
    for sd in E3_SEEDS_10:
        ood_jobs.append(("cem_vq_rl", sd, VQGuidedNeuralPolicy(ckpts["cem_vq_rl"][str(sd)], True, f"e3_1_vq_s{sd}", "full"), cfg, seed_cfg))
        ood_jobs.append(("cem_rl_no_vq", sd, VQGuidedNeuralPolicy(ckpts["cem_rl_no_vq"][str(sd)], False, f"e3_1_nv_s{sd}", "no_vq"), cfg, seed_cfg))

    raw_ood: Dict[str, Dict[str, dict]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, by_rg in pool.map(_eval_ood_worker, ood_jobs):
            raw_ood.setdefault(arm, {})[str(sd)] = by_rg
    t_ood_s = time.perf_counter() - t_ood0
    print(f"[E3.1] Held-out DEV 4-regime OOD eval finished in {t_ood_s:.1f}s. Running causal intervention & latency...", flush=True)

    # 5. 10-seed same-state counterfactual VQ intervention & pure decision latency benchmark
    vq_pols = [VQGuidedNeuralPolicy(ckpts["cem_vq_rl"][str(sd)], True, f"e3_1_vq_s{sd}", "full") for sd in E3_SEEDS_10]
    same_state_inv = run_same_state_vq_intervention(vq_pols, cfg)
    lat_us = _benchmark_latency_us(cfg, vq_pols[0])

    # 6. Aggregate full multi-dimensional stats & exact paired permutation tests
    metric_keys = (
        "mean_sla_shortfall",
        "all_slas_met_frac",
        "motion_plc_rate",
        "motion_plc_worst_ue",
        "vision_sensor_rate",
        "vision_sensor_worst_ue",
        "async_event_rate",
        "async_worst_ue",
        "overall_timely_rate",
        "mean_e2e_delay_ms",
        "p99_e2e_delay_ms",
        "mean_expired_kb",
        "gate_flips",
        "prb_utilization",
    )
    arm_summary: Dict[str, dict] = {}
    for arm, sd_map in raw_dev.items():
        recs = list(sd_map.values())
        arm_summary[arm] = {}
        for k in metric_keys:
            m, s = _mean_std([r["three_regime"][k] for r in recs])
            arm_summary[arm][f"{k}_mean"] = round(m, 5)
            arm_summary[arm][f"{k}_std"] = round(s, 5)

    def _s10(arm: str, key: str) -> List[float]:
        return [raw_dev[arm][str(sd)]["three_regime"][key] for sd in E3_SEEDS_10]

    paired_ind = {
        "cem_vq_vs_novq_async_10seed": exact_paired_stats(_s10("cem_vq_rl", "async_event_rate"), _s10("cem_rl_no_vq", "async_event_rate")),
        "cem_vq_vs_novq_wue_10seed": exact_paired_stats(_s10("cem_vq_rl", "async_worst_ue"), _s10("cem_rl_no_vq", "async_worst_ue")),
        "cem_vq_vs_novq_all_met_10seed": exact_paired_stats(_s10("cem_vq_rl", "all_slas_met_frac"), _s10("cem_rl_no_vq", "all_slas_met_frac")),
        "cem_vq_vs_novq_shortfall_10seed": exact_paired_stats(_s10("cem_vq_rl", "mean_sla_shortfall"), _s10("cem_rl_no_vq", "mean_sla_shortfall")),
        "cem_vq_vs_novq_overall_10seed": exact_paired_stats(_s10("cem_vq_rl", "overall_timely_rate"), _s10("cem_rl_no_vq", "overall_timely_rate")),
        "cem_vq_vs_novq_expired_kb_10seed": exact_paired_stats(_s10("cem_vq_rl", "mean_expired_kb"), _s10("cem_rl_no_vq", "mean_expired_kb")),
        "cem_vq_vs_novq_p99_ms_10seed": exact_paired_stats(_s10("cem_vq_rl", "p99_e2e_delay_ms"), _s10("cem_rl_no_vq", "p99_e2e_delay_ms")),
        "cem_zeroed_vs_vq_shortfall_10seed": exact_paired_stats(_s10("cem_vq_rl_zeroed", "mean_sla_shortfall"), _s10("cem_vq_rl", "mean_sla_shortfall")),
        "cem_zeroed_vs_vq_all_met_10seed": exact_paired_stats(_s10("cem_vq_rl_zeroed", "all_slas_met_frac"), _s10("cem_vq_rl", "all_slas_met_frac")),
        "cem_vq_vs_gate_vq_g4_async_10seed": exact_paired_stats(_s10("cem_vq_rl", "async_event_rate"), [arm_summary["gate_vq_g4"]["async_event_rate_mean"]] * len(E3_SEEDS_10)),
        "cem_vq_vs_gate_vq_g4_wue_10seed": exact_paired_stats(_s10("cem_vq_rl", "async_worst_ue"), [arm_summary["gate_vq_g4"]["async_worst_ue_mean"]] * len(E3_SEEDS_10)),
        "cem_vq_vs_gate_vq_pack_p3_async_10seed": exact_paired_stats(_s10("cem_vq_rl", "async_event_rate"), [arm_summary["gate_vq_pack_p3"]["async_event_rate_mean"]] * len(E3_SEEDS_10)),
        "cem_vq_vs_gate_vq_pack_p3_wue_10seed": exact_paired_stats(_s10("cem_vq_rl", "async_worst_ue"), [arm_summary["gate_vq_pack_p3"]["async_worst_ue_mean"]] * len(E3_SEEDS_10)),
        "cem_vq_vs_gate_vq_g3_async_10seed": exact_paired_stats(_s10("cem_vq_rl", "async_event_rate"), [arm_summary["gate_vq_g3"]["async_event_rate_mean"]] * len(E3_SEEDS_10)),
        "cem_vq_vs_lookahead_l3_async_10seed": exact_paired_stats(_s10("cem_vq_rl", "async_event_rate"), [arm_summary["lookahead_l3"]["async_event_rate_mean"]] * len(E3_SEEDS_10)),
    }

    ood_summary: Dict[str, Dict[str, dict]] = {rg: {} for rg in OOD_REGIMES}
    for rg in OOD_REGIMES:
        for arm, sd_map in raw_ood.items():
            recs = [v[rg] for v in sd_map.values()]
            ood_summary[rg][arm] = {}
            for k in (
                "mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "vision_sensor_rate",
                "async_event_rate", "async_event_worst_ue", "overall_timely_rate", "prb_utilization",
            ):
                m, s = _mean_std([r[k] for r in recs])
                ood_summary[rg][arm][f"{k}_mean"] = round(m, 5)
                ood_summary[rg][arm][f"{k}_std"] = round(s, 5)

    ood_paired: Dict[str, dict] = {}
    for rg in OOD_REGIMES:
        vq_sf = [raw_ood["cem_vq_rl"][str(sd)][rg]["mean_sla_shortfall"] for sd in E3_SEEDS_10]
        nv_sf = [raw_ood["cem_rl_no_vq"][str(sd)][rg]["mean_sla_shortfall"] for sd in E3_SEEDS_10]
        vq_mt = [raw_ood["cem_vq_rl"][str(sd)][rg]["all_slas_met_frac"] for sd in E3_SEEDS_10]
        nv_mt = [raw_ood["cem_rl_no_vq"][str(sd)][rg]["all_slas_met_frac"] for sd in E3_SEEDS_10]
        vq_as = [raw_ood["cem_vq_rl"][str(sd)][rg]["async_event_rate"] for sd in E3_SEEDS_10]
        nv_as = [raw_ood["cem_rl_no_vq"][str(sd)][rg]["async_event_rate"] for sd in E3_SEEDS_10]
        vq_wu = [raw_ood["cem_vq_rl"][str(sd)][rg]["async_event_worst_ue"] for sd in E3_SEEDS_10]
        nv_wu = [raw_ood["cem_rl_no_vq"][str(sd)][rg]["async_event_worst_ue"] for sd in E3_SEEDS_10]
        ood_paired[rg] = {
            "cem_vq_vs_novq_shortfall": exact_paired_stats(vq_sf, nv_sf),
            "cem_vq_vs_novq_all_met": exact_paired_stats(vq_mt, nv_mt),
            "cem_vq_vs_novq_async": exact_paired_stats(vq_as, nv_as),
            "cem_vq_vs_novq_wue": exact_paired_stats(vq_wu, nv_wu),
        }

    # 7. Evaluate Pre-Registered Stage E3.1 Gates (ZERO post-hoc adjustments)
    vq_s = arm_summary["cem_vq_rl"]
    nv_s = arm_summary["cem_rl_no_vq"]

    g1_strict_prot = (
        vq_s["all_slas_met_frac_mean"] >= 0.90
        and vq_s["mean_sla_shortfall_mean"] <= 0.005
    )
    g1_beats_g4 = (
        paired_ind["cem_vq_vs_gate_vq_g4_async_10seed"]["mean_diff"] > 0.0
        and paired_ind["cem_vq_vs_gate_vq_g4_async_10seed"]["exact_perm_p"] < 0.01
    )
    g1_beats_pack = (
        paired_ind["cem_vq_vs_gate_vq_pack_p3_async_10seed"]["mean_diff"] > 0.0
        and paired_ind["cem_vq_vs_gate_vq_pack_p3_async_10seed"]["exact_perm_p"] < 0.01
        and paired_ind["cem_vq_vs_gate_vq_pack_p3_wue_10seed"]["mean_diff"] > 0.0
        and paired_ind["cem_vq_vs_gate_vq_pack_p3_wue_10seed"]["exact_perm_p"] < 0.01
    )
    g1_ok = bool(g1_strict_prot and g1_beats_g4 and g1_beats_pack)

    g2_both_strict = (
        g1_strict_prot
        and nv_s["all_slas_met_frac_mean"] >= 0.90
        and nv_s["mean_sla_shortfall_mean"] <= 0.005
    )
    g2_vq_async_sig = (
        paired_ind["cem_vq_vs_novq_async_10seed"]["mean_diff"] > 0.0
        and paired_ind["cem_vq_vs_novq_async_10seed"]["exact_perm_p"] < 0.05
        and paired_ind["cem_vq_vs_novq_wue_10seed"]["mean_diff"] > 0.0
    )
    g2_ok = bool(g2_both_strict and g2_vq_async_sig)

    g3_ood_fade = (
        ood_paired["ood_severe_fade"]["cem_vq_vs_novq_async"]["mean_diff"] > 0.0
        and ood_paired["ood_severe_fade"]["cem_vq_vs_novq_async"]["exact_perm_p"] < 0.05
        and ood_summary["ood_severe_fade"]["cem_vq_rl"]["mean_sla_shortfall_mean"] <= 0.010
    )
    g3_ood_relax = (
        ood_paired["ood_sla_relax"]["cem_vq_vs_novq_async"]["mean_diff"] > 0.0
        and ood_paired["ood_sla_relax"]["cem_vq_vs_novq_async"]["exact_perm_p"] < 0.05
        and ood_summary["ood_sla_relax"]["cem_vq_rl"]["mean_sla_shortfall_mean"] <= 0.005
    )
    g3_causal = (
        paired_ind["cem_zeroed_vs_vq_shortfall_10seed"]["wins"] == len(E3_SEEDS_10)
        and paired_ind["cem_zeroed_vs_vq_shortfall_10seed"]["exact_perm_p"] < 0.01
        and same_state_inv["mean_prot_promoted_rate"] >= 0.60
    )
    g3_ok = bool(g3_ood_fade and g3_ood_relax and g3_causal)

    # Save CSVs & unified JSON + Markdown report
    per_seed_rows: List[dict] = []
    for arm in ("cem_vq_rl", "cem_rl_no_vq", "cem_vq_rl_zeroed"):
        for sd in E3_SEEDS_10:
            row = {"arm": arm, "seed": sd}
            row.update({k: round(v, 5) for k, v in raw_dev[arm][str(sd)]["three_regime"].items()})
            per_seed_rows.append(row)
    with (out_dir / "dev_per_seed_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)

    summary = {
        "artifact_id": out_dir.name,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "train_seconds": round(t_train_s, 3),
        "dev_indist_seconds": round(t_ind_s, 3),
        "dev_ood_seconds": round(t_ood_s, 3),
        "cert_locked": True,
        "e3_1_gates": {
            "E3_1_G1_strict_protection_beats_baselines": g1_ok,
            "E3_1_G1_strict_prot_met90_sf005": g1_strict_prot,
            "E3_1_G1_beats_gate_vq_g4": g1_beats_g4,
            "E3_1_G1_beats_gate_vq_pack_p3": g1_beats_pack,
            "E3_1_G2_matched_strict_vq_ablation_sig": g2_ok,
            "E3_1_G2_both_arms_strict_prot": g2_both_strict,
            "E3_1_G2_vq_async_sig_and_wue_pos": g2_vq_async_sig,
            "E3_1_G3_ood_async_adapt_and_causal": g3_ok,
            "E3_1_G3_ood_severe_fade_async_sig": g3_ood_fade,
            "E3_1_G3_ood_sla_relax_async_sig": g3_ood_relax,
            "E3_1_G3_causal_zeroing_and_injection": g3_causal,
            "ready_for_stage_e4_cert": bool(g1_ok and g2_ok and g3_ok),
        },
        "arm_summary_3reg": arm_summary,
        "paired_indist_10seed": paired_ind,
        "ood_summary": ood_summary,
        "ood_paired_10seed": ood_paired,
        "same_state_intervention_cem_10seed": same_state_inv,
        "pure_decision_latency_us": lat_us,
        "train_meta": metas,
        "raw_dev": raw_dev,
        "raw_ood": raw_ood,
    }
    write_json(out_dir / "summary.json", summary)
    _write_e3_1_report(out_dir / "REPORT.md", summary)

    g = summary["e3_1_gates"]
    print(
        f"[E3.1] DONE in {summary['elapsed_seconds']}s | "
        f"G1={g['E3_1_G1_strict_protection_beats_baselines']} "
        f"G2={g['E3_1_G2_matched_strict_vq_ablation_sig']} "
        f"G3={g['E3_1_G3_ood_async_adapt_and_causal']} | "
        f"Ready_for_E4={g['ready_for_stage_e4_cert']}",
        flush=True,
    )
    return summary


def _write_e3_1_report(path: Path, s: dict) -> None:
    g = s["e3_1_gates"]
    a = s["arm_summary_3reg"]
    p = s["paired_indist_10seed"]
    os_ = s["ood_summary"]
    op = s["ood_paired_10seed"]
    inv = s["same_state_intervention_cem_10seed"]
    lat = s["pure_decision_latency_us"]

    lines = [
        f"# Stage E3.1 Strict Matched-Protection 10-Seed Report (`{s['artifact_id']}`)",
        "",
        f"- **Elapsed Time**: `{s['elapsed_seconds']} s` (Train 20 policies: `{s['train_seconds']} s`; DEV in-dist: `{s['dev_indist_seconds']} s`; DEV OOD: `{s['dev_ood_seconds']} s`)",
        f"- **Data Isolation**: Trained & selected strictly on `TRAIN [0..911]`; evaluated on held-out `DEV [1000..1015]`; **`CERT [2000..2999]` LOCKED (`allow_cert=False`)**",
        f"- **Gate E3.1-G1 (Strict `All-Met>=90% & SF<=0.005` + Beats `gate_vq_g4` & `gate_vq_pack_p3`, `p<0.01`)**: **`{g['E3_1_G1_strict_protection_beats_baselines']}`**",
        f"- **Gate E3.1-G2 (Matched Strict-Protection 10-Seed VQ Ablation `cem_vq_rl` vs `cem_rl_no_vq`, `p<0.05`)**: **`{g['E3_1_G2_matched_strict_vq_ablation_sig']}`**",
        f"- **Gate E3.1-G3 (Narrowed OOD Async Adaptability + 10-Seed Causal Attribution)**: **`{g['E3_1_G3_ood_async_adapt_and_causal']}`**",
        f"- **Ready to Unlock One-Shot Stage E4 `CERT [2000..2999]`**: **`{g['ready_for_stage_e4_cert']}`**",
        "",
        "## 1. Held-Out `DEV [1000..1015]` 3-Regime Multi-Dimensional Comparison",
        "",
        "| Method | SLA Shortfall | All-Met% | PLC% | Vision% | Async% | Async W-UE% | Overall% | P99 (ms) | Expired (KB) | Gate Flips | PRB% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    order = (
        "protected_first_witness", "gate_vq_pack_p3", "gate_vq_g4", "myopic_vq_m4",
        "gate_vq_g3", "gate_vq_g2", "lookahead_l3", "cg_edf_b5", "edf", "max_ci_pf",
        "cem_rl_no_vq", "cem_vq_rl", "cem_vq_rl_zeroed",
    )
    for nm in order:
        if nm not in a:
            continue
        r = a[nm]
        tag = f"**`{nm}` (10-seed)**" if nm == "cem_vq_rl" else (f"`{nm}` (10-seed)" if nm.startswith("cem_") else f"`{nm}`")
        lines.append(
            f"| {tag} | {r['mean_sla_shortfall_mean']:.4f} ± {r['mean_sla_shortfall_std']:.4f} | "
            f"{r['all_slas_met_frac_mean']*100:.1f}% | "
            f"{r['motion_plc_rate_mean']*100:.2f}% | {r['vision_sensor_rate_mean']*100:.2f}% | "
            f"{r['async_event_rate_mean']*100:.2f}% ± {r['async_event_rate_std']*100:.2f}% | "
            f"{r['async_worst_ue_mean']*100:.2f}% | {r['overall_timely_rate_mean']*100:.2f}% | "
            f"{r['p99_e2e_delay_ms_mean']:.2f} | {r['mean_expired_kb_mean']:.1f} | "
            f"{r['gate_flips_mean']:.1f} | {r['prb_utilization_mean']*100:.1f}% |"
        )

    lines += [
        "",
        "## 2. Exact Paired Permutation Statistics (10 Independent Seeds, Two-Sided Sign-Flip `2^10 = 1024`)",
        "",
        "| Comparison | Mean Diff | 95% CI | Student-t | Exact Perm p | Wins |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for label, key, is_pct in (
        ("`cem_vq_rl` - `cem_rl_no_vq` (Async Rate)", "cem_vq_vs_novq_async_10seed", True),
        ("`cem_vq_rl` - `cem_rl_no_vq` (Async W-UE)", "cem_vq_vs_novq_wue_10seed", True),
        ("`cem_vq_rl` - `cem_rl_no_vq` (All-Met)", "cem_vq_vs_novq_all_met_10seed", True),
        ("`cem_vq_rl` - `cem_rl_no_vq` (SLA Shortfall)", "cem_vq_vs_novq_shortfall_10seed", False),
        ("`cem_vq_rl` - `cem_rl_no_vq` (Overall Timely)", "cem_vq_vs_novq_overall_10seed", True),
        ("`cem_vq_rl` - `cem_rl_no_vq` (Expired KB)", "cem_vq_vs_novq_expired_kb_10seed", False),
        ("`cem_vq_rl` - `gate_vq_g4` (Async Rate)", "cem_vq_vs_gate_vq_g4_async_10seed", True),
        ("`cem_vq_rl` - `gate_vq_pack_p3` (Async Rate)", "cem_vq_vs_gate_vq_pack_p3_async_10seed", True),
        ("`cem_vq_rl` - `gate_vq_pack_p3` (Async W-UE)", "cem_vq_vs_gate_vq_pack_p3_wue_10seed", True),
        ("`cem_vq_rl` - `gate_vq_g3` (Async Rate)", "cem_vq_vs_gate_vq_g3_async_10seed", True),
        ("`cem_vq_rl_zeroed` - `cem_vq_rl` (Shortfall)", "cem_zeroed_vs_vq_shortfall_10seed", False),
    ):
        st = p[key]
        scale = 100.0 if is_pct else 1.0
        unit = " pp" if is_pct else ""
        lines.append(
            f"| {label} | {st['mean_diff']*scale:+.4f}{unit} | "
            f"[{st['ci95_low']*scale:+.4f}, {st['ci95_high']*scale:+.4f}]{unit} | "
            f"{st['t_stat']:+.2f} | {st['exact_perm_p']:.5f} | {st['wins']}/{st['n']} |"
        )

    lines += [
        "",
        "## 3. Per-Seed Paired Breakdown (`DEV [1000..1015]` 3-Regime Mean)",
        "",
        "| Seed | `vq_rl` All-Met | `no_vq` All-Met | `vq_rl` SF | `no_vq` SF | `zeroed` SF | `vq_rl` Async (W-UE) | `no_vq` Async (W-UE) | Δ Async |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sd in E3_SEEDS_10:
        sv = s["raw_dev"]["cem_vq_rl"][str(sd)]["three_regime"]
        sn = s["raw_dev"]["cem_rl_no_vq"][str(sd)]["three_regime"]
        sz = s["raw_dev"]["cem_vq_rl_zeroed"][str(sd)]["three_regime"]
        lines.append(
            f"| {sd} | {sv['all_slas_met_frac']*100:.1f}% | {sn['all_slas_met_frac']*100:.1f}% | "
            f"{sv['mean_sla_shortfall']:.4f} | {sn['mean_sla_shortfall']:.4f} | {sz['mean_sla_shortfall']:.4f} | "
            f"{sv['async_event_rate']*100:.2f}% ({sv['async_worst_ue']*100:.2f}%) | "
            f"{sn['async_event_rate']*100:.2f}% ({sn['async_worst_ue']*100:.2f}%) | "
            f"{(sv['async_event_rate'] - sn['async_event_rate'])*100:+.2f} pp |"
        )

    lines += [
        "",
        "## 4. Zero-Retraining OOD Evaluation (`ood_severe_fade` & `ood_sla_relax` Adaptability; `ood_sla_tighten` & `ood_async_storm_2x` Protection Boundary Stress Tests)",
        "",
        "| OOD Regime | `cem_vq_rl` SF (All-Met) | `cem_rl_no_vq` SF (All-Met) | `cem_vq_rl` Async (W-UE) | `cem_rl_no_vq` Async (W-UE) | Δ Async (`p`) | Δ SF (`p`) | `gate_vq_g4` SF / Async |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rg in OOD_REGIMES:
        rv = os_[rg]["cem_vq_rl"]
        rn = os_[rg]["cem_rl_no_vq"]
        rg4 = os_[rg]["gate_vq_g4"]
        pa = op[rg]["cem_vq_vs_novq_async"]
        ps = op[rg]["cem_vq_vs_novq_shortfall"]
        lines.append(
            f"| `{rg}` | {rv['mean_sla_shortfall_mean']:.4f} ({rv['all_slas_met_frac_mean']*100:.1f}%) | "
            f"{rn['mean_sla_shortfall_mean']:.4f} ({rn['all_slas_met_frac_mean']*100:.1f}%) | "
            f"{rv['async_event_rate_mean']*100:.2f}% ({rv['async_event_worst_ue_mean']*100:.2f}%) | "
            f"{rn['async_event_rate_mean']*100:.2f}% ({rn['async_event_worst_ue_mean']*100:.2f}%) | "
            f"{pa['mean_diff']*100:+.2f} pp (`p={pa['exact_perm_p']:.4f}`, {pa['wins']}/10) | "
            f"{ps['mean_diff']:+.4f} (`p={ps['exact_perm_p']:.4f}`) | "
            f"{rg4['mean_sla_shortfall_mean']:.4f} / {rg4['async_event_rate_mean']*100:.2f}% |"
        )

    lines += [
        "",
        "## 5. 10-Seed Same-State Counterfactual VQ Intervention & Pure Decision Latency",
        "",
        f"- **Same-State Protected UE Promoted (`vq_sla_debt: 0 -> 1.5`)**: **`{inv['mean_prot_promoted_rate']*100:.1f}%`** (`to U0: {inv['mean_prot_promoted_to_u0_rate']*100:.1f}%`)",
        f"- **Same-State Async UE Promoted (`vq_starvation: 0 -> 4.5`)**: **`{inv['mean_async_promoted_rate']*100:.1f}%`**",
        f"- **Pure Decision Latency (`us/batch`, 5000 us budget)**: "
        + ", ".join(f"`{k}`={v} us" for k, v in lat.items()),
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage E3.1 Strict Matched-Protection 10-Seed Study on v4")
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed TRAIN-only smoke check (zero DEV access)")
    parser.add_argument("--max-workers", type=int, default=8, help="ProcessPoolExecutor worker count")
    args = parser.parse_args()
    if args.smoke:
        run_train_smoke(max_workers=min(2, args.max_workers))
    else:
        run_stage_e3_1(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
