"""Stage E3.3 (Final Development Iteration): Finite-Horizon Safety-Buffered HLG-VQ-RL (`HLG-VQ-RL-Buf`).

Pre-registered mechanistic successor to frozen Stages E3, E3.1, and E3.2 (all preserved untouched).

Mechanistic Diagnosis Resolved:
- Stage E3.2 (`HLG-VQ-RL`, kappa=0.0) achieved identical mean shortfall to `cem_rl_no_vq` (0.0006 vs
  0.0006, p=0.988) with massive async (+5.42 pp, p=0.0039), worst-UE (+7.91 pp, p=0.0039), and
  `ood_sla_relax` (+9.39 pp, p=0.0019) gains, **but** end-to-end risk compensation pinned Vision
  near the asymptotic 90% equilibrium of unbuffered Q(t+1) = max(0, Q + miss - (1 - tau)), leaving
  finite-horizon 5 s `All-Met = 88.3%` (< 90%) and `2x` storm `SF = 0.0076` (> 0.005).
- Stage E3.3 adds a single principled, zero-tuned one-sided Gaussian finite-horizon chance-constraint
  buffer (kappa = z_0.90 = 1.28 over reference horizon T_ref = 5.0 s):
      tau_buf(u) = min(0.998, tau_u + 1.28 * sqrt(tau_u * (1 - tau_u) / N_ref_u))
      eps_buf(u) = 1 - tau_buf(u)
  (nominal: PLC 98% -> 99.13%, Vision 90% -> 93.43%; online relax 80% -> 84.58%; tighten 95% -> 97.50%).
  External evaluation remains strictly against the exact frozen SLA targets (98% / 90%).

Hard Isolation & Stopping Contract:
- Strictly the FINAL E3.x development iteration before locking for Stage E4 `CERT`.
- Training rollouts: TRAIN [0..899]; checkpoint selection: TRAIN [900..911] (12 eps x 4.0 s);
  held-out evaluation: DEV [1000..1015]; CERT [2000..2999] HARD-LOCKED (`allow_cert=False`).
- Identical pre-registered gates to E3.2 (zero moving goalposts).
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
from typing import Dict, List, Tuple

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
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    HierarchicalLyapunovVQPolicy,
    num_hlg_policy_params,
)
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES, _aggregate
from r20_6g_tsn.hetero_vq.stage_e3_1_v4 import (
    StrictPrimalDualConfig,
    _avg_multidim_3reg,
    _strict_primal_score,
)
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


E3_3_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_3_20261125")
E3_1_REF_SUMMARY = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_1_20261125/summary.json")
E3_2_REF_SUMMARY = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_2_20261125/summary.json")
SAFETY_KAPPA: float = 1.28  # z_0.90 one-sided Gaussian finite-horizon chance-constraint quantile


def train_cem_e3_3_seed(
    seed: int,
    ablation_mode: str,
    pcfg: StrictPrimalDualConfig,
    seed_cfg: SeedSplitConfig,
    safety_kappa: float = SAFETY_KAPPA,
) -> Tuple[HierarchicalLyapunovVQPolicy, List[dict], dict]:
    """Train one HLG-VQ-RL-Buf or matched no-VQ seed strictly on TRAIN [0..911]."""
    use_vq = ablation_mode != "no_vq"
    eff_kappa = safety_kappa if use_vq else 0.0
    dim = num_hlg_policy_params()
    ns = f"e3_3_hlgbuf_s{seed}_{ablation_mode}"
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
            pol = HierarchicalLyapunovVQPolicy(cand, use_vq=use_vq, ablation_mode=ablation_mode, safety_kappa=eff_kappa)
            objs, sfs, misses, asys = [], [], [], []
            for ep_id, rg in gen_tasks:
                r = _run_regime_episode("train", ep_id, rg, train_cfg, pol, seed_cfg)  # type: ignore[arg-type]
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
            mean_pol = HierarchicalLyapunovVQPolicy(mean, use_vq=use_vq, ablation_mode=ablation_mode, safety_kappa=eff_kappa)
            v_sfs, v_mets, v_asys, v_wues = [], [], [], []
            for v_ep, v_rg in val_pairs:
                rv = _run_regime_episode("train", v_ep, v_rg, val_cfg, mean_pol, seed_cfg)  # type: ignore[arg-type]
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

    pname = f"e3_3_{'hlg_buf_vq_rl' if ablation_mode == 'full' else ablation_mode}_s{seed}"
    pol = HierarchicalLyapunovVQPolicy(
        chosen["theta"], use_vq=use_vq, name=pname, ablation_mode=ablation_mode, safety_kappa=eff_kappa
    )
    meta = {
        "seed": seed,
        "algo": "cem_hlg_buf_strict_primal_dual",
        "ablation_mode": ablation_mode,
        "safety_kappa": eff_kappa,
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


def _train_worker(args: Tuple[int, str, StrictPrimalDualConfig, SeedSplitConfig, float]) -> Tuple[int, str, List[float], str, List[dict], dict]:
    sd, mode, pcfg, seed_cfg, kappa = args
    t0 = time.perf_counter()
    pol, hist, meta = train_cem_e3_3_seed(sd, mode, pcfg, seed_cfg, safety_kappa=kappa)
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


def _write_e3_3_protocol(out_dir: Path, pcfg: StrictPrimalDualConfig) -> Path:
    path = out_dir / "PROTOCOL.md"
    text = f"""# Stage E3.3 Pre-Registered Protocol (Final Dev Iteration): Finite-Horizon Safety-Buffered HLG-VQ-RL (`{out_dir.name}`)

## 1. Scientific Basis & Relation to Frozen Stages E3 / E3.1 / E3.2
- Frozen Stage E3.2 (`HLG-VQ-RL`, `kappa=0.0`) matched `cem_rl_no_vq` on mean shortfall (`0.0006` vs `0.0006`, `p=0.988`) while achieving `+5.42 pp` async (`p=0.0039`), `+7.91 pp` worst-UE (`p=0.0039`), and `+9.39 pp` on `ood_sla_relax` (`p=0.0019`), **but** end-to-end risk compensation pinned Vision to the asymptotic `90%` Lyapunov equilibrium, causing finite-horizon 5 s `All-Met = 88.3% < 90%` and `2x` storm `SF = 0.0076 > 0.005`.
- **Stage E3.3 (`HLG-VQ-RL-Buf`)** introduces a single closed-form, zero-tuned finite-horizon chance-constraint safety buffer (`kappa = z_0.90 = {SAFETY_KAPPA}` over `T_ref = 5.0 s`):
  - `tau_buf(u) = min(0.998, tau_u + 1.28 * sqrt(tau_u * (1 - tau_u) / N_ref_u))`
  - Nominal internal VQ targets: `motion_plc 98% -> 99.13%`, `vision_sensor 90% -> 93.43%` (automatically adapts online on `ood_sla_relax 80% -> 84.58%` and `ood_sla_tighten 95% -> 97.50%`).
  - External evaluation remains strictly against the exact frozen targets (`98% / 90%`).
- **Hard Stopping Rule**: This is strictly the **final** E3.x training iteration prior to Stage E4 `CERT`.
- **Data Isolation**: Trained & selected strictly on `TRAIN [0..911]`; evaluated on `DEV [1000..1015]`; **`CERT [2000..2999]` HARD-LOCKED (`allow_cert=False`)**.

## 2. Pre-Registered Stage E3.3 Gates (Identical to E3.2 — Zero Moving Goalposts)
- **`E3.3-G1`**: 10-seed `cem_hlg_buf_vq_rl` achieves **`All-Met >= 90.0%`** AND **`SF <= 0.005`** on 3-regime `DEV`, AND beats `gate_vq_g4` (`p<0.01`) and `gate_vq_pack_p3` (`p<0.01` on both Async and W-UE).
- **`E3.3-G2`**: BOTH 10-seed arms (`cem_hlg_buf_vq_rl` and `cem_rl_no_vq`) satisfy **`All-Met >= 90.0%`** AND **`SF <= 0.005`**, AND `cem_hlg_buf_vq_rl` beats `cem_rl_no_vq` significantly on 3-regime `async_event` (`mean_diff > 0`, `exact_perm_p < 0.05`).
- **`E3.3-G3`**:
  - `ood_sla_relax`: `SF <= 0.005` AND `async` beats `cem_rl_no_vq` (`exact_perm_p < 0.05`);
  - `ood_async_storm_2x`: `SF <= 0.005`;
  - `ood_severe_fade` & `ood_sla_tighten`: `cem_hlg_buf_vq_rl` has strictly lower `SF` than `cem_rl_no_vq` on both (`mean_diff < 0`), with at least one `exact_perm_p < 0.05`;
  - Causal attribution: frozen VQ zeroing degrades shortfall on `10/10` seeds (`exact_perm_p < 0.01`) AND same-state VQ injection promotes protected UEs in `>= 80%` of contested states.
- **`Ready for Stage E4 (CERT)`** = `E3.3-G1 AND E3.3-G2 AND E3.3-G3`.
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def run_train_smoke(max_workers: int = 2) -> None:
    t0 = time.perf_counter()
    seed_cfg = SeedSplitConfig()
    pcfg = StrictPrimalDualConfig()
    jobs = [(11, "full", pcfg, seed_cfg, SAFETY_KAPPA), (11, "no_vq", pcfg, seed_cfg, SAFETY_KAPPA)]
    print(f"[E3.3 smoke] Starting 1-seed (seed=11) TRAIN-only check (kappa={SAFETY_KAPPA})...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_train_worker, j): j for j in jobs}
        for fut in as_completed(futs):
            _, _, _, pname, hist, meta = fut.result()
            print(
                f"[E3.3 smoke] {pname} ({meta['train_wall_seconds']}s) | tier={meta['selection_tier']} g={meta['selected_gen']} | "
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
    print(f"[E3.3 smoke] Finished in {time.perf_counter() - t0:.2f}s (ZERO DEV access).", flush=True)


def run_stage_e3_3(out_dir: Path = E3_3_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    pcfg = StrictPrimalDualConfig()

    proto_path = _write_e3_3_protocol(out_dir, pcfg)
    reg = {
        "stage": "Stage_E3_3_v4_buffered_hlg_vq_rl",
        "artifact_id": out_dir.name,
        "safety_kappa": SAFETY_KAPPA,
        "predecessor_frozen_artifacts": [
            "hetero_vq_v4_stage_e3_20261125",
            "hetero_vq_v4_stage_e3_1_20261125",
            "hetero_vq_v4_stage_e3_2_20261125",
        ],
        "protocol_sha256": sha256_file(proto_path),
        "code_sha256": {
            name: sha256_file(Path("r20_6g_tsn/hetero_vq") / name)
            for name in ("config.py", "physics.py", "vq_ledger.py", "env.py", "vq_rl.py", "hlg_vq_rl.py", "stage_e3_3_v4.py")
        },
        "v4_cell_config": cfg.to_dict(),
        "strict_primal_dual_config": asdict(pcfg),
        "seeds_10": list(E3_SEEDS_10),
        "cert_locked": True,
    }
    write_json(out_dir / "registration.json", reg)
    print(f"[E3.3] Protocol & registration frozen in {out_dir} (kappa={SAFETY_KAPPA})", flush=True)

    # 1. Parallel 10-seed training (20 runs) strictly on TRAIN [0..911]
    t_tr0 = time.perf_counter()
    train_jobs = [(sd, mode, pcfg, seed_cfg, SAFETY_KAPPA) for sd in E3_SEEDS_10 for mode in ("full", "no_vq")]
    ckpts: Dict[str, Dict[str, List[float]]] = {"cem_hlg_buf_vq_rl": {}, "cem_rl_no_vq": {}}
    metas: Dict[str, Dict[str, dict]] = {"cem_hlg_buf_vq_rl": {}, "cem_rl_no_vq": {}}
    curves: Dict[str, Dict[str, List[dict]]] = {"cem_hlg_buf_vq_rl": {}, "cem_rl_no_vq": {}}

    done_cnt = 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_train_worker, j): j for j in train_jobs}
        for fut in as_completed(futs):
            sd, mode, theta, pname, hist, meta = fut.result()
            key = "cem_hlg_buf_vq_rl" if mode == "full" else "cem_rl_no_vq"
            ckpts[key][str(sd)] = theta
            metas[key][str(sd)] = meta
            curves[key][str(sd)] = hist
            done_cnt += 1
            print(
                f"[E3.3 train {done_cnt:02d}/{len(train_jobs)}] {pname} ({meta['train_wall_seconds']}s) | "
                f"tier={meta['selection_tier']} g={meta['selected_gen']} w_vq={meta['learned_w_vq_drift']} | "
                f"TRAIN-val Met={meta['train_val_all_met_3reg']*100:.1f}% SF={meta['train_val_sf_3reg']:.4f} "
                f"Async={meta['train_val_async_3reg']*100:.2f}%",
                flush=True,
            )

    t_train_s = time.perf_counter() - t_tr0
    write_json(out_dir / "e3_3_checkpoints.json", {
        "checkpoints": ckpts,
        "train_meta": metas,
        "safety_kappa": SAFETY_KAPPA,
        "train_seconds": round(t_train_s, 3),
    })
    write_json(out_dir / "e3_3_learning_curves.json", curves)
    print(f"[E3.3] Training completed in {t_train_s:.1f}s. Starting held-out DEV evaluation...", flush=True)

    # 2. Held-out DEV [1000..1015] in-distribution evaluation
    t_ev0 = time.perf_counter()
    ind_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = []
    for base_pol in build_e3_non_learning_baselines():
        ind_jobs.append((base_pol.name, -1, base_pol, cfg, seed_cfg))  # type: ignore[attr-defined]
    for sd in E3_SEEDS_10:
        ind_jobs.append(("cem_hlg_buf_vq_rl", sd, HierarchicalLyapunovVQPolicy(ckpts["cem_hlg_buf_vq_rl"][str(sd)], True, f"e3_3_buf_s{sd}", "full", safety_kappa=SAFETY_KAPPA), cfg, seed_cfg))
        ind_jobs.append(("cem_rl_no_vq", sd, HierarchicalLyapunovVQPolicy(ckpts["cem_rl_no_vq"][str(sd)], False, f"e3_3_nv_s{sd}", "no_vq", safety_kappa=0.0), cfg, seed_cfg))
        ind_jobs.append(("cem_hlg_buf_vq_rl_zeroed", sd, HierarchicalLyapunovVQPolicy(ckpts["cem_hlg_buf_vq_rl"][str(sd)], False, f"e3_3_zr_s{sd}", "no_vq", safety_kappa=0.0), cfg, seed_cfg))

    raw_dev: Dict[str, Dict[str, dict]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, by_rg in pool.map(_eval_indist_worker, ind_jobs):
            raw_dev.setdefault(arm, {})[str(sd)] = {
                "three_regime": _avg_multidim_3reg(by_rg),
                "by_regime": by_rg,
            }
    t_ind_s = time.perf_counter() - t_ev0
    print(f"[E3.3] Held-out DEV in-dist eval finished in {t_ind_s:.1f}s. Starting 4-regime OOD eval...", flush=True)

    # 3. Held-out DEV [1000..1015] 4-regime OOD evaluation (zero retraining)
    t_ood0 = time.perf_counter()
    ood_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = []
    for base_pol in build_e3_non_learning_baselines():
        ood_jobs.append((base_pol.name, -1, base_pol, cfg, seed_cfg))  # type: ignore[attr-defined]
    for sd in E3_SEEDS_10:
        ood_jobs.append(("cem_hlg_buf_vq_rl", sd, HierarchicalLyapunovVQPolicy(ckpts["cem_hlg_buf_vq_rl"][str(sd)], True, f"e3_3_buf_s{sd}", "full", safety_kappa=SAFETY_KAPPA), cfg, seed_cfg))
        ood_jobs.append(("cem_rl_no_vq", sd, HierarchicalLyapunovVQPolicy(ckpts["cem_rl_no_vq"][str(sd)], False, f"e3_3_nv_s{sd}", "no_vq", safety_kappa=0.0), cfg, seed_cfg))

    raw_ood: Dict[str, Dict[str, dict]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, by_rg in pool.map(_eval_ood_worker, ood_jobs):
            raw_ood.setdefault(arm, {})[str(sd)] = by_rg
    t_ood_s = time.perf_counter() - t_ood0
    print(f"[E3.3] Held-out DEV 4-regime OOD eval finished in {t_ood_s:.1f}s. Running causal audit & latency...", flush=True)

    # 4. 10-seed same-state VQ intervention & pure decision latency
    buf_pols = [
        HierarchicalLyapunovVQPolicy(ckpts["cem_hlg_buf_vq_rl"][str(sd)], True, f"e3_3_buf_s{sd}", "full", safety_kappa=SAFETY_KAPPA)
        for sd in E3_SEEDS_10
    ]
    same_state_inv = run_same_state_vq_intervention(buf_pols, cfg)  # type: ignore[arg-type]
    lat_us = _benchmark_latency_us(cfg, buf_pols[0])  # type: ignore[arg-type]

    # 5. Aggregate full multi-dimensional stats & exact paired tests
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

    def _s10(arm: str, key: str) -> List[float]:
        return [raw_dev[arm][str(sd)]["three_regime"][key] for sd in E3_SEEDS_10]

    paired_ind = {
        "buf_vs_novq_async_10seed": exact_paired_stats(_s10("cem_hlg_buf_vq_rl", "async_event_rate"), _s10("cem_rl_no_vq", "async_event_rate")),
        "buf_vs_novq_wue_10seed": exact_paired_stats(_s10("cem_hlg_buf_vq_rl", "async_worst_ue"), _s10("cem_rl_no_vq", "async_worst_ue")),
        "buf_vs_novq_all_met_10seed": exact_paired_stats(_s10("cem_hlg_buf_vq_rl", "all_slas_met_frac"), _s10("cem_rl_no_vq", "all_slas_met_frac")),
        "buf_vs_novq_shortfall_10seed": exact_paired_stats(_s10("cem_hlg_buf_vq_rl", "mean_sla_shortfall"), _s10("cem_rl_no_vq", "mean_sla_shortfall")),
        "buf_vs_novq_overall_10seed": exact_paired_stats(_s10("cem_hlg_buf_vq_rl", "overall_timely_rate"), _s10("cem_rl_no_vq", "overall_timely_rate")),
        "buf_vs_novq_expired_kb_10seed": exact_paired_stats(_s10("cem_hlg_buf_vq_rl", "mean_expired_kb"), _s10("cem_rl_no_vq", "mean_expired_kb")),
        "buf_zeroed_vs_buf_shortfall_10seed": exact_paired_stats(_s10("cem_hlg_buf_vq_rl_zeroed", "mean_sla_shortfall"), _s10("cem_hlg_buf_vq_rl", "mean_sla_shortfall")),
        "buf_vs_gate_vq_g4_async_10seed": exact_paired_stats(_s10("cem_hlg_buf_vq_rl", "async_event_rate"), [arm_summary["gate_vq_g4"]["async_event_rate_mean"]] * len(E3_SEEDS_10)),
        "buf_vs_gate_vq_pack_p3_async_10seed": exact_paired_stats(_s10("cem_hlg_buf_vq_rl", "async_event_rate"), [arm_summary["gate_vq_pack_p3"]["async_event_rate_mean"]] * len(E3_SEEDS_10)),
        "buf_vs_gate_vq_pack_p3_wue_10seed": exact_paired_stats(_s10("cem_hlg_buf_vq_rl", "async_worst_ue"), [arm_summary["gate_vq_pack_p3"]["async_worst_ue_mean"]] * len(E3_SEEDS_10)),
        "buf_vs_gate_vq_g3_async_10seed": exact_paired_stats(_s10("cem_hlg_buf_vq_rl", "async_event_rate"), [arm_summary["gate_vq_g3"]["async_event_rate_mean"]] * len(E3_SEEDS_10)),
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
        vq_sf = [raw_ood["cem_hlg_buf_vq_rl"][str(sd)][rg]["mean_sla_shortfall"] for sd in E3_SEEDS_10]
        nv_sf = [raw_ood["cem_rl_no_vq"][str(sd)][rg]["mean_sla_shortfall"] for sd in E3_SEEDS_10]
        vq_mt = [raw_ood["cem_hlg_buf_vq_rl"][str(sd)][rg]["all_slas_met_frac"] for sd in E3_SEEDS_10]
        nv_mt = [raw_ood["cem_rl_no_vq"][str(sd)][rg]["all_slas_met_frac"] for sd in E3_SEEDS_10]
        vq_as = [raw_ood["cem_hlg_buf_vq_rl"][str(sd)][rg]["async_event_rate"] for sd in E3_SEEDS_10]
        nv_as = [raw_ood["cem_rl_no_vq"][str(sd)][rg]["async_event_rate"] for sd in E3_SEEDS_10]
        vq_wu = [raw_ood["cem_hlg_buf_vq_rl"][str(sd)][rg]["async_event_worst_ue"] for sd in E3_SEEDS_10]
        nv_wu = [raw_ood["cem_rl_no_vq"][str(sd)][rg]["async_event_worst_ue"] for sd in E3_SEEDS_10]
        ood_paired[rg] = {
            "buf_vs_novq_shortfall": exact_paired_stats(vq_sf, nv_sf),
            "buf_vs_novq_all_met": exact_paired_stats(vq_mt, nv_mt),
            "buf_vs_novq_async": exact_paired_stats(vq_as, nv_as),
            "buf_vs_novq_wue": exact_paired_stats(vq_wu, nv_wu),
        }

    # Read-only reference comparison against frozen E3.1 (flat VQ) & E3.2 (unbuffered HLG-VQ)
    ref_cmp: dict = {}
    if E3_1_REF_SUMMARY.exists():
        r31 = json.loads(E3_1_REF_SUMMARY.read_text(encoding="utf-8"))
        ref_cmp["e31_flat_summary"] = r31["arm_summary_3reg"]["cem_vq_rl"]
        ref_cmp["e31_flat_ood"] = {rg: r31["ood_summary"][rg]["cem_vq_rl"] for rg in OOD_REGIMES}
    if E3_2_REF_SUMMARY.exists():
        r32 = json.loads(E3_2_REF_SUMMARY.read_text(encoding="utf-8"))
        ref_cmp["e32_hlg_summary"] = r32["arm_summary_3reg"]["cem_hlg_vq_rl"]
        ref_cmp["e32_hlg_ood"] = {rg: r32["ood_summary"][rg]["cem_hlg_vq_rl"] for rg in OOD_REGIMES}

    # 6. Evaluate Pre-Registered Stage E3.3 Gates (IDENTICAL to E3.2 — zero moving goalposts)
    vq_s = arm_summary["cem_hlg_buf_vq_rl"]
    nv_s = arm_summary["cem_rl_no_vq"]

    g1_strict_prot = vq_s["all_slas_met_frac_mean"] >= 0.90 and vq_s["mean_sla_shortfall_mean"] <= 0.005
    g1_beats_g4 = (
        paired_ind["buf_vs_gate_vq_g4_async_10seed"]["mean_diff"] > 0.0
        and paired_ind["buf_vs_gate_vq_g4_async_10seed"]["exact_perm_p"] < 0.01
    )
    g1_beats_pack = (
        paired_ind["buf_vs_gate_vq_pack_p3_async_10seed"]["mean_diff"] > 0.0
        and paired_ind["buf_vs_gate_vq_pack_p3_async_10seed"]["exact_perm_p"] < 0.01
        and paired_ind["buf_vs_gate_vq_pack_p3_wue_10seed"]["mean_diff"] > 0.0
        and paired_ind["buf_vs_gate_vq_pack_p3_wue_10seed"]["exact_perm_p"] < 0.01
    )
    g1_ok = bool(g1_strict_prot and g1_beats_g4 and g1_beats_pack)

    g2_both_strict = g1_strict_prot and nv_s["all_slas_met_frac_mean"] >= 0.90 and nv_s["mean_sla_shortfall_mean"] <= 0.005
    g2_vq_async_sig = (
        paired_ind["buf_vs_novq_async_10seed"]["mean_diff"] > 0.0
        and paired_ind["buf_vs_novq_async_10seed"]["exact_perm_p"] < 0.05
    )
    g2_ok = bool(g2_both_strict and g2_vq_async_sig)

    g3_relax = (
        ood_summary["ood_sla_relax"]["cem_hlg_buf_vq_rl"]["mean_sla_shortfall_mean"] <= 0.005
        and ood_paired["ood_sla_relax"]["buf_vs_novq_async"]["mean_diff"] > 0.0
        and ood_paired["ood_sla_relax"]["buf_vs_novq_async"]["exact_perm_p"] < 0.05
    )
    g3_storm_fixed = ood_summary["ood_async_storm_2x"]["cem_hlg_buf_vq_rl"]["mean_sla_shortfall_mean"] <= 0.005
    sf_fade = ood_paired["ood_severe_fade"]["buf_vs_novq_shortfall"]
    sf_tight = ood_paired["ood_sla_tighten"]["buf_vs_novq_shortfall"]
    g3_ood_prot_resilient = (
        sf_fade["mean_diff"] < 0.0
        and sf_tight["mean_diff"] < 0.0
        and (sf_fade["exact_perm_p"] < 0.05 or sf_tight["exact_perm_p"] < 0.05)
    )
    g3_causal = (
        paired_ind["buf_zeroed_vs_buf_shortfall_10seed"]["wins"] == len(E3_SEEDS_10)
        and paired_ind["buf_zeroed_vs_buf_shortfall_10seed"]["exact_perm_p"] < 0.01
        and same_state_inv["mean_prot_promoted_rate"] >= 0.80
    )
    g3_ok = bool(g3_relax and g3_storm_fixed and g3_ood_prot_resilient and g3_causal)

    per_seed_rows: List[dict] = []
    for arm in ("cem_hlg_buf_vq_rl", "cem_rl_no_vq", "cem_hlg_buf_vq_rl_zeroed"):
        for sd in E3_SEEDS_10:
            row = {"arm": arm, "seed": sd}
            row.update({k: round(v, 5) for k, v in raw_dev[arm][str(sd)]["three_regime"].items()})
            per_seed_rows.append(row)
    with (out_dir / "dev_per_seed_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)

    learned_ws = [metas["cem_hlg_buf_vq_rl"][str(sd)]["learned_w_vq_drift"] for sd in E3_SEEDS_10]
    w_mean, w_std = _mean_std(learned_ws)

    summary = {
        "artifact_id": out_dir.name,
        "safety_kappa": SAFETY_KAPPA,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "train_seconds": round(t_train_s, 3),
        "dev_indist_seconds": round(t_ind_s, 3),
        "dev_ood_seconds": round(t_ood_s, 3),
        "cert_locked": True,
        "learned_w_vq_drift_summary": {
            "mean": round(w_mean, 4),
            "std": round(w_std, 4),
            "per_seed": {str(sd): metas["cem_hlg_buf_vq_rl"][str(sd)]["learned_w_vq_drift"] for sd in E3_SEEDS_10},
        },
        "e3_3_gates": {
            "E3_3_G1_strict_protection_beats_baselines": g1_ok,
            "E3_3_G1_strict_prot_met90_sf005": g1_strict_prot,
            "E3_3_G1_beats_gate_vq_g4": g1_beats_g4,
            "E3_3_G1_beats_gate_vq_pack_p3": g1_beats_pack,
            "E3_3_G2_matched_strict_vq_ablation_sig": g2_ok,
            "E3_3_G2_both_arms_strict_prot": g2_both_strict,
            "E3_3_G2_vq_async_sig": g2_vq_async_sig,
            "E3_3_G3_ood_resilience_adapt_and_causal": g3_ok,
            "E3_3_G3_ood_sla_relax_sig": g3_relax,
            "E3_3_G3_ood_storm_sf_le_005": g3_storm_fixed,
            "E3_3_G3_ood_fade_and_tighten_prot_resilient": g3_ood_prot_resilient,
            "E3_3_G3_causal_zeroing_and_injection": g3_causal,
            "ready_for_stage_e4_cert": bool(g1_ok and g2_ok and g3_ok),
        },
        "arm_summary_3reg": arm_summary,
        "paired_indist_10seed": paired_ind,
        "ood_summary": ood_summary,
        "ood_paired_10seed": ood_paired,
        "frozen_predecessor_refs": ref_cmp,
        "same_state_intervention_buf_10seed": same_state_inv,
        "pure_decision_latency_us": lat_us,
        "train_meta": metas,
        "raw_dev": raw_dev,
        "raw_ood": raw_ood,
    }
    write_json(out_dir / "summary.json", summary)
    _write_e3_3_report(out_dir / "REPORT.md", summary)

    g = summary["e3_3_gates"]
    print(
        f"[E3.3] DONE in {summary['elapsed_seconds']}s | w_vq={w_mean:.3f}±{w_std:.3f} | "
        f"G1={g['E3_3_G1_strict_protection_beats_baselines']} "
        f"G2={g['E3_3_G2_matched_strict_vq_ablation_sig']} "
        f"G3={g['E3_3_G3_ood_resilience_adapt_and_causal']} | "
        f"Ready_for_E4={g['ready_for_stage_e4_cert']}",
        flush=True,
    )
    return summary


def _write_e3_3_report(path: Path, s: dict) -> None:
    g = s["e3_3_gates"]
    a = s["arm_summary_3reg"]
    p = s["paired_indist_10seed"]
    os_ = s["ood_summary"]
    op = s["ood_paired_10seed"]
    inv = s["same_state_intervention_buf_10seed"]
    lat = s["pure_decision_latency_us"]
    ws = s["learned_w_vq_drift_summary"]
    ref = s.get("frozen_predecessor_refs", {})

    lines = [
        f"# Stage E3.3 Finite-Horizon Safety-Buffered HLG-VQ-RL Report (`{s['artifact_id']}`)",
        "",
        f"- **Elapsed Time**: `{s['elapsed_seconds']} s` (Train: `{s['train_seconds']} s`; DEV in-dist: `{s['dev_indist_seconds']} s`; DEV OOD: `{s['dev_ood_seconds']} s`)",
        f"- **Finite-Horizon Safety Buffer**: `kappa = z_0.90 = {s['safety_kappa']}` (`T_ref = 5.0 s`) | **Learned `w_vq_drift` (10 seeds)**: **`{ws['mean']:.3f} ± {ws['std']:.3f}`**",
        f"- **Data Isolation**: Trained & selected strictly on `TRAIN [0..911]`; evaluated on held-out `DEV [1000..1015]`; **`CERT [2000..2999]` LOCKED (`allow_cert=False`)**",
        f"- **Gate E3.3-G1 (Strict `All-Met>=90% & SF<=0.005` + Beats `gate_vq_g4` & `gate_vq_pack_p3`, `p<0.01`)**: **`{g['E3_3_G1_strict_protection_beats_baselines']}`**",
        f"- **Gate E3.3-G2 (Matched Strict-Protection 10-Seed VQ Ablation `cem_hlg_buf_vq_rl` vs `cem_rl_no_vq`, `p<0.05`)**: **`{g['E3_3_G2_matched_strict_vq_ablation_sig']}`**",
        f"- **Gate E3.3-G3 (OOD Protection Resilience + SLA-Relax Adaptability + 10-Seed Causal Attribution)**: **`{g['E3_3_G3_ood_resilience_adapt_and_causal']}`**",
        f"- **Ready to Unlock One-Shot Stage E4 `CERT [2000..2999]`**: **`{g['ready_for_stage_e4_cert']}`**",
        "",
        "## 1. Held-Out `DEV [1000..1015]` 3-Regime Architectural Ladder",
        "",
        "| Method | SLA Shortfall | All-Met% | PLC% | Vision% | Async% | Async W-UE% | Overall% | P99 (ms) | Expired (KB) | Gate Flips | PRB% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm in (
        "protected_first_witness", "gate_vq_pack_p3", "gate_vq_g4", "myopic_vq_m4",
        "gate_vq_g3", "lookahead_l3", "cg_edf_b5", "cem_rl_no_vq",
    ):
        if nm not in a:
            continue
        r = a[nm]
        tag = f"`{nm}` (10-seed)" if nm.startswith("cem_") else f"`{nm}`"
        lines.append(
            f"| {tag} | {r['mean_sla_shortfall_mean']:.4f} ± {r['mean_sla_shortfall_std']:.4f} | "
            f"{r['all_slas_met_frac_mean']*100:.1f}% | {r['motion_plc_rate_mean']*100:.2f}% | {r['vision_sensor_rate_mean']*100:.2f}% | "
            f"{r['async_event_rate_mean']*100:.2f}% ± {r['async_event_rate_std']*100:.2f}% | "
            f"{r['async_worst_ue_mean']*100:.2f}% | {r['overall_timely_rate_mean']*100:.2f}% | "
            f"{r['p99_e2e_delay_ms_mean']:.2f} | {r['mean_expired_kb_mean']:.1f} | {r['gate_flips_mean']:.1f} | {r['prb_utilization_mean']*100:.1f}% |"
        )
    for rkey, label in (("e31_flat_summary", "`e3_1_flat_vq_rl` (frozen ref)"), ("e32_hlg_summary", "`e3_2_hlg_vq_rl` (kappa=0 ref)")):
        if rkey in ref:
            r = ref[rkey]
            lines.append(
                f"| {label} | {r['mean_sla_shortfall_mean']:.4f} ± {r['mean_sla_shortfall_std']:.4f} | "
                f"{r['all_slas_met_frac_mean']*100:.1f}% | {r['motion_plc_rate_mean']*100:.2f}% | {r['vision_sensor_rate_mean']*100:.2f}% | "
                f"{r['async_event_rate_mean']*100:.2f}% ± {r['async_event_rate_std']*100:.2f}% | "
                f"{r['async_worst_ue_mean']*100:.2f}% | {r['overall_timely_rate_mean']*100:.2f}% | "
                f"{r['p99_e2e_delay_ms_mean']:.2f} | {r['mean_expired_kb_mean']:.1f} | {r['gate_flips_mean']:.1f} | {r['prb_utilization_mean']*100:.1f}% |"
            )
    for nm, tag in (("cem_hlg_buf_vq_rl", "**`cem_hlg_buf_vq_rl` (10-seed)**"), ("cem_hlg_buf_vq_rl_zeroed", "`cem_hlg_buf_vq_rl_zeroed` (10-seed)")):
        r = a[nm]
        lines.append(
            f"| {tag} | {r['mean_sla_shortfall_mean']:.4f} ± {r['mean_sla_shortfall_std']:.4f} | "
            f"{r['all_slas_met_frac_mean']*100:.1f}% | {r['motion_plc_rate_mean']*100:.2f}% | {r['vision_sensor_rate_mean']*100:.2f}% | "
            f"{r['async_event_rate_mean']*100:.2f}% ± {r['async_event_rate_std']*100:.2f}% | "
            f"{r['async_worst_ue_mean']*100:.2f}% | {r['overall_timely_rate_mean']*100:.2f}% | "
            f"{r['p99_e2e_delay_ms_mean']:.2f} | {r['mean_expired_kb_mean']:.1f} | {r['gate_flips_mean']:.1f} | {r['prb_utilization_mean']*100:.1f}% |"
        )

    lines += [
        "",
        "## 2. Exact Paired Permutation Statistics (10 Seeds, Two-Sided Sign-Flip `2^10 = 1024`)",
        "",
        "| Comparison | Mean Diff | 95% CI | Student-t | Exact Perm p | Wins |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for label, key, is_pct in (
        ("`cem_hlg_buf_vq_rl` - `cem_rl_no_vq` (Async Rate)", "buf_vs_novq_async_10seed", True),
        ("`cem_hlg_buf_vq_rl` - `cem_rl_no_vq` (Async W-UE)", "buf_vs_novq_wue_10seed", True),
        ("`cem_hlg_buf_vq_rl` - `cem_rl_no_vq` (All-Met)", "buf_vs_novq_all_met_10seed", True),
        ("`cem_hlg_buf_vq_rl` - `cem_rl_no_vq` (SLA Shortfall)", "buf_vs_novq_shortfall_10seed", False),
        ("`cem_hlg_buf_vq_rl` - `cem_rl_no_vq` (Overall Timely)", "buf_vs_novq_overall_10seed", True),
        ("`cem_hlg_buf_vq_rl` - `cem_rl_no_vq` (Expired KB)", "buf_vs_novq_expired_kb_10seed", False),
        ("`cem_hlg_buf_vq_rl` - `gate_vq_g4` (Async Rate)", "buf_vs_gate_vq_g4_async_10seed", True),
        ("`cem_hlg_buf_vq_rl` - `gate_vq_pack_p3` (Async Rate)", "buf_vs_gate_vq_pack_p3_async_10seed", True),
        ("`cem_hlg_buf_vq_rl` - `gate_vq_pack_p3` (Async W-UE)", "buf_vs_gate_vq_pack_p3_wue_10seed", True),
        ("`cem_hlg_buf_vq_rl` - `gate_vq_g3` (Async Rate)", "buf_vs_gate_vq_g3_async_10seed", True),
        ("`cem_hlg_buf_vq_rl_zeroed` - `cem_hlg_buf_vq_rl` (Shortfall)", "buf_zeroed_vs_buf_shortfall_10seed", False),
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
        "## 3. Zero-Retraining OOD Comparison: `HLG-VQ-Buf (E3.3)` vs `cem_rl_no_vq` vs `HLG-VQ (E3.2)` vs `Flat VQ (E3.1)`",
        "",
        "| OOD Regime | `E3.3 buf` SF (All-Met) | `no_vq` SF (All-Met) | `E3.2 hlg` SF | `E3.1 flat` SF | `E3.3` Async (W-UE) | `no_vq` Async (W-UE) | Δ SF `buf-no_vq` (`p`) | Δ Async `buf-no_vq` (`p`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rg in OOD_REGIMES:
        rv = os_[rg]["cem_hlg_buf_vq_rl"]
        rn = os_[rg]["cem_rl_no_vq"]
        r32 = ref.get("e32_hlg_ood", {}).get(rg)
        r31 = ref.get("e31_flat_ood", {}).get(rg)
        s32 = f"{r32['mean_sla_shortfall_mean']:.4f}" if r32 else "—"
        s31 = f"{r31['mean_sla_shortfall_mean']:.4f}" if r31 else "—"
        ps = op[rg]["buf_vs_novq_shortfall"]
        pa = op[rg]["buf_vs_novq_async"]
        lines.append(
            f"| `{rg}` | {rv['mean_sla_shortfall_mean']:.4f} ({rv['all_slas_met_frac_mean']*100:.1f}%) | "
            f"{rn['mean_sla_shortfall_mean']:.4f} ({rn['all_slas_met_frac_mean']*100:.1f}%) | {s32} | {s31} | "
            f"{rv['async_event_rate_mean']*100:.2f}% ({rv['async_event_worst_ue_mean']*100:.2f}%) | "
            f"{rn['async_event_rate_mean']*100:.2f}% ({rn['async_event_worst_ue_mean']*100:.2f}%) | "
            f"{ps['mean_diff']:+.4f} (`p={ps['exact_perm_p']:.4f}`) | "
            f"{pa['mean_diff']*100:+.2f} pp (`p={pa['exact_perm_p']:.4f}`, {pa['wins']}/10) |"
        )

    lines += [
        "",
        "## 4. Per-Seed Paired Breakdown (`DEV [1000..1015]` 3-Regime Mean)",
        "",
        "| Seed | `w_vq` | `buf` All-Met | `no_vq` All-Met | `buf` SF | `no_vq` SF | `zeroed` SF | `buf` Async (W-UE) | `no_vq` Async (W-UE) | Δ Async |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sd in E3_SEEDS_10:
        sv = s["raw_dev"]["cem_hlg_buf_vq_rl"][str(sd)]["three_regime"]
        sn = s["raw_dev"]["cem_rl_no_vq"][str(sd)]["three_regime"]
        sz = s["raw_dev"]["cem_hlg_buf_vq_rl_zeroed"][str(sd)]["three_regime"]
        w_sd = ws["per_seed"][str(sd)]
        lines.append(
            f"| {sd} | {w_sd:.3f} | {sv['all_slas_met_frac']*100:.1f}% | {sn['all_slas_met_frac']*100:.1f}% | "
            f"{sv['mean_sla_shortfall']:.4f} | {sn['mean_sla_shortfall']:.4f} | {sz['mean_sla_shortfall']:.4f} | "
            f"{sv['async_event_rate']*100:.2f}% ({sv['async_worst_ue']*100:.2f}%) | "
            f"{sn['async_event_rate']*100:.2f}% ({sn['async_worst_ue']*100:.2f}%) | "
            f"{(sv['async_event_rate'] - sn['async_event_rate'])*100:+.2f} pp |"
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
    parser = argparse.ArgumentParser(description="Stage E3.3 Buffered HLG-VQ-RL 10-Seed Study on v4")
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed TRAIN-only smoke check (zero DEV access)")
    parser.add_argument("--max-workers", type=int, default=8, help="ProcessPoolExecutor worker count")
    args = parser.parse_args()
    if args.smoke:
        run_train_smoke(max_workers=min(2, args.max_workers))
    else:
        run_stage_e3_3(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
