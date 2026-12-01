"""Stage E3.5 (Pre-Registered Bug-Fix Successor): Horizon-Consistent Buffered + CBF HLG-VQ-RL.

Fixes the exact engineering/horizon-truncation bug diagnosed in frozen Stage E3.4 (`G3=False`):
- In frozen E3.4, `episode_allowed_miss_budget` used truncated `cfg.episode_duration_ns = 2.0 s`
  during training rollouts (`B_plc = 2 <= guard_r = 3`), keeping CBF permanently active from cycle 0
  on TRAIN and inducing CEM to learn negative PLC base logits (`zeroed PLC 99.55% -> 96.50%`),
  destroying `ood_sla_tighten` (`43.1%`) and same-state causal promotion (`66.8% / 75.7%`).
- Stage E3.5 aligns `episode_allowed_miss_budget` with `finite_horizon_buffered_miss_budget`'s exact
  reference horizon (`cbf_use_ref_horizon=True` -> `eff_horizon_ns = max(T_ep, 5.0 s)`, so `B_plc = 5`
  on 2.0 s TRAIN and 5.0 s nominal DEV, and `B_plc = 2` on 5.0 s `ood_sla_tighten`), keeping canonical
  zero-tuned `safety_kappa = 1.28, cbf_gain = 1.0, cbf_guard_r = 3`.

Evaluates BOTH:
  1. Strict matched-control `E3.5` gates (CBF-matched `TRAIN`-selected rules `cbf_gvq_g1_h`/`cbf_la_ag1_h`,
     buffer-matched `cem_rl_no_vq_buf_train`, two-level hierarchical `(seed x episode)` bootstrap `B=4000`,
     and dual-channel clean VQ + CBF causal audit).
  2. Literal original non-narrowed `E3.3` protocol gates (`OrigE33-G1/G2/G3` vs `cem_rl_no_vq`).

All prior frozen artifacts (`E1–E3.4`) remain untouched; `CERT [2000..2999]` remains HARD-LOCKED (`allow_cert=False`).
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
from r20_6g_tsn.hetero_vq.constrained_e2_v4 import _run_regime_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import (
    HierarchicalLyapunovVQPolicy,
    num_hlg_policy_params,
)
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES
from r20_6g_tsn.hetero_vq.stage_e3_1_v4 import (
    StrictPrimalDualConfig,
    _strict_primal_score,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_controls_v4 import CONTROLS_OUT_DIR
from r20_6g_tsn.hetero_vq.stage_e3_3_fair_rules_and_diag_v4 import (
    _diag_tighten_worker,
    hierarchical_paired_bootstrap,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import E3_3_OUT_DIR, SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_4_v4 import (
    CBF_GAIN,
    CBF_GUARD_R,
    E3_4_OUT_DIR,
    _eval_indist_ep_worker,
    _eval_ood_ep_worker,
    build_e3_4_cbf_rule_grid,
    build_fixed_reference_rules,
    run_clean_same_state_vq_and_cbf_audit,
)
from r20_6g_tsn.hetero_vq.stage_e3_v4 import (
    E3_SEEDS_10,
    OOD_REGIMES,
    _benchmark_latency_us,
    _mean_std,
    exact_paired_stats,
)


E3_5_OUT_DIR = Path("r20_6g_tsn/artifacts/hetero_vq_v4_stage_e3_5_20261125")


def train_cem_e3_5_seed(
    seed: int,
    pcfg: StrictPrimalDualConfig,
    seed_cfg: SeedSplitConfig,
    safety_kappa: float = SAFETY_KAPPA,
    cbf_gain: float = CBF_GAIN,
    cbf_guard_r: int = CBF_GUARD_R,
) -> Tuple[HierarchicalLyapunovVQPolicy, List[dict], dict]:
    """Train one Horizon-Consistent HLG-VQ-CBF-RL seed strictly on TRAIN [0..911]."""
    dim = num_hlg_policy_params()
    ns = f"e3_5_hlg_hccbf_s{seed}_full"
    train_cfg = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=pcfg.val_episode_ms * MS)

    mean = [0.08 * keyed_normal(ns, 0, "init", d) for d in range(dim)]
    mean[-3] = -0.55
    mean[-1] = 0.65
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
                cbf_use_ref_horizon=True,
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

        lam_sla = max(pcfg.lambda_min, min(pcfg.lambda_max, lam_sla + pcfg.lambda_lr * (elite_sf - pcfg.sla_tol)))
        lam_met = max(pcfg.lam_met_min, min(pcfg.lam_met_max, lam_met + pcfg.lam_met_lr * (elite_miss - pcfg.miss_tol)))

        val_info: dict = {}
        if gen in val_gens:
            mean_pol = HierarchicalLyapunovVQPolicy(
                mean, use_vq=True, ablation_mode="full",
                safety_kappa=safety_kappa, cbf_gain=cbf_gain, cbf_guard_r=cbf_guard_r,
                cbf_use_ref_horizon=True,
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

    pname = f"e3_5_hlg_hccbf_vq_rl_s{seed}"
    pol = HierarchicalLyapunovVQPolicy(
        chosen["theta"], use_vq=True, name=pname, ablation_mode="full",
        safety_kappa=safety_kappa, cbf_gain=cbf_gain, cbf_guard_r=cbf_guard_r,
        cbf_use_ref_horizon=True,
    )
    meta = {
        "seed": seed,
        "algo": "cem_hlg_hccbf_strict_primal_dual",
        "safety_kappa": safety_kappa,
        "cbf_gain": cbf_gain,
        "cbf_guard_r": cbf_guard_r,
        "cbf_use_ref_horizon": True,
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


def _train_e3_5_worker(args: Tuple[int, StrictPrimalDualConfig, SeedSplitConfig, float, float, int]) -> Tuple[int, List[float], str, List[dict], dict]:
    sd, pcfg, seed_cfg, kappa, cbf_g, guard_r = args
    t0 = time.perf_counter()
    pol, hist, meta = train_cem_e3_5_seed(sd, pcfg, seed_cfg, kappa, cbf_g, guard_r)
    meta["train_wall_seconds"] = round(time.perf_counter() - t0, 2)
    return sd, list(pol.theta), pol.name, hist, meta


def _write_e3_5_protocol(out_dir: Path) -> Path:
    path = out_dir / "PROTOCOL.md"
    text = f"""# Stage E3.5 Pre-Registered Protocol (Bug-Fix Successor): Horizon-Consistent Buffered + CBF HLG-VQ-RL (`{out_dir.name}`)

## 1. Root Cause Fixed (No Retroactive Re-Grading of Frozen E3.3 / E3.4)
- Frozen Stage E3.4 (`G1=True, G2=True, G3=False`) failed `E3.4-G3` (`ood_sla_tighten = 43.1%`, same-state VQ `66.8%` / CBF `75.7%`) due to a verified training-horizon truncation mismatch: `episode_allowed_miss_budget` used `cfg.episode_duration_ns = 2.0 s` on `TRAIN` (`B_plc = 2 <= guard_r = 3`), keeping CBF permanently active from cycle 0 during training and inducing CEM to learn negative PLC base logits (`zeroed PLC 99.55% -> 96.50%`).
- **Minimal Principled Fix (`cbf_use_ref_horizon = True`)**: Align `episode_allowed_miss_budget` to the exact same `ref_horizon_ns = 5.0 s` reference horizon already used by `finite_horizon_buffered_miss_budget` (`eff_horizon_ns = max(T_ep, 5.0 s)`), while keeping canonical zero-tuned `safety_kappa = {SAFETY_KAPPA}, cbf_gain = {CBF_GAIN}, cbf_guard_r = {CBF_GUARD_R}`.
- **Data Isolation**: Trained & selected strictly on `TRAIN [0..911]`; CBF-matched rules selected strictly on `TRAIN [0..7]`; evaluated on `DEV [1000..1015]`; **`CERT [2000..2999]` HARD-LOCKED (`allow_cert = False`)**.

## 2. Pre-Registered Dual Gate Verification (NO Claim Narrowing!)
1. **Strict Matched-Control Gates (`E3.5-G1 / G2 / G3`, identical to E3.4)**:
   - `E3.5-G1`: `All-Met >= 90%`, `SF <= 0.005`, beats CBF-matched `TRAIN`-selected `cbf_gvq_g1_h` (`Async p<0.01`, `W-UE p<0.05`), `cbf_la_ag1_h` (`Async p<0.01`), and legacy `gate_vq_g4` / `gate_vq_pack_p3` under two-level hierarchical `(seed x episode)` bootstrap (`B=4000`).
   - `E3.5-G2`: Matched `All-Met >= 90% & SF <= 0.005` with `cem_rl_no_vq_buf_train`, beating it on `Async` and `W-UE` (`boot_p < 0.01`).
   - `E3.5-G3`: `fade` / `storm` / `relax` (`All-Met >= 90%, SF <= 0.005` + `Async > no_vq_buf_train`), `tighten` (`All-Met >= 80%, SF <= 0.005` + `Async > no_vq_buf_train`), AND clean 10-seed causal attribution (zeroing `10/10 p<0.01`, same-state VQ `>= 80%`, same-state CBF `>= 80%`).
2. **Literal Original Non-Narrowed `E3.3` Protocol Gates (`OrigE33-G1 / G2 / G3`)**:
   - Directly verifies against `cem_rl_no_vq` (`E3.3` unbuffered arm) whether `ood_severe_fade` & `ood_sla_tighten` BOTH achieve `SF diff < 0` with at least one `exact_perm_p < 0.05`, alongside `relax`, `storm`, and clean causal attribution.
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def run_stage_e3_5(out_dir: Path = E3_5_OUT_DIR, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    cfg = make_v4_cell_config()
    seed_cfg = SeedSplitConfig()
    pcfg = StrictPrimalDualConfig()

    nvb_ckpt_path = CONTROLS_OUT_DIR / "novq_buf_train_checkpoints.json"
    e33_ckpt_path = E3_3_OUT_DIR / "e3_3_checkpoints.json"
    e34_sweep_path = E3_4_OUT_DIR / "train_cbf_rule_sweep.csv"
    nvb_ckpts = json.loads(nvb_ckpt_path.read_text(encoding="utf-8"))["checkpoints"]
    e33_all = json.loads(e33_ckpt_path.read_text(encoding="utf-8"))["checkpoints"]
    e33_nv_ckpts = e33_all["cem_rl_no_vq"]
    e33_buf_ckpts = e33_all["cem_hlg_buf_vq_rl"]

    proto_path = _write_e3_5_protocol(out_dir)
    reg = {
        "stage": "Stage_E3_5_v4_horizon_consistent_buffered_cbf_hlg_vq_rl",
        "artifact_id": out_dir.name,
        "safety_kappa": SAFETY_KAPPA,
        "cbf_gain": CBF_GAIN,
        "cbf_guard_r": CBF_GUARD_R,
        "cbf_use_ref_horizon": True,
        "protocol_sha256": sha256_file(proto_path),
        "code_sha256": {
            name: sha256_file(Path("r20_6g_tsn/hetero_vq") / name)
            for name in ("config.py", "physics.py", "vq_ledger.py", "env.py", "hlg_vq_rl.py", "stage_e3_3_controls_v4.py", "stage_e3_4_v4.py", "stage_e3_5_v4.py")
        },
        "verified_frozen_control_sha256": {
            "novq_buf_train_checkpoints": sha256_file(nvb_ckpt_path),
            "e3_3_checkpoints": sha256_file(e33_ckpt_path),
            "e3_4_train_cbf_rule_sweep": sha256_file(e34_sweep_path),
        },
        "strict_primal_dual_config": asdict(pcfg),
        "seeds_10": list(E3_SEEDS_10),
        "dev_episodes": list(DEV_EPISODES),
        "cert_locked": True,
    }
    write_json(out_dir / "registration.json", reg)
    print(f"[E3.5] Protocol & registration frozen in {out_dir} (kappa={SAFETY_KAPPA}, cbf_gain={CBF_GAIN}, guard_r={CBF_GUARD_R}, ref_horizon=True)", flush=True)

    # 1. Train 10 independent seeds strictly on TRAIN [0..911]
    t_tr0 = time.perf_counter()
    train_jobs = [(sd, pcfg, seed_cfg, SAFETY_KAPPA, CBF_GAIN, CBF_GUARD_R) for sd in E3_SEEDS_10]
    ckpts: Dict[str, List[float]] = {}
    metas: Dict[str, dict] = {}
    curves: Dict[str, List[dict]] = {}
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_train_e3_5_worker, j): j for j in train_jobs}
        for fut in as_completed(futs):
            sd, theta, pname, hist, meta = fut.result()
            ckpts[str(sd)] = theta
            metas[str(sd)] = meta
            curves[str(sd)] = hist
            done_cnt += 1
            print(
                f"[E3.5 train {done_cnt:02d}/10] {pname} ({meta['train_wall_seconds']}s) | "
                f"tier={meta['selection_tier']} g={meta['selected_gen']} w_vq={meta['learned_w_vq_drift']} | "
                f"TRAIN-val Met={meta['train_val_all_met_3reg']*100:.1f}% SF={meta['train_val_sf_3reg']:.4f} "
                f"Async={meta['train_val_async_3reg']*100:.2f}%",
                flush=True,
            )
    t_train_s = time.perf_counter() - t_tr0
    write_json(out_dir / "e3_5_checkpoints.json", {
        "checkpoints": {"cem_hlg_hccbf_vq_rl": ckpts},
        "train_meta": metas,
        "safety_kappa": SAFETY_KAPPA,
        "cbf_gain": CBF_GAIN,
        "cbf_guard_r": CBF_GUARD_R,
        "cbf_use_ref_horizon": True,
        "train_seconds": round(t_train_s, 3),
        "total_train_episodes_10seeds": sum(m["train_episodes_run"] for m in metas.values()),
        "total_val_episodes_10seeds": sum(m["val_episodes_run"] for m in metas.values()),
    })
    write_json(out_dir / "e3_5_learning_curves.json", curves)
    print(f"[E3.5 Step 1] 10-seed training finished in {t_train_s:.1f}s. Evaluating held-out DEV [1000..1015]...", flush=True)

    # 2. Evaluate held-out DEV [1000..1015] 3-regime in-dist (all arms + TRAIN-selected CBF rule champions)
    rule_map = {pol.name: pol for _, pol in build_e3_4_cbf_rule_grid()}  # type: ignore[attr-defined]
    for _, pol in build_fixed_reference_rules():
        rule_map[pol.name] = pol  # type: ignore[attr-defined]
    cbf_gvq = "cbf_gvq_g1_h"
    cbf_la = "cbf_la_ag1_h"
    eval_rule_names = (cbf_gvq, cbf_la, "cbf_la_l3_h", "bgvq_g1_h", "gate_vq_g4", "gate_vq_pack_p3", "protected_first_witness", "edf")

    t_ev0 = time.perf_counter()
    ind_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = [(nm, -1, rule_map[nm], cfg, seed_cfg) for nm in eval_rule_names]
    for sd in E3_SEEDS_10:
        ind_jobs.append(("cem_hlg_hccbf_vq_rl", sd, HierarchicalLyapunovVQPolicy(ckpts[str(sd)], True, f"e3_5_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R, cbf_use_ref_horizon=True), cfg, seed_cfg))
        ind_jobs.append(("cem_hlg_hccbf_vq_rl_zeroed", sd, HierarchicalLyapunovVQPolicy(ckpts[str(sd)], False, f"e3_5_zr_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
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
    print(f"[E3.5 Step 2] Held-out DEV in-dist eval finished in {t_ind_s:.1f}s. Running 4-regime OOD eval...", flush=True)

    # 3. Held-out DEV [1000..1015] 4-regime OOD evaluation (zero retraining)
    t_ood0 = time.perf_counter()
    ood_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = [(nm, -1, rule_map[nm], cfg, seed_cfg) for nm in (cbf_gvq, cbf_la, "bgvq_g1_h", "protected_first_witness")]
    for sd in E3_SEEDS_10:
        ood_jobs.append(("cem_hlg_hccbf_vq_rl", sd, HierarchicalLyapunovVQPolicy(ckpts[str(sd)], True, f"e3_5_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R, cbf_use_ref_horizon=True), cfg, seed_cfg))
        ood_jobs.append(("cem_rl_no_vq_buf_train", sd, HierarchicalLyapunovVQPolicy(nvb_ckpts[str(sd)], False, f"nvb_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
        ood_jobs.append(("cem_rl_no_vq", sd, HierarchicalLyapunovVQPolicy(e33_nv_ckpts[str(sd)], False, f"e33_nv_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
        ood_jobs.append(("e3_3_hlg_buf_ref", sd, HierarchicalLyapunovVQPolicy(e33_buf_ckpts[str(sd)], True, f"e33_ref_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=0.0), cfg, seed_cfg))

    raw_ood: Dict[str, Dict[str, dict]] = {}
    ep_ood: Dict[str, Dict[str, Dict[str, List[dict]]]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, sd, by_rg, ep_by_rg in pool.map(_eval_ood_ep_worker, ood_jobs):
            raw_ood.setdefault(arm, {})[str(sd)] = by_rg
            ep_ood.setdefault(arm, {})[str(sd)] = ep_by_rg
    t_ood_s = time.perf_counter() - t_ood0
    print(f"[E3.5 Step 3] Held-out DEV 4-regime OOD eval finished in {t_ood_s:.1f}s. Running tighten diag, causal audit & latency...", flush=True)

    # 4. Per-class `ood_sla_tighten` breakdown, clean dual-channel causal audit & latency
    tight_jobs: List[Tuple[str, int, object, CellConfig, SeedSplitConfig]] = []
    for sd in E3_SEEDS_10:
        tight_jobs.append(("cem_hlg_hccbf_vq_rl", sd, HierarchicalLyapunovVQPolicy(ckpts[str(sd)], True, f"e3_5_s{sd}", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R, cbf_use_ref_horizon=True), cfg, seed_cfg))
        tight_jobs.append(("cem_rl_no_vq_buf_train", sd, HierarchicalLyapunovVQPolicy(nvb_ckpts[str(sd)], False, f"nvb_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
        tight_jobs.append(("cem_rl_no_vq", sd, HierarchicalLyapunovVQPolicy(e33_nv_ckpts[str(sd)], False, f"e33_nv_s{sd}", "no_vq", safety_kappa=0.0, cbf_gain=0.0), cfg, seed_cfg))
    for nm in (cbf_gvq, "bgvq_g1_h", "protected_first_witness"):
        tight_jobs.append((nm, -1, rule_map[nm], cfg, seed_cfg))

    tight_raw: Dict[str, List[dict]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for arm, _, drec in pool.map(_diag_tighten_worker, tight_jobs):
            tight_raw.setdefault(arm, []).append(drec)

    tight_breakdown: Dict[str, dict] = {}
    for arm, recs in tight_raw.items():
        n = float(len(recs))
        tight_breakdown[arm] = {
            k: round(sum(r[k] for r in recs) / n, 5)
            for k in ("all_met_frac", "plc_all_met_frac", "vis_all_met_frac", "mean_total_sf", "mean_plc_sf", "mean_vis_sf", "mean_plc_rate", "mean_vis_rate", "mean_plc_wue", "mean_vis_wue", "mean_async_rate")
        }

    clean_causal = run_clean_same_state_vq_and_cbf_audit(ckpts, cfg, SAFETY_KAPPA, CBF_GAIN, CBF_GUARD_R)
    pol_lat = HierarchicalLyapunovVQPolicy(ckpts[str(E3_SEEDS_10[0])], True, "cem_hlg_hccbf_vq_rl", "full", safety_kappa=SAFETY_KAPPA, cbf_gain=CBF_GAIN, cbf_guard_r=CBF_GUARD_R, cbf_use_ref_horizon=True)
    lat_rl_map = _benchmark_latency_us(cfg, pol_lat)  # type: ignore[arg-type]
    lat_gvq_map = _benchmark_latency_us(cfg, rule_map[cbf_gvq])  # type: ignore[arg-type]
    lat_la_map = _benchmark_latency_us(cfg, rule_map[cbf_la])  # type: ignore[arg-type]
    lat_rl_us = float(lat_rl_map["cem_hlg_hccbf_vq_rl"])
    lat_gvq_us = float(lat_gvq_map[cbf_gvq])
    lat_la_us = float(lat_la_map[cbf_la])

    # 5. Aggregate metrics & statistical tests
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
            for k in ("mean_sla_shortfall", "all_slas_met_frac", "motion_plc_rate", "vision_sensor_rate", "async_event_rate", "async_event_worst_ue", "overall_timely_rate", "p99_e2e_delay_ms", "prb_utilization"):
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

    def _s10_ood(arm: str, rg: str, key: str) -> List[float]:
        return [raw_ood[arm][str(sd)][rg][key] for sd in E3_SEEDS_10]

    boot_ind = {
        "e35_vs_novq_buf_async": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_hccbf_vq_rl", "async"), _mat_ind("cem_rl_no_vq_buf_train", "async")),
        "e35_vs_novq_buf_wue": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_hccbf_vq_rl", "wue"), _mat_ind("cem_rl_no_vq_buf_train", "wue")),
        "e35_vs_novq_buf_met": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_hccbf_vq_rl", "met"), _mat_ind("cem_rl_no_vq_buf_train", "met")),
        "e35_vs_novq_buf_p99": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_hccbf_vq_rl", "p99"), _mat_ind("cem_rl_no_vq_buf_train", "p99")),
        "e35_vs_novq_buf_exp_kb": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_hccbf_vq_rl", "exp_kb"), _mat_ind("cem_rl_no_vq_buf_train", "exp_kb")),
        "e35_vs_cbf_gvq_champ_async": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_hccbf_vq_rl", "async"), _mat_ind(cbf_gvq, "async")),
        "e35_vs_cbf_gvq_champ_wue": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_hccbf_vq_rl", "wue"), _mat_ind(cbf_gvq, "wue")),
        "e35_vs_cbf_la_champ_async": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_hccbf_vq_rl", "async"), _mat_ind(cbf_la, "async")),
        "e35_vs_cbf_la_champ_wue": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_hccbf_vq_rl", "wue"), _mat_ind(cbf_la, "wue")),
        "e35_vs_gate_vq_g4_async": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_hccbf_vq_rl", "async"), _mat_ind("gate_vq_g4", "async")),
        "e35_vs_gate_vq_pack_p3_async": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_hccbf_vq_rl", "async"), _mat_ind("gate_vq_pack_p3", "async")),
        "e35_vs_gate_vq_pack_p3_wue": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_hccbf_vq_rl", "wue"), _mat_ind("gate_vq_pack_p3", "wue")),
        "e35_vs_e33_ref_async": hierarchical_paired_bootstrap(_mat_ind("cem_hlg_hccbf_vq_rl", "async"), _mat_ind("e3_3_hlg_buf_ref", "async")),
        "interaction_2x2_async": hierarchical_paired_bootstrap(
            [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(_mat_ind("cem_hlg_hccbf_vq_rl", "async"), _mat_ind("cem_rl_no_vq_buf_train", "async"))],
            [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(_mat_ind(cbf_gvq, "async"), _mat_ind("protected_first_witness", "async"))],
        ),
    }

    zeroed_paired = exact_paired_stats(_s10_ind("cem_hlg_hccbf_vq_rl_zeroed", "mean_sla_shortfall"), _s10_ind("cem_hlg_hccbf_vq_rl", "mean_sla_shortfall"))

    boot_ood: Dict[str, dict] = {}
    exact_ood_vs_novq: Dict[str, dict] = {}
    exact_ood_vs_novq_buf: Dict[str, dict] = {}
    for rg in OOD_REGIMES:
        boot_ood[rg] = {
            "e35_vs_novq_buf_sf": hierarchical_paired_bootstrap(_mat_ood("cem_hlg_hccbf_vq_rl", rg, "sf"), _mat_ood("cem_rl_no_vq_buf_train", rg, "sf")),
            "e35_vs_novq_buf_met": hierarchical_paired_bootstrap(_mat_ood("cem_hlg_hccbf_vq_rl", rg, "met"), _mat_ood("cem_rl_no_vq_buf_train", rg, "met")),
            "e35_vs_novq_buf_async": hierarchical_paired_bootstrap(_mat_ood("cem_hlg_hccbf_vq_rl", rg, "async"), _mat_ood("cem_rl_no_vq_buf_train", rg, "async")),
            "e35_vs_cbf_gvq_champ_async": hierarchical_paired_bootstrap(_mat_ood("cem_hlg_hccbf_vq_rl", rg, "async"), _mat_ood(cbf_gvq, rg, "async")),
        }
        exact_ood_vs_novq[rg] = {
            "shortfall": exact_paired_stats(_s10_ood("cem_hlg_hccbf_vq_rl", rg, "mean_sla_shortfall"), _s10_ood("cem_rl_no_vq", rg, "mean_sla_shortfall")),
            "all_met": exact_paired_stats(_s10_ood("cem_hlg_hccbf_vq_rl", rg, "all_slas_met_frac"), _s10_ood("cem_rl_no_vq", rg, "all_slas_met_frac")),
            "async": exact_paired_stats(_s10_ood("cem_hlg_hccbf_vq_rl", rg, "async_event_rate"), _s10_ood("cem_rl_no_vq", rg, "async_event_rate")),
        }
        exact_ood_vs_novq_buf[rg] = {
            "shortfall": exact_paired_stats(_s10_ood("cem_hlg_hccbf_vq_rl", rg, "mean_sla_shortfall"), _s10_ood("cem_rl_no_vq_buf_train", rg, "mean_sla_shortfall")),
            "all_met": exact_paired_stats(_s10_ood("cem_hlg_hccbf_vq_rl", rg, "all_slas_met_frac"), _s10_ood("cem_rl_no_vq_buf_train", rg, "all_slas_met_frac")),
            "async": exact_paired_stats(_s10_ood("cem_hlg_hccbf_vq_rl", rg, "async_event_rate"), _s10_ood("cem_rl_no_vq_buf_train", rg, "async_event_rate")),
        }

    # 6A. Strict matched-control E3.5 gates
    e35_s = arm_summary["cem_hlg_hccbf_vq_rl"]
    nvb_s = arm_summary["cem_rl_no_vq_buf_train"]
    nv_s = arm_summary["cem_rl_no_vq"]

    def _sig_pos(b: dict, alpha: float) -> bool:
        return b["mean_diff"] > 0.0 and b["ci95_low"] > 0.0 and b["boot_p_two_sided"] < alpha

    g1_strict_prot = e35_s["all_slas_met_frac_mean"] >= 0.90 and e35_s["mean_sla_shortfall_mean"] <= 0.005
    g1_ok = bool(
        g1_strict_prot
        and _sig_pos(boot_ind["e35_vs_cbf_gvq_champ_async"], 0.01) and _sig_pos(boot_ind["e35_vs_cbf_gvq_champ_wue"], 0.05)
        and _sig_pos(boot_ind["e35_vs_cbf_la_champ_async"], 0.01)
        and _sig_pos(boot_ind["e35_vs_gate_vq_g4_async"], 0.01)
        and _sig_pos(boot_ind["e35_vs_gate_vq_pack_p3_async"], 0.01)
        and _sig_pos(boot_ind["e35_vs_gate_vq_pack_p3_wue"], 0.05)
    )
    g2_ok = bool(
        g1_strict_prot and nvb_s["all_slas_met_frac_mean"] >= 0.90 and nvb_s["mean_sla_shortfall_mean"] <= 0.005
        and _sig_pos(boot_ind["e35_vs_novq_buf_async"], 0.01) and _sig_pos(boot_ind["e35_vs_novq_buf_wue"], 0.01)
    )
    g3_fade = ood_summary["ood_severe_fade"]["cem_hlg_hccbf_vq_rl"]["mean_sla_shortfall_mean"] <= 0.005 and ood_summary["ood_severe_fade"]["cem_hlg_hccbf_vq_rl"]["all_slas_met_frac_mean"] >= 0.90 and _sig_pos(boot_ood["ood_severe_fade"]["e35_vs_novq_buf_async"], 0.05)
    g3_storm = ood_summary["ood_async_storm_2x"]["cem_hlg_hccbf_vq_rl"]["mean_sla_shortfall_mean"] <= 0.005 and ood_summary["ood_async_storm_2x"]["cem_hlg_hccbf_vq_rl"]["all_slas_met_frac_mean"] >= 0.90 and _sig_pos(boot_ood["ood_async_storm_2x"]["e35_vs_novq_buf_async"], 0.05)
    g3_relax = ood_summary["ood_sla_relax"]["cem_hlg_hccbf_vq_rl"]["mean_sla_shortfall_mean"] <= 0.005 and ood_summary["ood_sla_relax"]["cem_hlg_hccbf_vq_rl"]["all_slas_met_frac_mean"] >= 0.90 and _sig_pos(boot_ood["ood_sla_relax"]["e35_vs_novq_buf_async"], 0.01)
    g3_tight = ood_summary["ood_sla_tighten"]["cem_hlg_hccbf_vq_rl"]["mean_sla_shortfall_mean"] <= 0.005 and ood_summary["ood_sla_tighten"]["cem_hlg_hccbf_vq_rl"]["all_slas_met_frac_mean"] >= 0.80 and _sig_pos(boot_ood["ood_sla_tighten"]["e35_vs_novq_buf_async"], 0.05)
    g3_causal = zeroed_paired["wins"] == len(E3_SEEDS_10) and zeroed_paired["exact_perm_p"] < 0.01 and clean_causal["mean_vq_prot_promoted_rate"] >= 0.80 and clean_causal["mean_cbf_prot_promoted_rate"] >= 0.80
    g3_ok = bool(g3_fade and g3_storm and g3_relax and g3_tight and g3_causal)

    # 6B. Literal original non-narrowed E3.3 protocol gates (vs `cem_rl_no_vq`)
    p_ind_nv = exact_paired_stats(_s10_ind("cem_hlg_hccbf_vq_rl", "async_event_rate"), _s10_ind("cem_rl_no_vq", "async_event_rate"))
    p_ind_g4 = exact_paired_stats(_s10_ind("cem_hlg_hccbf_vq_rl", "async_event_rate"), [arm_summary["gate_vq_g4"]["async_event_rate_mean"]] * len(E3_SEEDS_10))
    p_ind_pk_a = exact_paired_stats(_s10_ind("cem_hlg_hccbf_vq_rl", "async_event_rate"), [arm_summary["gate_vq_pack_p3"]["async_event_rate_mean"]] * len(E3_SEEDS_10))
    p_ind_pk_w = exact_paired_stats(_s10_ind("cem_hlg_hccbf_vq_rl", "async_worst_ue"), [arm_summary["gate_vq_pack_p3"]["async_worst_ue_mean"]] * len(E3_SEEDS_10))

    orig_g1 = bool(g1_strict_prot and p_ind_g4["mean_diff"] > 0 and p_ind_g4["exact_perm_p"] < 0.01 and p_ind_pk_a["mean_diff"] > 0 and p_ind_pk_a["exact_perm_p"] < 0.01 and p_ind_pk_w["mean_diff"] > 0 and p_ind_pk_w["exact_perm_p"] < 0.01)
    orig_g2 = bool(g1_strict_prot and nv_s["all_slas_met_frac_mean"] >= 0.90 and nv_s["mean_sla_shortfall_mean"] <= 0.005 and p_ind_nv["mean_diff"] > 0 and p_ind_nv["exact_perm_p"] < 0.05)
    sf_f_nv = exact_ood_vs_novq["ood_severe_fade"]["shortfall"]
    sf_t_nv = exact_ood_vs_novq["ood_sla_tighten"]["shortfall"]
    orig_g3 = bool(
        ood_summary["ood_sla_relax"]["cem_hlg_hccbf_vq_rl"]["mean_sla_shortfall_mean"] <= 0.005
        and exact_ood_vs_novq["ood_sla_relax"]["async"]["mean_diff"] > 0 and exact_ood_vs_novq["ood_sla_relax"]["async"]["exact_perm_p"] < 0.05
        and ood_summary["ood_async_storm_2x"]["cem_hlg_hccbf_vq_rl"]["mean_sla_shortfall_mean"] <= 0.005
        and sf_f_nv["mean_diff"] < 0.0 and sf_t_nv["mean_diff"] < 0.0 and (sf_f_nv["exact_perm_p"] < 0.05 or sf_t_nv["exact_perm_p"] < 0.05)
        and zeroed_paired["wins"] == len(E3_SEEDS_10) and zeroed_paired["exact_perm_p"] < 0.01
        and clean_causal["mean_vq_prot_promoted_rate"] >= 0.80
    )

    per_seed_rows: List[dict] = []
    for arm in ("cem_hlg_hccbf_vq_rl", "cem_rl_no_vq_buf_train", "cem_hlg_hccbf_vq_rl_zeroed", "e3_3_hlg_buf_ref"):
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
        "cbf_use_ref_horizon": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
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
        "e3_5_gates": {
            "E3_5_G1_beats_cbf_matched_and_legacy_rules": g1_ok,
            "E3_5_G2_matched_strict_vq_ablation_sig": g2_ok,
            "E3_5_G3_complete_ood_and_clean_causal": g3_ok,
            "E3_5_G3_ood_severe_fade": g3_fade,
            "E3_5_G3_ood_async_storm_2x": g3_storm,
            "E3_5_G3_ood_sla_relax": g3_relax,
            "E3_5_G3_ood_sla_tighten_met80": g3_tight,
            "E3_5_G3_clean_causal_vq_and_cbf": g3_causal,
            "ready_to_draft_stage_e4_cert_protocol": bool(g1_ok and g2_ok and g3_ok),
        },
        "literal_original_e3_3_gates": {
            "OrigE33_G1": orig_g1,
            "OrigE33_G2": orig_g2,
            "OrigE33_G3": orig_g3,
            "OrigE33_ALL_PASS": bool(orig_g1 and orig_g2 and orig_g3),
        },
        "arm_summary_3reg": arm_summary,
        "hierarchical_bootstrap_indist_4000": boot_ind,
        "zeroed_shortfall_exact_paired_10seed": zeroed_paired,
        "ood_summary": ood_summary,
        "hierarchical_bootstrap_ood_4000": boot_ood,
        "exact_ood_vs_novq_10seed": exact_ood_vs_novq,
        "exact_ood_vs_novq_buf_10seed": exact_ood_vs_novq_buf,
        "ood_sla_tighten_per_class_breakdown": tight_breakdown,
        "clean_same_state_vq_and_cbf_audit_10seed": clean_causal,
        "pure_decision_latency_us": {
            "cem_hlg_hccbf_vq_rl": lat_rl_us,
            "cbf_gvq_champ": lat_gvq_us,
            "cbf_la_champ": lat_la_us,
            "lookahead_l3": float(lat_rl_map["lookahead_l3"]),
            "edf": float(lat_rl_map["edf"]),
            "speedup_vs_cbf_lookahead": round(lat_la_us / max(1e-6, lat_rl_us), 2),
        },
        "train_meta": metas,
    }
    write_json(out_dir / "summary.json", summary)
    _write_e3_5_report(out_dir / "REPORT.md", summary)

    g = summary["e3_5_gates"]
    og = summary["literal_original_e3_3_gates"]
    print(
        f"[E3.5] DONE in {summary['elapsed_seconds']}s | w_vq={w_mean:.3f}±{w_std:.3f} | "
        f"E3.5(G1={g['E3_5_G1_beats_cbf_matched_and_legacy_rules']}, G2={g['E3_5_G2_matched_strict_vq_ablation_sig']}, G3={g['E3_5_G3_complete_ood_and_clean_causal']}) | "
        f"OrigE33(G1={og['OrigE33_G1']}, G2={og['OrigE33_G2']}, G3={og['OrigE33_G3']}) | "
        f"Ready_to_Draft_E4={g['ready_to_draft_stage_e4_cert_protocol']}",
        flush=True,
    )
    return summary


def _write_e3_5_report(path: Path, s: dict) -> None:
    g = s["e3_5_gates"]
    og = s["literal_original_e3_3_gates"]
    a = s["arm_summary_3reg"]
    bi = s["hierarchical_bootstrap_indist_4000"]
    os_ = s["ood_summary"]
    bo = s["hierarchical_bootstrap_ood_4000"]
    en = s["exact_ood_vs_novq_10seed"]
    enb = s["exact_ood_vs_novq_buf_10seed"]
    tb = s["ood_sla_tighten_per_class_breakdown"]
    ca = s["clean_same_state_vq_and_cbf_audit_10seed"]
    zp = s["zeroed_shortfall_exact_paired_10seed"]
    lat = s["pure_decision_latency_us"]
    ws = s["learned_w_vq_drift_summary"]
    tc = s["train_cost"]

    lines = [
        f"# Stage E3.5 Report: Horizon-Consistent Buffered + CBF HLG-VQ-RL (`{s['artifact_id']}`)",
        "",
        f"- **Elapsed Time**: `{s['elapsed_seconds']} s` (10-seed Train: `{s['train_seconds']} s`; DEV in-dist: `{s['dev_indist_seconds']} s`; DEV OOD: `{s['dev_ood_seconds']} s`)",
        f"- **Mechanism (Zero-Tuned Canonical + Horizon Fix)**: `kappa = {s['safety_kappa']}`, `cbf_gain = {s['cbf_gain']}`, `cbf_guard_r = {s['cbf_guard_r']}`, `cbf_use_ref_horizon = True` (`5.0 s`) | **Learned `w_vq_drift`**: **`{ws['mean']:.3f} ± {ws['std']:.3f}`**",
        f"- **Training Cost**: `{tc['train_episodes_per_seed_2s']} (2s) + {tc['val_episodes_per_seed_4s']} (4s) = {tc['train_episodes_per_seed_2s'] + tc['val_episodes_per_seed_4s']}` eps/seed (`{tc['total_episodes_10seeds']}` total, `{tc['wall_seconds_8workers']} s` on 8 workers)",
        f"- **Pure Decision Latency**: `cem_hlg_hccbf_vq_rl = {lat['cem_hlg_hccbf_vq_rl']:.1f} us/batch` vs `cbf_la_ag1_h = {lat['cbf_la_champ']:.1f} us/batch` (**`{lat['speedup_vs_cbf_lookahead']:.2f}x`** faster) and `cbf_gvq_g1_h = {lat['cbf_gvq_champ']:.1f} us/batch`",
        "- **Data Isolation**: Trained & selected strictly on `TRAIN [0..911]`; evaluated on `DEV [1000..1015]`; **`CERT [2000..2999]` HARD-LOCKED (`allow_cert=False`)**",
        "",
        "## Pre-Registered Gate Summary (BOTH Strict E3.5 AND Literal Original Non-Narrowed E3.3)",
        "",
        f"- **`E3.5-G1` (Strict Protection + Beats CBF-Matched & Legacy Rules, Hierarchical Bootstrap)**: **`{g['E3_5_G1_beats_cbf_matched_and_legacy_rules']}`**",
        f"- **`E3.5-G2` (Matched Strict-Protection 10-Seed VQ+CBF vs `cem_rl_no_vq_buf_train`)**: **`{g['E3_5_G2_matched_strict_vq_ablation_sig']}`**",
        f"- **`E3.5-G3` (4-Regime OOD Non-Inferiority + `tighten >= 80%` + Dual Causal Audit)**: **`{g['E3_5_G3_complete_ood_and_clean_causal']}`** (`fade={g['E3_5_G3_ood_severe_fade']}`, `storm={g['E3_5_G3_ood_async_storm_2x']}`, `relax={g['E3_5_G3_ood_sla_relax']}`, `tighten={g['E3_5_G3_ood_sla_tighten_met80']}`, `causal={g['E3_5_G3_clean_causal_vq_and_cbf']}`)",
        f"- **Literal Original Non-Narrowed `E3.3` Protocol (`vs cem_rl_no_vq`)**: **`G1={og['OrigE33_G1']}, G2={og['OrigE33_G2']}, G3={og['OrigE33_G3']}` -> `ALL_PASS={og['OrigE33_ALL_PASS']}`**",
        f"- **Ready to Draft Stage E4 Blind `CERT` Protocol**: **`{g['ready_to_draft_stage_e4_cert_protocol']}`**",
        "",
        "## 1. Held-Out `DEV [1000..1015]` 3-Regime Full Multi-Dimensional Comparison",
        "",
        "| Method | Role | SF | All-Met% | PLC% | Vision% | Async% | W-UE% | Overall% | P99 (ms) | Expired (KB) | Flips | PRB% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm, role in (
        ("edf", "Unconstrained Ref"),
        ("protected_first_witness", "(Rule, No-VQ)"),
        ("gate_vq_g4", "Legacy Rule"),
        ("gate_vq_pack_p3", "Legacy Pack Rule"),
        ("bgvq_g1_h", "E3.3 Buf Rule"),
        ("cbf_gvq_g1_h", "(Rule, Buf+CBF, TRAIN-sel)"),
        ("cbf_la_ag1_h", "(Lookahead, Buf+CBF, TRAIN-sel)"),
        ("cem_rl_no_vq", "RL No-VQ (10s)"),
        ("cem_rl_no_vq_buf_train", "(RL, No-VQ+BufTrain, 10s)"),
        ("e3_3_hlg_buf_ref", "Frozen E3.3 Ref (10s)"),
        ("cem_hlg_hccbf_vq_rl", "**(RL, E3.5 HC-CBF, 10s)**"),
        ("cem_hlg_hccbf_vq_rl_zeroed", "E3.5 Zeroed Causal (10s)"),
    ):
        if nm not in a:
            continue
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
        "| OOD Regime | `E3.5 HC-CBF` SF (Met) / Async | `no_vq_buf` SF (Met) / Async | `no_vq` SF (Met) / Async | `cbf_gvq_g1_h` SF (Met) / Async | Δ SF vs `no_vq` (`exact_p`) | Δ SF vs `no_vq_buf` (`exact_p`) | Δ Async vs `no_vq_buf` (`boot_p`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rg in OOD_REGIMES:
        r35 = os_[rg]["cem_hlg_hccbf_vq_rl"]
        rnb = os_[rg]["cem_rl_no_vq_buf_train"]
        rnv = os_[rg]["cem_rl_no_vq"]
        rru = os_[rg]["cbf_gvq_g1_h"]
        s_nv = en[rg]["shortfall"]
        s_nb = enb[rg]["shortfall"]
        ba = bo[rg]["e35_vs_novq_buf_async"]
        lines.append(
            f"| `{rg}` | {r35['mean_sla_shortfall_mean']:.4f} ({r35['all_slas_met_frac_mean']*100:.1f}%) / {r35['async_event_rate_mean']*100:.2f}% | "
            f"{rnb['mean_sla_shortfall_mean']:.4f} ({rnb['all_slas_met_frac_mean']*100:.1f}%) / {rnb['async_event_rate_mean']*100:.2f}% | "
            f"{rnv['mean_sla_shortfall_mean']:.4f} ({rnv['all_slas_met_frac_mean']*100:.1f}%) / {rnv['async_event_rate_mean']*100:.2f}% | "
            f"{rru['mean_sla_shortfall_mean']:.4f} ({rru['all_slas_met_frac_mean']*100:.1f}%) / {rru['async_event_rate_mean']*100:.2f}% | "
            f"{s_nv['mean_diff']:+.4f} (`p={s_nv['exact_perm_p']:.5f}`) | "
            f"{s_nb['mean_diff']:+.4f} (`p={s_nb['exact_perm_p']:.5f}`) | "
            f"{ba['mean_diff']*100:+.2f} pp (`p={ba['boot_p_two_sided']:.4f}`) |"
        )

    lines += [
        "",
        "## 4. `ood_sla_tighten` (`PLC>=99%, Vis>=95%, -1.5 dB`) Per-Class Breakdown",
        "",
        "| Policy | All-Met% | PLC All-Met% | Vis All-Met% | Total SF | PLC SF | Vis SF | PLC Rate (W-UE) | Vis Rate (W-UE) | Async% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for nm in ("cem_hlg_hccbf_vq_rl", "cem_rl_no_vq_buf_train", "cem_rl_no_vq", "cbf_gvq_g1_h", "bgvq_g1_h", "protected_first_witness"):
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
        "## 5. Clean 10-Seed Dual-Channel Causal Attribution",
        "",
        f"- **Frozen VQ+CBF Zeroing Shortfall Degradation**: `{zp['mean_diff']:+.4f}` (`wins = {zp['wins']}/10`, `exact_perm_p = {zp['exact_perm_p']:.5f}`)",
        f"- **Same-State VQ Debt Injection (`vq_sla_debt: 0 -> 1.5`, `CBF == 0`)**: **`{ca['mean_vq_prot_promoted_rate']*100:.1f}%`** (`to U0: {ca['mean_vq_prot_to_u0_rate']*100:.1f}%`)",
        f"- **Same-State CBF Barrier Injection (`R_u -> 1`, `Q == 0`)**: **`{ca['mean_cbf_prot_promoted_rate']*100:.1f}%`** (`to U0: {ca['mean_cbf_prot_to_u0_rate']*100:.1f}%`)",
        f"- **Same-State Async Starvation Injection (`vq_starvation: 0 -> 4.5`)**: **`{ca['mean_async_promoted_rate']*100:.1f}%`**",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage E3.5 Horizon-Consistent Buffered + CBF HLG-VQ-RL")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    run_stage_e3_5(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
