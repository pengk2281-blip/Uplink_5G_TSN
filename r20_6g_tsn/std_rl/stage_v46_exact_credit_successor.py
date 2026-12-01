"""Stage `v4.6-ExactCredit-CPPO` Official Successor Suite (`CERT13 [2576..2639]`, Full `N = 64`).

Preserves ALL `74/74` prior frozen SHA-256 locks (`63` `v4` + `8` `v4.5-StdRL` + `3` `v4.5` audit) 100% untouched!
Upgrades standard Safe-RL to **`EC-CPPO-PID` (Exact-Credit Constrained PPO with Delayed Causal Attribution)**:
  - Exact `grant_batch` back-attribution of NW-TT timely async completions + `prot_skip_hist` back-attribution
    of periodic protected misses + 500 ms intermediate fairness shaping (`P1-1`);
  - Calibrated cost-advantage floor (`0.18`) + smooth anti-windup PID (`12` eps/iter x `74` iters = `960` eps) (`P0-1`);
  - Exact Schulman nonnegative `k3` KL + Running-Norm Huber Dual Critics + bit-exact fused fwd/bwd (`P1-3`).

100% UNIFIED single-slice confirmatory suite (`CERT13 [2576..2639]`, `N = 64`) covering ALL 8 pillars:
  1. Complete `EC_CPPO` `VQ x DynV` 2x2 Factorial (`r=5, 3`), `EC_NoVQ_NoCBF`, Full `r=2..5` Pareto,
     3-Generation Head-to-Head (`v4.6 EC-CPPO` vs `v4.5 CPPO` vs `v4 CEM-ES`, `10` paired seeds),
     `OffPol_4Step_TR` (`5` seeds), Native `120`-ep `r=5/r=3` rules, 3GPP `CG_Type1_PF`, `JWR-PF`;
  2. Complete 7-Way Unified LOO (`-DynV, -CRC, -CBF, -4.30ms, -VQ, -BoundedUtil k=1x, -RL`) on BOTH `r=5` & `r=3`;
  3. Proposition 1 OOD Logit-Scale Curve (`k in {1,2,4,8}`, `10`-seed dominance + `r=5/r=3` live `BLER20`);
  4. `PLC P99 Survival (ms)` 95% CIs & Miss-Consequence Breakdown;
  5. `OARC-DynV` `8x` Hyperparameter Sensitivity (`7` configs on `EC_CPPO_DynV_r5`);
  6. Bit-Exact `CounterfactualAuditPolicy` Mechanism Audit (`r=5` & `r=3`);
  7. Full `N=64` External Validity (`mix_plc_heavy`, unaligned `+2.08 ms` `tsn_2hop`, `multicell_ici`)
     + `20/24/32 UE` Zero-Retrain Cross-Scale Transfer (`N=32`) + Unified `13`-Method Cost/FLOPs/Latency;
  8. Global `28`-Test Cross-Family Holm-Bonferroni (`FWER <= 0.05`: `14` Confirmatory + `14` Exploratory) & `6` Gates.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Dict, List, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config, sha256_file, write_json
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.external_baselines_c6_v4 import CGType1PFBaseline
from r20_6g_tsn.hetero_vq.fair_baselines_and_offpol_c7_v4 import (
    BufferedMLWDFEDFLexBaseline,
    BufferedVQDPPEDFLexBaseline,
    ExactBnBOARCDynVPolicy,
    LogitScaledOARCDynVPolicy,
    measure_prop1_same_state_dominance,
)
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import OARCv3CleanPolicy
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.hetero_vq.probes_e1 import DEV_EPISODES
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import _softplus, make_scaled_cell_config
from r20_6g_tsn.hetero_vq.stage_c4_pareto_and_power_v4 import (
    FairJointWindowReservationRule,
    _agg_arms,
    _agg_shifts,
    _cluster_ind_by_ep,
    holm_bonferroni_adjust,
)
from r20_6g_tsn.hetero_vq.stage_c5_oarc_dynv_closure_v4 import (
    C5_M_BASE_R2_CFG,
    C5_OARC_DYNV_NOCRC_R3_CFG,
    C5_OARC_DYNV_R2_CFG,
    C5_OARC_DYNV_R3_CFG,
    C5_SCALES,
    C5_STATIC_R3_CFG,
    C5_STATIC_R4_CFG,
    C5_STATIC_R5_CFG,
    C5_STRESS_3,
)
from r20_6g_tsn.hetero_vq.stage_c6_icc_globecom_v4 import (
    C6_LOO_NO430_CFG,
    C6_LOO_NOCBF_CFG,
    _apply_holm_inplace,
    _estimate_memory_kb,
    _measure_policy_latency_dist,
    clustered_paired_bootstrap_es,
)
from r20_6g_tsn.hetero_vq.stage_c7_hardening_v4 import C7_OARC_DYNV_R4_CFG, C7_OARC_DYNV_R5_CFG
from r20_6g_tsn.hetero_vq.stage_c8_v4_freeze_v4 import (
    C8_SHIFTS,
    C8_TRAIN120_RULES,
    _c8_main_worker,
    clustered_2x2_interaction,
    clustered_mean_ci,
    compute_miss_consequence_breakdown,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_controls_v4 import make_buffered_target_v4_config
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_OUT_DIR, E3_7_V_MAX
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.hetero_vq.verify_v4_final_freeze import _check_protocol_hashes
from r20_6g_tsn.std_rl.cmdp_rollout import CMDPTransition, critic16_forward, num_critic16_params
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import (
    CPPOExactCreditR2Config,
    ExactCreditCMDPCollector,
    train_cppo_exact_credit_v46r2,
)
from r20_6g_tsn.std_rl.cppo_tuned_v46 import (
    _AdamWState,
    _AntiWindupPIDLagrangian,
    _RunningNorm,
    bu4_actor_fused_ppo_step,
    critic16_fused_huber_backward_add,
)
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _eval_train_val_3reg, _select_lex_val
from r20_6g_tsn.std_rl.stage_v45_readonly_audit import (
    AUDIT_OUT_DIR,
    LOO_NO430_R5_CFG,
    LOO_NOCBF_DYNV_CFG,
    LOO_NOCRC_R5_CFG,
    _prop1_logit_worker,
    _scale_audit_worker,
    verify_all_71_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.stage_v45_stdrl_successor import (
    V45_EXTVAL_REGIMES,
    V45_SEEDS_5,
    V45_TRAINED_BUNDLE,
    _cf_audit_worker,
    _extval_worker,
    _sens_worker,
)


V46_OUT_DIR = Path("r20_6g_tsn/artifacts/v46_exact_credit_cppo_20261128")
V46_TRAINED_BUNDLE = V46_OUT_DIR / "v46_ec_cppo_trained_bundle.json"

# Brand-new untouched 64-episode disjoint confirmatory slice (`CERT1..12` used [2000..2575])
CERT13_EPISODES: Tuple[int, ...] = tuple(range(2576, 2640))

# Exact `T4_ExactCredit_Calib` champion config verified on DEV [1000..1015]
V46_EC_CPPO_VQ_CFG = CPPOExactCreditR2Config(
    cost_adv_std_floor=0.18,
    safe_integral_decay=0.965,
    lam_init=0.65,
    lam_min=0.25,
    lam_max=2.2,
    miss_cost_weight=1.40,
    pos_drift_weight=0.08,
    q_level_weight=0.015,
    actor_weight_decay=0.0,
    scalar_lr_scale=1.0,
)

# Fair uncapped-PID NoVQ anchor (`use_vq=False`, matched 960 eps exact, fair `lam_max=18.0` like v4.5!)
V46_EC_CPPO_NOVQ_CFG = CPPOExactCreditR2Config(
    cost_adv_std_floor=0.15,
    cost_tol=0.0005,
    miss_err_weight=0.045,
    lam_init=2.5,
    kp=5.0,
    ki=3.5,
    kd=2.0,
    lam_min=0.50,
    lam_max=18.0,
    safe_integral_decay=0.98,
    miss_cost_weight=1.40,
    pos_drift_weight=0.08,
    q_level_weight=0.015,
    actor_weight_decay=0.0,
    scalar_lr_scale=1.0,
)


def verify_all_74_prior_locks_untouched() -> Tuple[int, int, int]:
    """Verify ALL 63 frozen `v4` + 8 frozen `v4.5` + 3 frozen `v4.5` audit locks = 74 total untouched."""
    v4_n, v45_n = verify_all_71_prior_locks_untouched()
    aud_n = _check_protocol_hashes(AUDIT_OUT_DIR / "PROTOCOL.md")
    if v4_n + v45_n + aud_n != 74:
        raise RuntimeError(f"Expected 74 prior frozen locks, got {v4_n + v45_n + aud_n}")
    return v4_n, v45_n, aud_n


# ---------------------------------------------------------------------------
# 1. Exact-Credit `NoVQ` Trainer (`use_vq=False`, `960` eps, identical loop to VQ)
# ---------------------------------------------------------------------------

def train_ec_cppo_novq(
    seed: int,
    cfg: CPPOExactCreditR2Config = V46_EC_CPPO_NOVQ_CFG,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
) -> Tuple[List[float], dict]:
    """Train 1 seed of fair uncapped-PID `EC_CPPO_NoVQ` (`use_vq=False`, buffered targets, `960` eps exact)."""
    t0 = time.perf_counter()
    dim_a = num_hlg_policy_params()
    dim_c = num_critic16_params()
    ns = f"stdrl_v46_ec_novq_s{seed}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[222] = -0.50
    theta[223] = 0.0
    theta[224] = 1.55
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    opt_a = _AdamWState(dim_a, lr=cfg.actor_lr_init, weight_decay=0.0, decay_end_idx=222)
    opt_r = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    opt_c = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    pid = _AntiWindupPIDLagrangian(
        lam_init=cfg.lam_init,
        kp=cfg.kp,
        ki=cfg.ki,
        kd=cfg.kd,
        lam_min=cfg.lam_min,
        lam_max=cfg.lam_max,
        err_ema_beta=cfg.err_ema_beta,
        safe_integral_decay=cfg.safe_integral_decay,
    )
    norm_r = _RunningNorm(std_floor=1.0)
    norm_c = _RunningNorm(std_floor=0.20)

    train_cfg = make_buffered_target_v4_config(cfg.train_episode_ms * MS, safety_kappa=SAFETY_KAPPA)
    val_cfg = make_buffered_target_v4_config(cfg.val_episode_ms * MS, safety_kappa=SAFETY_KAPPA)

    val_start = max(8, int(0.35 * cfg.iterations))
    val_iters = {
        int(round(val_start + i * (cfg.iterations - 1 - val_start) / float(cfg.n_val_evals - 1)))
        for i in range(cfg.n_val_evals)
    }
    val_iters.add(cfg.iterations - 1)

    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    rng = random.Random(20261130 + seed * 997 + cfg.iterations)
    train_eps = 0
    val_eps = 0
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")

    for it in range(cfg.iterations):
        frac = it / float(max(1, cfg.iterations - 1))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_final + (cfg.temp_init - cfg.temp_final) * cos_f
        opt_a.lr = cfg.actor_lr_final + (cfg.actor_lr_init - cfg.actor_lr_final) * cos_f

        rollout_items: List[Tuple[CMDPTransition, float, float, float, float]] = []
        ep_sfs, ep_mets = [], []
        batch_ret_r: List[float] = []
        batch_ret_c: List[float] = []

        for k in range(cfg.episodes_per_iter):
            ep_id = (seed * 67 + it * cfg.episodes_per_iter + k) % 900
            rg = regimes[k % 3]
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
            coll = ExactCreditCMDPCollector(
                theta, temp, ns, it * 32 + k + 1, use_vq=False,
                miss_cost_weight=cfg.miss_cost_weight, pos_drift_weight=cfg.pos_drift_weight, q_level_weight=cfg.q_level_weight,
            )
            res = run_episode("train", ep_id, train_cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)

            trs = coll.transitions
            if not trs:
                continue
            trs[-1].step_reward += (
                coll._unattributed_async_rew
                + 4.0 * res.class_timely_rate["async_event"]
                + 4.0 * cfg.fair_weight * res.class_worst_ue_rate["async_event"]
            )
            miss_ind = 0.0 if res.all_protected_slas_met else 1.0
            trs[-1].step_cost += 6.0 * res.sla_shortfall_sum + 0.60 * miss_ind

            T = len(trs)
            vr = [norm_r.denormalize(critic16_forward(phi_r, tr.critic_feat)[1]) for tr in trs]
            vc = [norm_c.denormalize(critic16_forward(phi_c, tr.critic_feat)[1]) for tr in trs]
            adv_r, ret_r, adv_c, ret_c = [0.0] * T, [0.0] * T, [0.0] * T, [0.0] * T
            gr = gc = 0.0
            for t in range(T - 1, -1, -1):
                vr_nxt = 0.0 if t == T - 1 else vr[t + 1]
                vc_nxt = 0.0 if t == T - 1 else vc[t + 1]
                gr = (trs[t].step_reward + cfg.gamma * vr_nxt - vr[t]) + cfg.gamma * cfg.gae_lambda * gr
                gc = (trs[t].step_cost + cfg.gamma * vc_nxt - vc[t]) + cfg.gamma * cfg.gae_lambda * gc
                adv_r[t], ret_r[t] = gr, gr + vr[t]
                adv_c[t], ret_c[t] = gc, gc + vc[t]
            batch_ret_r.extend(ret_r)
            batch_ret_c.extend(ret_c)
            for t in range(T):
                rollout_items.append((trs[t], adv_r[t], ret_r[t], adv_c[t], ret_c[t]))

        if rollout_items:
            norm_r.update_batch(batch_ret_r)
            norm_c.update_batch(batch_ret_c)
            ar_vals = [x[1] for x in rollout_items]
            ac_vals = [x[3] for x in rollout_items]
            n_tot = float(len(rollout_items))
            mr = sum(ar_vals) / n_tot
            sr = math.sqrt(sum((v - mr) ** 2 for v in ar_vals) / n_tot + 1e-8)
            mc = sum(ac_vals) / n_tot
            sc_eff = max(math.sqrt(sum((v - mc) ** 2 for v in ac_vals) / n_tot + 1e-8), cfg.cost_adv_std_floor)
            lam_now = pid.lam
            inv_denom = 1.0 / (1.0 + lam_now)
            comb = [(((ar - mr) / sr) - lam_now * ((ac - mc) / sc_eff)) * inv_denom for ar, ac in zip(ar_vals, ac_vals)]
            mca = sum(comb) / n_tot
            sca = math.sqrt(sum((v - mca) ** 2 for v in comb) / n_tot + 1e-8)
            dataset = [
                (rollout_items[i][0], (comb[i] - mca) / sca, norm_r.normalize(rollout_items[i][2]), norm_c.normalize(rollout_items[i][4]))
                for i in range(len(rollout_items))
            ]
            mb_size = max(48, len(dataset) // cfg.n_minibatches)
            kl_stop = False
            for _ in range(cfg.ppo_epochs):
                if kl_stop:
                    break
                rng.shuffle(dataset)
                for start in range(0, len(dataset), mb_size):
                    mb = dataset[start : start + mb_size]
                    if len(mb) < 24:
                        continue
                    inv_mb = 1.0 / float(len(mb))
                    g_a, g_r, g_c = [0.0] * dim_a, [0.0] * dim_c, [0.0] * dim_c
                    kl_sum, kl_cnt = 0.0, 0
                    for tr, adv_n, rr_norm, rc_norm in mb:
                        ks, kn = bu4_actor_fused_ppo_step(
                            theta, tr.elig_feats, tr.picks, temp, adv_n, cfg.clip_eps, inv_mb, cfg.entropy_coef, g_a, v_max=E3_7_V_MAX
                        )
                        kl_sum += ks
                        kl_cnt += kn
                        critic16_fused_huber_backward_add(phi_r, tr.critic_feat, rr_norm, inv_mb, cfg.huber_delta, g_r)
                        critic16_fused_huber_backward_add(phi_c, tr.critic_feat, rc_norm, inv_mb, cfg.huber_delta, g_c)
                    if (kl_sum / float(max(1, kl_cnt))) > cfg.target_kl_k3:
                        kl_stop = True
                        break
                    opt_a.step(theta, g_a, ascent=True, clip_norm=1.2)
                    opt_r.step(phi_r, g_r, ascent=False, clip_norm=2.0)
                    opt_c.step(phi_c, g_c, ascent=False, clip_norm=2.0)

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        raw_err = (mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met)
        pid.update(raw_err, strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol))

        if it in val_iters:
            m_met, m_sf, m_asy, m_wue, obj = _eval_train_val_3reg(theta, val_cfg, seed_cfg, cfg.fair_weight, use_vq=False)
            val_eps += len(VAL_PAIRS_12)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(theta)))

    tier, best = _select_lex_val(val_records)
    best_th = best[6]
    meta = {
        "seed": seed,
        "algo": f"ec_cppo_novq_{train_eps + val_eps}ep",
        "use_vq": False,
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "selection_tier": tier,
        "selected_iter": best[5],
        "train_val_all_met": round(best[0], 4),
        "train_val_sf": round(best[1], 6),
        "train_val_async": round(best[2], 5),
        "train_val_wue": round(best[3], 5),
        "mlp_w_norm": round(math.sqrt(sum(v * v for v in best_th[:222])), 3),
        "final_pid_lam": round(pid.lam, 4),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return best_th, meta


def _v46_train_worker(args):
    fam, sd = args
    if fam == "ec_cppo_vq":
        th, meta = train_cppo_exact_credit_v46r2(seed=sd, cfg=V46_EC_CPPO_VQ_CFG, tag="T4_ExactCredit_Calib")
    elif fam == "ec_cppo_novq":
        th, meta = train_ec_cppo_novq(seed=sd, cfg=V46_EC_CPPO_NOVQ_CFG)
    else:
        raise ValueError(fam)
    return fam, sd, th, meta


def train_v46_bundle(out_path: Path = V46_TRAINED_BUNDLE, max_workers: int = 16) -> dict:
    """Train ALL `10` `EC_CPPO_VQ` + `10` fair `EC_CPPO_NoVQ` seeds strictly on `16 UE TRAIN [0..911]` (`960` eps)."""
    verify_all_74_prior_locks_untouched()
    if out_path.exists():
        print(f"[v4.6 TRAIN] Loaded existing frozen bundle: {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    V46_OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [("ec_cppo_vq", sd) for sd in E3_SEEDS_10] + [("ec_cppo_novq", sd) for sd in E3_SEEDS_10]
    ckpts: Dict[str, Dict[str, List[float]]] = {}
    metas: Dict[str, Dict[str, dict]] = {}
    print(f"[v4.6 TRAIN] Training {len(jobs)} Exact-Credit Safe-RL jobs (10 VQ + 10 NoVQ) on TRAIN [0..911]...", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for fam, sd, th, meta in pool.map(_v46_train_worker, jobs):
            ckpts.setdefault(fam, {})[str(sd)] = th
            metas.setdefault(fam, {})[str(sd)] = meta
            print(
                f"  [TRAIN] {fam} sd={sd} ({meta['wall_seconds']}s) | "
                f"val={meta['train_val_all_met']*100:.1f}%/{meta['train_val_async']*100:.2f}% "
                f"it={meta['selected_iter']} lam={meta['final_pid_lam']} ||w||={meta['mlp_w_norm']} ({meta['selection_tier']})",
                flush=True,
            )
    bundle = {
        "train_split": "TRAIN[0..911]_16UE_3REG_EXACT_960EP_ZERO_DEV_CERT_LEAKAGE",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "checkpoints": ckpts,
        "meta": metas,
    }
    write_json(out_path, bundle)
    print(f"[v4.6 TRAIN] Saved frozen bundle to {out_path} ({bundle['elapsed_seconds']}s total).", flush=True)
    return bundle


# ---------------------------------------------------------------------------
# 2. Unified 13-Method Cost, Analytical FLOPs & `16 / 32 UE` Latency Benchmark
# ---------------------------------------------------------------------------

def _run_v46_cost_benchmark(v46_b: dict, v45_b: dict, ckpts_e37: dict, rules120_r3: dict) -> dict:
    cfg16 = make_v4_cell_config()
    cfg32 = make_scaled_cell_config("bw40_32ue")
    th_ec = v46_b["checkpoints"]["ec_cppo_vq"]["11"]
    th_ecnv = v46_b["checkpoints"]["ec_cppo_novq"]["11"]
    th_v45 = v45_b["checkpoints"]["cppo_pid_bal_vq"]["11"]
    th_off = v45_b["checkpoints"]["offpol_4step_tr_vq"]["11"]
    th_cem = ckpts_e37["bu4_hlg_buf_vq_rl"]["11"]
    ec_wall = round(sum(m["wall_seconds"] for m in v46_b["meta"]["ec_cppo_vq"].values()) / 10.0, 1)
    v45_wall = round(sum(m["wall_seconds"] for m in v45_b["meta"]["cppo_pid_bal_vq"].values()) / 10.0, 1)
    off_wall = round(sum(m["wall_seconds"] for m in v45_b["meta"]["offpol_4step_tr_vq"].values()) / 5.0, 1)
    r5_vq_p = v45_b["native_r5_rules_120ep"]["best_vqdpp_r5_native"]["params"]
    r5_ml_p = v45_b["native_r5_rules_120ep"]["best_mlwdf_r5_native"]["params"]
    r3_vq_p = rules120_r3["best_vqdpp_strict"]["params"]
    r3_ml_p = rules120_r3["best_mlwdf_strict"]["params"]

    entries = [
        ("EC_CPPO_DynV_r5 (v4.6 Default)", OARCv3CleanPolicy(th_ec, True, "c_ec5", "full", C7_OARC_DYNV_R5_CFG), 225, 192, 7040, 14080, "888+72=960", ec_wall),
        ("EC_CPPO_DynV_r3 (v4.6 Eff)", OARCv3CleanPolicy(th_ec, True, "c_ec3", "full", C5_OARC_DYNV_R3_CFG), 225, 192, 7040, 14080, "888+72=960", ec_wall),
        ("EC_CPPO_Static_r5 (v4.6)", OARCv3CleanPolicy(th_ec, True, "c_ecs5", "full", C5_STATIC_R5_CFG), 225, 192, 7040, 14080, "888+72=960", ec_wall),
        ("EC_CPPO_NoVQ_DynV_r5 (v4.6)", OARCv3CleanPolicy(th_ecnv, False, "c_ecnv", "no_vq", C7_OARC_DYNV_R5_CFG, allow_lex_cbf_when_novq=True), 225, 192, 7040, 14080, "888+72=960", ec_wall),
        ("Exact_BnB_EC_CPPO_r3 (Same Front)", ExactBnBOARCDynVPolicy(th_ec, True, "c_bnb", "full", C5_OARC_DYNV_R3_CFG), 225, 192, 7040, 14080, "888+72=960", ec_wall),
        ("CPPO_v45_DynV_r5 (v4.5 StdRL)", OARCv3CleanPolicy(th_v45, True, "c_v45", "full", C7_OARC_DYNV_R5_CFG), 225, 192, 7040, 14080, "888+72=960", v45_wall),
        ("OffPol_4Step_TR_r5 (Off-Policy)", OARCv3CleanPolicy(th_off, True, "c_off", "full", C7_OARC_DYNV_R5_CFG), 225, 192, 7040, 14080, "888+72=960", off_wall),
        ("CEM_Frozen_DynV_r5 (v4 ES Ref)", OARCv3CleanPolicy(th_cem, True, "c_cem", "full", C7_OARC_DYNV_R5_CFG), 225, 192, 7040, 14080, "896+72=968", 263.2),
        ("Tuned120_VQDPP_r5_native", BufferedVQDPPEDFLexBaseline("c_vq5", r_min=5, enable_dyn_v=False, **r5_vq_p), 0, 48, 640, 1280, "16x120=1920", 142.9),
        ("Tuned120_MLWDF_r5_native", BufferedMLWDFEDFLexBaseline("c_ml5", r_min=5, **r5_ml_p), 0, 64, 640, 1280, "16x120=1920", 142.9),
        ("Tuned120_VQDPP_r3", BufferedVQDPPEDFLexBaseline("c_vq3", r_min=3, enable_dyn_v=False, **r3_vq_p), 0, 48, 640, 1280, "16x120=1920", 363.1),
        ("CG_Type1_PF (3GPP Rel-16/18)", CGType1PFBaseline("c_cg"), 0, 16, 320, 640, "0 (Rule)", 0.0),
        ("jwr_pf_fair (TSCAI Fair)", FairJointWindowReservationRule("c_jwr"), 0, 16, 320, 640, "0 (Rule)", 0.0),
    ]
    rows: Dict[str, dict] = {}
    for lbl, pol, n_p, st_fl, fl16, fl32, bud, tw in entries:
        l16 = _measure_policy_latency_dist(cfg16, pol, n_batches=300, warmup_batches=50, n_trials=3)
        l32 = _measure_policy_latency_dist(cfg32, pol, n_batches=150, warmup_batches=30, n_trials=3)
        rows[lbl] = {
            "params": n_p,
            "state_and_weights_kb": _estimate_memory_kb(n_p, st_fl),
            "flops_per_batch_16ue": fl16,
            "flops_per_batch_32ue": fl32,
            "train_val_episodes": bud,
            "train_wall_s_per_seed": tw,
            "lat_16ue": l16,
            "lat_32ue": l32,
        }
    return rows


# ---------------------------------------------------------------------------
# 3. Main Official Unified Suite (`dev` preflight & one-shot `cert13`)
# ---------------------------------------------------------------------------

def run_stage_v46(phase: str, out_dir: Path = V46_OUT_DIR, max_workers: int = 16) -> dict:
    t0 = time.perf_counter()
    v4_n, v45_n, aud_n = verify_all_74_prior_locks_untouched()
    mod_sha = sha256_file(Path("r20_6g_tsn/std_rl/stage_v46_exact_credit_successor.py"))

    if not V46_TRAINED_BUNDLE.exists():
        raise FileNotFoundError(f"Missing frozen v4.6 trained bundle: {V46_TRAINED_BUNDLE}. Run --prepare-train first!")
    v46_b = json.loads(V46_TRAINED_BUNDLE.read_text(encoding="utf-8"))
    v45_b = json.loads(V45_TRAINED_BUNDLE.read_text(encoding="utf-8"))
    ckpts_e37 = json.loads((E3_7_OUT_DIR / "e3_7_checkpoints.json").read_text(encoding="utf-8"))["checkpoints"]
    rules120_r3 = json.loads(C8_TRAIN120_RULES.read_text(encoding="utf-8"))

    ec_vq = v46_b["checkpoints"]["ec_cppo_vq"]
    ec_nv = v46_b["checkpoints"]["ec_cppo_novq"]
    v45_vq = v45_b["checkpoints"]["cppo_pid_bal_vq"]
    off_vq = v45_b["checkpoints"]["offpol_4step_tr_vq"]
    cem_vq = ckpts_e37["bu4_hlg_buf_vq_rl"]
    r5_vq_p = v45_b["native_r5_rules_120ep"]["best_vqdpp_r5_native"]["params"]
    r5_ml_p = v45_b["native_r5_rules_120ep"]["best_mlwdf_r5_native"]["params"]
    r3_vq_p = rules120_r3["best_vqdpp_strict"]["params"]
    r3_ml_p = rules120_r3["best_mlwdf_strict"]["params"]

    if phase == "dev":
        split, episodes, sub_eps, allow_cert, tag = "dev", DEV_EPISODES, DEV_EPISODES, False, "dev"
    elif phase == "cert13":
        split, episodes, sub_eps, allow_cert, tag = "cert", CERT13_EPISODES, CERT13_EPISODES[:32], True, "cert13"
    else:
        raise ValueError(phase)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"v46_main_{tag}.json"

    if cache_path.exists():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        ind_raw, ind_ep = saved["ind_raw"], saved["ind_ep"]
        sh_raw, sh_ep = saved["sh_raw"], saved["sh_ep"]
        prop1_dom, prop1_curve = saved["prop1_dom"], saved["prop1_curve"]
        sens_raw, cf_raw = saved["sens_raw"], saved["cf_raw"]
        ext_raw, ext_ep = saved["ext_raw"], saved["ext_ep"]
        scale_raw, scale_ep = saved["scale_raw"], saved["scale_ep"]
        cost_13 = saved["cost_13"]
        print(f"[v4.6 {tag.upper()}] Loaded cached results.", flush=True)
    else:
        # ---- Suite V46-0: Cool-CPU Single-Core Latency & Cost Benchmark FIRST (avoids post-burn thermal throttling!) ----
        p_cost = out_dir / f"v46_part_{tag}_cost.json"
        if p_cost.exists():
            cost_13 = json.loads(p_cost.read_text(encoding="utf-8"))
        else:
            t_c = time.perf_counter()
            import gc
            gc.collect()
            cost_13 = _run_v46_cost_benchmark(v46_b, v45_b, ckpts_e37, rules120_r3)
            write_json(p_cost, cost_13)
            print(f"[v4.6 {tag.upper()}] Suite V46-0 Cool-CPU Latency/Cost done in {time.perf_counter() - t_c:.1f}s (EC_r5 16UE P99={cost_13['EC_CPPO_DynV_r5 (v4.6 Default)']['lat_16ue']['p99_us']}us).", flush=True)

        # ---- Suite V46-1 & V46-2a: Complete Core + 3-Gen Comparison + Complete 7-Way LOO (Full N=64!) ----
        p_s1 = out_dir / f"v46_part_{tag}_s1.json"
        if p_s1.exists():
            d1 = json.loads(p_s1.read_text(encoding="utf-8"))
            ind_raw, ind_ep, sh_raw, sh_ep = d1["ind_raw"], d1["ind_ep"], d1["sh_raw"], d1["sh_ep"]
            print(f"[v4.6 {tag.upper()}] Loaded cached Suite V46-1/2a.", flush=True)
        else:
            t1 = time.perf_counter()
            jobs = [
                ("Tuned120_VQDPP_r5_native", -1, BufferedVQDPPEDFLexBaseline("vq5", r_min=5, enable_dyn_v=False, **r5_vq_p), C8_SHIFTS, split, episodes, allow_cert),
                ("Tuned120_MLWDF_r5_native", -1, BufferedMLWDFEDFLexBaseline("ml5", r_min=5, **r5_ml_p), C8_SHIFTS, split, episodes, allow_cert),
                ("Tuned120_VQDPP_r3", -1, BufferedVQDPPEDFLexBaseline("vq3", r_min=3, enable_dyn_v=False, **r3_vq_p), C8_SHIFTS, split, episodes, allow_cert),
                ("Tuned120_MLWDF_r3", -1, BufferedMLWDFEDFLexBaseline("ml3", r_min=3, **r3_ml_p), C8_SHIFTS, split, episodes, allow_cert),
                ("CG_Type1_PF", -1, CGType1PFBaseline("cg_t1"), C8_SHIFTS, split, episodes, allow_cert),
                ("jwr_pf_fair", -1, FairJointWindowReservationRule("jwr_pf"), C8_SHIFTS, split, episodes, allow_cert),
            ]
            for sd in E3_SEEDS_10:
                s = str(sd)
                th, th_nv = ec_vq[s], ec_nv[s]
                th_45, th_cem = v45_vq[s], cem_vq[s]
                jobs.append(("EC_CPPO_DynV_r5", sd, OARCv3CleanPolicy(th, True, f"ed5_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_CPPO_Static_r5", sd, OARCv3CleanPolicy(th, True, f"es5_{sd}", "full", C5_STATIC_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_CPPO_NoVQ_DynV_r5", sd, OARCv3CleanPolicy(th_nv, False, f"envd5_{sd}", "no_vq", C7_OARC_DYNV_R5_CFG, allow_lex_cbf_when_novq=True), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_CPPO_NoVQ_Static_r5", sd, OARCv3CleanPolicy(th_nv, False, f"envs5_{sd}", "no_vq", C5_STATIC_R5_CFG, allow_lex_cbf_when_novq=True), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_CPPO_DynV_r3", sd, OARCv3CleanPolicy(th, True, f"ed3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_CPPO_Static_r3", sd, OARCv3CleanPolicy(th, True, f"es3_{sd}", "full", C5_STATIC_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_CPPO_NoVQ_DynV_r3", sd, OARCv3CleanPolicy(th_nv, False, f"envd3_{sd}", "no_vq", C5_OARC_DYNV_R3_CFG, allow_lex_cbf_when_novq=True), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_CPPO_NoVQ_Static_r3", sd, OARCv3CleanPolicy(th_nv, False, f"envs3_{sd}", "no_vq", C5_STATIC_R3_CFG, allow_lex_cbf_when_novq=True), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_CPPO_NoVQ_NoCBF", sd, OARCv3CleanPolicy(th_nv, False, f"envnc_{sd}", "no_vq", C6_LOO_NOCBF_CFG, allow_lex_cbf_when_novq=False), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_CPPO_DynV_r4", sd, OARCv3CleanPolicy(th, True, f"ed4_{sd}", "full", C7_OARC_DYNV_R4_CFG), C5_STRESS_3, split, episodes, allow_cert))
                jobs.append(("EC_CPPO_Static_r4", sd, OARCv3CleanPolicy(th, True, f"es4_{sd}", "full", C5_STATIC_R4_CFG), C5_STRESS_3, split, episodes, allow_cert))
                jobs.append(("EC_CPPO_DynV_r2", sd, OARCv3CleanPolicy(th, True, f"ed2_{sd}", "full", C5_OARC_DYNV_R2_CFG), C5_STRESS_3, split, episodes, allow_cert))
                jobs.append(("EC_CPPO_Static_r2", sd, OARCv3CleanPolicy(th, True, f"es2_{sd}", "full", C5_M_BASE_R2_CFG), C5_STRESS_3, split, episodes, allow_cert))
                jobs.append(("EC_LOO_NoCRC_r5", sd, OARCv3CleanPolicy(th, True, f"lnc5_{sd}", "full", LOO_NOCRC_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_LOO_NoCRC_r3", sd, OARCv3CleanPolicy(th, True, f"lnc3_{sd}", "full", C5_OARC_DYNV_NOCRC_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_LOO_NoCBF_DynV", sd, OARCv3CleanPolicy(th, True, f"lnb_{sd}", "full", LOO_NOCBF_DYNV_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_LOO_No430ms_r5", sd, OARCv3CleanPolicy(th, True, f"ln45_{sd}", "full", LOO_NO430_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_LOO_No430ms_r3", sd, OARCv3CleanPolicy(th, True, f"ln43_{sd}", "full", C6_LOO_NO430_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_LOO_LinearUtil_r5", sd, LogitScaledOARCDynVPolicy(th, False, 1.0, f"llu5_{sd}", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("EC_LOO_LinearUtil_r3", sd, LogitScaledOARCDynVPolicy(th, False, 1.0, f"llu3_{sd}", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("CPPO_v45_DynV_r5", sd, OARCv3CleanPolicy(th_45, True, f"v45d5_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("CPPO_v45_DynV_r3", sd, OARCv3CleanPolicy(th_45, True, f"v45d3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("CEM_Frozen_DynV_r5", sd, OARCv3CleanPolicy(th_cem, True, f"cem5_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("CEM_Frozen_DynV_r3", sd, OARCv3CleanPolicy(th_cem, True, f"cem3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))
            for sd in V45_SEEDS_5:
                th_off = off_vq[str(sd)]
                jobs.append(("OffPol_4Step_TR_r5", sd, OARCv3CleanPolicy(th_off, True, f"off5_{sd}", "full", C7_OARC_DYNV_R5_CFG), C8_SHIFTS, split, episodes, allow_cert))
                jobs.append(("OffPol_4Step_TR_r3", sd, OARCv3CleanPolicy(th_off, True, f"off3_{sd}", "full", C5_OARC_DYNV_R3_CFG), C8_SHIFTS, split, episodes, allow_cert))

            ind_raw, ind_ep, sh_raw, sh_ep = {}, {}, {}, {}
            print(f"[v4.6 {tag.upper()}] Running Suite V46-1/2a ({len(jobs)} jobs, N={len(episodes)})...", flush=True)
            done_n = 0
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                for arm, sd, i3, ie, sa, se in pool.map(_c8_main_worker, jobs):
                    ind_raw.setdefault(arm, {})[str(sd)] = i3
                    ind_ep.setdefault(arm, {})[str(sd)] = ie
                    sh_raw.setdefault(arm, {})[str(sd)] = sa
                    sh_ep.setdefault(arm, {})[str(sd)] = se
                    done_n += 1
                    if done_n % 32 == 0 or done_n == len(jobs):
                        print(f"  [Suite V46-1/2a] {done_n}/{len(jobs)} done ({time.perf_counter() - t1:.1f}s)", flush=True)
            write_json(p_s1, {"ind_raw": ind_raw, "ind_ep": ind_ep, "sh_raw": sh_raw, "sh_ep": sh_ep})
            print(f"[v4.6 {tag.upper()}] Suite V46-1/2a saved in {time.perf_counter() - t1:.1f}s.", flush=True)

        # ---- Suite V46-2b: Proposition 1 OOD Logit-Scale Curve (`10`-seed dom + `r=5/r=3` live BLER20) ----
        p_s2b = out_dir / f"v46_part_{tag}_s2b.json"
        if p_s2b.exists():
            d2 = json.loads(p_s2b.read_text(encoding="utf-8"))
            prop1_dom, prop1_curve = d2["prop1_dom"], d2["prop1_curve"]
        else:
            t2 = time.perf_counter()
            prop1_dom = measure_prop1_same_state_dominance([ec_vq[str(sd)] for sd in E3_SEEDS_10])
            p1_jobs = [
                (f"r{rv}_{pref}_k{int(kv)}", rv, bnd, kv, sd, ec_vq[str(sd)], split, sub_eps, allow_cert)
                for rv in (5, 3)
                for kv in (1.0, 2.0, 4.0, 8.0)
                for bnd, pref in ((True, "bounded_tanh"), (False, "linear_scaled"))
                for sd in V45_SEEDS_5
            ]
            p1_bkt, p1_ep = {}, {}
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                for tg, sd, mv, av, m_ep in pool.map(_prop1_logit_worker, p1_jobs):
                    p1_bkt.setdefault(tg, []).append((mv, av))
                    p1_ep.setdefault(tg, {})[str(sd)] = m_ep
            prop1_curve = {
                tg: {"bler20_met": round(sum(x[0] for x in vs) / len(vs), 5), "bler20_async": round(sum(x[1] for x in vs) / len(vs), 5), "ep_met": p1_ep[tg]}
                for tg, vs in p1_bkt.items()
            }
            write_json(p_s2b, {"prop1_dom": prop1_dom, "prop1_curve": prop1_curve})
            print(f"[v4.6 {tag.upper()}] Suite V46-2b Prop. 1 saved in {time.perf_counter() - t2:.1f}s.", flush=True)

        # ---- Suite V46-3: `OARC-DynV` 8x Sensitivity & Bit-Exact Counterfactual Audit ----
        p_s3 = out_dir / f"v46_part_{tag}_s3.json"
        if p_s3.exists():
            d3 = json.loads(p_s3.read_text(encoding="utf-8"))
            sens_raw, cf_raw = d3["sens_raw"], d3["cf_raw"]
        else:
            t3 = time.perf_counter()
            sens_grid = (
                ("gv1.0_vm0.35", replace(C7_OARC_DYNV_R5_CFG, gamma_v=1.0, v_min=0.35)),
                ("gv2.0_vm0.35", replace(C7_OARC_DYNV_R5_CFG, gamma_v=2.0, v_min=0.35)),
                ("gv4.0_vm0.35_default", replace(C7_OARC_DYNV_R5_CFG, gamma_v=4.0, v_min=0.35)),
                ("gv8.0_vm0.35", replace(C7_OARC_DYNV_R5_CFG, gamma_v=8.0, v_min=0.35)),
                ("gv4.0_vm0.15", replace(C7_OARC_DYNV_R5_CFG, gamma_v=4.0, v_min=0.15)),
                ("gv4.0_vm0.70", replace(C7_OARC_DYNV_R5_CFG, gamma_v=4.0, v_min=0.70)),
                ("gv4.0_vm1.20", replace(C7_OARC_DYNV_R5_CFG, gamma_v=4.0, v_min=1.20)),
            )
            sens_jobs = [(lbl, sd, ec_vq[str(sd)], oc, split, episodes, allow_cert) for lbl, oc in sens_grid for sd in V45_SEEDS_5]
            sens_raw = {}
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                for lbl, sd, rec in pool.map(_sens_worker, sens_jobs):
                    sens_raw.setdefault(lbl, {})[str(sd)] = rec

            cf_jobs = [
                (al, sd, ec_vq[str(sd)], oc, split, episodes, allow_cert)
                for al, oc in (("EC_CPPO_DynV_r5", C7_OARC_DYNV_R5_CFG), ("EC_CPPO_DynV_r3", C5_OARC_DYNV_R3_CFG))
                for sd in V45_SEEDS_5
            ]
            cf_raw = {}
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                for al, sd, rmap in pool.map(_cf_audit_worker, cf_jobs):
                    cf_raw.setdefault(al, {})[str(sd)] = rmap
            write_json(p_s3, {"sens_raw": sens_raw, "cf_raw": cf_raw})
            print(f"[v4.6 {tag.upper()}] Suite V46-3 Sensitivity & Counterfactual saved in {time.perf_counter() - t3:.1f}s.", flush=True)

        # ---- Suite V46-4a: Full N=64 External Validity ----
        p_s4a = out_dir / f"v46_part_{tag}_s4a.json"
        if p_s4a.exists():
            d4a = json.loads(p_s4a.read_text(encoding="utf-8"))
            ext_raw, ext_ep = d4a["ext_raw"], d4a["ext_ep"]
        else:
            t4 = time.perf_counter()
            ext_jobs = [
                ("Tuned120_VQDPP_r5_native", -1, BufferedVQDPPEDFLexBaseline("ex_vq5", r_min=5, enable_dyn_v=False, **r5_vq_p), split, episodes, allow_cert),
                ("Tuned120_MLWDF_r5_native", -1, BufferedMLWDFEDFLexBaseline("ex_ml5", r_min=5, **r5_ml_p), split, episodes, allow_cert),
                ("CG_Type1_PF", -1, CGType1PFBaseline("ex_cg"), split, episodes, allow_cert),
            ]
            for sd in V45_SEEDS_5:
                s = str(sd)
                ext_jobs.append(("EC_CPPO_DynV_r5", sd, OARCv3CleanPolicy(ec_vq[s], True, f"ex_ed5_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, episodes, allow_cert))
                ext_jobs.append(("EC_CPPO_Static_r5", sd, OARCv3CleanPolicy(ec_vq[s], True, f"ex_es5_{sd}", "full", C5_STATIC_R5_CFG), split, episodes, allow_cert))
                ext_jobs.append(("EC_CPPO_DynV_r3", sd, OARCv3CleanPolicy(ec_vq[s], True, f"ex_ed3_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, episodes, allow_cert))
                ext_jobs.append(("CPPO_v45_DynV_r5", sd, OARCv3CleanPolicy(v45_vq[s], True, f"ex_v45_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, episodes, allow_cert))
                ext_jobs.append(("CEM_Frozen_DynV_r5", sd, OARCv3CleanPolicy(cem_vq[s], True, f"ex_c5_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, episodes, allow_cert))
                ext_jobs.append(("CEM_Frozen_DynV_r3", sd, OARCv3CleanPolicy(cem_vq[s], True, f"ex_c3_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, episodes, allow_cert))
            ext_raw, ext_ep = {}, {}
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                for arm, sd, amap, rmap in pool.map(_extval_worker, ext_jobs):
                    ext_raw.setdefault(arm, {})[str(sd)] = amap
                    ext_ep.setdefault(arm, {})[str(sd)] = rmap
            write_json(p_s4a, {"ext_raw": ext_raw, "ext_ep": ext_ep})
            print(f"[v4.6 {tag.upper()}] Suite V46-4a External Validity (N={len(episodes)}) saved in {time.perf_counter() - t4:.1f}s.", flush=True)

        # ---- Suite V46-4b: Multi-Scale Zero-Retrain Transfer (`20/24/32 UE`, N=32) ----
        p_s4b = out_dir / f"v46_part_{tag}_s4b.json"
        if p_s4b.exists():
            d4b = json.loads(p_s4b.read_text(encoding="utf-8"))
            scale_raw, scale_ep = d4b["scale_raw"], d4b["scale_ep"]
        else:
            t5 = time.perf_counter()
            sc_jobs = []
            for sc in C5_SCALES:
                sc_jobs.append((sc, "CG_Type1_PF", -1, CGType1PFBaseline(f"sc_cg_{sc}"), split, sub_eps, allow_cert))
                for sd in V45_SEEDS_5:
                    s = str(sd)
                    sc_jobs.append((sc, "EC_CPPO_DynV_r5", sd, OARCv3CleanPolicy(ec_vq[s], True, f"sc_ed5_{sc}_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, sub_eps, allow_cert))
                    sc_jobs.append((sc, "EC_CPPO_Static_r5", sd, OARCv3CleanPolicy(ec_vq[s], True, f"sc_es5_{sc}_{sd}", "full", C5_STATIC_R5_CFG), split, sub_eps, allow_cert))
                    sc_jobs.append((sc, "EC_CPPO_DynV_r3", sd, OARCv3CleanPolicy(ec_vq[s], True, f"sc_ed3_{sc}_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, sub_eps, allow_cert))
                    sc_jobs.append((sc, "CPPO_v45_DynV_r5", sd, OARCv3CleanPolicy(v45_vq[s], True, f"sc_v45_{sc}_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, sub_eps, allow_cert))
                    sc_jobs.append((sc, "CPPO_v45_DynV_r3", sd, OARCv3CleanPolicy(v45_vq[s], True, f"sc_v453_{sc}_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, sub_eps, allow_cert))
                    sc_jobs.append((sc, "CEM_Frozen_DynV_r5", sd, OARCv3CleanPolicy(cem_vq[s], True, f"sc_c5_{sc}_{sd}", "full", C7_OARC_DYNV_R5_CFG), split, sub_eps, allow_cert))
                    sc_jobs.append((sc, "CEM_Frozen_DynV_r3", sd, OARCv3CleanPolicy(cem_vq[s], True, f"sc_c3_{sc}_{sd}", "full", C5_OARC_DYNV_R3_CFG), split, sub_eps, allow_cert))
            scale_raw, scale_ep = {}, {}
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                for sc, arm, sd, agg, ep_rec in pool.map(_scale_audit_worker, sc_jobs):
                    scale_raw.setdefault(sc, {}).setdefault(arm, {})[str(sd)] = agg
                    scale_ep.setdefault(sc, {}).setdefault(arm, {})[str(sd)] = ep_rec
            write_json(p_s4b, {"scale_raw": scale_raw, "scale_ep": scale_ep})
            print(f"[v4.6 {tag.upper()}] Suite V46-4b Cross-Scale saved in {time.perf_counter() - t5:.1f}s.", flush=True)

        write_json(
            cache_path,
            {
                "ind_raw": ind_raw, "ind_ep": ind_ep, "sh_raw": sh_raw, "sh_ep": sh_ep,
                "prop1_dom": prop1_dom, "prop1_curve": prop1_curve, "sens_raw": sens_raw, "cf_raw": cf_raw,
                "ext_raw": ext_raw, "ext_ep": ext_ep, "scale_raw": scale_raw, "scale_ep": scale_ep, "cost_13": cost_13,
            },
        )

    # ---- Aggregations ----
    ind_sum = _agg_arms(ind_raw)
    sh_sum = _agg_shifts(sh_raw, C8_SHIFTS)
    ext_sum = _agg_shifts(ext_raw, V45_EXTVAL_REGIMES)

    plc_p99_ci: Dict[str, dict] = {}
    miss_conseq: Dict[str, dict] = {}
    for arm in (
        "EC_CPPO_DynV_r5", "EC_CPPO_Static_r5", "EC_CPPO_NoVQ_DynV_r5", "EC_CPPO_DynV_r3", "EC_CPPO_Static_r3",
        "EC_CPPO_NoVQ_DynV_r3", "EC_CPPO_NoVQ_NoCBF", "EC_LOO_NoCBF_DynV", "EC_LOO_No430ms_r5", "EC_LOO_NoCRC_r5",
        "CPPO_v45_DynV_r5", "CPPO_v45_DynV_r3", "CEM_Frozen_DynV_r5", "CEM_Frozen_DynV_r3", "OffPol_4Step_TR_r5",
        "Tuned120_VQDPP_r5_native", "Tuned120_MLWDF_r5_native", "CG_Type1_PF",
    ):
        sds = ["-1"] if "-1" in ind_ep[arm] else [str(sd) for sd in (V45_SEEDS_5 if len(ind_ep[arm]) == 5 else E3_SEEDS_10)]
        mat = []
        for s in sds:
            by_e: Dict[int, List[float]] = {ep: [] for ep in episodes}
            for r in ind_ep[arm][s]:
                if r.get("plc_p99_surv") is not None:
                    by_e[int(r["ep"])].append(float(r["plc_p99_surv"]))
            mat.append([sum(by_e[ep]) / float(len(by_e[ep])) if by_e[ep] else 100.0 for ep in episodes])
        plc_p99_ci[arm] = clustered_mean_ci(mat)
        miss_conseq[arm] = compute_miss_consequence_breakdown(ind_ep[arm])

    sens_sum = {
        lbl: {k: round(sum(r[k] for r in sd_map.values()) / len(sd_map), 5) for k in ("met", "async", "stress3", "bler20", "olla", "recov")}
        for lbl, sd_map in sens_raw.items()
    }
    cf_sum = {}
    for al, sd_map in cf_raw.items():
        cf_sum[al] = {}
        rgs = list(next(iter(sd_map.values())).keys())
        for rg in rgs:
            ks = list(next(iter(sd_map.values()))[rg].keys())
            cf_sum[al][rg] = {k: round(sum(sd_map[s][rg][k] for s in sd_map) / len(sd_map), 5) for k in ks}

    scale_sum: Dict[str, Dict[str, dict]] = {}
    for sc in C5_SCALES:
        scale_sum[sc] = {}
        for arm, sd_map in scale_raw[sc].items():
            recs = list(sd_map.values())
            n = float(len(recs))
            scale_sum[sc][arm] = {"n_seeds": len(recs), **{k: round(sum(float(r[k]) for r in recs) / n, 5) for k in recs[0].keys()}}

    # ---- Clustered Paired Bootstrap Helpers + Global 28-Test Cross-Family Holm FWER <= 0.05 ----
    def _ind_cl(arm: str, key: str, sds: Sequence[int] = E3_SEEDS_10) -> List[List[float]]:
        if "-1" in ind_ep[arm]:
            return [_cluster_ind_by_ep(ind_ep[arm]["-1"], episodes, key)]
        return [_cluster_ind_by_ep(ind_ep[arm][str(sd)], episodes, key) for sd in sds]

    def _s3_cl(arm: str, key: str = "met", sds: Sequence[int] = E3_SEEDS_10) -> List[List[float]]:
        if "-1" in sh_ep[arm]:
            return [[sum(sh_ep[arm]["-1"][rg][i][key] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))]]
        return [[sum(sh_ep[arm][str(sd)][rg][i][key] for rg in C5_STRESS_3) / 3.0 for i in range(len(episodes))] for sd in sds]

    def _sh_rg(arm: str, rg: str, key: str = "met", sds: Sequence[int] = E3_SEEDS_10) -> List[List[float]]:
        if "-1" in sh_ep[arm]:
            return [[r[key] for r in sh_ep[arm]["-1"][rg]]]
        return [[r[key] for r in sh_ep[arm][str(sd)][rg]] for sd in sds]

    def _ext_cl(arm: str, rg: str, key: str) -> List[List[float]]:
        if "-1" in ext_ep[arm]:
            return [[r[key] for r in ext_ep[arm]["-1"][rg]]]
        return [[r[key] for r in ext_ep[arm][str(sd)][rg]] for sd in V45_SEEDS_5]

    def _sc_cl(sc: str, arm: str, key: str) -> List[List[float]]:
        if "-1" in scale_ep[sc][arm]:
            return [scale_ep[sc][arm]["-1"][key]]
        return [scale_ep[sc][arm][str(sd)][key] for sd in V45_SEEDS_5]

    def _p1_cl(tg: str) -> List[List[float]]:
        return [prop1_curve[tg]["ep_met"][str(sd)] for sd in V45_SEEDS_5]

    # 14 Pre-Registered Confirmatory Primary Tests
    conf_boots = {
        "CONF_EC_r5_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("EC_CPPO_DynV_r5"), _s3_cl("EC_CPPO_Static_r5")),
        "CONF_EC_r3_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("EC_CPPO_DynV_r3"), _s3_cl("EC_CPPO_Static_r3")),
        "CONF_EC_r2_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("EC_CPPO_DynV_r2"), _s3_cl("EC_CPPO_Static_r2")),
        "CONF_EC_r4_DynV_vs_Static_stress3": clustered_paired_bootstrap_es(_s3_cl("EC_CPPO_DynV_r4"), _s3_cl("EC_CPPO_Static_r4")),
        "CONF_EC_r5_vs_CEM_r5_async": clustered_paired_bootstrap_es(_ind_cl("EC_CPPO_DynV_r5", "async"), _ind_cl("CEM_Frozen_DynV_r5", "async")),
        "CONF_EC_r3_vs_CEM_r3_async": clustered_paired_bootstrap_es(_ind_cl("EC_CPPO_DynV_r3", "async"), _ind_cl("CEM_Frozen_DynV_r3", "async")),
        "CONF_EC_r5_vs_CPPOv45_r5_async": clustered_paired_bootstrap_es(_ind_cl("EC_CPPO_DynV_r5", "async"), _ind_cl("CPPO_v45_DynV_r5", "async")),
        "CONF_EC_VQ_r5_vs_NoVQ_async": clustered_paired_bootstrap_es(_ind_cl("EC_CPPO_DynV_r5", "async"), _ind_cl("EC_CPPO_NoVQ_DynV_r5", "async")),
        "CONF_EC_VQ_r3_vs_NoVQ_async": clustered_paired_bootstrap_es(_ind_cl("EC_CPPO_DynV_r3", "async"), _ind_cl("EC_CPPO_NoVQ_DynV_r3", "async")),
        "CONF_EC_r5_vs_Tuned120_VQDPP_r5_async": clustered_paired_bootstrap_es(_ind_cl("EC_CPPO_DynV_r5", "async"), _ind_cl("Tuned120_VQDPP_r5_native", "async")),
        "CONF_EC_r5_vs_Tuned120_MLWDF_r5_async": clustered_paired_bootstrap_es(_ind_cl("EC_CPPO_DynV_r5", "async"), _ind_cl("Tuned120_MLWDF_r5_native", "async")),
        "CONF_EC_r5_vs_CG_Type1_async": clustered_paired_bootstrap_es(_ind_cl("EC_CPPO_DynV_r5", "async"), _ind_cl("CG_Type1_PF", "async")),
        "CONF_EC_r5_vs_Tuned120_MLWDF_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("EC_CPPO_DynV_r5"), _s3_cl("Tuned120_MLWDF_r5_native")),
        "CONF_EC_LOO_r5_minus_CBF_tighten": clustered_paired_bootstrap_es(_sh_rg("EC_CPPO_DynV_r5", "ood_sla_tighten_pure"), _sh_rg("EC_LOO_NoCBF_DynV", "ood_sla_tighten_pure")),
    }
    _apply_holm_inplace(conf_boots)

    # 14 Pre-Registered Secondary / LOO / Prop. 1 / External Validity Tests
    expl_boots = {
        "EXPL_EC_r5_vs_CEM_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("EC_CPPO_DynV_r5"), _s3_cl("CEM_Frozen_DynV_r5")),
        "EXPL_EC_r5_vs_CG_Type1_stress3": clustered_paired_bootstrap_es(_s3_cl("EC_CPPO_DynV_r5"), _s3_cl("CG_Type1_PF")),
        "EXPL_EC_r5_vs_Tuned120_VQDPP_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("EC_CPPO_DynV_r5"), _s3_cl("Tuned120_VQDPP_r5_native")),
        "EXPL_EC_r5_vs_OffPol_r5_stress3": clustered_paired_bootstrap_es(_s3_cl("EC_CPPO_DynV_r5", "met", V45_SEEDS_5), _s3_cl("OffPol_4Step_TR_r5", "met", V45_SEEDS_5)),
        "EXPL_EC_LOO_r5_minus_CBF_stress3": clustered_paired_bootstrap_es(_s3_cl("EC_CPPO_DynV_r5"), _s3_cl("EC_LOO_NoCBF_DynV")),
        "EXPL_EC_LOO_r3_minus_430ms_stress3": clustered_paired_bootstrap_es(_s3_cl("EC_CPPO_DynV_r3"), _s3_cl("EC_LOO_No430ms_r3")),
        "EXPL_EC_LOO_r5_minus_CRC_olla": clustered_paired_bootstrap_es(_sh_rg("EC_CPPO_DynV_r5", "phy_olla_inspired_shock"), _sh_rg("EC_LOO_NoCRC_r5", "phy_olla_inspired_shock")),
        "EXPL_Interaction_EC_VQ_x_DynV_r5_stress3": clustered_2x2_interaction(_s3_cl("EC_CPPO_DynV_r5"), _s3_cl("EC_CPPO_Static_r5"), _s3_cl("EC_CPPO_NoVQ_DynV_r5"), _s3_cl("EC_CPPO_NoVQ_Static_r5")),
        "EXPL_Prop1_r5_k8_Bounded_vs_Linear_bler20": clustered_paired_bootstrap_es(_p1_cl("r5_bounded_tanh_k8"), _p1_cl("r5_linear_scaled_k8")),
        "EXPL_Prop1_r3_k8_Bounded_vs_Linear_bler20": clustered_paired_bootstrap_es(_p1_cl("r3_bounded_tanh_k8"), _p1_cl("r3_linear_scaled_k8")),
        "EXPL_ExtVal_mixPLC_EC_r5_vs_CPPOv45_async": clustered_paired_bootstrap_es(_ext_cl("EC_CPPO_DynV_r5", "mix_plc_heavy", "async"), _ext_cl("CPPO_v45_DynV_r5", "mix_plc_heavy", "async")),
        "EXPL_ExtVal_2HopUnaligned_EC_r5_vs_CG_async": clustered_paired_bootstrap_es(_ext_cl("EC_CPPO_DynV_r5", "tsn_2hop_tandem_unaligned", "async"), _ext_cl("CG_Type1_PF", "tsn_2hop_tandem_unaligned", "async")),
        "EXPL_Scale_20ue_EC_r5_vs_CG_nom_async": clustered_paired_bootstrap_es(_sc_cl("load_20ue", "EC_CPPO_DynV_r5", "nom_async"), _sc_cl("load_20ue", "CG_Type1_PF", "nom_async")),
        "EXPL_Scale_32ue_EC_r3_vs_CPPOv45_r3_bler20": clustered_paired_bootstrap_es(_sc_cl("bw40_32ue", "EC_CPPO_DynV_r3", "bler20_met"), _sc_cl("bw40_32ue", "CPPO_v45_DynV_r3", "bler20_met")),
    }
    _apply_holm_inplace(expl_boots)

    # Global Cross-Family 28-Test Holm-Bonferroni FWER <= 0.05!
    all_raw_p = {k: v["boot_p_raw"] for k, v in {**conf_boots, **expl_boots}.items()}
    glob_adj = holm_bonferroni_adjust(all_raw_p, n_boot=4000)
    for d in (conf_boots, expl_boots):
        for k, v in d.items():
            v["global_p_holm_upper"] = glob_adj[k]["p_holm_upper"]
            v["global_p_holm_str"] = glob_adj[k]["p_holm_str"]
            v["global_sig_005"] = glob_adj[k]["sig_005"]

    # ---- Pre-Registered 6 Binary Gates (All Protected Under Global 28-Test FWER <= 0.05) ----
    def _s3(arm: str) -> float:
        return sum(sh_sum[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0

    g1 = (
        ind_sum["EC_CPPO_DynV_r5"]["all_slas_met_frac_mean"] >= 0.995
        and plc_p99_ci["EC_CPPO_DynV_r5"]["ci95_high"] is not None
        and plc_p99_ci["EC_CPPO_DynV_r5"]["ci95_high"] <= 11.0
        and conf_boots["CONF_EC_r5_DynV_vs_Static_stress3"]["mean_diff"] > 0
        and conf_boots["CONF_EC_r5_DynV_vs_Static_stress3"]["global_sig_005"]
    )
    g2 = (
        conf_boots["CONF_EC_r5_vs_CEM_r5_async"]["mean_diff"] > 0
        and conf_boots["CONF_EC_r5_vs_CEM_r5_async"]["global_sig_005"]
        and conf_boots["CONF_EC_r3_vs_CEM_r3_async"]["mean_diff"] > 0
        and conf_boots["CONF_EC_r3_vs_CEM_r3_async"]["global_sig_005"]
        and (_s3("EC_CPPO_DynV_r5") >= _s3("CEM_Frozen_DynV_r5") - 0.015)
    )
    g3 = (
        conf_boots["CONF_EC_r5_vs_CPPOv45_r5_async"]["mean_diff"] > 0
        and conf_boots["CONF_EC_r5_vs_CPPOv45_r5_async"]["global_sig_005"]
        and (_s3("EC_CPPO_DynV_r5") >= _s3("CPPO_v45_DynV_r5") - 0.015)
        and all(
            conf_boots[k]["mean_diff"] > 0 and conf_boots[k]["global_sig_005"]
            for k in (
                "CONF_EC_r2_DynV_vs_Static_stress3",
                "CONF_EC_r3_DynV_vs_Static_stress3",
                "CONF_EC_r4_DynV_vs_Static_stress3",
                "CONF_EC_r5_DynV_vs_Static_stress3",
                "CONF_EC_VQ_r5_vs_NoVQ_async",
                "CONF_EC_VQ_r3_vs_NoVQ_async",
            )
        )
    )
    g4 = all(
        conf_boots[k]["mean_diff"] > 0 and conf_boots[k]["global_sig_005"]
        for k in (
            "CONF_EC_r5_vs_Tuned120_VQDPP_r5_async",
            "CONF_EC_r5_vs_Tuned120_MLWDF_r5_async",
            "CONF_EC_r5_vs_CG_Type1_async",
            "CONF_EC_r5_vs_Tuned120_MLWDF_r5_stress3",
        )
    )
    g5 = (
        conf_boots["CONF_EC_LOO_r5_minus_CBF_tighten"]["mean_diff"] > 0
        and conf_boots["CONF_EC_LOO_r5_minus_CBF_tighten"]["global_sig_005"]
        and expl_boots["EXPL_Prop1_r5_k8_Bounded_vs_Linear_bler20"]["mean_diff"] > 0
        and expl_boots["EXPL_Prop1_r5_k8_Bounded_vs_Linear_bler20"]["global_sig_005"]
        and expl_boots["EXPL_Prop1_r3_k8_Bounded_vs_Linear_bler20"]["mean_diff"] > 0
        and expl_boots["EXPL_Prop1_r3_k8_Bounded_vs_Linear_bler20"]["global_sig_005"]
        and prop1_dom["bounded_tanh"]["k_8"] >= 0.99
    )
    cf3 = cf_sum["EC_CPPO_DynV_r3"]
    g6 = (
        all(r["met"] >= 0.995 for r in sens_sum.values())
        and cf3["imp_high_bler_20pct"]["dynv_action_change_frac"] >= 10.0 * max(1e-4, cf3["nominal_inf"]["dynv_action_change_frac"])
        and cf3["ood_sla_tighten_pure"]["cbf_true_override_frac"] >= 3.0 * max(1e-4, cf3["nominal_inf"]["cbf_true_override_frac"])
        and expl_boots["EXPL_ExtVal_2HopUnaligned_EC_r5_vs_CG_async"]["global_sig_005"]
        and expl_boots["EXPL_Scale_20ue_EC_r5_vs_CG_nom_async"]["global_sig_005"]
        and cost_13["EC_CPPO_DynV_r5 (v4.6 Default)"]["lat_16ue"]["p99_us"] < 500.0
        and cost_13["EC_CPPO_DynV_r3 (v4.6 Eff)"]["lat_32ue"]["p99_us"] < cost_13["Exact_BnB_EC_CPPO_r3 (Same Front)"]["lat_32ue"]["p99_us"]
    )
    gates = {
        "G1_safe_default": bool(g1),
        "G2_beat_frozen_cem_both_knobs": bool(g2),
        "G3_beat_v45_and_pareto_vq": bool(g3),
        "G4_beat_native_120ep_rules_and_cg": bool(g4),
        "G5_loo_and_prop1_unified": bool(g5),
        "G6_sens_cf_extval_cost": bool(g6),
        "V46_ALL_GATES_PASS": bool(g1 and g2 and g3 and g4 and g5 and g6),
    }

    prop1_curve_compact = {k: {"bler20_met": v["bler20_met"], "bler20_async": v["bler20_async"]} for k, v in prop1_curve.items()}

    summary = {
        "artifact_id": out_dir.name,
        "phase": tag,
        "split": split,
        "episodes": [episodes[0], episodes[-1]],
        "n_episodes": len(episodes),
        "n_sub_episodes": len(sub_eps),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "prior_frozen_locks_verified": v4_n + v45_n + aud_n,
        "v46_module_sha256": mod_sha,
        "v46_gates": gates,
        "indist_3reg": ind_sum,
        "shifts": sh_sum,
        "plc_p99_bootstrap_ci": plc_p99_ci,
        "miss_consequence_breakdown": miss_conseq,
        "prop1_same_state_dominance_10sd": prop1_dom,
        "prop1_ood_logit_curve": prop1_curve_compact,
        "oarc_dynv_sensitivity_r5": sens_sum,
        "counterfactual_audit": cf_sum,
        "external_validity": ext_sum,
        "cross_scale_transfer": scale_sum,
        "complete_13method_cost": cost_13,
        "bootstrap_confirmatory_holm": conf_boots,
        "bootstrap_exploratory_holm": expl_boots,
    }
    write_json(out_dir / f"summary_{tag}.json", summary)
    _write_v46_report(out_dir / f"REPORT_{tag.upper()}.md", summary)
    print(
        f"[v4.6 {tag.upper()}] DONE in {summary['elapsed_seconds']}s | "
        + " ".join(f"{k.split('_')[0]}={v}" for k, v in gates.items() if k != "V46_ALL_GATES_PASS")
        + f" -> ALL_PASS={gates['V46_ALL_GATES_PASS']}",
        flush=True,
    )
    return summary


def _write_v46_report(path: Path, s: dict) -> None:
    g = s["v46_gates"]
    ind = s["indist_3reg"]
    sh = s["shifts"]
    dom = s["prop1_same_state_dominance_10sd"]
    p1c = s["prop1_ood_logit_curve"]
    sc = s["cross_scale_transfer"]

    lines = [
        f"# Stage `v4.6-ExactCredit-CPPO` Official Unified Report — `{s['phase'].upper()}` (`{s['split']} [{s['episodes'][0]}..{s['episodes'][1]}]`, `N = {s['n_episodes']}` Eps)",
        "",
        f"- **Elapsed**: `{s['elapsed_seconds']} s` | **Prior Frozen Locks Untouched**: `{s['prior_frozen_locks_verified']}/74`",
        f"- **Pre-Registered Global-FWER (28-Test) Gates**: `G1={g['G1_safe_default']}`, `G2={g['G2_beat_frozen_cem_both_knobs']}`, `G3={g['G3_beat_v45_and_pareto_vq']}`, `G4={g['G4_beat_native_120ep_rules_and_cg']}`, `G5={g['G5_loo_and_prop1_unified']}`, `G6={g['G6_sens_cf_extval_cost']}` -> **`V46_ALL_GATES_PASS={g['V46_ALL_GATES_PASS']}`**",
        "",
        f"## 1. Unified Core Table: `EC-CPPO-PID` (`v4.6`) vs `CPPO` (`v4.5`) vs `CEM-ES` (`v4`) & Native `120`-Ep Rules (`N = {s['n_episodes']}`)",
        "",
        "| Arm (Seeds) | Role | In-Dist Met% | Async% | W-UE% | PLC P99 (ms) | `BLER20` | `OLLA` | `Recov28%` | **3-Stress Mean** | `Tighten` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows1 = (
        ("EC_CPPO_DynV_r5", "**v4.6 EC-CPPO Safety Default (`r=5`)**"),
        ("EC_CPPO_Static_r5", "v4.6 EC-CPPO Static (`r=5`)"),
        ("EC_CPPO_NoVQ_DynV_r5", "v4.6 EC-CPPO NoVQ + DynV (`r=5`)"),
        ("EC_CPPO_NoVQ_Static_r5", "v4.6 EC-CPPO NoVQ Static (`r=5`)"),
        ("EC_CPPO_DynV_r3", "**v4.6 EC-CPPO Efficiency (`r=3`)**"),
        ("EC_CPPO_Static_r3", "v4.6 EC-CPPO Static (`r=3`)"),
        ("EC_CPPO_NoVQ_DynV_r3", "v4.6 EC-CPPO NoVQ + DynV (`r=3`)"),
        ("EC_CPPO_NoVQ_Static_r3", "v4.6 EC-CPPO NoVQ Static (`r=3`)"),
        ("EC_CPPO_NoVQ_NoCBF", "v4.6 Pure NoVQ (No Lex-CBF)"),
        ("EC_CPPO_DynV_r4", "v4.6 Intermediate (`r=4`)"),
        ("EC_CPPO_Static_r4", "v4.6 Static (`r=4`)"),
        ("EC_CPPO_DynV_r2", "v4.6 Aggressive (`r=2`)"),
        ("EC_CPPO_Static_r2", "v4.6 Static (`r=2`)"),
        ("CPPO_v45_DynV_r5", "Frozen `v4.5` CPPO (`r=5`, w/o ExactCredit)"),
        ("CPPO_v45_DynV_r3", "Frozen `v4.5` CPPO (`r=3`, w/o ExactCredit)"),
        ("CEM_Frozen_DynV_r5", "Frozen `v4` CEM-ES (`r=5`, 968 eps)"),
        ("CEM_Frozen_DynV_r3", "Frozen `v4` CEM-ES (`r=3`, 968 eps)"),
        ("OffPol_4Step_TR_r5", "Off-Policy 4-Step DC (`r=5`)"),
        ("OffPol_4Step_TR_r3", "Off-Policy 4-Step DC (`r=3`)"),
        ("Tuned120_VQDPP_r5_native", "Native 120-ep VQ-DPP (`r=5`)"),
        ("Tuned120_MLWDF_r5_native", "Native 120-ep M-LWDF (`r=5`)"),
        ("Tuned120_VQDPP_r3", "120-ep VQ-DPP (`r=3`)"),
        ("Tuned120_MLWDF_r3", "120-ep M-LWDF (`r=3`)"),
        ("CG_Type1_PF", "3GPP Rel-16/18 CG-T1 + PF"),
        ("jwr_pf_fair", "Fair TSCAI JWR-PF"),
    )
    for arm, role in rows1:
        ri = ind[arm]
        s3 = sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        ps = f"{ri['plc_p99_survival_ms_mean']:.2f}" if ri["plc_p99_survival_ms_mean"] is not None else ">100"
        tig = f"{sh['ood_sla_tighten_pure'][arm]['all_slas_met_frac_mean']*100:.1f}%" if arm in sh.get("ood_sla_tighten_pure", {}) else "—"
        nm = f"**{arm}**" if arm in ("EC_CPPO_DynV_r5", "EC_CPPO_DynV_r3") else f"`{arm}`"
        lines.append(
            f"| {nm} ({ri['n_seeds']}) | {role} | {ri['all_slas_met_frac_mean']*100:.1f}% | {ri['async_event_rate_mean']*100:.2f}% | "
            f"{ri['async_worst_ue_mean']*100:.2f}% | {ps} | "
            f"{sh['imp_high_bler_20pct'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['phy_olla_inspired_shock'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['ns_bler_recover_28pct_10s'][arm]['all_slas_met_frac_mean']*100:.1f}% | **{s3:.1f}%** | {tig} |"
        )

    lines.extend([
        "",
        "## 2. Unified 7-Way Leave-One-Out (LOO) Ablation on `EC-CPPO-PID` (`r=5` & `r=3`, `10` Seeds)",
        "",
        "| Variant | Removed Pillar | In-Dist Met% | Async% | PLC P99 (ms) | `BLER20` | `OLLA` | `Recov28%` | **3-Stress Mean** | `Tighten` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm, desc in (
        ("EC_CPPO_DynV_r5", "None (**Full `r=5`**)"),
        ("EC_CPPO_Static_r5", "`-DynV` (`r=5`)"),
        ("EC_LOO_NoCRC_r5", "`-CRC` (`r=5`)"),
        ("EC_LOO_NoCBF_DynV", "`-CBF` (`r_min=-1`)"),
        ("EC_LOO_No430ms_r5", "`-4.30ms` (`r=5`)"),
        ("EC_CPPO_NoVQ_DynV_r5", "`-VQ` (`r=5`)"),
        ("EC_LOO_LinearUtil_r5", "`-BoundedUtil k=1x` (`r=5`)"),
        ("EC_CPPO_DynV_r3", "None (**Full `r=3`**)"),
        ("EC_CPPO_Static_r3", "`-DynV` (`r=3`)"),
        ("EC_LOO_NoCRC_r3", "`-CRC` (`r=3`)"),
        ("EC_LOO_No430ms_r3", "`-4.30ms` (`r=3`)"),
        ("EC_CPPO_NoVQ_DynV_r3", "`-VQ` (`r=3`)"),
        ("EC_LOO_LinearUtil_r3", "`-BoundedUtil k=1x` (`r=3`)"),
    ):
        ri = ind[arm]
        s3 = sum(sh[rg][arm]["all_slas_met_frac_mean"] for rg in C5_STRESS_3) / 3.0 * 100.0
        ps = f"{ri['plc_p99_survival_ms_mean']:.2f}" if ri["plc_p99_survival_ms_mean"] is not None else ">100"
        lines.append(
            f"| `{arm}` | {desc} | {ri['all_slas_met_frac_mean']*100:.1f}% | {ri['async_event_rate_mean']*100:.2f}% | {ps} | "
            f"{sh['imp_high_bler_20pct'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['phy_olla_inspired_shock'][arm]['all_slas_met_frac_mean']*100:.1f}% | "
            f"{sh['ns_bler_recover_28pct_10s'][arm]['all_slas_met_frac_mean']*100:.1f}% | **{s3:.1f}%** | "
            f"{sh['ood_sla_tighten_pure'][arm]['all_slas_met_frac_mean']*100:.1f}% |"
        )

    lines.extend([
        "",
        "## 3. Proposition 1 Bounded-Utility (`V(t)*tanh`) vs Linear Scaling Under OOD Logit Surge",
        "",
        "| Scale `k` | Same-State VQ Dom (`10` sd): `V*tanh` vs `Linear` | `r=5` `BLER20`: `V*tanh` vs `Linear` | `r=3` `BLER20`: `V*tanh` vs `Linear` |",
        "|---:|---:|---:|---:|",
    ])
    for k in (1, 2, 4, 8):
        lines.append(
            f"| `{k}x` | **{dom['bounded_tanh'][f'k_{k}']*100:.1f}%** vs {dom['linear_scaled'][f'k_{k}']*100:.1f}% | "
            f"**{p1c[f'r5_bounded_tanh_k{k}']['bler20_met']*100:.1f}%** vs {p1c[f'r5_linear_scaled_k{k}']['bler20_met']*100:.1f}% | "
            f"**{p1c[f'r3_bounded_tanh_k{k}']['bler20_met']*100:.1f}%** vs {p1c[f'r3_linear_scaled_k{k}']['bler20_met']*100:.1f}% |"
        )

    lines.extend([
        "",
        "## 4. `PLC P99 Survival (ms)` 95% CI & Miss-Consequence Breakdown",
        "",
        "| Arm | PLC P99 Mean [95% CI] (ms) | Slipped / Total | PLC / Vis Slips | Mean (Max) Exc PLC | Mean (Max) Exc Vis |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for arm, c in s["miss_consequence_breakdown"].items():
        ci = s["plc_p99_bootstrap_ci"][arm]
        ci_s = f"{ci['mean']:.2f} [{ci['ci95_low']:.2f}, {ci['ci95_high']:.2f}]" if ci["mean"] is not None else ">100"
        lines.append(
            f"| `{arm}` | {ci_s} | {c['slipped_episodes']}/{c['total_rollouts']} ({c['slip_rate_pct']:.2f}%) | "
            f"{c['plc_caused_slips']} / {c['vision_caused_slips']} | "
            f"{c['mean_plc_excess_frames_when_slipped']:.2f} ({c['max_plc_excess_frames']}) | "
            f"{c['mean_vis_excess_frames_when_slipped']:.2f} ({c['max_vis_excess_frames']}) |"
        )

    lines.extend([
        "",
        "## 5. `OARC-DynV` 8x Hyperparameter Sensitivity (`EC_CPPO_DynV_r5`, `5` Seeds)",
        "",
        "| Config (`gamma_v`, `v_min`) | In-Dist Met% | Async% | `BLER20` | `OLLA` | `Recov28%` | **3-Stress Mean** |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for lbl, r in s["oarc_dynv_sensitivity_r5"].items():
        lines.append(
            f"| `{lbl}` | {r['met']*100:.1f}% | {r['async']*100:.2f}% | {r['bler20']*100:.1f}% | {r['olla']*100:.1f}% | {r['recov']*100:.1f}% | **{r['stress3']*100:.1f}%** |"
        )

    lines.extend([
        "",
        "## 6. Bit-Exact Counterfactual Mechanism Activation Audit (`5` Seeds)",
        "",
        "| Arm | Regime | RL-Unchanged% | CBF True Override% | CBF UE-Set% | DynV Active% | DynV Action-Change% | Mean `V(t)` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for al, rmap in s["counterfactual_audit"].items():
        for rg, r in rmap.items():
            lines.append(
                f"| `{al}` | `{rg}` | {r['rl_unchanged_grant_frac']*100:.2f}% | {r['cbf_true_override_frac']*100:.2f}% | "
                f"{r['cbf_ue_set_override_frac']*100:.2f}% | {r['dynv_active_frac']*100:.2f}% | "
                f"**{r['dynv_action_change_frac']*100:.2f}%** | {r['mean_v_t']:.2f} |"
            )

    lines.extend([
        "",
        f"## 7. External Validity (`N = {s['n_episodes']}`) & Cross-Scale Zero-Retrain Transfer (`N = {s['n_sub_episodes']}`)",
        "",
        "| Arm | `mix_plc_heavy` (Met / Async) | `tsn_2hop_unaligned` (Met / Async) | `multicell_ici_surge` (Met / Async) |",
        "|---|---:|---:|---:|",
    ])
    ext = s["external_validity"]
    for arm in (
        "EC_CPPO_DynV_r5", "EC_CPPO_Static_r5", "EC_CPPO_DynV_r3", "CPPO_v45_DynV_r5",
        "CEM_Frozen_DynV_r5", "CEM_Frozen_DynV_r3", "Tuned120_VQDPP_r5_native", "Tuned120_MLWDF_r5_native", "CG_Type1_PF",
    ):
        lines.append(
            f"| `{arm}` | {ext['mix_plc_heavy'][arm]['all_slas_met_frac_mean']*100:.1f}% / {ext['mix_plc_heavy'][arm]['async_event_rate_mean']*100:.2f}% | "
            f"{ext['tsn_2hop_tandem_unaligned'][arm]['all_slas_met_frac_mean']*100:.1f}% / {ext['tsn_2hop_tandem_unaligned'][arm]['async_event_rate_mean']*100:.2f}% | "
            f"{ext['multicell_ici_surge'][arm]['all_slas_met_frac_mean']*100:.1f}% / {ext['multicell_ici_surge'][arm]['async_event_rate_mean']*100:.2f}% |"
        )

    lines.extend([
        "",
        "| Scale | Arm | Nom Met% | Nom Async% | `BLER20` Met% | `OLLA` Met% | **2-Stress Mean** |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for sc_name in C5_SCALES:
        for arm in (
            "EC_CPPO_DynV_r5", "EC_CPPO_Static_r5", "EC_CPPO_DynV_r3", "CPPO_v45_DynV_r5",
            "CPPO_v45_DynV_r3", "CEM_Frozen_DynV_r5", "CEM_Frozen_DynV_r3", "CG_Type1_PF",
        ):
            r = sc[sc_name][arm]
            lines.append(
                f"| `{sc_name}` | `{arm}` | {r['nom_met']*100:.1f}% | {r['nom_async']*100:.2f}% | "
                f"{r['bler20_met']*100:.1f}% | {r['olla_met']*100:.1f}% | **{r['stress2_met']*100:.1f}%** |"
            )

    lines.extend([
        "",
        "## 8. Unified `13`-Method Cost, Analytical FLOPs & `16 / 32 UE` Latency (Pure CPython)",
        "",
        "| Method | Params | Mem (KB) | FLOPs (16/32) | Budget | Wall (s/sd) | 16-UE Mean/P95/P99 (us) | **32-UE Mean/P95/P99 (us)** |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ])
    for lbl, r in s["complete_13method_cost"].items():
        l16, l32 = r["lat_16ue"], r["lat_32ue"]
        lines.append(
            f"| `{lbl}` | {r['params']} | {r['state_and_weights_kb']:.2f} | {r['flops_per_batch_16ue']:,} / {r['flops_per_batch_32ue']:,} | "
            f"{r['train_val_episodes']} | {r['train_wall_s_per_seed']} | "
            f"{l16['mean_us']:.1f} / {l16['p95_us']:.1f} / **{l16['p99_us']:.1f}** | "
            f"{l32['mean_us']:.1f} / {l32['p95_us']:.1f} / **{l32['p99_us']:.1f}** |"
        )

    for title, bmap in (
        ("9. Confirmatory Primary Family (`14` Tests — Family Holm & **Global 28-Test Holm FWER <= 0.05**)", s["bootstrap_confirmatory_holm"]),
        ("10. Secondary / LOO / Prop. 1 / External Validity Family (`14` Tests — + Global 28-Test Holm)", s["bootstrap_exploratory_holm"]),
    ):
        lines.extend([
            "",
            f"## {title}",
            "",
            "| Test | Clusters | Mean Diff | 95% CI | **Cohen's d_z** | Ep W/T/L | Raw p | Family Holm | **Global Holm (28)** | Global Sig |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|:---:|",
        ])
        for k, b in bmap.items():
            lines.append(
                f"| `{k}` | `{b['n_seeds_a']}v{b['n_seeds_b']}, E={b['n_episode_clusters']}` | {b['mean_diff']*100:+.2f} pp | "
                f"[{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp | **{b['cohens_dz']:+.2f}** | `{b['ep_win_tie_loss']}` | "
                f"`{b['boot_p_raw_str']}` | `{b['p_holm_str']}` | **`{b['global_p_holm_str']}`** | `{b['global_sig_005']}` |"
            )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage v4.6-ExactCredit-CPPO Official Successor Suite")
    parser.add_argument("--prepare-train", action="store_true")
    parser.add_argument("--phase", choices=("dev", "cert13"), default=None)
    parser.add_argument("--i-confirm-approved-one-shot-v46-cert13", action="store_true")
    parser.add_argument("--max-workers", type=int, default=16)
    args = parser.parse_args()

    if args.prepare_train:
        train_v46_bundle(max_workers=args.max_workers)
    if args.phase == "dev":
        run_stage_v46("dev", max_workers=args.max_workers)
    elif args.phase == "cert13":
        if not args.i_confirm_approved_one_shot_v46_cert13:
            raise SystemExit("Refusing blind CERT13 without --i-confirm-approved-one-shot-v46-cert13")
        run_stage_v46("cert13", max_workers=args.max_workers)


if __name__ == "__main__":
    main()
