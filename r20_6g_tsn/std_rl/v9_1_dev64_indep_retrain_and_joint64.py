r"""v9.1 Non-Blind DEV64 From-Scratch Independent Retraining (10 Disjoint Seeds + Permuted Episode Order)
& Wilks-95%/95% 64-Draw Simultaneous 16-Constant Random Perturbation Study.

Strictly additive & non-blind (`TRAIN = train[0..911]`, `DEV64 = dev[1016..1079]`, `allow_cert=False`):
  - ZERO modifications to any of the `384/384` SHA-256 locked files (`v4..v9.1-dev64-rl-attrib`);
  - ZERO access to any `cert` slice (`allow_cert=False` enforced throughout).

Answers two specific peer-review reproducibility & statistical-power questions on `DEV64 [1016..1079]` (`N = 64`):
  1. **True From-Scratch Independent Retraining (`IndepRetrain_10Seeds`, Disjoint Seeds + Permuted Episode Order)**:
     Trains `10` completely fresh random seeds `INDEP_RETRAIN_SEEDS_10 = (101, 202, ..., 1010)` (disjoint from
     `E3_SEEDS_10 = (11, 22, ..., 110)`) from scratch on `TRAIN [0..911]` (`355.2k` batches/seed, zero hyperparameter
     edits, `allow_cert=False`) with fresh neural weight initializations, fresh Plackett-Luce rollout PRNG streams,
     fresh PPO minibatch shuffling, AND per-seed independently shuffled training episode permutations (`ep_perm`),
     evaluating both `Adapt` (`Val-Sel.`) and `FinalIter` across Python/C99 and standalone C++17 stacks on `DEV64`.
  2. **Wilks 95%/95% Simultaneous 16-Constant Random Perturbation (`64` Draws from `U[0.80, 1.20]^16`, Zero Retrain)**:
     Expands simultaneous 16-constant random perturbations from `16` draws (`56.0%` tail coverage) to `64` independent
     16-D draws (`1 - 0.95^64 = 96.26% > 95%` Wilks non-parametric order-statistic confidence on the 95th-percentile
     perturbation shift, `n >= 59`) across all 10 frozen `PredVQ-RL` seeds on `DEV64`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, sha256_file
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_V_MAX
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10 as ORIG_SEEDS_10, IN_DIST_REGIMES as TRAIN_REGIMES_3
from r20_6g_tsn.std_rl.cmdp_rollout import critic16_forward, num_critic16_params
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import CPPOExactCreditR2Config
from r20_6g_tsn.std_rl.cppo_tuned_v46 import (
    _AdamWState,
    _AntiWindupPIDLagrangian,
    _RunningNorm,
    critic16_fused_huber_backward_add,
)
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _select_lex_val
from r20_6g_tsn.std_rl.v7_5_cert17_core_and_study import paired_dual_stats_v75
from r20_6g_tsn.std_rl.v8_predvq_core import (
    ParametricTimingModel,
    V8_CPPO_PID_CFG,
    make_timing_regime_cell_config,
    run_episode_with_tscai_bats,
)
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import v91_hyper_vector
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH, V91_STAGE2_BUNDLE
from r20_6g_tsn.std_rl.v9_1_dev64_oat_and_cpp_mech_diag import DIAG_SUMMARY_PATH
from r20_6g_tsn.std_rl.v9_1_dev64_rl_attrib_and_joint_sens import (
    RL_ATTRIB_LOCK_PATH,
    RL_ATTRIB_SUMMARY_PATH,
    _agg_matrices,
    _eval_attrib_or_joint_worker,
    _extract_seed_ep_matrices,
    build_joint_random_16_archs,
    verify_all_381_prior_locks_untouched,
)
from r20_6g_tsn.std_rl.v9_1_predvq_core import PredVQv91CausalPolicy, V91ArchConfig
from r20_6g_tsn.std_rl.v9_1_redteam_fortification import DEV64_EPS, FORT_SUMMARY_PATH
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import compile_v9_c99_kernel
from r20_6g_tsn.std_rl.v9_predvq_core import (
    UnifiedV9Collector,
    V9_IDX_PRB,
    V9_IDX_V0,
    V9_IDX_VQ,
    V9_MLP_WEIGHTS,
    V9_NUM_PARAMS,
    run_episode_v9_exact_credit,
    v9_actor_fused_ppo_step,
)
from tools.verify_cleanroom_v9_1_cert19 import CPP_V91_EXT_EXE, ensure_v91_cpp17_compiled_if_available

INDEP_RETRAIN_SEEDS_10: Tuple[int, ...] = (101, 202, 303, 404, 505, 606, 707, 808, 909, 1010)
WILKS_JOINT_DRAWS_64: int = 64

INDEP_RETRAIN_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_dev64_indep_retrain_joint64_20261209"
INDEP_RETRAIN_WEIGHTS_PATH = INDEP_RETRAIN_DIR / "v9_1_dev64_indep_retrain_10seeds.json"
INDEP_RETRAIN_SUMMARY_PATH = INDEP_RETRAIN_DIR / "summary_v9_1_dev64_indep_retrain_joint64.json"
INDEP_RETRAIN_LOCK_PATH = INDEP_RETRAIN_DIR / "V9_1_DEV64_INDEP_RETRAIN_SHA256_LOCK.json"


def verify_all_384_prior_locks_untouched() -> Dict[str, int]:
    """Verify all `381/381` pre-attrib locks PLUS `3/3` DEV64 RL-attrib locks = `384/384` untouched."""
    prior381 = verify_all_381_prior_locks_untouched()
    assert prior381["total_all_prior"] == 381
    attrib_doc = json.loads((ROOT / RL_ATTRIB_LOCK_PATH).read_text(encoding="utf-8"))
    attrib_files = attrib_doc["files"]
    assert len(attrib_files) == 3
    for rel_p, exp_h in attrib_files.items():
        cur_h = sha256_file(ROOT / rel_p)
        if cur_h != exp_h:
            raise AssertionError(f"SHA-256 mismatch on locked DEV64 RL-attrib file {rel_p}: expected {exp_h}, got {cur_h}")
    out = dict(prior381)
    out["v9_1_dev64_rl_attrib_joint_sens"] = len(attrib_files)
    out["total_all_prior"] = 381 + len(attrib_files)
    assert out["total_all_prior"] == 384
    return out


def build_seed_episode_permutation(seed: int, pool_size: int = 912) -> List[int]:
    """Deterministically generate a seed-specific full permutation of `0..pool_size-1`."""
    perm = list(range(pool_size))
    rng_ep = random.Random(20261212 + 104729 * int(seed))
    rng_ep.shuffle(perm)
    return perm


def train_indep_retrain_v91_seed(
    seed: int,
    arch: V91ArchConfig = V91_FROZEN_ARCH,
    smoke: bool = False,
) -> Tuple[List[float], List[float], dict]:
    """Train 1 fresh disjoint seed of `PredVQ-RL` from scratch on `TRAIN [0..911]` (`allow_cert=False`)
    with independent weight initialization, independent rollout PRNG, AND permuted training episode order.
    """
    assert seed not in ORIG_SEEDS_10, f"Independent retrain seed {seed} must be disjoint from ORIG_SEEDS_10!"
    cfg: CPPOExactCreditR2Config = V8_CPPO_PID_CFG
    lam_max = cfg.lam_max
    v9_arch = arch.to_v9_compat()
    sc = SeedSplitConfig()
    dim_a = V9_NUM_PARAMS
    dim_c = num_critic16_params()
    ns = f"v91_indep_retrain_s{seed}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[V9_MLP_WEIGHTS - 1] = -0.50
    theta[V9_IDX_V0] = 0.0
    theta[V9_IDX_PRB] = 0.0
    theta[V9_IDX_VQ] = 1.55
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    opt_a = _AdamWState(dim_a, lr=cfg.actor_lr_init, weight_decay=cfg.actor_weight_decay, decay_end_idx=V9_MLP_WEIGHTS)
    opt_r = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    opt_c = _AdamWState(dim_c, lr=cfg.critic_lr, weight_decay=0.0)
    pid = _AntiWindupPIDLagrangian(
        min(cfg.lam_init, lam_max), cfg.kp, cfg.ki, cfg.kd, cfg.lam_min, lam_max, cfg.err_ema_beta, cfg.safe_integral_decay
    )
    norm_r = _RunningNorm(std_floor=1.0)
    norm_c = _RunningNorm(std_floor=0.20)

    t_base = make_timing_regime_cell_config("cfg1_colocated_k2", cfg.train_episode_ms * MS)
    tmodel_base = ParametricTimingModel.from_cell_config(t_base)
    tau_analytic = tmodel_base.tau_u0_1retx_ms
    val_cfg = make_timing_regime_cell_config("cfg1_colocated_k2", (2_000 if smoke else 5_000) * MS)

    ep_perm = build_seed_episode_permutation(seed, pool_size=912)
    risk_grid = arch.train_risk_grid
    n_iters = 2 if smoke else cfg.iterations
    eps_per_it = 3 if smoke else cfg.episodes_per_iter
    val_iters = {0, 1} if smoke else {10, 21, 32, 42, 53, 63, 73}
    rng = random.Random(20261211 + 7919 * int(seed))
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    val_curve: List[dict] = []
    tot_fb, tot_miss_map = 0, 0

    for it in range(n_iters):
        frac = it / float(max(1, n_iters - 1))
        opt_a.lr = cfg.actor_lr_final + 0.5 * (cfg.actor_lr_init - cfg.actor_lr_final) * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_init * ((cfg.temp_final / cfg.temp_init) ** frac)
        rollout_items, batch_ret_r, batch_ret_c, ep_sfs, ep_mets = [], [], [], [], []

        for k in range(eps_per_it):
            idx_g = it * eps_per_it + k
            ep_id = ep_perm[idx_g % 912]
            rg = TRAIN_REGIMES_3[(idx_g + seed) % 3]
            risk_s = risk_grid[(idx_g + seed) % len(risk_grid)]
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, t_base)

            coll = UnifiedV9Collector(
                theta=theta,
                temperature=temp,
                rng_ns=ns,
                rng_ep_tag=it * 32 + k + 1,
                mode="pred_vq",
                risk_s=risk_s,
                tau_u0_ms=tau_analytic,
                arch=v9_arch,
                cost_lookback_k=3,
                miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=cfg.pos_drift_weight,
                q_level_weight=cfg.q_level_weight,
            )
            res = run_episode_v9_exact_credit(
                "train", ep_id, t_base, coll, sc, False,
                sinr_offset_db=so, bats_ns=None, custom_messages=cm, custom_channel=cc,
            )
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            tot_fb += coll.n_fallback_ptr_used
            tot_miss_map += coll.n_missing_map_error

            trs = coll.transitions
            if not trs:
                continue
            trs[-1].step_reward += (
                coll._unattributed_async_rew
                + 4.0 * res.class_timely_rate["async_event"]
                + 4.0 * cfg.fair_weight * res.class_worst_ue_rate["async_event"]
            )
            trs[-1].step_cost += (
                coll._pending_miss_c
                + (6.0 * coll.cost_scale) * res.sla_shortfall_sum
                + (0.60 * coll.cost_scale) * (0.0 if res.all_protected_slas_met else 1.0)
            )
            T = len(trs)
            vr = [norm_r.denormalize(critic16_forward(phi_r, tr.critic_feat)[1]) for tr in trs]
            vc = [norm_c.denormalize(critic16_forward(phi_c, tr.critic_feat)[1]) for tr in trs]
            adv_r, ret_r, adv_c, ret_c = [0.0] * T, [0.0] * T, [0.0] * T, [0.0] * T
            gr = gc = 0.0
            for t in range(T - 1, -1, -1):
                vr_n = 0.0 if t == T - 1 else vr[t + 1]
                vc_n = 0.0 if t == T - 1 else vc[t + 1]
                gr = (trs[t].step_reward + cfg.gamma * vr_n - vr[t]) + cfg.gamma * cfg.gae_lambda * gr
                gc = (trs[t].step_cost + cfg.gamma * vc_n - vc[t]) + cfg.gamma * cfg.gae_lambda * gc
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
            inv_d = 1.0 / (1.0 + lam_now)
            comb = [(((ar - mr) / sr) - lam_now * ((ac - mc) / sc_eff)) * inv_d for ar, ac in zip(ar_vals, ac_vals)]
            mca = sum(comb) / n_tot
            sca = math.sqrt(sum((v - mca) ** 2 for v in comb) / n_tot + 1e-8)
            dataset = [
                (rollout_items[i][0], (comb[i] - mca) / sca, norm_r.normalize(rollout_items[i][2]), norm_c.normalize(rollout_items[i][4]))
                for i in range(len(rollout_items))
            ]
            mb_sz = max(48, len(dataset) // cfg.n_minibatches)
            kl_stop = False
            for _ep in range(cfg.ppo_epochs):
                if kl_stop:
                    break
                rng.shuffle(dataset)
                for start in range(0, len(dataset), mb_sz):
                    mb = dataset[start : start + mb_sz]
                    if len(mb) < 24:
                        continue
                    inv_mb = 1.0 / float(len(mb))
                    ga, gr_w, gc_w = [0.0] * dim_a, [0.0] * dim_c, [0.0] * dim_c
                    kl_sum, pick_cnt = 0.0, 0
                    for tr, adv_n, rrn, rcn in mb:
                        kl_b, np_b = v9_actor_fused_ppo_step(
                            theta, tr.elig_feats, tr.picks, temp, adv_n, cfg.clip_eps,
                            inv_mb, cfg.entropy_coef, ga, v_max=E3_7_V_MAX, use_vq=True,
                        )
                        kl_sum += kl_b
                        pick_cnt += np_b
                        critic16_fused_huber_backward_add(phi_r, tr.critic_feat, rrn, inv_mb, cfg.huber_delta, gr_w)
                        critic16_fused_huber_backward_add(phi_c, tr.critic_feat, rcn, inv_mb, cfg.huber_delta, gc_w)
                    if (kl_sum / float(max(1, pick_cnt))) > cfg.target_kl_k3:
                        kl_stop = True
                        break
                    opt_a.step(theta, ga, ascent=True, clip_norm=1.2)
                    opt_r.step(phi_r, gr_w, ascent=False, clip_norm=2.0)
                    opt_c.step(phi_c, gc_w, ascent=False, clip_norm=2.0)
                    theta[V9_IDX_PRB] = max(-6.0, min(6.0, theta[V9_IDX_PRB]))
                    theta[V9_IDX_VQ] = max(-6.0, min(6.0, theta[V9_IDX_VQ]))

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        pid.update(
            (mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met),
            strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol),
        )

        if it in val_iters:
            pol_v = PredVQv91CausalPolicy(
                theta, name="val_indep_v91", mode="pred_vq", fixed_risk_s=0.0, arch=arch,
                enable_la_vq_term=False, enable_tscai_track=False, enable_pure_dyn_la=False,
            )
            mets, sfs, asys, wues = [], [], [], []
            for ep_v, rg_v in VAL_PAIRS_12:
                cm_v, cc_v, so_v = None, None, (-2.0 if rg_v == "harsh_clutter_inf" else 0.0)
                if rg_v == "drift_surge_inf":
                    cm_v, cc_v = build_v4_drift_surge_episode("train", ep_v, val_cfg)
                rv = run_episode_with_tscai_bats(
                    "train", ep_v, val_cfg, pol_v, sc, False,
                    sinr_offset_db=so_v, bats_ns=None, custom_messages=cm_v, custom_channel=cc_v,
                )
                mets.append(1.0 if rv.all_protected_slas_met else 0.0)
                sfs.append(rv.sla_shortfall_sum)
                asys.append(rv.class_timely_rate["async_event"])
                wues.append(rv.class_worst_ue_rate["async_event"])
            nv = float(len(mets))
            vm, vsf, va, vw = sum(mets) / nv, sum(sfs) / nv, sum(asys) / nv, sum(wues) / nv
            val_records.append((vm, vsf, va, vw, va + cfg.fair_weight * vw, it, list(theta)))
            val_curve.append({
                "iter": it,
                "train_batches": (it + 1) * eps_per_it * 400,
                "train_ep_met": round(mean_met, 4),
                "val5s_met": round(vm, 4),
                "val5s_async_timely": round(va, 6),
                "pid_lam": round(pid.lam, 4),
            })

    zero_fb_ok = (tot_fb == 0 and tot_miss_map == 0)
    if not zero_fb_ok:
        raise AssertionError(f"Non-zero fallback/missing map in independent retrain seed {seed}: fb={tot_fb}, miss={tot_miss_map}")
    tier, best = _select_lex_val(val_records)
    return list(best[6]), list(theta), {
        "seed": seed,
        "first_8_permuted_train_eps": ep_perm[:8],
        "selected_tier": tier,
        "selected_iter": int(best[5]),
        "val5s_met": round(float(best[0]), 6),
        "val5s_async_timely": round(float(best[2]), 6),
        "final_iter_val5s_met": val_curve[-1]["val5s_met"] if val_curve else 0.0,
        "final_iter_val5s_async_timely": val_curve[-1]["val5s_async_timely"] if val_curve else 0.0,
        "zero_fallback_verified": zero_fb_ok,
        "curve": val_curve,
    }


def _train_indep_worker(args: Tuple[int, bool]) -> Tuple[int, List[float], List[float], dict]:
    seed, smoke = args
    tb, tf, meta = train_indep_retrain_v91_seed(seed=seed, arch=V91_FROZEN_ARCH, smoke=smoke)
    return seed, tb, tf, meta


def _eval_cpp17_dev64_arms(
    arm_seed_thetas: Dict[str, Dict[str, List[float]]],
    ep_start: int,
    ep_count: int,
) -> Dict[str, Dict[str, dict]]:
    """Run standalone C++17 simulator (`cpp_16ue_nom`, `cpp_16ue_eesm_bler20`, `cpp_16ue_plc_heavy`) on non-blind `DEV64`."""
    assert ep_start + ep_count <= 2000, "Strictly non-blind dev/train episodes (<2000) only!"
    cxx_ok = ensure_v91_cpp17_compiled_if_available(include_ext=True)
    if cxx_ok is None or not CPP_V91_EXT_EXE.exists():
        raise RuntimeError("C++17 binary required for DEV64 independent-retrain cross-stack check!")

    pol_specs: List[dict] = []
    hyp = v91_hyper_vector(V91_FROZEN_ARCH)
    for arm_nm, by_seed in arm_seed_thetas.items():
        for sd_s, th in sorted(by_seed.items(), key=lambda kv: int(kv[0])):
            pol_specs.append(
                {
                    "arm": arm_nm,
                    "seed": int(sd_s),
                    "kind": "predvq_v9_1_mlp",
                    "mode_code": 0,
                    "mask_class_id": 1,
                    "use_vq": True,
                    "use_oarc_la": True,
                    "r_min": -1,
                    "r_stress": -1,
                    "fixed_risk_s": -1.0,
                    "eta_pred": float(V91_FROZEN_ARCH.eta_pred),
                    "theta": list(th),
                    "hyper": hyp,
                }
            )

    out_by_regime: Dict[str, Dict[str, dict]] = {}
    with tempfile.TemporaryDirectory(prefix="predvq_indep_cpp17_") as td:
        td_p = Path(td)
        pol_in = td_p / "pol_in.json"
        pol_in.write_text(json.dumps(pol_specs), encoding="utf-8")
        for rg in ("cpp_16ue_nom", "cpp_16ue_plc_heavy", "cpp_16ue_eesm_bler20"):
            out_p = td_p / f"out_{rg}.json"
            pr = subprocess.run(
                [
                    str(CPP_V91_EXT_EXE.resolve()),
                    "--policies", str(pol_in),
                    "--out", str(out_p),
                    "--ep-start", str(ep_start),
                    "--ep-count", str(ep_count),
                    "--regime", rg,
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if pr.returncode != 0:
                raise RuntimeError(f"C++17 DEV64 {rg} failed:\nSTDOUT: {pr.stdout}\nSTDERR: {pr.stderr}")
            doc = json.loads(out_p.read_text(encoding="utf-8"))
            rows_by_arm: Dict[str, List[dict]] = {}
            for r_item in doc["results"]:
                rows_by_arm.setdefault(r_item["arm"], []).append(r_item["agg"])
            out_by_regime[rg] = {}
            for arm_nm, aggs in rows_by_arm.items():
                mets = [float(a["met"]) * 100.0 for a in aggs]
                asys = [float(a.get("async", a.get("async_timely", 0.0))) * 100.0 for a in aggs]
                out_by_regime[rg][arm_nm] = {
                    "sla_pct": round(sum(mets) / float(len(mets)), 2),
                    "async_pct": round(sum(asys) / float(len(asys)), 2),
                    "sla_sd_pp": round(statistics.stdev(mets), 2) if len(mets) > 1 else 0.0,
                    "async_sd_pp": round(statistics.stdev(asys), 2) if len(asys) > 1 else 0.0,
                }
    return out_by_regime


def wilks_order_stat_coverage(n_draws: int, quantile_q: float = 0.95) -> float:
    """Probability `1 - q^n` that the sample maximum of `n_draws` i.i.d. draws upper-bounds quantile `q`."""
    return 1.0 - (float(quantile_q) ** int(n_draws))


def run_dev64_indep_retrain_and_joint64(workers: int = 56, smoke: bool = False) -> dict:
    t0 = time.perf_counter()
    prior384 = verify_all_384_prior_locks_untouched()
    assert prior384["total_all_prior"] == 384
    compile_v9_c99_kernel()

    split_nm = "train" if smoke else "dev"
    eps: Tuple[int, ...] = (0,) if smoke else DEV64_EPS
    orig_seeds: Tuple[int, ...] = tuple(ORIG_SEEDS_10[:2]) if smoke else tuple(ORIG_SEEDS_10)
    indep_seeds: Tuple[int, ...] = tuple(INDEP_RETRAIN_SEEDS_10[:2]) if smoke else tuple(INDEP_RETRAIN_SEEDS_10)
    n_joint_draws = 2 if smoke else WILKS_JOINT_DRAWS_64

    s2_doc = json.loads((ROOT / V91_STAGE2_BUNDLE).read_text(encoding="utf-8"))
    b91_orig = s2_doc["checkpoints_best_val"]["predvq_v9_1"]
    f91_orig = s2_doc["checkpoints_final_iter"]["predvq_v9_1"]

    # Step 1: Train 10 fresh disjoint seeds from scratch with permuted episode orders (`allow_cert=False`)
    indep_best: Dict[str, List[float]] = {}
    indep_final: Dict[str, List[float]] = {}
    indep_metas: Dict[str, dict] = {}
    train_tasks = [(int(sd), smoke) for sd in indep_seeds]
    with ProcessPoolExecutor(max_workers=min(workers, len(train_tasks))) as ex:
        futs = [ex.submit(_train_indep_worker, tk) for tk in train_tasks]
        for f in as_completed(futs):
            sd, tb, tf, meta = f.result()
            indep_best[str(sd)] = tb
            indep_final[str(sd)] = tf
            indep_metas[str(sd)] = meta

    # Step 2: Evaluate original frozen 10-seed `PredVQ_v9_1` (`Adapt` & `FinalIter`), independent 10-seed retrain
    # (`Adapt` & `FinalIter`), and `64` simultaneous 16-constant random perturbations (`U[0.80, 1.20]^16`) on `DEV64`
    joint_archs = build_joint_random_16_archs(n_draws=n_joint_draws, rng_seed=20261210)
    eval_tasks: List[tuple] = []
    for sd in orig_seeds:
        eval_tasks.append(("PredVQ_v9_1_Orig_Adapt", int(sd), "c99", b91_orig[str(sd)], V91_FROZEN_ARCH, split_nm, eps))
        eval_tasks.append(("PredVQ_v9_1_Orig_FinalIter", int(sd), "c99", f91_orig[str(sd)], V91_FROZEN_ARCH, split_nm, eps))
        for j_key, (_mults, j_arch) in joint_archs.items():
            eval_tasks.append((j_key, int(sd), "c99", b91_orig[str(sd)], j_arch, split_nm, eps))
    for sd in indep_seeds:
        eval_tasks.append(("PredVQ_v9_1_IndepRetrain_Adapt", int(sd), "c99", indep_best[str(sd)], V91_FROZEN_ARCH, split_nm, eps))
        eval_tasks.append(("PredVQ_v9_1_IndepRetrain_FinalIter", int(sd), "c99", indep_final[str(sd)], V91_FROZEN_ARCH, split_nm, eps))

    raw_by_arm: Dict[str, Dict[int, dict]] = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(eval_tasks))) as ex:
        futs2 = [ex.submit(_eval_attrib_or_joint_worker, tk) for tk in eval_tasks]
        for f in as_completed(futs2):
            arm_nm, sd, payload = f.result()
            raw_by_arm.setdefault(arm_nm, {})[sd] = payload

    mats_by_arm = {k: _extract_seed_ep_matrices(v, len(eps)) for k, v in raw_by_arm.items()}
    agg_by_arm = {k: _agg_matrices(m) for k, m in mats_by_arm.items()}

    # Step 3: Cross-stack C++17 evaluation on DEV64 (`cpp_16ue_nom`, `cpp_16ue_plc_heavy`, `cpp_16ue_eesm_bler20`)
    cpp17_dev64 = _eval_cpp17_dev64_arms(
        arm_seed_thetas={
            "PredVQ_v9_1_Orig_Adapt": {str(sd): b91_orig[str(sd)] for sd in orig_seeds},
            "PredVQ_v9_1_IndepRetrain_Adapt": {str(sd): indep_best[str(sd)] for sd in indep_seeds},
            "PredVQ_v9_1_IndepRetrain_FinalIter": {str(sd): indep_final[str(sd)] for sd in indep_seeds},
        },
        ep_start=int(eps[0]),
        ep_count=len(eps),
    )

    # Step 4: Cross-seed standard deviations & episode-paired equivalence diagnostics (IndepRetrain vs Orig)
    metric_keys = ("nom_sla", "nom_async", "nom_wue", "stress3_sla", "tighten_sla", "eesm_nom_async", "eesm_bler20_sla")
    seed_sds_pp: Dict[str, Dict[str, float]] = {}
    for ak in (
        "PredVQ_v9_1_Orig_Adapt",
        "PredVQ_v9_1_Orig_FinalIter",
        "PredVQ_v9_1_IndepRetrain_Adapt",
        "PredVQ_v9_1_IndepRetrain_FinalIter",
    ):
        seed_sds_pp[ak] = {}
        for mk in metric_keys:
            s_means = [sum(row) / float(len(row)) * 100.0 for row in mats_by_arm[ak][mk]]
            seed_sds_pp[ak][mk] = round(statistics.stdev(s_means), 2) if len(s_means) > 1 else 0.0

    indep_vs_orig: Dict[str, dict] = {}
    for pair_tag, a_ind, a_ref in (
        ("Adapt_Indep_vs_Orig", "PredVQ_v9_1_IndepRetrain_Adapt", "PredVQ_v9_1_Orig_Adapt"),
        ("FinalIter_Indep_vs_Orig", "PredVQ_v9_1_IndepRetrain_FinalIter", "PredVQ_v9_1_Orig_FinalIter"),
    ):
        indep_vs_orig[pair_tag] = {}
        for mk in metric_keys:
            st_p = paired_dual_stats_v75(mats_by_arm[a_ind][mk], mats_by_arm[a_ref][mk], n_boot=(500 if smoke else 10000))
            indep_vs_orig[pair_tag][mk] = {
                "indep_mean_pct": round(agg_by_arm[a_ind][mk]["mean"] * 100.0, 2),
                "orig_mean_pct": round(agg_by_arm[a_ref][mk]["mean"] * 100.0, 2),
                "mean_diff_pp": round(float(st_p["mean_diff"]) * 100.0, 2),
                "ci95_pp": [round(float(st_p["ci95_low"]) * 100.0, 2), round(float(st_p["ci95_high"]) * 100.0, 2)],
                "p_boot": float(st_p["boot_p_raw"]),
                "w_t_l": st_p["episode_w_t_l"],
                "sign_p": float(st_p["exact_sign_p"]),
            }

    # Step 5: Aggregate 64-draw Wilks-95%/95% simultaneous 16-constant random perturbations
    base_agg = agg_by_arm["PredVQ_v9_1_Orig_Adapt"]
    j_keys = sorted(joint_archs.keys())
    joint_metrics = ("nom_sla", "nom_async", "stress3_sla", "tighten_sla", "eesm_nom_async", "eesm_bler20_sla")
    joint_max_abs_pp: Dict[str, float] = {}
    joint_p95_abs_pp: Dict[str, float] = {}
    joint_mean_abs_pp: Dict[str, float] = {}
    joint_min_pct: Dict[str, float] = {}
    joint_max_pct: Dict[str, float] = {}
    for mk in joint_metrics:
        b_pct = base_agg[mk]["mean"] * 100.0
        vals = [agg_by_arm[jk][mk]["mean"] * 100.0 for jk in j_keys]
        adiffs = sorted(abs(v - b_pct) for v in vals)
        p95_idx = min(len(adiffs) - 1, max(0, int(math.ceil(0.95 * len(adiffs))) - 1))
        joint_max_abs_pp[f"max_abs_{mk}_delta_pp"] = round(adiffs[-1], 2)
        joint_p95_abs_pp[f"p95_abs_{mk}_delta_pp"] = round(adiffs[p95_idx], 2)
        joint_mean_abs_pp[f"mean_abs_{mk}_delta_pp"] = round(sum(adiffs) / float(len(adiffs)), 2)
        joint_min_pct[mk] = round(min(vals), 2)
        joint_max_pct[mk] = round(max(vals), 2)

    attrib_doc = json.loads((ROOT / RL_ATTRIB_SUMMARY_PATH).read_text(encoding="utf-8"))
    fort_doc = json.loads((ROOT / FORT_SUMMARY_PATH).read_text(encoding="utf-8"))
    diag_doc = json.loads((ROOT / DIAG_SUMMARY_PATH).read_text(encoding="utf-8"))

    comp_refs: Dict[str, Dict[str, float]] = {}
    indep_margins_vs_baselines_pp: Dict[str, Dict[str, float]] = {}
    if not smoke:
        comp_refs = {
            "vs_Linear46_CEM": {mk: attrib_doc["rl_attribution_arms_dev64"]["Linear46_CEM"][mk]["mean"] * 100.0 for mk in joint_metrics},
            "vs_Linear46_CPPO_BestVal": {mk: attrib_doc["rl_attribution_arms_dev64"]["Linear46_CPPO_BestVal"][mk]["mean"] * 100.0 for mk in joint_metrics},
            "vs_NoVQ_lam6_Raw": {mk: fort_doc["arms"]["NoVQ_lam6_Raw"][mk]["mean"] * 100.0 for mk in joint_metrics},
            "vs_PredVQ_v8_Adapt": {mk: fort_doc["arms"]["PredVQ_v8_Adapt"][mk]["mean"] * 100.0 for mk in joint_metrics},
            "vs_Lyap_CPPO_PID_BestVal": {mk: diag_doc["lyap_cppo_pid_dev64_full"]["BestVal"][mk]["mean"] * 100.0 for mk in joint_metrics},
            "vs_Lyap_CPPO_PID_FinalIter": {mk: diag_doc["lyap_cppo_pid_dev64_full"]["FinalIter"][mk]["mean"] * 100.0 for mk in joint_metrics},
        }
        for ck, cref in comp_refs.items():
            indep_margins_vs_baselines_pp[ck] = {
                mk: round(agg_by_arm["PredVQ_v9_1_IndepRetrain_Adapt"][mk]["mean"] * 100.0 - cref[mk], 2)
                for mk in joint_metrics
            }

    joint_comp_margins: Dict[str, dict] = {}
    for ck, cref in comp_refs.items():
        pos_cnt: Dict[str, int] = {}
        worst_m: Dict[str, float] = {}
        base_m: Dict[str, float] = {}
        for mk in joint_metrics:
            b_v = base_agg[mk]["mean"] * 100.0
            c_v = cref[mk]
            margins = [agg_by_arm[jk][mk]["mean"] * 100.0 - c_v for jk in j_keys]
            base_m[mk] = round(b_v - c_v, 2)
            worst_m[mk] = round(min(margins), 2)
            pos_cnt[mk] = sum(1 for m in margins if m > 0.0)
        joint_comp_margins[ck] = {
            "base_v91_minus_comp_pp": base_m,
            f"worst_joint{len(j_keys)}_v91_minus_comp_pp": worst_m,
            f"n_joint{len(j_keys)}_positive_margins": pos_cnt,
        }

    summary = {
        "version": "v9_1_dev64_indep_retrain_joint64_20261209",
        "slice": f"{split_nm}[{eps[0]}..{eps[-1]}]",
        "n_episodes": len(eps),
        "orig_seeds": list(orig_seeds),
        "indep_retrain_seeds": list(indep_seeds),
        "seeds_disjoint": len(set(orig_seeds) & set(indep_seeds)) == 0,
        "per_seed_permuted_train_episode_order": True,
        "allow_cert": False,
        "prior_locks_verified": 384,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "indep_retrain_convergence": {
            "strict_100pct_val_seeds": f"{sum(1 for m in indep_metas.values() if m['val5s_met'] >= 0.9999)}/{len(indep_seeds)}",
            "zero_fallback_seeds": f"{sum(1 for m in indep_metas.values() if m['zero_fallback_verified'])}/{len(indep_seeds)}",
            "mean_best_val5s_met": round(sum(m["val5s_met"] for m in indep_metas.values()) / float(len(indep_seeds)), 4),
            "mean_best_val5s_async": round(sum(m["val5s_async_timely"] for m in indep_metas.values()) / float(len(indep_seeds)), 4),
            "mean_final_val5s_met": round(sum(m["final_iter_val5s_met"] for m in indep_metas.values()) / float(len(indep_seeds)), 4),
            "mean_final_val5s_async": round(sum(m["final_iter_val5s_async_timely"] for m in indep_metas.values()) / float(len(indep_seeds)), 4),
        },
        "indep_retrain_arms_dev64": {
            ak: agg_by_arm[ak]
            for ak in (
                "PredVQ_v9_1_Orig_Adapt",
                "PredVQ_v9_1_Orig_FinalIter",
                "PredVQ_v9_1_IndepRetrain_Adapt",
                "PredVQ_v9_1_IndepRetrain_FinalIter",
            )
        },
        "cross_seed_sd_pp": seed_sds_pp,
        "paired_indep_vs_orig_dev64": indep_vs_orig,
        "indep_retrain_margins_vs_baselines_pp": indep_margins_vs_baselines_pp,
        "cpp17_cross_stack_dev64": cpp17_dev64,
        "joint_16const_random_20pct_perturbation_64draws": {
            "n_constants_simultaneously_perturbed": 16,
            "n_random_draws": len(j_keys),
            "rng_seed": 20261210,
            "wilks_p95_coverage_prob": round(wilks_order_stat_coverage(len(j_keys), 0.95), 4),
            "distribution": "Independent Uniform[0.80, 1.20]^16 across all 16 fixed deployment constants simultaneously",
            "max_abs_deltas_pp": joint_max_abs_pp,
            "p95_abs_deltas_pp": joint_p95_abs_pp,
            "mean_abs_deltas_pp": joint_mean_abs_pp,
            "min_pct_across_draws": joint_min_pct,
            "max_pct_across_draws": joint_max_pct,
            "same_slice_comparator_margins_pp": joint_comp_margins,
            "draws": {
                jk: {
                    "multipliers": joint_archs[jk][0],
                    "metrics_pct": {mk: round(agg_by_arm[jk][mk]["mean"] * 100.0, 2) for mk in joint_metrics},
                }
                for jk in j_keys
            },
        },
    }

    if smoke:
        print(f"SMOKE V9.1 INDEP RETRAIN & JOINT64: PASS | cpp17={cpp17_dev64}")
        return summary

    INDEP_RETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    weights_doc = {
        "version": "v9_1_dev64_indep_retrain_joint64_20261209",
        "train_split": "train[0..911] (per-seed shuffled permutation)",
        "allow_cert": False,
        "batches_per_seed": 355200,
        "seeds": list(indep_seeds),
        "checkpoints_best_val": {"predvq_v9_1_indep": indep_best},
        "checkpoints_final_iter": {"predvq_v9_1_indep": indep_final},
        "train_metadata": indep_metas,
    }
    INDEP_RETRAIN_WEIGHTS_PATH.write_text(json.dumps(weights_doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    INDEP_RETRAIN_SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    assert verify_all_384_prior_locks_untouched()["total_all_prior"] == 384
    lock_files = {
        "r20_6g_tsn/std_rl/v9_1_dev64_indep_retrain_and_joint64.py": sha256_file(Path(__file__).resolve()),
        "r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/v9_1_dev64_indep_retrain_10seeds.json": sha256_file(INDEP_RETRAIN_WEIGHTS_PATH),
        "r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/summary_v9_1_dev64_indep_retrain_joint64.json": sha256_file(INDEP_RETRAIN_SUMMARY_PATH),
    }
    INDEP_RETRAIN_LOCK_PATH.write_text(
        json.dumps(
            {
                "version": "v9_1_dev64_indep_retrain_joint64_20261209",
                "prior_locks_verified": 384,
                "indep_retrain_locks": len(lock_files),
                "total_locks": 384 + len(lock_files),
                "files": lock_files,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"V9.1 DEV64 INDEP RETRAIN & JOINT64 COMPLETE | "
        f"indep_vs_orig={json.dumps(indep_vs_orig['Adapt_Indep_vs_Orig'])} | "
        f"cpp17_dev64={json.dumps(cpp17_dev64)} | "
        f"joint64_max={json.dumps(joint_max_abs_pp)} | joint64_p95={json.dumps(joint_p95_abs_pp)}"
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=56)
    ap.add_argument("--smoke", action="store_true")
    ns = ap.parse_args()
    run_dev64_indep_retrain_and_joint64(workers=ns.workers, smoke=ns.smoke)
