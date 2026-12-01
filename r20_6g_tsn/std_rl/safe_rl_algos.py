"""Pure Standard Gradient Safe-RL Algorithms (`StdRL-v1`):
1. `train_cppo_pid_dual_gae`: On-Policy Constrained PPO with Decoupled Reward & Cost 16-Dim Critics,
   Dual GAE, PID-Lagrangian (Stooke et al. ICML 2020), Per-Pick PPO-Clip, Mini-Batch Adam, and KL Early-Stop.
2. `train_offpol_nstep_dual_critic`: Off-Policy Replay Actor-Critic with Pure Decoupled `(r, c)` Tuples,
   4-Step Bootstrapped Return Targets, Twin 16-Dim Reward & Cost Critics, Per-Pick Truncated V-Trace, and PID-Lag.

Strictly uses `TRAIN [0..899]` (exact same 3 in-distribution regimes as frozen `CEM-BU4`) and
`TRAIN [900..911]` lexicographic validation. ZERO edits to any frozen `v4` file.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
import time
from typing import Deque, List, Optional, Tuple

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import num_hlg_policy_params
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import _AdamState, _softplus
from r20_6g_tsn.hetero_vq.stage_e3_3_controls_v4 import make_buffered_target_v4_config
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_V_MAX, make_e3_7_policy
from r20_6g_tsn.std_rl.cmdp_rollout import (
    CMDPTransition,
    TrueCausalCMDPCollector,
    bu4_actor_per_pick_backward_add,
    critic16_backward_add,
    critic16_forward,
    evaluate_bu4_per_pick_logprobs,
    num_critic16_params,
)


VAL_PAIRS_12: Tuple[Tuple[int, str], ...] = (
    (900, "nominal_inf"), (901, "nominal_inf"), (902, "nominal_inf"), (903, "nominal_inf"),
    (904, "harsh_clutter_inf"), (905, "harsh_clutter_inf"), (906, "harsh_clutter_inf"), (907, "harsh_clutter_inf"),
    (908, "drift_surge_inf"), (909, "drift_surge_inf"), (910, "drift_surge_inf"), (911, "drift_surge_inf"),
)


def _eval_train_val_3reg(
    theta: List[float],
    cfg_val,
    seed_cfg: SeedSplitConfig,
    fair_w: float = 0.25,
    use_vq: bool = True,
):
    mode = "full" if use_vq else "no_vq"
    pol = make_e3_7_policy(theta, use_vq, "std_rl_val", mode, lex_r_hard=-1)
    mets, sfs, asys, wues = [], [], [], []
    for ep, rg in VAL_PAIRS_12:
        cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
        if rg == "drift_surge_inf":
            cm, cc = build_v4_drift_surge_episode("train", ep, cfg_val)
        r = run_episode("train", ep, cfg_val, pol, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        sfs.append(r.sla_shortfall_sum)
        asys.append(r.class_timely_rate["async_event"])
        wues.append(r.class_worst_ue_rate["async_event"])
    m_met = sum(mets) / len(mets)
    m_sf = sum(sfs) / len(sfs)
    m_asy = sum(asys) / len(asys)
    m_wue = sum(wues) / len(wues)
    return m_met, m_sf, m_asy, m_wue, m_asy + fair_w * m_wue


def _select_lex_val(val_records: List[Tuple[float, float, float, float, float, int, List[float]]]):
    t1 = [r for r in val_records if r[0] >= 0.999 and r[1] <= 0.0020]
    t2 = [r for r in val_records if r[0] >= 0.916 and r[1] <= 0.0020]
    t3 = [r for r in val_records if r[1] <= 0.0050]
    if t1:
        return "Strict_100pct_train_val", max(t1, key=lambda r: (r[4], -r[1]))
    if t2:
        return "Strict_92pct_train_val", max(t2, key=lambda r: (r[4], r[0], -r[1]))
    if t3:
        return "S0_sf_fallback", max(t3, key=lambda r: (r[0], r[4], -r[1]))
    return "min_shortfall_fallback", min(val_records, key=lambda r: (r[1], -r[0], -r[4]))


class _PIDLagrangian:
    """Stooke et al. (ICML 2020) PID-Lagrangian safety multiplier controller."""

    def __init__(
        self,
        lam_init: float = 1.2,
        kp: float = 3.0,
        ki: float = 1.8,
        kd: float = 1.5,
        lam_min: float = 0.15,
        lam_max: float = 12.0,
    ):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.lam_min = float(lam_min)
        self.lam_max = float(lam_max)
        self.integral = float(lam_init)
        self.prev_err = 0.0
        self.lam = float(lam_init)

    def update(self, err: float) -> float:
        self.integral = max(self.lam_min, min(self.lam_max, self.integral + self.ki * err))
        p_term = self.kp * max(0.0, err)
        d_term = self.kd * max(0.0, err - self.prev_err)
        self.prev_err = err
        self.lam = max(self.lam_min, min(self.lam_max, self.integral + p_term + d_term))
        return self.lam


@dataclass(frozen=True)
class CPPOPIDConfig:
    iterations: int = 150          # 150 * 6 = 900 train eps (+ 60 val = 960 eps matched!)
    episodes_per_iter: int = 6
    n_val_evals: int = 5           # 5 * 12 = 60 val eps
    train_episode_ms: int = 2_000
    val_episode_ms: int = 4_000
    gamma: float = 0.97
    gae_lambda: float = 0.94
    clip_eps: float = 0.20
    target_kl: float = 0.035
    ppo_epochs: int = 2
    n_minibatches: int = 8         # 16 Adam updates per iter (vs 3 in legacy PPO!)
    actor_lr_init: float = 0.012
    actor_lr_final: float = 0.0025
    critic_lr: float = 0.015
    entropy_coef: float = 0.008
    temp_init: float = 0.36
    temp_final: float = 0.16
    cost_tol: float = 0.0010
    miss_err_weight: float = 0.030
    lam_init: float = 1.2
    kp: float = 3.0
    ki: float = 1.8
    kd: float = 1.5
    lam_min: float = 0.15
    lam_max: float = 12.0
    fair_weight: float = 0.25


def train_cppo_pid_dual_gae(
    seed: int,
    cfg: CPPOPIDConfig = CPPOPIDConfig(),
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
    use_vq: bool = True,
) -> Tuple[List[float], dict]:
    """Train 1 seed of `CPPO-PID-DualGAE` (`use_vq=True` or matched buffered-target `use_vq=False`) on `TRAIN [0..911]`."""
    t0 = time.perf_counter()
    dim_a = num_hlg_policy_params()
    dim_c = num_critic16_params()
    vq_tag = "vq" if use_vq else "novq"
    ns = f"stdrl_cppo_pid_{vq_tag}_s{seed}_{cfg.iterations}_{int(round(cfg.lam_init*100))}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[222] = -0.50
    theta[223] = 0.0
    theta[224] = 1.55  # softplus(1.55) ~ 1.74 Lyapunov drift init (matches E3.7!)
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    opt_a = _AdamState(dim_a, lr=cfg.actor_lr_init)
    opt_r = _AdamState(dim_c, lr=cfg.critic_lr)
    opt_c = _AdamState(dim_c, lr=cfg.critic_lr)
    pid = _PIDLagrangian(
        lam_init=cfg.lam_init,
        kp=cfg.kp,
        ki=cfg.ki,
        kd=cfg.kd,
        lam_min=cfg.lam_min,
        lam_max=cfg.lam_max,
    )

    if use_vq:
        train_cfg = make_v4_cell_config(episode_duration_ns=cfg.train_episode_ms * MS)
        val_cfg = make_v4_cell_config(episode_duration_ns=cfg.val_episode_ms * MS)
    else:
        train_cfg = make_buffered_target_v4_config(cfg.train_episode_ms * MS, safety_kappa=SAFETY_KAPPA)
        val_cfg = make_buffered_target_v4_config(cfg.val_episode_ms * MS, safety_kappa=SAFETY_KAPPA)

    # Space `n_val_evals` evenly across the second half of training + final iter
    val_start = max(10, int(0.35 * cfg.iterations))
    if cfg.n_val_evals <= 1:
        val_iters = {cfg.iterations - 1}
    else:
        val_iters = {
            int(round(val_start + i * (cfg.iterations - 1 - val_start) / float(cfg.n_val_evals - 1)))
            for i in range(cfg.n_val_evals)
        }
        val_iters.add(cfg.iterations - 1)

    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    rng = random.Random(20261127 + seed * 997 + cfg.iterations)
    train_eps = 0
    val_eps = 0
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")

    for it in range(cfg.iterations):
        frac = it / float(max(1, cfg.iterations - 1))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_final + (cfg.temp_init - cfg.temp_final) * cos_f
        opt_a.lr = cfg.actor_lr_final + (cfg.actor_lr_init - cfg.actor_lr_final) * cos_f

        rollout_items: List[Tuple[CMDPTransition, float, float, float, float]] = []
        ep_sfs, ep_mets, ep_asys = [], [], []

        for k in range(cfg.episodes_per_iter):
            ep_id = (seed * 67 + it * cfg.episodes_per_iter + k) % 900
            rg = regimes[k % 3]
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
            coll = TrueCausalCMDPCollector(theta, temp, ns, it * 32 + k + 1, use_vq=use_vq)
            res = run_episode("train", ep_id, train_cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)
            ep_asys.append(res.class_timely_rate["async_event"])

            trs = coll.transitions
            if not trs:
                continue
            # Flush any remaining NW-TT rewards at episode end + exact terminal KPI alignment
            trs[-1].step_reward += (
                coll._pending_async_reward
                + 6.0 * res.class_timely_rate["async_event"]
                + 6.0 * cfg.fair_weight * res.class_worst_ue_rate["async_event"]
            )
            miss_ind = 0.0 if res.all_protected_slas_met else 1.0
            trs[-1].step_cost += 8.0 * res.sla_shortfall_sum + 0.80 * miss_ind

            T = len(trs)
            vr = [critic16_forward(phi_r, tr.critic_feat)[1] for tr in trs]
            vc = [critic16_forward(phi_c, tr.critic_feat)[1] for tr in trs]
            adv_r = [0.0] * T
            ret_r = [0.0] * T
            adv_c = [0.0] * T
            ret_c = [0.0] * T
            gr = 0.0
            gc = 0.0
            for t in range(T - 1, -1, -1):
                vr_nxt = 0.0 if t == T - 1 else vr[t + 1]
                vc_nxt = 0.0 if t == T - 1 else vc[t + 1]
                dr = trs[t].step_reward + cfg.gamma * vr_nxt - vr[t]
                dc = trs[t].step_cost + cfg.gamma * vc_nxt - vc[t]
                gr = dr + cfg.gamma * cfg.gae_lambda * gr
                gc = dc + cfg.gamma * cfg.gae_lambda * gc
                adv_r[t] = gr
                ret_r[t] = gr + vr[t]
                adv_c[t] = gc
                ret_c[t] = gc + vc[t]
            for t in range(T):
                rollout_items.append((trs[t], adv_r[t], ret_r[t], adv_c[t], ret_c[t]))

        if rollout_items:
            # Separate normalization of Reward GAE & Cost GAE, combined via live PID multiplier `lam`
            ar_vals = [x[1] for x in rollout_items]
            ac_vals = [x[3] for x in rollout_items]
            n_tot = float(len(rollout_items))
            mr = sum(ar_vals) / n_tot
            sr = math.sqrt(sum((v - mr) ** 2 for v in ar_vals) / n_tot + 1e-8)
            mc = sum(ac_vals) / n_tot
            sc = math.sqrt(sum((v - mc) ** 2 for v in ac_vals) / n_tot + 1e-8)
            lam_now = pid.lam
            inv_denom = 1.0 / (1.0 + lam_now)
            comb = [(((ar - mr) / sr) - lam_now * ((ac - mc) / sc)) * inv_denom for ar, ac in zip(ar_vals, ac_vals)]
            # Re-standardize combined advantage cleanly
            mca = sum(comb) / n_tot
            sca = math.sqrt(sum((v - mca) ** 2 for v in comb) / n_tot + 1e-8)
            dataset = [
                (rollout_items[i][0], (comb[i] - mca) / sca, rollout_items[i][2], rollout_items[i][4])
                for i in range(len(rollout_items))
            ]

            mb_size = max(32, len(dataset) // cfg.n_minibatches)
            kl_stop = False
            for _ in range(cfg.ppo_epochs):
                if kl_stop:
                    break
                rng.shuffle(dataset)
                for start in range(0, len(dataset), mb_size):
                    mb = dataset[start : start + mb_size]
                    if len(mb) < 16:
                        continue
                    inv_mb = 1.0 / float(len(mb))
                    g_a = [0.0] * dim_a
                    g_r = [0.0] * dim_c
                    g_c = [0.0] * dim_c
                    kl_sum = 0.0
                    kl_cnt = 0

                    for tr, adv_n, rr_t, rc_t in mb:
                        new_lps, _ = evaluate_bu4_per_pick_logprobs(theta, tr.elig_feats, tr.picks, temp, v_max=E3_7_V_MAX)
                        pw: List[float] = []
                        for k_i, pk in enumerate(tr.picks):
                            diff_lp = max(-8.0, min(8.0, new_lps[k_i] - pk.old_log_prob))
                            kl_sum += pk.old_log_prob - new_lps[k_i]
                            kl_cnt += 1
                            ratio = math.exp(diff_lp)
                            if (adv_n >= 0.0 and ratio <= 1.0 + cfg.clip_eps) or (adv_n < 0.0 and ratio >= 1.0 - cfg.clip_eps):
                                pw.append(ratio * adv_n * inv_mb)
                            else:
                                pw.append(0.0)
                        if any(w != 0.0 for w in pw) or cfg.entropy_coef > 0.0:
                            bu4_actor_per_pick_backward_add(
                                theta, tr.elig_feats, tr.picks, temp, pw, cfg.entropy_coef * inv_mb, g_a, v_max=E3_7_V_MAX
                            )
                        vr_p = critic16_forward(phi_r, tr.critic_feat)[1]
                        vc_p = critic16_forward(phi_c, tr.critic_feat)[1]
                        critic16_backward_add(phi_r, tr.critic_feat, 2.0 * (vr_p - rr_t) * inv_mb, g_r)
                        critic16_backward_add(phi_c, tr.critic_feat, 2.0 * (vc_p - rc_t) * inv_mb, g_c)

                    approx_kl = abs(kl_sum / float(max(1, kl_cnt)))
                    if approx_kl > cfg.target_kl:
                        kl_stop = True
                        break
                    opt_a.step(theta, g_a, ascent=True, clip_norm=1.2)
                    opt_r.step(phi_r, g_r, ascent=False, clip_norm=2.0)
                    opt_c.step(phi_c, g_c, ascent=False, clip_norm=2.0)

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        err = (mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met)
        pid.update(err)

        if it in val_iters:
            m_met, m_sf, m_asy, m_wue, obj = _eval_train_val_3reg(theta, val_cfg, seed_cfg, cfg.fair_weight, use_vq=use_vq)
            val_eps += len(VAL_PAIRS_12)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(theta)))

    tier, best = _select_lex_val(val_records)
    best_th = best[6]
    meta = {
        "seed": seed,
        "algo": f"cppo_pid_dual_gae_{vq_tag}_{train_eps + val_eps}ep",
        "use_vq": use_vq,
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "selection_tier": tier,
        "selected_iter": best[5],
        "train_val_all_met": round(best[0], 4),
        "train_val_sf": round(best[1], 6),
        "train_val_async": round(best[2], 5),
        "train_val_wue": round(best[3], 5),
        "learned_w_vq": round(_softplus(best_th[224]), 4),
        "final_pid_lam": round(pid.lam, 4),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return best_th, meta


@dataclass(frozen=True)
class OffPolNStepConfig:
    iterations: int = 150          # 150 * 6 = 900 train eps (+ 60 val = 960 eps matched!)
    episodes_per_iter: int = 6
    n_val_evals: int = 5
    train_episode_ms: int = 2_000
    val_episode_ms: int = 4_000
    gamma: float = 0.97
    n_step: int = 4                # 4-step return targets bridge 20ms PLC/TSN delay!
    replay_capacity: int = 40_000
    replay_batch_size: int = 256
    replay_updates_per_iter: int = 6
    tau_target: float = 0.05
    actor_lr: float = 0.006
    critic_lr: float = 0.012
    alpha_init: float = 0.018
    target_entropy: float = 1.0
    temp_init: float = 0.36
    temp_final: float = 0.16
    cost_tol: float = 0.0010
    miss_err_weight: float = 0.030
    lam_init: float = 1.2
    kp: float = 3.0
    ki: float = 1.8
    kd: float = 1.5
    lam_min: float = 0.20
    lam_max: float = 12.0
    rho_min: float = 0.0
    rho_max: float = 1.50
    fair_weight: float = 0.25


def train_offpol_nstep_dual_critic(
    seed: int,
    cfg: OffPolNStepConfig = OffPolNStepConfig(),
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
    use_vq: bool = True,
) -> Tuple[List[float], dict]:
    """Train 1 seed of `OffPol-4Step-DualCritic` (pure decoupled `(r, c)` replay + 4-step returns + Twin 16-dim Critics)."""
    t0 = time.perf_counter()
    dim_a = num_hlg_policy_params()
    dim_c = num_critic16_params()
    ns = f"stdrl_offpol_nstep_s{seed}_{cfg.iterations}_{int(round(cfg.lam_init*100))}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[222] = -0.50
    theta[223] = 0.0
    theta[224] = 1.55
    phi_r1 = [0.05 * keyed_normal(ns, 0, "r1", d) for d in range(dim_c)]
    phi_r2 = [0.05 * keyed_normal(ns, 0, "r2", d) for d in range(dim_c)]
    phi_c1 = [0.05 * keyed_normal(ns, 0, "c1", d) for d in range(dim_c)]
    phi_c2 = [0.05 * keyed_normal(ns, 0, "c2", d) for d in range(dim_c)]
    phi_r1_t, phi_r2_t = list(phi_r1), list(phi_r2)
    phi_c1_t, phi_c2_t = list(phi_c1), list(phi_c2)

    opt_a = _AdamState(dim_a, lr=cfg.actor_lr)
    opt_r1 = _AdamState(dim_c, lr=cfg.critic_lr)
    opt_r2 = _AdamState(dim_c, lr=cfg.critic_lr)
    opt_c1 = _AdamState(dim_c, lr=cfg.critic_lr)
    opt_c2 = _AdamState(dim_c, lr=cfg.critic_lr)
    pid = _PIDLagrangian(
        lam_init=cfg.lam_init,
        kp=cfg.kp,
        ki=cfg.ki,
        kd=cfg.kd,
        lam_min=cfg.lam_min,
        lam_max=cfg.lam_max,
    )
    alpha = cfg.alpha_init

    train_cfg = make_v4_cell_config(episode_duration_ns=cfg.train_episode_ms * MS)
    val_cfg = make_v4_cell_config(episode_duration_ns=cfg.val_episode_ms * MS)
    val_start = max(10, int(0.35 * cfg.iterations))
    if cfg.n_val_evals <= 1:
        val_iters = {cfg.iterations - 1}
    else:
        val_iters = {
            int(round(val_start + i * (cfg.iterations - 1 - val_start) / float(cfg.n_val_evals - 1)))
            for i in range(cfg.n_val_evals)
        }
        val_iters.add(cfg.iterations - 1)
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []

    # (elig_feats, picks, critic_feat, boot_feat, r_nstep, c_nstep, gamma_pow, done_n, temp)
    replay: Deque[Tuple[List[List[float]], List, List[float], Optional[List[float]], float, float, float, bool, float]] = deque(
        maxlen=cfg.replay_capacity
    )
    rng = random.Random(20261127 + seed * 1511)
    train_eps = 0
    val_eps = 0
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")

    for it in range(cfg.iterations):
        frac = it / float(max(1, cfg.iterations - 1))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_final + (cfg.temp_init - cfg.temp_final) * cos_f
        ep_sfs, ep_mets = [], []

        for k in range(cfg.episodes_per_iter):
            ep_id = (seed * 79 + it * cfg.episodes_per_iter + k) % 900
            rg = regimes[k % 3]
            cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if rg == "drift_surge_inf":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)
            coll = TrueCausalCMDPCollector(theta, temp, ns, it * 32 + k + 1, use_vq=use_vq)
            res = run_episode("train", ep_id, train_cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            train_eps += 1
            ep_sfs.append(res.sla_shortfall_sum)
            ep_mets.append(1.0 if res.all_protected_slas_met else 0.0)

            trs = coll.transitions
            if not trs:
                continue
            trs[-1].step_reward += (
                coll._pending_async_reward
                + 6.0 * res.class_timely_rate["async_event"]
                + 6.0 * cfg.fair_weight * res.class_worst_ue_rate["async_event"]
            )
            miss_ind = 0.0 if res.all_protected_slas_met else 1.0
            trs[-1].step_cost += 8.0 * res.sla_shortfall_sum + 0.80 * miss_ind

            T = len(trs)
            n_st = cfg.n_step
            for t in range(T):
                r_acc = 0.0
                c_acc = 0.0
                g_pow = 1.0
                end_t = min(T, t + n_st)
                for j in range(t, end_t):
                    r_acc += g_pow * trs[j].step_reward
                    c_acc += g_pow * trs[j].step_cost
                    g_pow *= cfg.gamma
                done_n = end_t >= T
                boot_f = None if done_n else trs[end_t].critic_feat
                replay.append((trs[t].elig_feats, trs[t].picks, trs[t].critic_feat, boot_f, r_acc, c_acc, g_pow, done_n, temp))

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        pid.update((mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met))

        if len(replay) < cfg.replay_batch_size:
            continue

        n_rep = len(replay)
        inv_b = 1.0 / float(cfg.replay_batch_size)
        lam_now = pid.lam
        inv_denom = 1.0 / (1.0 + lam_now)

        for _ in range(cfg.replay_updates_per_iter):
            batch_items = [replay[rng.randrange(n_rep)] for _ in range(cfg.replay_batch_size)]
            g_r1 = [0.0] * dim_c
            g_r2 = [0.0] * dim_c
            g_c1 = [0.0] * dim_c
            g_c2 = [0.0] * dim_c
            g_a = [0.0] * dim_a
            adv_r_list: List[float] = []
            adv_c_list: List[float] = []

            for _, _, cf, bf, rn, cn, gp, done_n, _ in batch_items:
                vr1 = critic16_forward(phi_r1, cf)[1]
                vr2 = critic16_forward(phi_r2, cf)[1]
                vc1 = critic16_forward(phi_c1, cf)[1]
                vc2 = critic16_forward(phi_c2, cf)[1]
                if done_n or bf is None:
                    vr_nxt = 0.0
                    vc_nxt = 0.0
                else:
                    # Conservative Twin-min for Reward, Twin-max for Cost (pessimistic safety!)
                    vr_nxt = min(critic16_forward(phi_r1_t, bf)[1], critic16_forward(phi_r2_t, bf)[1])
                    vc_nxt = max(critic16_forward(phi_c1_t, bf)[1], critic16_forward(phi_c2_t, bf)[1])
                tgt_r = rn + gp * vr_nxt
                tgt_c = cn + gp * vc_nxt
                critic16_backward_add(phi_r1, cf, 2.0 * (vr1 - tgt_r) * inv_b, g_r1)
                critic16_backward_add(phi_r2, cf, 2.0 * (vr2 - tgt_r) * inv_b, g_r2)
                critic16_backward_add(phi_c1, cf, 2.0 * (vc1 - tgt_c) * inv_b, g_c1)
                critic16_backward_add(phi_c2, cf, 2.0 * (vc2 - tgt_c) * inv_b, g_c2)
                adv_r_list.append(tgt_r - 0.5 * (vr1 + vr2))
                adv_c_list.append(tgt_c - 0.5 * (vc1 + vc2))

            opt_r1.step(phi_r1, g_r1, ascent=False, clip_norm=2.0)
            opt_r2.step(phi_r2, g_r2, ascent=False, clip_norm=2.0)
            opt_c1.step(phi_c1, g_c1, ascent=False, clip_norm=2.0)
            opt_c2.step(phi_c2, g_c2, ascent=False, clip_norm=2.0)

            mr = sum(adv_r_list) * inv_b
            sr = math.sqrt(sum((v - mr) ** 2 for v in adv_r_list) * inv_b + 1e-8)
            mc = sum(adv_c_list) * inv_b
            sc = math.sqrt(sum((v - mc) ** 2 for v in adv_c_list) * inv_b + 1e-8)
            comb = [(((ar - mr) / sr) - lam_now * ((ac - mc) / sc)) * inv_denom for ar, ac in zip(adv_r_list, adv_c_list)]
            mca = sum(comb) * inv_b
            sca = math.sqrt(sum((v - mca) ** 2 for v in comb) * inv_b + 1e-8)
            norm_adv = [(v - mca) / sca for v in comb]

            ent_acc = 0.0
            ent_cnt = 0
            for (ef, pks, _, _, _, _, _, _, t_col), na in zip(batch_items, norm_adv):
                cur_lps, cur_ents = evaluate_bu4_per_pick_logprobs(theta, ef, pks, t_col, v_max=E3_7_V_MAX)
                pw: List[float] = []
                for k_i, pk in enumerate(pks):
                    ent_acc += cur_ents[k_i]
                    ent_cnt += 1
                    rho = max(cfg.rho_min, min(cfg.rho_max, math.exp(max(-6.0, min(6.0, cur_lps[k_i] - pk.old_log_prob)))))
                    pw.append(rho * na * inv_b)
                bu4_actor_per_pick_backward_add(theta, ef, pks, t_col, pw, alpha * inv_b, g_a, v_max=E3_7_V_MAX)
            opt_a.step(theta, g_a, ascent=True, clip_norm=1.2)

            mean_ent = ent_acc / float(max(1, ent_cnt))
            alpha = max(0.002, min(0.05, alpha * math.exp(0.006 * (cfg.target_entropy - mean_ent))))
            for j in range(dim_c):
                phi_r1_t[j] = (1.0 - cfg.tau_target) * phi_r1_t[j] + cfg.tau_target * phi_r1[j]
                phi_r2_t[j] = (1.0 - cfg.tau_target) * phi_r2_t[j] + cfg.tau_target * phi_r2[j]
                phi_c1_t[j] = (1.0 - cfg.tau_target) * phi_c1_t[j] + cfg.tau_target * phi_c1[j]
                phi_c2_t[j] = (1.0 - cfg.tau_target) * phi_c2_t[j] + cfg.tau_target * phi_c2[j]

        if it in val_iters:
            m_met, m_sf, m_asy, m_wue, obj = _eval_train_val_3reg(theta, val_cfg, seed_cfg, cfg.fair_weight)
            val_eps += len(VAL_PAIRS_12)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(theta)))

    tier, best = _select_lex_val(val_records)
    best_th = best[6]
    meta = {
        "seed": seed,
        "algo": f"offpol_4step_dual_critic_{train_eps + val_eps}ep",
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "selection_tier": tier,
        "selected_iter": best[5],
        "train_val_all_met": round(best[0], 4),
        "train_val_sf": round(best[1], 6),
        "train_val_async": round(best[2], 5),
        "train_val_wue": round(best[3], 5),
        "learned_w_vq": round(_softplus(best_th[224]), 4),
        "final_pid_lam": round(pid.lam, 4),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return best_th, meta
