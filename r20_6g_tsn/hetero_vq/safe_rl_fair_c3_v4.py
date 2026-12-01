"""Stage C3 Fairly Validation-Aligned Safe-RL Trainers (`Wide-PPO H=24` & `RCPO`).

Fixes Red-Team D1 & D2 completely without touching any frozen E4/E4.1/E5/C1/C2 files:
- Both `Wide-PPO (H=24, 533 params)` and `RCPO (225 params)` now run with:
  1. Matched episode budget (`150` iters x `6` eps = `900` train eps + `60` val eps = `960` total eps,
     matching `PPO-BU4 3x = 960 eps` and `CEM-BU4 = 896 + 72 = 968 eps`), AND
  2. **100% IDENTICAL `TRAIN [900..911]` 3-regime validation set** (`4 nominal + 4 harsh_clutter + 4 drift_surge`)
     and **100% IDENTICAL lexicographic selection criterion** (`Strict_100pct_train_val` -> `Strict_92pct_train_val`
     -> `S0_sf_fallback`) as `CEM-BU4` and `PPO-BU4 (3x)`!
- Records exact per-seed wall-clock training seconds and exact train/val episode counts.
"""
from __future__ import annotations

from dataclasses import replace
import math
import time
from typing import List, Tuple

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.hetero_vq.ppo_lagrangian import (
    _AdamState,
    critic_backward_add,
    critic_forward,
    num_critic_params,
)
from r20_6g_tsn.hetero_vq.safe_rl_capacity_c2_v4 import (
    WIDE_HIDDEN_DIM,
    WideBU4HLGPolicy,
    _WidePPORolloutCollector,
    evaluate_wide_bu4_batch_logprob,
    num_wide_bu4_params,
    wide_bu4_actor_batch_backward_add,
)
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    SCIPPOConfig,
    _BU4Transition,
    _SCI_PPORolloutCollector,
    bu4_actor_batch_backward_add,
)
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import make_e3_7_policy
from r20_6g_tsn.hetero_vq.vq_rl import INPUT_DIM


VAL_PAIRS_3REG = (
    (900, "nominal_inf"), (901, "nominal_inf"), (902, "nominal_inf"), (903, "nominal_inf"),
    (904, "harsh_clutter_inf"), (905, "harsh_clutter_inf"), (906, "harsh_clutter_inf"), (907, "harsh_clutter_inf"),
    (908, "drift_surge_inf"), (909, "drift_surge_inf"), (910, "drift_surge_inf"), (911, "drift_surge_inf"),
)


def _eval_val_3reg_aligned(
    pol: object,
    val_cfg,
    seed_cfg: SeedSplitConfig,
    fair_weight: float,
) -> Tuple[float, float, float, float, float]:
    """Evaluate policy on exact 12-ep `TRAIN [900..911]` 3-regime grid (identical to E3.7 & E5-1)."""
    mets, sfs, asys, wues = [], [], [], []
    for ep_id, rg in VAL_PAIRS_3REG:
        cm, cc, so = None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
        if rg == "drift_surge_inf":
            cm, cc = build_v4_drift_surge_episode("train", ep_id, val_cfg)
        r = run_episode("train", ep_id, val_cfg, pol, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)  # type: ignore[arg-type]
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        sfs.append(r.sla_shortfall_sum)
        asys.append(r.class_timely_rate["async_event"])
        wues.append(r.class_worst_ue_rate["async_event"])
    m_met = sum(mets) / len(mets)
    m_sf = sum(sfs) / len(sfs)
    m_asy = sum(asys) / len(asys)
    m_wue = sum(wues) / len(wues)
    obj = m_asy + fair_weight * m_wue
    return m_met, m_sf, m_asy, m_wue, obj


def _select_lexicographic(records: List[Tuple[float, float, float, float, float, int, List[float]]]) -> Tuple[str, Tuple[float, float, float, float, float, int, List[float]]]:
    """Exact lexicographic selection identical to `train_sci_ppo_seed` & `E3.7 CEM`."""
    tier_100 = [r for r in records if r[0] >= 1.0 - 1e-9 and r[1] <= 1e-9]
    if tier_100:
        return "Strict_100pct_train_val", max(tier_100, key=lambda r: (r[4], r[2], r[3]))
    tier_92 = [r for r in records if r[0] >= (11.0 / 12.0) - 1e-9]
    if tier_92:
        return "Strict_92pct_train_val", max(tier_92, key=lambda r: (-r[1], r[4]))
    return "S0_sf_fallback", min(records, key=lambda r: (r[1], -r[0], -r[4]))


def train_wide_ppo_aligned_seed(
    seed: int,
    iterations: int = 150,
    h_dim: int = WIDE_HIDDEN_DIM,
    actor_lr: float = 0.008,
) -> Tuple[List[float], dict]:
    """Train Wide-MLP (`H=24`, 533 params) PPO-Lagrangian with matched 960-ep budget and exact
    `TRAIN [900..911]` 3-regime lexicographic validation (identical to CEM-BU4 & PPO-BU4 3x)."""
    t0 = time.perf_counter()
    pcfg = replace(SCIPPOConfig(), iterations=iterations, actor_lr=actor_lr)
    seed_cfg = SeedSplitConfig()
    n_p = num_wide_bu4_params(h_dim)
    scale = math.sqrt(2.0 / float(INPUT_DIM + h_dim))
    theta = [scale * keyed_normal("c3_wide_aligned_init", seed, "a", i) for i in range(n_p)]
    theta[n_p - 2] = 0.0
    theta[n_p - 1] = 1.6
    phi = [0.05 * keyed_normal("c3_wide_aligned_init", seed, "c", i) for i in range(num_critic_params())]
    opt_a = _AdamState(n_p, pcfg.actor_lr)
    opt_c = _AdamState(num_critic_params(), pcfg.critic_lr)
    lam = pcfg.lambda_init
    cfg_tr = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    cfg_val = make_v4_cell_config(episode_duration_ns=pcfg.val_episode_ms * MS)
    val_iters = {29, 59, 89, 119, iterations - 1}
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    train_eps = 0
    val_eps = 0

    for it in range(pcfg.iterations):
        frac = it / float(max(1, pcfg.iterations - 1))
        temp = pcfg.temperature_init * (1.0 - frac) + pcfg.temperature_final * frac
        batch_trans: List[_BU4Transition] = []
        batch_advs: List[float] = []
        batch_rets: List[float] = []
        sfs: List[float] = []
        for k in range(pcfg.episodes_per_iter):
            ep_id = (it * pcfg.episodes_per_iter + k) % 900
            rg_idx = k % 3
            col = _WidePPORolloutCollector(theta, h_dim, temp, f"c3w_{seed}_{it}", ep_id * 10 + rg_idx, lam)
            cm, cc, so = None, None, (-2.0 if rg_idx == 1 else 0.0)
            if rg_idx == 2:
                cm, cc = build_v4_drift_surge_episode("train", ep_id, cfg_tr)
            res = run_episode("train", ep_id, cfg_tr, col, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            train_eps += 1
            sfs.append(res.sla_shortfall_sum)
            tr = col.transitions
            if not tr:
                continue
            miss_pen = 0.0 if res.all_protected_slas_met else 1.0
            tr[-1].step_reward += (
                4.0 * res.class_timely_rate["async_event"]
                + 4.0 * pcfg.fair_weight * res.class_worst_ue_rate["async_event"]
                - 3.5 * lam * res.sla_shortfall_sum
                - 0.35 * lam * miss_pen
            )
            vals = [critic_forward(phi, t.global_feat)[1] for t in tr]
            advs = [0.0] * len(tr)
            gae = 0.0
            for idx in range(len(tr) - 1, -1, -1):
                r_t = tr[idx].step_reward - 0.60 * lam * tr[idx].step_sla_cost
                v_next = vals[idx + 1] if idx + 1 < len(tr) else 0.0
                delta = r_t + pcfg.gamma * v_next - vals[idx]
                gae = delta + pcfg.gamma * pcfg.gae_lambda * gae
                advs[idx] = gae
            rets = [advs[idx] + vals[idx] for idx in range(len(tr))]
            batch_trans.extend(tr)
            batch_advs.extend(advs)
            batch_rets.extend(rets)

        if batch_trans:
            m_a = sum(batch_advs) / len(batch_advs)
            s_a = math.sqrt(sum((a - m_a) ** 2 for a in batch_advs) / len(batch_advs) + 1e-8)
            norm_advs = [(a - m_a) / s_a for a in batch_advs]
            inv_n = 1.0 / len(batch_trans)
            for _ in range(pcfg.ppo_epochs):
                ga = [0.0] * n_p
                gc = [0.0] * num_critic_params()
                for tr, adv, ret in zip(batch_trans, norm_advs, batch_rets):
                    old_lp = sum(pk.old_log_prob for pk in tr.picks)
                    new_lp, _ = evaluate_wide_bu4_batch_logprob(theta, tr.elig_feats, tr.picks, temp, h_dim)
                    ratio = math.exp(max(-8.0, min(8.0, new_lp - old_lp)))
                    clipped = (adv > 0.0 and ratio > 1.0 + pcfg.clip_eps) or (adv < 0.0 and ratio < 1.0 - pcfg.clip_eps)
                    w_lp = 0.0 if clipped else (ratio * adv * inv_n)
                    wide_bu4_actor_batch_backward_add(theta, tr.elig_feats, tr.picks, temp, w_lp, pcfg.entropy_coef * inv_n, ga, h_dim)
                    _, v_pred = critic_forward(phi, tr.global_feat)
                    critic_backward_add(phi, tr.global_feat, 2.0 * (v_pred - ret) * inv_n, gc)
                opt_a.step(theta, ga, ascent=True, clip_norm=1.5)
                opt_c.step(phi, gc, ascent=False, clip_norm=2.0)

        lam = max(pcfg.lambda_min, min(pcfg.lambda_max, lam + pcfg.lambda_lr * (sum(sfs) / len(sfs) - pcfg.sla_tol)))
        if it in val_iters:
            pol_v = WideBU4HLGPolicy(theta, "val", h_dim, lex_r_hard=-1)
            m_met, m_sf, m_asy, m_wue, obj = _eval_val_3reg_aligned(pol_v, cfg_val, seed_cfg, pcfg.fair_weight)
            val_eps += len(VAL_PAIRS_3REG)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(theta)))

    tier, best = _select_lexicographic(val_records)
    return best[6], {
        "seed": seed,
        "algo": "ppo_bu4_wide_h24_aligned",
        "params": n_p,
        "iterations": pcfg.iterations,
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "val_split": "TRAIN[900..911]_3reg_lexicographic",
        "selection_tier": tier,
        "selected_iter": best[5],
        "train_val_all_met_3reg": round(best[0], 4),
        "train_val_sf_3reg": round(best[1], 5),
        "train_val_async_3reg": round(best[2], 5),
        "train_val_wue_3reg": round(best[3], 5),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }


def train_rcpo_aligned_seed(
    seed: int,
    iterations: int = 150,
    actor_lr: float = 0.010,
) -> Tuple[List[float], dict]:
    """Train distinct RCPO (unclipped single-epoch PG + slower two-timescale dual) with matched 960-ep
    budget and exact `TRAIN [900..911]` 3-regime lexicographic validation."""
    t0 = time.perf_counter()
    pcfg = replace(SCIPPOConfig(), iterations=iterations, actor_lr=actor_lr, lambda_lr=1.5)
    seed_cfg = SeedSplitConfig()
    n_p = 225
    theta = [0.10 * keyed_normal("c3_rcpo_aligned_init", seed, "a", i) for i in range(n_p)]
    theta[222] = -0.45
    theta[224] = 1.6
    phi = [0.05 * keyed_normal("c3_rcpo_aligned_init", seed, "c", i) for i in range(num_critic_params())]
    opt_a = _AdamState(n_p, pcfg.actor_lr)
    opt_c = _AdamState(num_critic_params(), pcfg.critic_lr)
    lam = 2.0
    cfg_tr = make_v4_cell_config(episode_duration_ns=pcfg.train_episode_ms * MS)
    cfg_val = make_v4_cell_config(episode_duration_ns=pcfg.val_episode_ms * MS)
    val_iters = {29, 59, 89, 119, iterations - 1}
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    train_eps = 0
    val_eps = 0

    for it in range(pcfg.iterations):
        frac = it / float(max(1, pcfg.iterations - 1))
        temp = pcfg.temperature_init * (1.0 - frac) + pcfg.temperature_final * frac
        batch_trans: List[_BU4Transition] = []
        batch_advs: List[float] = []
        batch_rets: List[float] = []
        sfs: List[float] = []
        for k in range(pcfg.episodes_per_iter):
            ep_id = (it * pcfg.episodes_per_iter + k) % 900
            rg_idx = k % 3
            col = _SCI_PPORolloutCollector(theta, True, temp, f"c3r_{seed}_{it}", ep_id * 10 + rg_idx, lam)
            cm, cc, so = None, None, (-2.0 if rg_idx == 1 else 0.0)
            if rg_idx == 2:
                cm, cc = build_v4_drift_surge_episode("train", ep_id, cfg_tr)
            res = run_episode("train", ep_id, cfg_tr, col, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
            train_eps += 1
            sfs.append(res.sla_shortfall_sum)
            tr = col.transitions
            if not tr:
                continue
            miss_pen = 0.0 if res.all_protected_slas_met else 1.0
            tr[-1].step_reward += (
                4.0 * res.class_timely_rate["async_event"]
                + 4.0 * pcfg.fair_weight * res.class_worst_ue_rate["async_event"]
                - 3.5 * lam * res.sla_shortfall_sum
                - 0.35 * lam * miss_pen
            )
            vals = [critic_forward(phi, t.global_feat)[1] for t in tr]
            advs = [0.0] * len(tr)
            gae = 0.0
            for idx in range(len(tr) - 1, -1, -1):
                r_t = tr[idx].step_reward - 0.60 * lam * tr[idx].step_sla_cost
                v_next = vals[idx + 1] if idx + 1 < len(tr) else 0.0
                delta = r_t + pcfg.gamma * v_next - vals[idx]
                gae = delta + pcfg.gamma * pcfg.gae_lambda * gae
                advs[idx] = gae
            rets = [advs[idx] + vals[idx] for idx in range(len(tr))]
            batch_trans.extend(tr)
            batch_advs.extend(advs)
            batch_rets.extend(rets)

        if batch_trans:
            m_a = sum(batch_advs) / len(batch_advs)
            s_a = math.sqrt(sum((a - m_a) ** 2 for a in batch_advs) / len(batch_advs) + 1e-8)
            norm_advs = [(a - m_a) / s_a for a in batch_advs]
            inv_n = 1.0 / len(batch_trans)
            ga = [0.0] * n_p
            for tr, adv in zip(batch_trans, norm_advs):
                bu4_actor_batch_backward_add(theta, tr.elig_feats, tr.picks, temp, adv * inv_n, pcfg.entropy_coef * inv_n, ga, use_lyap_drift=True)
            opt_a.step(theta, ga, ascent=True, clip_norm=1.5)
            for _ in range(3):
                gc = [0.0] * num_critic_params()
                for tr, ret in zip(batch_trans, batch_rets):
                    _, v_pred = critic_forward(phi, tr.global_feat)
                    critic_backward_add(phi, tr.global_feat, 2.0 * (v_pred - ret) * inv_n, gc)
                opt_c.step(phi, gc, ascent=False, clip_norm=2.0)

        lam = max(0.2, min(20.0, lam + pcfg.lambda_lr * (sum(sfs) / len(sfs) - pcfg.sla_tol)))
        if it in val_iters:
            pol_v = make_e3_7_policy(theta, True, "val", "full", lex_r_hard=-1)
            m_met, m_sf, m_asy, m_wue, obj = _eval_val_3reg_aligned(pol_v, cfg_val, seed_cfg, pcfg.fair_weight)
            val_eps += len(VAL_PAIRS_3REG)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(theta)))

    tier, best = _select_lexicographic(val_records)
    return best[6], {
        "seed": seed,
        "algo": "rcpo_bu4_dual_aligned",
        "params": n_p,
        "iterations": pcfg.iterations,
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "val_split": "TRAIN[900..911]_3reg_lexicographic",
        "selection_tier": tier,
        "selected_iter": best[5],
        "train_val_all_met_3reg": round(best[0], 4),
        "train_val_sf_3reg": round(best[1], 5),
        "train_val_async_3reg": round(best[2], 5),
        "train_val_wue_3reg": round(best[3], 5),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
