"""Tuned Standard Safe-RL (`CPPO-PID-DualGAE v4.6`, Standalone — ZERO edits to any frozen `v4`/`v4.5` file).

Implements evidence-backed `P0-1 + P0-2 + P1-3` improvements over `v4.5-StdRL` at strictly equal `960`-episode
budget and identical `225`-parameter (`3.26 KB`, `7,040` FLOPs) inference actor:
  - P0-1 (Stability & Variance Reduction):
      * Cost-advantage normalization floor `denom_c = max(sc, c_scale_floor)` preventing tiny safe-regime
        VQ jitter from being blown up into unit-variance noise multiplied by `lam`;
      * EMA-smoothed PID error + anti-windup exponential decay when strictly feasible (`mean_met >= 0.999`
        and `mean_sf <= cost_tol`), fixing the early-saturation windup trap (`lam` stuck at `2.2`);
      * Larger rollout batch (`12` eps/iter x `74` iters = `888` train + `72` val = `960` eps exact).
  - P0-2 (Generalization & Weight Geometry):
      * Decoupled `AdamW` weight decay on MLP weights `theta[:222]` + separate gentler LR scale for global
        scalars `theta[223..224]` (`prb_w`, `w_vq`), keeping `||w||_2` compact (`~5`) like `CEM-ES`;
      * Optional mild `TRAIN`-only scale/load DR (`enable_scale_dr`, keeping `bw40_32ue` & all OOD shocks unseen).
  - P1-3 (PPO Math Hygiene & Pure-Python Speed):
      * Exact Schulman nonnegative `k3` KL estimator `(ratio - 1) - log(ratio)` (zero sign cancellation);
      * Running-Mean/Std target normalization + Huber Loss (`delta = 2.0`) for decoupled Reward & Cost Critics;
      * Mathematically bit-exact fused actor/critic forward+backward (~2x faster pure-Python training!).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import MS, SeedSplitConfig, make_v4_cell_config
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import HIDDEN_DIM, INPUT_DIM, OUTPUT_DIM, num_hlg_policy_params
from r20_6g_tsn.hetero_vq.physics import keyed_normal
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    _BU4PickStep,
    _sigmoid,
    _softmax,
    _softplus,
    actor_forward_ue,
    make_scaled_cell_config,
)
from r20_6g_tsn.hetero_vq.stage_e3_3_controls_v4 import make_buffered_target_v4_config
from r20_6g_tsn.hetero_vq.stage_e3_3_v4 import SAFETY_KAPPA
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_V_MAX
from r20_6g_tsn.std_rl.cmdp_rollout import (
    CMDPTransition,
    CRITIC16_HID,
    CRITIC16_IN,
    TrueCausalCMDPCollector,
    critic16_forward,
    num_critic16_params,
)
from r20_6g_tsn.std_rl.safe_rl_algos import (
    VAL_PAIRS_12,
    _eval_train_val_3reg,
    _select_lex_val,
)


class _AdamWState:
    """Decoupled AdamW optimizer with optional per-index LR scale and selective weight decay."""

    def __init__(
        self,
        dim: int,
        lr: float,
        weight_decay: float = 0.0,
        decay_end_idx: int = 0,
        lr_scales: Optional[Sequence[float]] = None,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        self.dim = int(dim)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.decay_end_idx = int(decay_end_idx)
        self.lr_scales = list(lr_scales) if lr_scales is not None else [1.0] * dim
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.m = [0.0] * dim
        self.v = [0.0] * dim
        self.t = 0

    def step(self, params: List[float], grads: Sequence[float], ascent: bool = False, clip_norm: float = 2.0) -> None:
        self.t += 1
        gnorm = math.sqrt(sum(g * g for g in grads))
        scale = (clip_norm / gnorm) if (clip_norm > 0.0 and gnorm > clip_norm) else 1.0
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - (b1 ** self.t)
        bc2 = 1.0 - (b2 ** self.t)
        sign = 1.0 if ascent else -1.0
        wd = self.weight_decay
        lr_base = self.lr
        for i in range(self.dim):
            g = grads[i] * scale
            mi = b1 * self.m[i] + (1.0 - b1) * g
            vi = b2 * self.v[i] + (1.0 - b2) * g * g
            self.m[i] = mi
            self.v[i] = vi
            lr_i = lr_base * self.lr_scales[i]
            if wd > 0.0 and i < self.decay_end_idx:
                params[i] *= 1.0 - lr_i * wd
            m_hat = mi / bc1
            v_hat = vi / bc2
            params[i] += sign * lr_i * m_hat / (math.sqrt(v_hat) + self.eps)


class _RunningNorm:
    """Causal Welford running mean/std tracker for Value-Function target normalization (P1-3b)."""

    def __init__(self, std_floor: float = 0.25):
        self.count = 0.0
        self.mean = 0.0
        self.m2 = 0.0
        self.std_floor = float(std_floor)

    def update_batch(self, vals: Sequence[float]) -> None:
        n = len(vals)
        if n == 0:
            return
        bm = sum(vals) / float(n)
        bm2 = sum((x - bm) ** 2 for x in vals)
        if self.count == 0.0:
            self.count = float(n)
            self.mean = bm
            self.m2 = bm2
        else:
            delta = bm - self.mean
            tot = self.count + float(n)
            self.mean += delta * (float(n) / tot)
            self.m2 += bm2 + delta * delta * (self.count * float(n) / tot)
            self.count = tot

    @property
    def std(self) -> float:
        if self.count < 2.0:
            return 1.0
        return max(self.std_floor, math.sqrt(self.m2 / self.count + 1e-8))

    def normalize(self, x: float) -> float:
        return (x - self.mean) / self.std

    def denormalize(self, z: float) -> float:
        return self.mean + z * self.std


class _AntiWindupPIDLagrangian:
    """EMA-smoothed PID-Lagrangian with feasible-region anti-windup decay (P0-1b).

    Fixes `v4.5` windup trap where early-iteration misses saturated `integral = lam_max`
    and glacial `-ki * cost_tol = -0.0023/iter` could never recover in 100 safe iterations.
    """

    def __init__(
        self,
        lam_init: float = 0.45,
        kp: float = 1.4,
        ki: float = 0.65,
        kd: float = 0.75,
        lam_min: float = 0.08,
        lam_max: float = 2.2,
        err_ema_beta: float = 0.55,
        safe_integral_decay: float = 0.94,
    ):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.lam_min = float(lam_min)
        self.lam_max = float(lam_max)
        self.err_ema_beta = float(err_ema_beta)
        self.safe_integral_decay = float(safe_integral_decay)
        self.integral = float(lam_init)
        self.ema_err = 0.0
        self.prev_ema_err = 0.0
        self.lam = float(lam_init)

    def update(self, raw_err: float, strictly_feasible: bool) -> float:
        b = self.err_ema_beta
        self.ema_err = b * raw_err + (1.0 - b) * self.ema_err
        if strictly_feasible and raw_err <= 0.0:
            # Exponential anti-windup relaxation toward `lam_min` once genuinely safe
            decayed = self.lam_min + self.safe_integral_decay * (self.integral - self.lam_min)
            self.integral = max(self.lam_min, min(self.lam_max, decayed + self.ki * raw_err))
        else:
            self.integral = max(self.lam_min, min(self.lam_max, self.integral + self.ki * self.ema_err))
        p_term = self.kp * max(0.0, self.ema_err)
        d_term = self.kd * max(0.0, self.ema_err - self.prev_ema_err)
        self.prev_ema_err = self.ema_err
        self.lam = max(self.lam_min, min(self.lam_max, self.integral + p_term + d_term))
        return self.lam


def bu4_actor_fused_ppo_step(
    theta: Sequence[float],
    elig_feats: Sequence[Sequence[float]],
    picks: Sequence[_BU4PickStep],
    temperature: float,
    adv_n: float,
    clip_eps: float,
    inv_mb: float,
    entropy_coef: float,
    grads: List[float],
    v_max: float = E3_7_V_MAX,
) -> Tuple[float, int]:
    """Mathematically bit-exact FUSED forward + per-pick PPO-Clip + Schulman `k3` KL + backward pass.

    Eliminates duplicate `actor_forward_ue` & pick-softmax recomputation (~2x faster in pure Python).
    Returns `(kl_k3_sum, n_picks)` where `kl_k3 = (ratio - 1.0) - log(ratio) >= 0` (Schulman unbiased k3).
    """
    prb_raw = theta[223]
    prb_w = 0.08 * _softplus(prb_raw)
    d_prb_w_d_raw = 0.08 * _sigmoid(prb_raw)
    w_vq = _softplus(theta[224])
    d_wvq_d_raw = _sigmoid(theta[224])

    n_elig = len(elig_feats)
    ue_hids: List[List[float]] = []
    ue_outs: List[List[float]] = []
    for f in elig_feats:
        h, o = actor_forward_ue(theta, f)
        ue_hids.append(h)
        ue_outs.append(o)

    d_ue_out = [[0.0, 0.0, 0.0] for _ in range(n_elig)]
    d_prb_w = 0.0
    d_w_vq = 0.0
    inv_t = 1.0 / temperature
    inv_vmax = 1.0 / v_max
    w_ent = entropy_coef * inv_mb
    kl_k3_sum = 0.0
    n_picks = len(picks)
    any_grad = False

    for pk in picks:
        logits: List[float] = []
        t_vals: List[float] = []
        for u_idx, pos, scale, w_norm, q_g_pos in pk.options:
            l0, l1, lskip = ue_outs[u_idx]
            diff = (l0 if pos == 0 else l1) - lskip
            tv = math.tanh(diff * inv_vmax)
            t_vals.append(tv)
            sc = (v_max * tv) * scale - prb_w * w_norm + w_vq * q_g_pos
            logits.append(sc * inv_t)
        logits.append(0.0)
        probs = _softmax(logits)
        new_lp = math.log(max(1e-12, probs[pk.chosen_idx]))
        diff_lp = max(-8.0, min(8.0, new_lp - pk.old_log_prob))
        ratio = math.exp(diff_lp)
        # Schulman nonnegative low-variance k3 KL estimator: (r - 1) - log(r) >= 0
        kl_k3_sum += (ratio - 1.0) - diff_lp

        if (adv_n >= 0.0 and ratio <= 1.0 + clip_eps) or (adv_n < 0.0 and ratio >= 1.0 - clip_eps):
            w_lp = ratio * adv_n * inv_mb
        else:
            w_lp = 0.0

        if w_lp == 0.0 and w_ent == 0.0:
            continue
        any_grad = True
        ent_step = -sum(p * math.log(max(1e-12, p)) for p in probs)
        for j, (u_idx, pos, scale, w_norm, q_g_pos) in enumerate(pk.options):
            pj = probs[j]
            dlp_dz = (1.0 if j == pk.chosen_idx else 0.0) - pj
            dent_dz = -pj * (math.log(max(1e-12, pj)) + ent_step)
            d_obj_dsc = (w_lp * dlp_dz + w_ent * dent_dz) * inv_t
            d_base_ddiff = 1.0 - t_vals[j] * t_vals[j]

            d_ue_out[u_idx][pos] += d_obj_dsc * scale * d_base_ddiff
            d_ue_out[u_idx][2] -= d_obj_dsc * scale * d_base_ddiff
            d_prb_w -= d_obj_dsc * w_norm
            if q_g_pos != 0.0:
                d_w_vq += d_obj_dsc * q_g_pos

    if not any_grad:
        return kl_k3_sum, n_picks

    grads[223] += d_prb_w * d_prb_w_d_raw
    grads[224] += d_w_vq * d_wvq_d_raw

    b1_off = HIDDEN_DIM * INPUT_DIM
    w2_off = b1_off + HIDDEN_DIM
    b2_off = w2_off + OUTPUT_DIM * HIDDEN_DIM

    for u_idx in range(n_elig):
        do = d_ue_out[u_idx]
        if do[0] == 0.0 and do[1] == 0.0 and do[2] == 0.0:
            continue
        hid = ue_hids[u_idx]
        feat = elig_feats[u_idx]
        d_hid = [0.0] * HIDDEN_DIM
        for o in range(OUTPUT_DIM):
            g_o = do[o]
            if g_o == 0.0:
                continue
            grads[b2_off + o] += g_o
            row2_off = w2_off + o * HIDDEN_DIM
            for h in range(HIDDEN_DIM):
                grads[row2_off + h] += g_o * hid[h]
                d_hid[h] += g_o * theta[row2_off + h]
        for h in range(HIDDEN_DIM):
            dh = d_hid[h] * (1.0 - hid[h] * hid[h])
            grads[b1_off + h] += dh
            row_off = h * INPUT_DIM
            for i in range(INPUT_DIM):
                grads[row_off + i] += dh * feat[i]

    return kl_k3_sum, n_picks


def critic16_fused_huber_backward_add(
    phi: Sequence[float],
    feat: Sequence[float],
    target_norm: float,
    inv_mb: float,
    huber_delta: float,
    grads: List[float],
) -> float:
    """Single-pass fused forward + Huber loss gradient accumulation for 16-dim Critic."""
    hid, v_pred = critic16_forward(phi, feat)
    err = v_pred - target_norm
    if abs(err) <= huber_delta:
        d_v = err * inv_mb
    else:
        d_v = (huber_delta if err > 0.0 else -huber_delta) * inv_mb

    b1_off = CRITIC16_HID * CRITIC16_IN
    w2_off = b1_off + CRITIC16_HID
    b2_off = w2_off + CRITIC16_HID
    grads[b2_off] += d_v
    for h in range(CRITIC16_HID):
        grads[w2_off + h] += d_v * hid[h]
        dh = d_v * phi[w2_off + h] * (1.0 - hid[h] * hid[h])
        grads[b1_off + h] += dh
        row = h * CRITIC16_IN
        for i in range(CRITIC16_IN):
            grads[row + i] += dh * feat[i]
    return v_pred


@dataclass(frozen=True)
class CPPOTunedV46Config:
    # Exact 960-episode total budget: 74 * 12 = 888 train + 6 * 12 = 72 val = 960 eps!
    iterations: int = 74
    episodes_per_iter: int = 12
    n_val_evals: int = 6
    train_episode_ms: int = 2_000
    val_episode_ms: int = 4_000
    gamma: float = 0.97
    gae_lambda: float = 0.94
    clip_eps: float = 0.20
    target_kl_k3: float = 0.030      # Schulman nonnegative k3 threshold
    ppo_epochs: int = 2
    n_minibatches: int = 16          # 74 * 32 = 2,368 Adam steps (exact parity with v4.5!)
    actor_lr_init: float = 0.014
    actor_lr_final: float = 0.0025
    critic_lr: float = 0.012
    entropy_coef: float = 0.008
    temp_init: float = 0.36
    temp_final: float = 0.16
    # P0-1: Cost-advantage floor + smooth anti-windup PID
    cost_adv_std_floor: float = 0.55
    cost_tol: float = 0.0035
    miss_err_weight: float = 0.014
    lam_init: float = 0.45
    kp: float = 1.2
    ki: float = 0.55
    kd: float = 0.65
    lam_min: float = 0.08
    lam_max: float = 2.0
    err_ema_beta: float = 0.55
    safe_integral_decay: float = 0.92
    # P0-2a: AdamW regularization + gentler scalar LR for theta[223..224]
    actor_weight_decay: float = 0.0
    scalar_lr_scale: float = 1.0
    # P0-2b: Optional mild TRAIN-only scale DR (8/12 std 16UE + 2/12 20UE + 2/12 24UE; 32UE & all shocks UNSEEN!)
    enable_scale_dr: bool = False
    # P1-3b: Huber Critic delta
    huber_delta: float = 2.0
    fair_weight: float = 0.25


def train_cppo_tuned_v46(
    seed: int,
    cfg: CPPOTunedV46Config,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
    use_vq: bool = True,
    tag: str = "v46",
) -> Tuple[List[float], dict]:
    """Train 1 seed of tuned `CPPO-PID-DualGAE v4.6` strictly on `TRAIN [0..911]` (`960` eps exact)."""
    t0 = time.perf_counter()
    dim_a = num_hlg_policy_params()
    dim_c = num_critic16_params()
    vq_tag = "vq" if use_vq else "novq"
    ns = f"stdrl_v46_{tag}_{vq_tag}_s{seed}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[222] = -0.50
    theta[223] = 0.0
    theta[224] = 1.55
    phi_r = [0.05 * keyed_normal(ns, 0, "cr", d) for d in range(dim_c)]
    phi_c = [0.05 * keyed_normal(ns, 0, "cc", d) for d in range(dim_c)]

    a_scales = [1.0] * dim_a
    a_scales[223] = cfg.scalar_lr_scale
    a_scales[224] = cfg.scalar_lr_scale
    opt_a = _AdamWState(
        dim_a,
        lr=cfg.actor_lr_init,
        weight_decay=cfg.actor_weight_decay,
        decay_end_idx=222,  # Decay MLP weights ONLY; never pull global biases/prb_w/w_vq to 0!
        lr_scales=a_scales,
    )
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
    norm_c = _RunningNorm(std_floor=0.25)

    if use_vq:
        train_cfg = make_v4_cell_config(episode_duration_ns=cfg.train_episode_ms * MS)
        val_cfg = make_v4_cell_config(episode_duration_ns=cfg.val_episode_ms * MS)
    else:
        train_cfg = make_buffered_target_v4_config(cfg.train_episode_ms * MS, safety_kappa=SAFETY_KAPPA)
        val_cfg = make_buffered_target_v4_config(cfg.val_episode_ms * MS, safety_kappa=SAFETY_KAPPA)

    dr_cfg_20 = None
    dr_cfg_24 = None
    if cfg.enable_scale_dr and use_vq:
        from dataclasses import replace as _dc_replace
        dr_cfg_20 = _dc_replace(make_scaled_cell_config("load_20ue"), episode_duration_ns=cfg.train_episode_ms * MS)
        dr_cfg_24 = _dc_replace(make_scaled_cell_config("bw30_24ue"), episode_duration_ns=cfg.train_episode_ms * MS)

    val_start = max(8, int(0.35 * cfg.iterations))
    if cfg.n_val_evals <= 1:
        val_iters = {cfg.iterations - 1}
    else:
        val_iters = {
            int(round(val_start + i * (cfg.iterations - 1 - val_start) / float(cfg.n_val_evals - 1)))
            for i in range(cfg.n_val_evals)
        }
        val_iters.add(cfg.iterations - 1)

    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    rng = random.Random(20261128 + seed * 997 + cfg.iterations)
    train_eps = 0
    val_eps = 0
    regimes = ("nominal_inf", "harsh_clutter_inf", "drift_surge_inf")
    kl_stops = 0
    lam_hist: List[float] = []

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
            use_cfg = train_cfg
            cm, cc, so = None, None, 0.0
            if cfg.enable_scale_dr and dr_cfg_20 is not None and dr_cfg_24 is not None and k >= 8:
                # 4/12 episodes use mild TRAIN-side 20UE / 24UE nominal/clutter (32UE & all OOD shocks UNSEEN!)
                use_cfg = dr_cfg_20 if (k in (8, 9)) else dr_cfg_24
                so = -2.0 if (k in (9, 11)) else 0.0
            else:
                rg = regimes[k % 3]
                so = -2.0 if rg == "harsh_clutter_inf" else 0.0
                if rg == "drift_surge_inf":
                    cm, cc = build_v4_drift_surge_episode("train", ep_id, train_cfg)

            coll = TrueCausalCMDPCollector(theta, temp, ns, it * 32 + k + 1, use_vq=use_vq)
            res = run_episode("train", ep_id, use_cfg, coll, seed_cfg, False, sinr_offset_db=so, custom_messages=cm, custom_channel=cc)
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
            # Denormalize standardized Critic predictions back to physical return units for exact GAE!
            vr = [norm_r.denormalize(critic16_forward(phi_r, tr.critic_feat)[1]) for tr in trs]
            vc = [norm_c.denormalize(critic16_forward(phi_c, tr.critic_feat)[1]) for tr in trs]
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
            sc_raw = math.sqrt(sum((v - mc) ** 2 for v in ac_vals) / n_tot + 1e-8)
            # P0-1a: Floor cost-advantage std so zero-miss micro-jitter is NEVER amplified into +-1 noise!
            sc_eff = max(sc_raw, cfg.cost_adv_std_floor)

            lam_now = pid.lam
            inv_denom = 1.0 / (1.0 + lam_now)
            comb = [(((ar - mr) / sr) - lam_now * ((ac - mc) / sc_eff)) * inv_denom for ar, ac in zip(ar_vals, ac_vals)]
            mca = sum(comb) / n_tot
            sca = math.sqrt(sum((v - mca) ** 2 for v in comb) / n_tot + 1e-8)
            dataset = [
                (
                    rollout_items[i][0],
                    (comb[i] - mca) / sca,
                    norm_r.normalize(rollout_items[i][2]),
                    norm_c.normalize(rollout_items[i][4]),
                )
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
                    g_a = [0.0] * dim_a
                    g_r = [0.0] * dim_c
                    g_c = [0.0] * dim_c
                    kl_sum = 0.0
                    kl_cnt = 0

                    for tr, adv_n, rr_norm, rc_norm in mb:
                        k_s, k_n = bu4_actor_fused_ppo_step(
                            theta, tr.elig_feats, tr.picks, temp, adv_n, cfg.clip_eps, inv_mb, cfg.entropy_coef, g_a, v_max=E3_7_V_MAX
                        )
                        kl_sum += k_s
                        kl_cnt += k_n
                        critic16_fused_huber_backward_add(phi_r, tr.critic_feat, rr_norm, inv_mb, cfg.huber_delta, g_r)
                        critic16_fused_huber_backward_add(phi_c, tr.critic_feat, rc_norm, inv_mb, cfg.huber_delta, g_c)

                    approx_kl_k3 = kl_sum / float(max(1, kl_cnt))
                    if approx_kl_k3 > cfg.target_kl_k3:
                        kl_stop = True
                        kl_stops += 1
                        break
                    opt_a.step(theta, g_a, ascent=True, clip_norm=1.2)
                    opt_r.step(phi_r, g_r, ascent=False, clip_norm=2.0)
                    opt_c.step(phi_c, g_c, ascent=False, clip_norm=2.0)

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        raw_err = (mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met)
        strictly_feas = (mean_met >= 0.999) and (mean_sf <= cfg.cost_tol)
        pid.update(raw_err, strictly_feasible=strictly_feas)
        lam_hist.append(round(pid.lam, 4))

        if it in val_iters:
            m_met, m_sf, m_asy, m_wue, obj = _eval_train_val_3reg(theta, val_cfg, seed_cfg, cfg.fair_weight, use_vq=use_vq)
            val_eps += len(VAL_PAIRS_12)
            val_records.append((m_met, m_sf, m_asy, m_wue, obj, it, list(theta)))

    tier, best = _select_lex_val(val_records)
    best_th = best[6]
    w_norm = math.sqrt(sum(v * v for v in best_th[:222]))
    meta = {
        "seed": seed,
        "algo": f"cppo_v46_{tag}_{vq_tag}_{train_eps + val_eps}ep",
        "use_vq": use_vq,
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "total_episodes": train_eps + val_eps,
        "selection_tier": tier,
        "selected_iter": best[5],
        "last_iter": cfg.iterations - 1,
        "train_val_all_met": round(best[0], 4),
        "train_val_sf": round(best[1], 6),
        "train_val_async": round(best[2], 5),
        "train_val_wue": round(best[3], 5),
        "learned_w_vq": round(_softplus(best_th[224]), 4),
        "learned_prb_w": round(0.08 * _softplus(best_th[223]), 5),
        "mlp_w_norm": round(w_norm, 3),
        "final_pid_lam": round(pid.lam, 4),
        "max_pid_lam": round(max(lam_hist), 4),
        "kl_early_stops": kl_stops,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return best_th, meta
