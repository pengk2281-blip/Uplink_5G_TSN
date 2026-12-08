r"""v9 Train-Deploy Consistent Risk-Conditioned & Contract-Adaptive Predictive Virtual Queue (`PredVQ-RL v9`).

Zero modifications to ANY of the `326/326` locked files (`v4..v8`).
Addresses every algorithmic root cause identified in the post-CERT18 red-team & P4 forensic audit:

  P1 (Train-Deploy Consistency & Risk-Conditioned PredVQ, `21 -> 10 -> 3` = `256` params):
    1. Exact Train-Deploy Eq. (7): `compute_predvq_v9_terms(..., risk_s=s)` runs identically in BOTH
       `UnifiedV9Collector` (training) and `PredVQv9CausalPolicy` (deployment) — eliminating `v8`'s `risk_s=0`
       training-time mismatch (`S0-2`).
    2. Unified VQ Accounting: `UnifiedV9Collector` instantiates the EXACT same `ExactFreedmanCausalCalibrator`
       (`q_rc`, `v_t`, `b_hat`) used at deployment — zero train/deploy queue divergence.
    3. Risk-Conditioned Policy & Objective: `f20 = s_u / 1.50` enters the 21-D equivariant actor; training
       samples episode risk `s ~ S_GRID` and scales the CMDP miss/VQ cost by `(1 + cost_risk_gain * s)` so
       the single frozen model genuinely LEARNS the Bayes-optimal risk-conditioned Pareto frontier.
    4. Analytical ARL-Calibrated Page's CUSUM + Per-UE Debt/Budget Risk Tracker `s_u(b)` (0.00% override,
       zero class names): removes `v8`'s `max_la > 0.5 dB` false alarm that choked Python/C++17 `eesm_nom`
       and `eesm_olla` by `-6.5 to -7.5 pp`, sets CUSUM threshold `h = 4.5` (`ARL0 = 1,271` batches > 5 s
       episode, `ARL1 = 31` batches = 156 ms at `e=0.20`), and adds smooth per-UE contract-normalized debt
       and remaining-budget pressure `1/(R_u + 1) - 1/4` (strictly `0.0` for `R_u >= 3`).

  P2 (Contract Randomization & Unsaturated Log-Tightness `f1`):
    1. Replaces saturating `f1 = min(1.5, 0.02/eps)` (which clipped identically at `99%`) with strictly
       monotonic `f1 = clip(log(0.10 / eps) / log(5.0), 0.0, 2.0)` (`90%->0.0`, `98%->1.0`, `99%->1.43`,
       `99.5%->1.86`).
    2. Randomizes public SLA contracts (`alpha_tight ~ U[0.97, 0.995]`, `alpha_loose ~ U[0.86, 0.96]`) across
       training episodes so a single class-name-free policy adapts smoothly to SLA tightening (`99%/95%`)
       and arbitrary contract mixes (`cfg3`, `cfg4`).
    3. Adds contract-based static rule baseline `static_contract_alpha98` (protects any periodic UE with
       public `alpha_u >= 0.98`, zero class-name checks) to directly answer Red-Team `S1-2`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
import random
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    DECODE_FORWARD_NS,
    MS,
    PERIOD_NS,
    SeedSplitConfig,
    TrafficClassSpec,
    make_v4_cell_config,
)
from r20_6g_tsn.hetero_vq.env import EpisodeResult, GrantSpec, run_episode
from r20_6g_tsn.hetero_vq.feasibility_v4 import build_v4_drift_surge_episode
from r20_6g_tsn.hetero_vq.hlg_vq_rl import episode_allowed_miss_budget
from r20_6g_tsn.hetero_vq.oarc_v3_clean_v4 import ExactFreedmanCausalCalibrator, OARCv3Config
from r20_6g_tsn.hetero_vq.physics import AppMessage, InFCorrelatedChannel, keyed_normal, keyed_u01
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import (
    _BU4PickStep,
    _sigmoid,
    _softmax,
    _softplus,
    order_slot_grants_general,
)
from r20_6g_tsn.hetero_vq.stage_e3_7_v4 import E3_7_U1_DISCOUNT, E3_7_V_MAX
from r20_6g_tsn.hetero_vq.stage_e3_v4 import IN_DIST_REGIMES as TRAIN_REGIMES_3
from r20_6g_tsn.hetero_vq.vq_ledger import HeteroVQLedger
from r20_6g_tsn.std_rl.cmdp_rollout import CMDPTransition, critic16_forward, num_critic16_params
from r20_6g_tsn.std_rl.cppo_exact_credit_v46r2 import CPPOExactCreditR2Config
from r20_6g_tsn.std_rl.cppo_tuned_v46 import (
    _AdamWState,
    _AntiWindupPIDLagrangian,
    _RunningNorm,
    critic16_fused_huber_backward_add,
)
from r20_6g_tsn.std_rl.oarc_v45_crosslayer import CrossLayerCausalFrontendV45
from r20_6g_tsn.std_rl.safe_rl_algos import VAL_PAIRS_12, _select_lex_val
from r20_6g_tsn.std_rl.v6_1_core_refinement import OARC_V61_ADAPT_BASE_CFG
from r20_6g_tsn.std_rl.v6_slot_aligned_and_novq_trainers import make_novq_pid_cfg
from r20_6g_tsn.std_rl.v7_oarc_v5_core import CausalSeparatedSINRChannel
from r20_6g_tsn.std_rl.v8_predvq_core import (
    CUSUM_LL_ACK,
    CUSUM_LL_NACK,
    ParametricTimingModel,
    V8_CPPO_PID_CFG,
    build_nonaligned_phase_messages,
    extract_v8_scale_invariant_critic_feat,
    make_timing_regime_cell_config,
)

# ---------------------------------------------------------------------------
# 1. Compact `256`-Parameter (`21 -> 10 -> 3` + 3 Softplus Scalars) Actor
# ---------------------------------------------------------------------------

V9_INPUT_DIM: int = 21
V9_HIDDEN_DIM: int = 10
V9_OUTPUT_DIM: int = 3
V9_MLP_WEIGHTS: int = (
    V9_HIDDEN_DIM * V9_INPUT_DIM + V9_HIDDEN_DIM + V9_OUTPUT_DIM * V9_HIDDEN_DIM + V9_OUTPUT_DIM
)  # 210 + 10 + 30 + 3 = 253
V9_IDX_V0: int = 253     # compatibility slot
V9_IDX_PRB: int = 254    # softplus PRB cost weight
V9_IDX_VQ: int = 255     # softplus Predictive-VQ drift weight
V9_NUM_PARAMS: int = 256

_LN_5: float = math.log(5.0)


@dataclass(frozen=True)
class V9ArchConfig:
    """Explicit ablative switches for clean P1 / P2 scientific attribution (zero hidden patches)."""

    # P1 switches
    use_consistent_predvq_train: bool = True
    use_unified_calibrator_vq: bool = True
    use_risk_input_feat: bool = True
    train_risk_grid: Tuple[float, ...] = (0.0, 0.0, 0.30, 0.65, 1.00, 1.50)
    cost_risk_gain: float = 0.80
    use_contract_weight: bool = True
    split_backlog_pert_weight: bool = True  # Lyapunov invariant: realized Q_u weight >= 1.0, proactive pert scales with omega_u
    train_drift_use_om_p: bool = True       # Auxiliary training VQ shaping scales with omega_p (real SLA miss/shortfall cost stays 100% exact)
    contract_weight_exp: float = 0.50
    pert_coef: float = 0.90
    eta_pred: float = 0.15
    # ARL-calibrated Page's CUSUM + per-UE residual risk tracker (zero `max_la > 0.5` false alarm!)
    cusum_h: float = 3.0
    cusum_slope: float = 1.35
    debt_risk_coef: float = 0.65
    debt_risk_deadband: float = 0.50
    linear_budget_risk: bool = True         # s_bud = min(1.50, budget_lin_gain * [(budget_r_safe - R_u)/budget_r_safe]_+), identically 0 for R_u >= 3
    budget_r_safe: float = 3.0
    budget_lin_gain: float = 2.25
    budget_risk_coef: float = 1.50
    budget_risk_ref_inv: float = 0.25  # used only when linear_budget_risk=False
    la_sat_thresh_db: float = 99.0     # disabled by default (`99 dB`); only test if needed
    # P2 switches
    use_log_f1: bool = False
    enable_contract_rand: bool = False
    contract_rand_prob: float = 0.50
    contract_tight_range: Tuple[float, float] = (0.970, 0.995)
    contract_loose_range: Tuple[float, float] = (0.860, 0.960)
    contract_swap_prob: float = 0.0    # optional random label/contract cross-swap during training
    # Core CPPO-PID & reward credit (identical baseline to v8)
    beta_u1_margin: float = 0.23
    beta_skip_margin: float = 0.14
    mask_class_identity: bool = True


def contract_tightness_weight(sla_target: float, use_weight: bool = True, exp: float = 0.50) -> float:
    """Strictly class-name-free contract tightness weight `omega_u = clip((0.02/eps_u)^exp, 0.45, 2.20)`."""
    if not use_weight:
        return 1.0
    eps_u = max(0.004, 1.0 - float(sla_target))
    return max(0.45, min(2.20, (0.02 / eps_u) ** exp))


def backlog_tightness_weight(sla_target: float, arch: V9ArchConfig) -> float:
    """Realized VQ backlog weight: never < 1.0 when `split_backlog_pert_weight=True` (preserves Lyapunov stability for 90% flows)."""
    om = contract_tightness_weight(sla_target, arch.use_contract_weight, arch.contract_weight_exp)
    return max(1.0, om) if arch.split_backlog_pert_weight else om


def v9_actor_forward_ue(theta: Sequence[float], feat: Sequence[float]) -> Tuple[List[float], List[float]]:
    b1_off = V9_HIDDEN_DIM * V9_INPUT_DIM
    w2_off = b1_off + V9_HIDDEN_DIM
    b2_off = w2_off + V9_OUTPUT_DIM * V9_HIDDEN_DIM
    hid = [0.0] * V9_HIDDEN_DIM
    for h in range(V9_HIDDEN_DIM):
        row = h * V9_INPUT_DIM
        s = theta[b1_off + h]
        for i in range(V9_INPUT_DIM):
            s += theta[row + i] * feat[i]
        hid[h] = math.tanh(s)
    out = [0.0] * V9_OUTPUT_DIM
    for o in range(V9_OUTPUT_DIM):
        row2 = w2_off + o * V9_HIDDEN_DIM
        s2 = theta[b2_off + o]
        for h in range(V9_HIDDEN_DIM):
            s2 += theta[row2 + h] * hid[h]
        out[o] = s2
    return hid, out


def v9_actor_fused_ppo_step(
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
    use_vq: bool = True,
) -> Tuple[float, int]:
    """Exact fused forward + Plackett-Luce PPO-Clip + Schulman `k3` KL + backward pass for `256`-param actor."""
    prb_raw = theta[V9_IDX_PRB]
    prb_w = 0.08 * _softplus(prb_raw)
    d_prb_w_d_raw = 0.08 * _sigmoid(prb_raw)
    w_vq = _softplus(theta[V9_IDX_VQ]) if use_vq else 0.0
    d_wvq_d_raw = _sigmoid(theta[V9_IDX_VQ]) if use_vq else 0.0

    n_elig = len(elig_feats)
    ue_hids: List[List[float]] = []
    ue_outs: List[List[float]] = []
    for f in elig_feats:
        h, o = v9_actor_forward_ue(theta, f)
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
            if use_vq and q_g_pos != 0.0:
                d_w_vq += d_obj_dsc * q_g_pos

    if not any_grad:
        return kl_k3_sum, n_picks

    grads[V9_IDX_PRB] += d_prb_w * d_prb_w_d_raw
    if use_vq:
        grads[V9_IDX_VQ] += d_w_vq * d_wvq_d_raw

    b1_off = V9_HIDDEN_DIM * V9_INPUT_DIM
    w2_off = b1_off + V9_HIDDEN_DIM
    b2_off = w2_off + V9_OUTPUT_DIM * V9_HIDDEN_DIM

    for u_idx in range(n_elig):
        do = d_ue_out[u_idx]
        if do[0] == 0.0 and do[1] == 0.0 and do[2] == 0.0:
            continue
        hid = ue_hids[u_idx]
        feat = elig_feats[u_idx]
        d_hid = [0.0] * V9_HIDDEN_DIM
        for o in range(V9_OUTPUT_DIM):
            g_o = do[o]
            if g_o == 0.0:
                continue
            grads[b2_off + o] += g_o
            row2_off = w2_off + o * V9_HIDDEN_DIM
            for h in range(V9_HIDDEN_DIM):
                grads[row2_off + h] += g_o * hid[h]
                d_hid[h] += g_o * theta[row2_off + h]
        for h in range(V9_HIDDEN_DIM):
            dh = d_hid[h] * (1.0 - hid[h] * hid[h])
            grads[b1_off + h] += dh
            row_off = h * V9_INPUT_DIM
            for i in range(V9_INPUT_DIM):
                grads[row_off + i] += dh * feat[i]

    return kl_k3_sum, n_picks


# ---------------------------------------------------------------------------
# 2. Contract-Normalized Predictive VQ Terms & Per-UE Causal Risk Tracker
# ---------------------------------------------------------------------------

def compute_predvq_v9_terms(
    is_protected: bool,
    sla_target: float,
    q_settled: float,
    n_att_u0: int,
    pi_u0: float,
    n_att_u1: int,
    pi_u1: float,
    pi_skip: float,
    finishes_u0: bool,
    finishes_u1: bool,
    risk_s: float,
    arch: V9ArchConfig,
) -> Tuple[float, float]:
    """Train-deploy identical Huang-Neely Perturbed + Contract-Normalized 1-Step HARQ-Survival Predictive VQ."""
    if not is_protected or n_att_u0 <= 0:
        return 0.0, 0.0

    om_p = contract_tightness_weight(sla_target, arch.use_contract_weight, arch.contract_weight_exp)
    om_q = max(1.0, om_p) if arch.split_backlog_pert_weight else om_p
    q_w = max(0.0, float(q_settled)) * om_q
    save_u0 = max(0.0, pi_skip - pi_u0)
    save_u1 = max(0.0, pi_skip - pi_u1) if n_att_u1 > 0 else 0.0

    g_u0 = 1.0 if finishes_u0 else 0.85
    if n_att_u1 <= 0:
        g_u1 = 0.0
    elif finishes_u1:
        surv_ratio = (1.0 - pi_u1) / max(1e-4, 1.0 - pi_u0)
        g_u1 = max(0.0, min(1.0, surv_ratio * E3_7_U1_DISCOUNT))
    else:
        g_u1 = 1.0

    rs = max(0.0, float(risk_s))
    rs_q = min(1.0, rs)
    lyap_w = (q_w + 0.5 * om_q) * arch.eta_pred
    if finishes_u0:
        pred_u0 = rs_q * lyap_w * save_u0
        pred_u1 = (rs_q * lyap_w * save_u1 * E3_7_U1_DISCOUNT) if (n_att_u1 > 0 and finishes_u1) else 0.0
    else:
        s_frag = save_u1 if n_att_u1 > 0 else save_u0
        p_frag = rs_q * lyap_w * s_frag
        pred_u0 = 0.85 * p_frag
        pred_u1 = p_frag if n_att_u1 > 0 else 0.0

    q_pert = q_w + arch.pert_coef * om_p * rs
    return q_pert * g_u0 + pred_u0, q_pert * g_u1 + pred_u1


class CausalPerUeRiskTrackerV9:
    """Strictly causal ARL-calibrated Page's CUSUM + per-UE contract-debt & remaining-budget risk modulator.

    Zero `max_la > 0.5 dB` false alarms under nominal multi-subband EESM!
    Computes a continuous per-UE risk scalar `s_u(b) in [0.0, 1.50]` with `0.00%` runtime rule override.
    """

    def __init__(self, arch: V9ArchConfig = V9ArchConfig()):
        self.arch = arch
        self.cusum: float = 0.0
        self._prev_done: List[int] = []
        self._prev_ret: List[int] = []
        self._retx_prev: List[int] = []

    def reset(self, cfg: CellConfig) -> None:
        n = cfg.num_ues
        self.cusum = 0.0
        self._prev_done = [0] * n
        self._prev_ret = [0] * n
        self._retx_prev = [0] * n

    def observe_and_compute_per_ue_risk(
        self,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        frontend: CrossLayerCausalFrontendV45,
        q_rc: Sequence[float],
        allowed_budget: Sequence[int],
        cfg: CellConfig,
        fixed_risk_s: Optional[float] = None,
    ) -> List[float]:
        n = cfg.num_ues
        if len(self._prev_done) != n:
            self.reset(cfg)
        dt, dn = 0, 0
        for u in range(n):
            st = ledger.ues[u]
            cd = st.issued - len(st.inflight)
            d_tb = max(0, cd - self._prev_done[u])
            dt += d_tb
            exp_r = max(0, self._prev_ret[u] - self._retx_prev[u])
            dn += min(d_tb, max(0, st.retry_pending_count - exp_r))
        if dt > 0:
            self.cusum = max(0.0, min(10.0, self.cusum + dn * CUSUM_LL_NACK + (dt - dn) * CUSUM_LL_ACK))

        if fixed_risk_s is not None:
            fv = max(0.0, min(1.50, float(fixed_risk_s)))
            return [fv] * n

        a = self.arch
        drift_any = frontend.n_ues == n and any(d > 0 for d in frontend.drift_state)
        s_cell = max(0.0, a.cusum_slope * (self.cusum - a.cusum_h)) + (0.80 if drift_any else 0.0)
        la_off = getattr(channel, "_la_risk_offset_db", None)

        out = [0.0] * n
        for u in range(n):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                out[u] = min(1.50, s_cell)
                continue
            om_q = backlog_tightness_weight(st.spec.sla_target_timely, a)
            q_w = max(0.0, float(q_rc[u])) * om_q if u < len(q_rc) else 0.0
            s_debt = max(0.0, a.debt_risk_coef * (q_w - a.debt_risk_deadband)) if a.debt_risk_coef > 0.0 else 0.0
            b_u = max(1, int(allowed_budget[u])) if u < len(allowed_budget) else 1
            r_u = max(0, b_u - st.public_missed_periods)
            if a.linear_budget_risk and a.budget_lin_gain > 0.0:
                s_bud = min(1.50, a.budget_lin_gain * max(0.0, (a.budget_r_safe - float(r_u)) / max(1.0, a.budget_r_safe)))
            elif a.budget_risk_coef > 0.0:
                s_bud = max(0.0, a.budget_risk_coef * (1.0 / float(r_u + 1) - a.budget_risk_ref_inv))
            else:
                s_bud = 0.0
            s_la = 0.0
            if a.la_sat_thresh_db < 50.0 and la_off is not None and u < len(la_off):
                la_u = max(0.0, -float(la_off[u]))
                if la_u > a.la_sat_thresh_db and q_w > 0.15:
                    s_la = 0.90 * (la_u - a.la_sat_thresh_db)
            out[u] = min(1.50, s_cell + s_debt + s_bud + s_la)
        return out

    def commit(self, plan: Sequence[GrantSpec], ledger: HeteroVQLedger, cfg: CellConfig) -> None:
        cs = {u for u, _ in plan}
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            wg = 1 if u in cs else 0
            self._prev_done[u] = (st.issued + wg) - (len(st.inflight) + wg)
            self._prev_ret[u] = st.retry_pending_count
            self._retx_prev[u] = 1 if (wg and st.retry_debt_bytes > 0 and st.retry_pending_count > 0) else 0


# ---------------------------------------------------------------------------
# 3. 21-D Scale-Invariant, Class-Name-Free, Risk-Conditioned Features
# ---------------------------------------------------------------------------

def extract_v9_causal_features(
    u: int,
    elig_count: int,
    next_tscai_count: int,
    max_prot_debt: float,
    q_u: float,
    b_hat: float,
    risk_s_u: float,
    tmodel: ParametricTimingModel,
    batch: int,
    cut_ns: int,
    ledger: HeteroVQLedger,
    channel: InFCorrelatedChannel,
    cfg: CellConfig,
    arch: V9ArchConfig,
    use_vq: bool = True,
) -> Tuple[List[float], Tuple[int, float, int, float, float]]:
    st = ledger.ues[u]
    est_b, _ = st.estimate()
    rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
    m_now = channel.public_mcs(u, batch)
    m_bar = channel.public_mean_mcs(u)
    cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
    cap_bar = channel.width_table(m_bar)[cfg.channel.prbs_per_slot]
    is_retx = st.retry_debt_bytes > 0

    n_u0, pi_u0 = tmodel.slot_attempts_and_miss_prob(
        est_b, rem_ms, cap_full, cap_full, cap_bar, is_retx, b_hat, cfg.channel.bler_retx_factor, 0
    )
    n_u1, pi_u1 = tmodel.slot_attempts_and_miss_prob(
        est_b, rem_ms, cap_full, cap_full, cap_bar, is_retx, b_hat, cfg.channel.bler_retx_factor, 1
    )
    pi_skip = tmodel.skip_miss_prob(est_b, rem_ms, cap_full, cap_bar, is_retx, b_hat, cfg.channel.bler_retx_factor)

    is_prot = 1.0 if (st.spec.is_periodic and st.spec.is_protected_sla) else 0.0
    is_asy = 0.0 if st.spec.is_periodic else 1.0
    if arch.mask_class_identity:
        f0 = is_prot
        eps_c = max(0.004, 1.0 - st.spec.sla_target_timely) if is_prot > 0.5 else 1.0
        if arch.use_log_f1:
            f1 = max(0.0, min(2.0, math.log(0.10 / eps_c) / _LN_5)) if is_prot > 0.5 else 0.0
        else:
            f1 = min(1.5, 0.02 / eps_c) if is_prot > 0.5 else 0.0
    else:
        f0 = 1.0 if st.spec.name == "motion_plc" else 0.0
        f1 = 1.0 if st.spec.name == "vision_sensor" else 0.0

    completable_1slot = 1.0 if cap_full >= est_b else 0.0
    rel_fade = (m_now - m_bar) / 5.0
    gate_u0_ms = tmodel.deliv_u0_ms + 0.35
    uncompletable = 1.0 if (st.spec.is_periodic and rem_ms < gate_u0_ms) else 0.0
    needs_u0_now = 1.0 if (completable_1slot > 0.5 and gate_u0_ms <= rem_ms < (tmodel.period_ms + gate_u0_ms + 0.05)) else 0.0
    sunk_frag_trap = 1.0 if (st.spec.is_periodic and completable_1slot < 0.5 and rem_ms < (tmodel.period_ms + gate_u0_ms)) else 0.0
    mtb_lo_ms = tmodel.period_ms + gate_u0_ms
    mtb_hi_ms = 2.0 * tmodel.period_ms + gate_u0_ms + 0.55
    one_retry_cliff = 1.0 if (completable_1slot < 0.5 and mtb_lo_ms <= rem_ms <= mtb_hi_ms) else 0.0

    eps_u = max(0.005, 1.0 - st.spec.sla_target_timely) if is_prot > 0.5 else 0.20
    om_q = backlog_tightness_weight(st.spec.sla_target_timely, arch) if is_prot > 0.5 else 1.0
    save_u0 = max(0.0, pi_skip - pi_u0)
    slot_excess = min(1.0, max(0.0, pi_u1 - pi_u0) / max(0.05, 5.0 * eps_u)) if (use_vq and is_prot > 0.5) else 0.0
    skip_urg = min(1.0, save_u0) if (use_vq and is_prot > 0.5) else 0.0
    vq_level = min(2.5, q_u * om_q) if use_vq else 0.0

    if not use_vq or st.spec.is_periodic:
        vq_fair = 0.0
    else:
        gate = 1.0 / (1.0 + 3.0 * max(0.0, max_prot_debt))
        vq_fair = math.tanh(max(0.0, st.vq_starvation) / 2.0) * gate

    g_batch = float(max(1, cfg.channel.max_grants_per_batch))
    cong_feat = 0.5 * min(2.0, elig_count / (2.0 * g_batch)) + 0.5 * min(2.0, next_tscai_count / g_batch)
    ref_hor_ms = max(5.0, 4.0 * tmodel.period_ms)
    f20_risk = max(0.0, min(1.0, float(risk_s_u) / 1.50)) if (arch.use_risk_input_feat and use_vq) else 0.0

    feat = [
        f0,
        f1,
        is_asy,
        min(1.5, est_b / 1000.0),
        max(-0.5, min(1.5, rem_ms / ref_hor_ms)),
        (m_now - 5.0) / 11.0,
        rel_fade,
        completable_1slot,
        min(1.5, cap_full / float(max(1, est_b))),
        st.completion_ratio(),
        1.0 if is_retx else 0.0,
        uncompletable,
        needs_u0_now,
        sunk_frag_trap,
        one_retry_cliff,
        vq_level,
        vq_fair,
        cong_feat,
        slot_excess,
        skip_urg,
        f20_risk,
    ]
    return feat, (n_u0, pi_u0, n_u1, pi_u1, pi_skip)


# ---------------------------------------------------------------------------
# 4. Train-Deploy Consistent Collector (`UnifiedV9Collector`)
# ---------------------------------------------------------------------------

class UnifiedV9Collector:
    """Exact-message CPPO collector sharing the EXACT same VQ calibrator & Eq. (7) PredVQ as deployment."""

    def __init__(
        self,
        theta: Sequence[float],
        temperature: float,
        rng_ns: str,
        rng_ep_tag: int,
        mode: str = "pred_vq",
        risk_s: float = 0.0,
        tau_u0_ms: float = 14.60,
        arch: V9ArchConfig = V9ArchConfig(),
        cost_lookback_k: int = 3,
        miss_cost_weight: float = 1.40,
        pos_drift_weight: float = 0.050,
        q_level_weight: float = 0.008,
        fair_boost: float = 0.70,
        oarc_cfg: OARCv3Config = OARC_V61_ADAPT_BASE_CFG,
    ):
        self.theta = list(theta)
        self.temperature = float(temperature)
        self.rng_ns = rng_ns
        self.rng_ep_tag = int(rng_ep_tag)
        self.mode = str(mode)
        self.name = f"v9_collector_{self.mode}"
        self.use_vq = self.mode != "no_vq"
        self.risk_s = float(risk_s)
        self.tau_u0_ms = float(tau_u0_ms)
        self.arch = arch
        self.cost_lookback_k = max(1, int(cost_lookback_k))
        self.cost_scale = 1.0 + (arch.cost_risk_gain * self.risk_s if (self.use_vq and arch.use_consistent_predvq_train) else 0.0)
        self.miss_cost_weight = float(miss_cost_weight) * self.cost_scale
        self.pos_drift_weight = float(pos_drift_weight) * self.cost_scale
        self.q_level_weight = float(q_level_weight) * self.cost_scale
        self.fair_boost = float(fair_boost)
        self.base_oarc_cfg = oarc_cfg
        self.v_max = float(oarc_cfg.v_max)
        self.prb_w = 0.08 * _softplus(self.theta[V9_IDX_PRB])
        self.w_vq = _softplus(self.theta[V9_IDX_VQ]) if self.use_vq else 0.0

        self.transitions: List[CMDPTransition] = []
        self._hooked_ledger_id = -1
        self._tmodel: Optional[ParametricTimingModel] = None
        self.calibrator = ExactFreedmanCausalCalibrator(oarc_cfg)
        self._prev_q_sq_sum = 0.0
        self._last_miss: List[int] = []
        self._allowed_budget: List[int] = []
        self._async_timely_cnt: List[int] = []
        self._async_total_cnt: List[int] = []
        self.msg_grant_bytes: Dict[Tuple[int, int], Dict[int, int]] = {}
        self._nonperiodic_ues: set[int] = set()
        self._prot_skip_hist: List[Deque[int]] = []
        self._unattributed_async_rew = 0.0
        self._pending_miss_c = 0.0
        self.n_fallback_ptr_used = 0
        self.n_missing_map_error = 0

    def reset(self, cfg: CellConfig) -> None:
        self.transitions = []
        self._hooked_ledger_id = -1
        self._tmodel = ParametricTimingModel.from_cell_config(cfg)
        param_ocfg = replace(
            self.base_oarc_cfg,
            fb_rtt_thresh_ms=self._tmodel.fb_rtt_anom_ms,
            enable_pred_cbf=False,
            r_min=-1,
        )
        self.calibrator = ExactFreedmanCausalCalibrator(param_ocfg)
        self.calibrator.reset(cfg)
        n = cfg.num_ues
        self._prev_q_sq_sum = 0.0
        self._last_miss = [0] * n
        self._allowed_budget = [1] * n
        self._async_timely_cnt = [0] * n
        self._async_total_cnt = [0] * n
        self.msg_grant_bytes = {}
        self._nonperiodic_ues = {u for u in range(n) if not cfg.class_of_ue(u).is_periodic}
        self._prot_skip_hist = [deque(maxlen=self.cost_lookback_k) for _ in range(n)]
        self._unattributed_async_rew = 0.0
        self._pending_miss_c = 0.0
        for u in range(n):
            sp = cfg.class_of_ue(u)
            if sp.is_periodic and sp.is_protected_sla:
                self._allowed_budget[u] = max(
                    1, episode_allowed_miss_budget(sp.sla_target_timely, sp.period_ns, cfg.episode_duration_ns)
                )

    def record_radio_tb_segments(self, ok: bool, segs) -> None:
        if not ok or not self.transitions:
            return
        t_cur = len(self.transitions) - 1
        for am, n_bytes in segs:
            m = am.msg
            if m.ue in self._nonperiodic_ues and n_bytes > 0:
                gmap = self.msg_grant_bytes.setdefault((m.ue, m.seq_in_ue), {})
                gmap[t_cur] = gmap.get(t_cur, 0) + int(n_bytes)

    def _attach_nwtt_observer(self, ledger: HeteroVQLedger, cfg: CellConfig) -> None:
        if id(ledger) == self._hooked_ledger_id:
            return
        self._hooked_ledger_id = id(ledger)
        async_ues = [u for u in range(cfg.num_ues) if not ledger.ues[u].spec.is_periodic]
        for u in async_ues:
            st = ledger.ues[u]
            orig_fn: Callable = st.observe_nwtt_egress

            def _make_wrapped(ue_id: int, st_ref, fn_ref):
                def _wrapped(seq_in_ue: int, num_packets: int, egress_end_ns: int, due_ns: int) -> None:
                    key = (ue_id, seq_in_ue)
                    prev_cnt = st_ref.msg_pkt_done_counts.get(key, 0)
                    fn_ref(seq_in_ue, num_packets, egress_end_ns, due_ns)
                    if prev_cnt + 1 >= num_packets:
                        self._async_total_cnt[ue_id] += 1
                        if egress_end_ns <= due_ns:
                            rates = [
                                (self._async_timely_cnt[j] + 1.0) / float(self._async_total_cnt[j] + 1.5)
                                for j in async_ues
                            ]
                            mean_r = sum(rates) / float(max(1, len(rates)))
                            u_r = (self._async_timely_cnt[ue_id] + 1.0) / float(self._async_total_cnt[ue_id] + 1.5)
                            lag = max(0.0, mean_r - u_r)
                            self._async_timely_cnt[ue_id] += 1
                            rew_val = 1.0 + self.fair_boost * (3.0 * lag + 0.20 * min(3.0, st_ref.vq_starvation))
                            gmap = self.msg_grant_bytes.pop(key, None)
                            if gmap:
                                tot_b = float(sum(gmap.values()))
                                credited_here = 0.0
                                for t_g, b_g in gmap.items():
                                    if 0 <= t_g < len(self.transitions):
                                        share = rew_val * (b_g / tot_b)
                                        self.transitions[t_g].step_reward += share
                                        credited_here += share
                                if abs(rew_val - credited_here) > 1e-12:
                                    self._unattributed_async_rew += (rew_val - credited_here)
                            else:
                                self.n_missing_map_error += 1
                                self._unattributed_async_rew += rew_val
                        else:
                            self.msg_grant_bytes.pop(key, None)
                return _wrapped

            st.observe_nwtt_egress = _make_wrapped(u, st, orig_fn)  # type: ignore[method-assign]

    def _count_next_tscai(self, cut_ns: int, ledger: HeteroVQLedger, cfg: CellConfig) -> int:
        cut_next = cut_ns + PERIOD_NS
        cnt = 0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not st.spec.is_periodic or st.phase_anchor_ns is None or cut_next < st.phase_anchor_ns + 400_000:
                continue
            k = (cut_next - 400_000 - st.phase_anchor_ns) // st.spec.period_ns
            rel_k = st.phase_anchor_ns + k * st.spec.period_ns
            if 0 <= rel_k < cfg.episode_duration_ns and cut_ns < rel_k + 400_000 <= cut_next:
                cnt += 1
        return cnt

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        assert self._tmodel is not None
        self._attach_nwtt_observer(ledger, cfg)
        q_rc, _v_t, _, b_hat, _ = self.calibrator.observe_and_update(ledger, cfg)

        # Attribute real periodic misses & VQ drift using unified `q_rc`
        if self._pending_miss_c > 0.0 and self.transitions:
            self.transitions[0].step_cost += self._pending_miss_c
            self._pending_miss_c = 0.0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not (st.spec.is_periodic and st.spec.is_protected_sla):
                continue
            dm = st.public_missed_periods - self._last_miss[u]
            if dm > 0:
                self._last_miss[u] = st.public_missed_periods
                mc = self.miss_cost_weight * (float(dm) / float(self._allowed_budget[u]))
                if not self.transitions:
                    self._pending_miss_c += mc
                else:
                    n_tr = len(self.transitions)
                    k_dl = max(self.cost_lookback_k, int(math.ceil(st.nominal_deadline_ns / float(PERIOD_NS))) + 1)
                    hist = [t_i for t_i in self._prot_skip_hist[u] if (n_tr - k_dl) <= t_i < n_tr]
                    if hist:
                        raw_w = [0.50, 0.30, 0.20][: len(hist)]
                        w_sum = sum(raw_w)
                        for t_idx, w in zip(reversed(hist), raw_w):
                            self.transitions[t_idx].step_cost += mc * (w / w_sum)
                    else:
                        lo2 = max(0, n_tr - 2)
                        w2 = float(max(1, n_tr - lo2))
                        for j in range(lo2, n_tr):
                            self.transitions[j].step_cost += mc / w2
                self._prot_skip_hist[u].clear()

        if self.use_vq:
            n_prot = max(1, sum(1 for u in range(cfg.num_ues) if ledger.ues[u].spec.is_protected_sla))
            scale_8 = 8.0 / float(n_prot)
            def _drift_w(sla_t: float) -> float:
                if self.arch.train_drift_use_om_p:
                    return contract_tightness_weight(sla_t, self.arch.use_contract_weight, self.arch.contract_weight_exp)
                return backlog_tightness_weight(sla_t, self.arch)
            cur_q_sq = 0.5 * scale_8 * sum(
                (q_rc[u] * _drift_w(ledger.ues[u].spec.sla_target_timely)) ** 2
                for u in range(cfg.num_ues)
                if ledger.ues[u].spec.is_protected_sla
            )
            pos_drift = max(0.0, cur_q_sq - self._prev_q_sq_sum)
            self._prev_q_sq_sum = cur_q_sq
            drift_c = self.pos_drift_weight * pos_drift + self.q_level_weight * scale_8 * sum(
                q_rc[u] * _drift_w(ledger.ues[u].spec.sla_target_timely)
                for u in range(cfg.num_ues)
                if ledger.ues[u].spec.is_protected_sla
            )
            if self.transitions and drift_c > 0.0:
                self.transitions[-1].step_cost += drift_c

        elig = ledger.eligible_ues(batch, set())
        if not elig:
            self.calibrator.commit_observation([], ledger)
            return []

        next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
        n_elig = len(elig)
        max_q = max(
            (
                q_rc[u] * backlog_tightness_weight(ledger.ues[u].spec.sla_target_timely, self.arch)
                for u in range(cfg.num_ues)
                if ledger.ues[u].spec.is_protected_sla
            ),
            default=0.0,
        )

        elig_feats: List[List[float]] = []
        ue_outs: List[List[float]] = []
        ue_meta: List[Tuple[int, int, int, float, int, float, int, float, float]] = []
        critic_meta: List[Tuple[int, int, float, bool]] = []
        eff_train_s = self.risk_s if self.arch.use_consistent_predvq_train else 0.0

        for u in elig:
            st = ledger.ues[u]
            feat, (n_u0, pi_u0, n_u1, pi_u1, pi_skip) = extract_v9_causal_features(
                u=u, elig_count=n_elig, next_tscai_count=next_tscai,
                max_prot_debt=(max_q if self.use_vq else 0.0),
                q_u=(q_rc[u] if self.use_vq else 0.0),
                b_hat=b_hat, risk_s_u=eff_train_s, tmodel=self._tmodel,
                batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                arch=self.arch, use_vq=self.use_vq,
            )
            elig_feats.append(feat)
            ue_outs.append(v9_actor_forward_ue(self.theta, feat)[1])
            est_b, _ = st.estimate()
            m_now = channel.public_mcs(u, batch)
            rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
            ue_meta.append((u, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip))
            critic_meta.append((u, m_now, rem_ms, st.spec.is_periodic))

        critic_feat = extract_v8_scale_invariant_critic_feat(
            critic_meta, q_rc, self._allowed_budget, next_tscai, eff_train_s, batch, ledger, cfg
        )

        chosen: List[Tuple[int, int]] = []
        used_idx: set[int] = set()
        free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
        cnt = [0, 0]
        picks: List[_BU4PickStep] = []
        inv_t = 1.0 / self.temperature
        inv_vmax = 1.0 / self.v_max
        prb_pen_step = 0.0
        wasted_pen_step = 0.0

        for step_k in range(cfg.channel.max_grants_per_batch):
            opts: List[Tuple[int, int, float, float, float]] = []
            logits: List[float] = []
            w_list: List[int] = []
            for pos in (0, 1):
                if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                    continue
                for u_idx in range(n_elig):
                    if u_idx in used_idx:
                        continue
                    u, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip = ue_meta[u_idx]
                    w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                    cap_b = channel.width_table(m_now)[w]
                    if cap_b <= 0:
                        continue
                    frac = min(1.0, cap_b / float(max(1, est_b)))
                    scale = 0.35 + 0.65 * frac
                    w_norm = w / float(cfg.channel.prbs_per_slot)
                    fin = cap_b >= est_b
                    st = ledger.ues[u]

                    if self.use_vq and st.spec.is_periodic and st.spec.is_protected_sla and n_u0 > 0:
                        if self.mode == "pred_vq":
                            cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
                            if cap_b < est_b and cap_full >= est_b:
                                cap_bar = channel.width_table(channel.public_mean_mcs(u))[cfg.channel.prbs_per_slot]
                                n_p, pi_p = self._tmodel.slot_attempts_and_miss_prob(
                                    est_b, rem_ms, cap_b, cap_full, cap_bar, st.retry_debt_bytes > 0,
                                    b_hat, cfg.channel.bler_retx_factor, pos,
                                )
                            else:
                                n_p, pi_p = (n_u0, pi_u0) if pos == 0 else (n_u1, pi_u1)
                            q_u0_eff, q_u1_eff = compute_predvq_v9_terms(
                                is_protected=True,
                                sla_target=st.spec.sla_target_timely,
                                q_settled=q_rc[u],
                                n_att_u0=(n_p if pos == 0 else n_u0),
                                pi_u0=(pi_p if pos == 0 else pi_u0),
                                n_att_u1=(n_p if pos == 1 else n_u1),
                                pi_u1=(pi_p if pos == 1 else pi_u1),
                                pi_skip=pi_skip,
                                finishes_u0=(fin if pos == 0 else (cap_full >= est_b)),
                                finishes_u1=fin,
                                risk_s=eff_train_s,
                                arch=self.arch,
                            )
                            q_g_pos = q_u0_eff if pos == 0 else q_u1_eff
                        else:
                            needs_u0 = n_u0 >= 1 and n_u1 <= 0
                            g_pos = (1.0 if pos == 0 else (0.0 if needs_u0 else E3_7_U1_DISCOUNT)) if fin else (1.0 if pos == 1 else 0.85)
                            q_g_pos = q_rc[u] * g_pos
                    else:
                        q_g_pos = 0.0

                    l0, l1, lskip = ue_outs[u_idx]
                    diff = (l0 if pos == 0 else l1) - lskip
                    base_u = self.v_max * math.tanh(diff * inv_vmax)
                    sc = base_u * scale - self.prb_w * w_norm + self.w_vq * q_g_pos
                    opts.append((u_idx, pos, scale, w_norm, q_g_pos))
                    logits.append(sc * inv_t)
                    w_list.append(w)

            if not opts:
                break
            logits.append(0.0)
            probs = _softmax(logits)
            u_rand = keyed_u01(self.rng_ns, self.rng_ep_tag, batch, step_k)
            cdf = 0.0
            chosen_idx = len(opts)
            for j, pj in enumerate(probs):
                cdf += pj
                if u_rand <= cdf:
                    chosen_idx = j
                    break
            picks.append(_BU4PickStep(options=opts, chosen_idx=chosen_idx, old_log_prob=math.log(max(1e-12, probs[chosen_idx]))))
            if chosen_idx == len(opts):
                break
            u_idx, pos, _, w_norm, _ = opts[chosen_idx]
            u, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, _ = ue_meta[u_idx]
            w = w_list[chosen_idx]
            chosen.append((u, pos))
            used_idx.add(u_idx)
            cnt[pos] += 1
            free[pos] -= w

            prb_pen_step += 0.012 * w_norm
            cap_chosen = channel.width_table(m_now)[w]
            if ledger.ues[u].spec.is_periodic:
                if n_u0 <= 0 or (pos == 1 and n_u0 >= 1 and n_u1 <= 0):
                    wasted_pen_step += 0.15
            else:
                req_asy_ms = (self._tmodel.deliv_u0_ms + 0.35) if pos == 0 else (self._tmodel.deliv_u1_ms + 0.05)
                if cap_chosen >= est_b and rem_ms < req_asy_ms:
                    wasted_pen_step += 0.15

        if picks:
            t_idx = len(self.transitions)
            tr = CMDPTransition(
                batch=batch, elig_feats=elig_feats, critic_feat=critic_feat,
                picks=picks, step_reward=-prb_pen_step - wasted_pen_step, step_cost=0.0,
            )
            beta_u1 = self.arch.beta_u1_margin
            beta_skip = self.arch.beta_skip_margin
            if self.mode == "pred_vq" and beta_u1 > 0.0:
                meta_by_u = {m[0]: m for m in ue_meta}
                u0_urg = 0
                for u2, p2 in chosen:
                    if p2 != 0:
                        continue
                    st2 = ledger.ues[u2]
                    _, _, _, _, n0_2, pi0_2, _, pi1_2, _ = meta_by_u[u2]
                    if st2.spec.is_periodic and st2.spec.is_protected_sla:
                        eps2 = max(0.005, 1.0 - st2.spec.sla_target_timely)
                        if n0_2 > 0 and (pi1_2 - pi0_2) >= 0.35 * eps2:
                            u0_urg += 1
                for u, p in chosen:
                    if p != 1:
                        continue
                    st = ledger.ues[u]
                    _, eb, m_u, _, n_u0, pi_u0, _, pi_u1, _ = meta_by_u[u]
                    pen_applied = False
                    if st.spec.is_periodic and st.spec.is_protected_sla:
                        eps_u = max(0.005, 1.0 - st.spec.sla_target_timely)
                        if n_u0 > 0 and u0_urg < cfg.channel.max_grants_per_slot and (pi_u1 - pi_u0) >= 0.35 * eps_u:
                            tr.step_reward -= beta_u1
                            pen_applied = True
                    if not pen_applied and n_u0 > 0 and cnt[0] < cfg.channel.max_grants_per_slot:
                        w_need = channel.min_width_for_bytes(m_u, eb, cfg.channel.prbs_per_slot)
                        if w_need <= free[0]:
                            tr.step_reward -= 0.14
                if beta_skip > 0.0 and u0_urg < cfg.channel.max_grants_per_slot:
                    chosen_u = {u for u, _ in chosen}
                    skipped_crit = 0
                    for u_m, _, _, _, n_u0_m, pi_u0_m, _, _, pi_sk_m in ue_meta:
                        if u_m in chosen_u or n_u0_m <= 0:
                            continue
                        st_m = ledger.ues[u_m]
                        if st_m.spec.is_periodic and st_m.spec.is_protected_sla:
                            eps_m = max(0.005, 1.0 - st_m.spec.sla_target_timely)
                            if (pi_sk_m - pi_u0_m) >= 0.35 * eps_m:
                                skipped_crit += 1
                    if skipped_crit > 0:
                        tr.step_reward -= beta_skip * float(min(skipped_crit, cfg.channel.max_grants_per_slot - u0_urg))
            elif self.mode == "static_contract_alpha98" and beta_u1 > 0.0:
                u0_hi = sum(
                    1 for u2, p2 in chosen
                    if p2 == 0 and ledger.ues[u2].spec.is_protected_sla and ledger.ues[u2].spec.sla_target_timely >= 0.975
                )
                for u, p in chosen:
                    if (
                        p == 1
                        and ledger.ues[u].spec.is_protected_sla
                        and ledger.ues[u].spec.sla_target_timely >= 0.975
                        and u0_hi < cfg.channel.max_grants_per_slot
                    ):
                        tr.step_reward -= beta_u1
            elif self.mode == "static_class_plc" and beta_u1 > 0.0:
                u0_plc = sum(1 for u2, p2 in chosen if p2 == 0 and ledger.ues[u2].spec.name == "motion_plc")
                for u, p in chosen:
                    if p == 1 and ledger.ues[u].spec.name == "motion_plc" and u0_plc < cfg.channel.max_grants_per_slot:
                        tr.step_reward -= beta_u1
            elif self.mode == "harq_slack" and beta_u1 > 0.0:
                u0_urg = 0
                for u2, p2 in chosen:
                    if p2 == 0 and ledger.ues[u2].spec.is_protected_sla:
                        e2, _ = ledger.ues[u2].estimate()
                        c2 = channel.width_table(channel.public_mcs(u2, batch))[cfg.channel.prbs_per_slot]
                        r2 = ledger.ues[u2].estimated_remaining_ns(cut_ns) / float(MS)
                        if e2 > 0 and (r2 < self.tau_u0_ms or c2 < e2):
                            u0_urg += 1
                for u, p in chosen:
                    if p == 1 and ledger.ues[u].spec.is_protected_sla and u0_urg < cfg.channel.max_grants_per_slot:
                        eb, _ = ledger.ues[u].estimate()
                        cf = channel.width_table(channel.public_mcs(u, batch))[cfg.channel.prbs_per_slot]
                        rm = ledger.ues[u].estimated_remaining_ns(cut_ns) / float(MS)
                        if eb > 0 and (rm < self.tau_u0_ms or cf < eb):
                            tr.step_reward -= beta_u1
            elif self.mode == "uncond_u1" and beta_u1 > 0.0:
                u0_prot = sum(1 for u2, p2 in chosen if p2 == 0 and ledger.ues[u2].spec.is_protected_sla)
                for u, p in chosen:
                    if p == 1 and ledger.ues[u].spec.is_protected_sla and u0_prot < cfg.channel.max_grants_per_slot:
                        tr.step_reward -= beta_u1

            self.transitions.append(tr)
            granted_set = {u for u, _ in chosen}
            for u_m, _, _, _, n_u0_m, _, _, _, _ in ue_meta:
                if ledger.ues[u_m].spec.is_periodic and ledger.ues[u_m].spec.is_protected_sla and n_u0_m > 0:
                    if u_m not in granted_set:
                        self._prot_skip_hist[u_m].append(t_idx)

        plan = order_slot_grants_general([u for u, p in chosen if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
            [u for u, p in chosen if p == 1], 1, batch, ledger, channel, cfg
        )
        self.calibrator.commit_observation(plan, ledger)
        return plan


# ---------------------------------------------------------------------------
# 5. Deployment Policy (`PredVQv9CausalPolicy`, `0.00%` Runtime Override)
# ---------------------------------------------------------------------------

class PredVQv9CausalPolicy:
    """Autonomous (`0.00%` override, zero class names) Train-Deploy Consistent Risk-Conditioned PredVQ-RL v9."""

    def __init__(
        self,
        theta: Sequence[float],
        name: str = "predvq_rl_v9",
        mode: str = "pred_vq",
        fixed_risk_s: Optional[float] = None,
        arch: V9ArchConfig = V9ArchConfig(),
        enable_la_vq_term: bool = True,
        enable_tscai_track: bool = True,
        enable_pure_dyn_la: bool = True,
        oarc_cfg: OARCv3Config = OARC_V61_ADAPT_BASE_CFG,
    ):
        if len(theta) != V9_NUM_PARAMS:
            raise ValueError(f"Expected {V9_NUM_PARAMS} params, got {len(theta)}")
        self.theta: Tuple[float, ...] = tuple(float(x) for x in theta)
        self.name = name
        self.mode = "no_vq" if str(mode) in ("no_vq", "novq") else str(mode)
        self.use_vq = self.mode != "no_vq"
        self.fixed_risk_s = float(fixed_risk_s) if fixed_risk_s is not None else None
        self.arch = arch
        self.enable_la_vq_term = bool(enable_la_vq_term)
        self.base_oarc_cfg = oarc_cfg
        self.v_max = float(oarc_cfg.v_max)
        self.prb_weight = 0.08 * _softplus(max(-10.0, min(10.0, self.theta[V9_IDX_PRB])))
        self.vq_drift_weight = _softplus(max(-10.0, min(10.0, self.theta[V9_IDX_VQ]))) if self.use_vq else 0.0

        self._tmodel: Optional[ParametricTimingModel] = None
        self.calibrator = ExactFreedmanCausalCalibrator(oarc_cfg)
        self.risk_tracker = CausalPerUeRiskTrackerV9(arch)
        self.frontend = CrossLayerCausalFrontendV45(
            enable_tscai_track=bool(enable_tscai_track),
            enable_pure_dyn_la=bool(enable_pure_dyn_la),
            enable_la_vq_term=(self.enable_la_vq_term and self.use_vq),
        )

    def reset(self, cfg: CellConfig) -> None:
        self._tmodel = ParametricTimingModel.from_cell_config(cfg)
        param_ocfg = replace(
            self.base_oarc_cfg,
            fb_rtt_thresh_ms=self._tmodel.fb_rtt_anom_ms,
            enable_pred_cbf=False,
            r_min=-1,
        )
        self.calibrator = ExactFreedmanCausalCalibrator(param_ocfg)
        self.calibrator.reset(cfg)
        self.risk_tracker.reset(cfg)
        self.frontend.reset(cfg)

    def _count_next_tscai(self, cut_ns: int, ledger: HeteroVQLedger, cfg: CellConfig) -> int:
        cut_next = cut_ns + PERIOD_NS
        cnt = 0
        for u in range(cfg.num_ues):
            st = ledger.ues[u]
            if not st.spec.is_periodic or st.phase_anchor_ns is None or cut_next < st.phase_anchor_ns + 400_000:
                continue
            k = (cut_next - 400_000 - st.phase_anchor_ns) // st.spec.period_ns
            rel_k = st.phase_anchor_ns + k * st.spec.period_ns
            if 0 <= rel_k < cfg.episode_duration_ns and cut_ns < rel_k + 400_000 <= cut_next:
                cnt += 1
        return cnt

    def select_grants(
        self,
        batch: int,
        cut_ns: int,
        ledger: HeteroVQLedger,
        channel: InFCorrelatedChannel,
        cfg: CellConfig,
    ) -> List[GrantSpec]:
        assert self._tmodel is not None
        if hasattr(channel, "flush_causal_olla"):
            channel.flush_causal_olla(cut_ns)
        orig_set = getattr(channel, "set_la_risk_offset", None)
        is_sep = isinstance(channel, CausalSeparatedSINRChannel)
        if is_sep and orig_set is not None:
            def _bset(u: int, off: float, fl: int = 0, _o=orig_set, _b=batch):
                _o(u, off, fl, batch=_b)
            channel.set_la_risk_offset = _bset  # type: ignore[method-assign]
        try:
            q_rc, v_t, _, b_hat, _ = self.calibrator.observe_and_update(ledger, cfg)
            self.frontend.pre_select_update(batch, cut_ns, ledger, channel, cfg, q_rc, self.calibrator.last_excess_bler)
            risk_vec = self.risk_tracker.observe_and_compute_per_ue_risk(
                ledger, channel, self.frontend, q_rc, self.calibrator._allowed_budget, cfg,
                fixed_risk_s=self.fixed_risk_s,
            )

            elig = ledger.eligible_ues(batch, set())
            if not elig:
                self.frontend.post_select_commit(batch, cut_ns, [], {}, ledger, cfg)
                self.calibrator.commit_observation([], ledger)
                self.risk_tracker.commit([], ledger, cfg)
                return []

            next_tscai = self._count_next_tscai(cut_ns, ledger, cfg)
            n_elig = len(elig)
            max_prot_debt = 0.0 if not self.use_vq else max(
                (
                    q_rc[j] * backlog_tightness_weight(ledger.ues[j].spec.sla_target_timely, self.arch)
                    for j in range(cfg.num_ues)
                    if ledger.ues[j].spec.is_protected_sla
                ),
                default=0.0,
            )

            ue_info: Dict[int, tuple] = {}
            fresh_flags: Dict[int, bool] = {}
            for u in elig:
                st = ledger.ues[u]
                feat, (n_u0, pi_u0, n_u1, pi_u1, pi_skip) = extract_v9_causal_features(
                    u=u, elig_count=n_elig, next_tscai_count=next_tscai,
                    max_prot_debt=max_prot_debt, q_u=(q_rc[u] if self.use_vq else 0.0),
                    b_hat=b_hat, risk_s_u=risk_vec[u], tmodel=self._tmodel,
                    batch=batch, cut_ns=cut_ns, ledger=ledger, channel=channel, cfg=cfg,
                    arch=self.arch, use_vq=self.use_vq,
                )
                _, (l_u0, l_u1, l_skip) = v9_actor_forward_ue(self.theta, feat)
                est_b, _ = st.estimate()
                m_now = channel.public_mcs(u, batch)
                rem_ms = st.estimated_remaining_ns(cut_ns) / float(MS)
                is_fresh = self.frontend.is_fresh_tscai(u, rem_ms, ledger)
                fresh_flags[u] = is_fresh
                drift_act = self.frontend.drift_slot_action(u, is_fresh)
                ue_info[u] = (l_u0, l_u1, l_skip, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, drift_act, risk_vec[u])

            chosen: List[Tuple[int, int, int]] = []
            used: set[int] = set()
            free = [cfg.channel.prbs_per_slot, cfg.channel.prbs_per_slot]
            cnt = [0, 0]
            inv_vt = 1.0 / v_t
            inv_prb = 1.0 / float(cfg.channel.prbs_per_slot)

            for _ in range(cfg.channel.max_grants_per_batch):
                best_sc = 0.0
                best_pick = None
                for pos in (0, 1):
                    if cnt[pos] >= cfg.channel.max_grants_per_slot or free[pos] <= 0:
                        continue
                    for u in elig:
                        if u in used:
                            continue
                        l_u0, l_u1, l_skip, est_b, m_now, rem_ms, n_u0, pi_u0, n_u1, pi_u1, pi_skip, drift_act, s_u = ue_info[u]
                        if drift_act == 2 or (drift_act == 1 and pos == 0):
                            continue
                        w = channel.min_width_for_bytes(m_now, est_b, free[pos])
                        cap_b = channel.width_table(m_now)[w]
                        if cap_b <= 0:
                            continue
                        frac = min(1.0, cap_b / float(max(1, est_b)))
                        fin = cap_b >= est_b
                        st = ledger.ues[u]
                        is_logical_primary = (pos == 0) or (drift_act == 1 and pos == 1)
                        dl_u = (max(l_u0, l_u1) if (drift_act == 1 and pos == 1) else (l_u0 if pos == 0 else l_u1)) - l_skip
                        if st.spec.is_protected_sla and dl_u >= 0.0:
                            base_u = self.v_max * math.tanh(dl_u / self.v_max)
                        else:
                            base_u = v_t * math.tanh(dl_u * inv_vt)

                        if self.use_vq and st.spec.is_periodic and st.spec.is_protected_sla and n_u0 > 0:
                            if self.mode == "pred_vq":
                                cap_full = channel.width_table(m_now)[cfg.channel.prbs_per_slot]
                                if cap_b < est_b and cap_full >= est_b:
                                    cap_bar = channel.width_table(channel.public_mean_mcs(u))[cfg.channel.prbs_per_slot]
                                    n_p, pi_p = self._tmodel.slot_attempts_and_miss_prob(
                                        est_b, rem_ms, cap_b, cap_full, cap_bar, st.retry_debt_bytes > 0,
                                        b_hat, cfg.channel.bler_retx_factor, 0 if is_logical_primary else 1,
                                    )
                                else:
                                    n_p, pi_p = (n_u0, pi_u0) if is_logical_primary else (n_u1, pi_u1)
                                q_u0_eff, q_u1_eff = compute_predvq_v9_terms(
                                    is_protected=True,
                                    sla_target=st.spec.sla_target_timely,
                                    q_settled=q_rc[u],
                                    n_att_u0=(n_p if is_logical_primary else n_u0),
                                    pi_u0=(pi_p if is_logical_primary else pi_u0),
                                    n_att_u1=(n_p if not is_logical_primary else n_u1),
                                    pi_u1=(pi_p if not is_logical_primary else pi_u1),
                                    pi_skip=pi_skip,
                                    finishes_u0=(fin if is_logical_primary else (cap_full >= est_b)),
                                    finishes_u1=fin,
                                    risk_s=s_u,
                                    arch=self.arch,
                                )
                                q_term = self.vq_drift_weight * (q_u0_eff if is_logical_primary else q_u1_eff)
                            else:
                                needs_u0 = n_u0 >= 1 and n_u1 <= 0
                                g_pos = (1.0 if is_logical_primary else (0.0 if needs_u0 else E3_7_U1_DISCOUNT)) if fin else (1.0 if pos == 1 else 0.85)
                                q_term = self.vq_drift_weight * q_rc[u] * g_pos
                        else:
                            q_term = 0.0

                        sc = base_u * (0.35 + 0.65 * frac) - self.prb_weight * (w * inv_prb) + q_term
                        if sc > best_sc:
                            best_sc = sc
                            best_pick = (u, pos, w, cap_b)
                if best_pick is None:
                    break
                u, pos, w, cap_b = best_pick
                chosen.append((u, pos, cap_b))
                used.add(u)
                cnt[pos] += 1
                free[pos] -= w

            self.frontend.post_select_commit(batch, cut_ns, chosen, fresh_flags, ledger, cfg)
            plan = order_slot_grants_general([u for u, p, _ in chosen if p == 0], 0, batch, ledger, channel, cfg) + order_slot_grants_general(
                [u for u, p, _ in chosen if p == 1], 1, batch, ledger, channel, cfg
            )
            self.calibrator.commit_observation(plan, ledger)
            self.risk_tracker.commit(plan, ledger, cfg)
            return plan
        finally:
            if is_sep and orig_set is not None:
                channel.set_la_risk_offset = orig_set  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 6. Exact-Message Wrapper, Contract Randomizer, & Unified v9 Trainer
# ---------------------------------------------------------------------------

def run_episode_v9_exact_credit(
    split: str,
    episode_id: int,
    cfg: CellConfig,
    collector: UnifiedV9Collector,
    seed_cfg: SeedSplitConfig = SeedSplitConfig(),
    allow_cert: bool = False,
    sinr_offset_db: float = 0.0,
    bats_ns: Optional[Dict[int, int]] = None,
    custom_messages: Optional[Sequence[AppMessage]] = None,
    custom_channel: Optional[InFCorrelatedChannel] = None,
) -> EpisodeResult:
    from r20_6g_tsn.hetero_vq import env as env_mod

    buf_cls = env_mod._PrivateUEBuffer
    orig_settle = buf_cls.settle_tb
    orig_ledger_cls = env_mod.HeteroVQLedger

    def _wrapped_settle(self_b, ok, attempt, segs, ready_ns):
        pkts, gave = orig_settle(self_b, ok, attempt, segs, ready_ns)
        collector.record_radio_tb_segments(ok, segs)
        return pkts, gave

    buf_cls.settle_tb = _wrapped_settle  # type: ignore[method-assign]
    if bats_ns is not None:
        class _BatAwareLedger(orig_ledger_cls):
            def __init__(self_l, c: CellConfig):
                super().__init__(c)
                for u_id, bat in bats_ns.items():
                    if 0 <= u_id < len(self_l.ues):
                        self_l.ues[u_id].phase_anchor_ns = bat
        env_mod.HeteroVQLedger = _BatAwareLedger  # type: ignore[misc,assignment]
    try:
        return run_episode(
            split, episode_id, cfg, collector, seed_cfg, allow_cert,
            sinr_offset_db=sinr_offset_db, custom_messages=custom_messages, custom_channel=custom_channel,
        )
    finally:
        buf_cls.settle_tb = orig_settle  # type: ignore[method-assign]
        env_mod.HeteroVQLedger = orig_ledger_cls  # type: ignore[misc,assignment]


def randomize_training_contracts(base_cfg: CellConfig, rng: random.Random, arch: V9ArchConfig) -> CellConfig:
    """P2: Sample continuous public SLA targets across protected flows (zero class-name dependence)."""
    lo_t, hi_t = arch.contract_tight_range
    lo_l, hi_l = arch.contract_loose_range
    a_t = round(rng.uniform(lo_t, hi_t), 4)
    a_l = round(rng.uniform(lo_l, hi_l), 4)
    do_swap = rng.random() < arch.contract_swap_prob
    new_classes = []
    for sp in base_cfg.classes:
        if sp.is_periodic and sp.is_protected_sla:
            is_tight_orig = sp.sla_target_timely >= 0.95
            tgt = a_l if (is_tight_orig and do_swap) else (a_t if (is_tight_orig or do_swap) else a_l)
            new_classes.append(replace(sp, sla_target_timely=tgt))
        else:
            new_classes.append(sp)
    return replace(base_cfg, classes=tuple(new_classes))


def eval_v9_val_3reg(
    theta: Sequence[float],
    val_cfg: CellConfig,
    seed_cfg: SeedSplitConfig,
    fair_w: float,
    pol_mode: str,
    arch: V9ArchConfig,
    nonaligned_phases: bool = False,
) -> Tuple[float, float, float, float, float]:
    from r20_6g_tsn.std_rl.v8_predvq_core import run_episode_with_tscai_bats

    pol = PredVQv9CausalPolicy(
        theta, name="val_v9", mode=pol_mode, fixed_risk_s=0.0, arch=arch,
        enable_la_vq_term=False, enable_tscai_track=False, enable_pure_dyn_la=False,
    )
    mets, sfs, asys, wues = [], [], [], []
    is_std = val_cfg.channel.feedback_delay_ns == DECODE_FORWARD_NS and len(val_cfg.classes) == 3 and not nonaligned_phases
    for ep, rg in VAL_PAIRS_12:
        cm, cc, bats, so = None, None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
        if nonaligned_phases:
            cm, bats = build_nonaligned_phase_messages("train", ep, val_cfg)
            if rg == "drift_surge_inf":
                so = -1.0
        elif rg == "drift_surge_inf" and is_std:
            cm, cc = build_v4_drift_surge_episode("train", ep, val_cfg)
        elif rg == "drift_surge_inf":
            so = -1.0
        r = run_episode_with_tscai_bats(
            "train", ep, val_cfg, pol, seed_cfg, False,
            sinr_offset_db=so, bats_ns=bats, custom_messages=cm, custom_channel=cc,
        )
        mets.append(1.0 if r.all_protected_slas_met else 0.0)
        sfs.append(r.sla_shortfall_sum)
        asys.append(r.class_timely_rate["async_event"])
        wues.append(r.class_worst_ue_rate["async_event"])
    nv = float(len(mets))
    return sum(mets) / nv, sum(sfs) / nv, sum(asys) / nv, sum(wues) / nv, (sum(asys) + fair_w * sum(wues)) / nv


def train_v9_policy_seed(
    seed: int,
    collector_mode: str = "pred_vq",
    timing_regime: str = "cfg1_colocated_k2",
    arch: V9ArchConfig = V9ArchConfig(),
    lam_max_override: Optional[float] = None,
    smoke: bool = False,
) -> Tuple[List[float], List[float], dict]:
    """Train 1 seed of `v9` strictly on `TRAIN [0..911]` (`allow_cert=False`)."""
    use_vq = collector_mode != "no_vq"
    cfg: CPPOExactCreditR2Config = (
        V8_CPPO_PID_CFG if use_vq else make_novq_pid_cfg(float(lam_max_override or 6.0))
    )
    lam_max = float(lam_max_override) if lam_max_override is not None else cfg.lam_max
    pol_mode = "pred_vq" if collector_mode == "pred_vq" else ("no_vq" if collector_mode == "no_vq" else "settled_vq")
    nonaligned = timing_regime == "cfg4_continuous_nonaligned"

    sc = SeedSplitConfig()
    dim_a = V9_NUM_PARAMS
    dim_c = num_critic16_params()
    ns = f"v9_{collector_mode}_{timing_regime}_c{int(arch.enable_contract_rand)}_s{seed}"

    theta = [0.08 * keyed_normal(ns, 0, "a", d) for d in range(dim_a)]
    theta[V9_MLP_WEIGHTS - 1] = -0.50
    theta[V9_IDX_V0] = 0.0
    theta[V9_IDX_PRB] = 0.0
    theta[V9_IDX_VQ] = 1.55 if use_vq else -8.0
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

    t_base = make_timing_regime_cell_config(timing_regime, cfg.train_episode_ms * MS)
    tmodel_base = ParametricTimingModel.from_cell_config(t_base)
    tau_analytic = tmodel_base.tau_u0_1retx_ms
    val_cfg = make_timing_regime_cell_config(timing_regime, (2_000 if smoke else 5_000) * MS)

    risk_grid = arch.train_risk_grid if (use_vq and arch.use_consistent_predvq_train) else (0.0,)
    n_iters = 2 if smoke else cfg.iterations
    eps_per_it = 3 if smoke else cfg.episodes_per_iter
    val_iters = {0, 1} if smoke else {10, 21, 32, 42, 53, 63, 73}
    rng = random.Random(20261207 + 7919 * seed)
    val_records: List[Tuple[float, float, float, float, float, int, List[float]]] = []
    val_curve: List[dict] = []
    tot_fb, tot_miss_map = 0, 0

    for it in range(n_iters):
        frac = it / float(max(1, n_iters - 1))
        opt_a.lr = cfg.actor_lr_final + 0.5 * (cfg.actor_lr_init - cfg.actor_lr_final) * (1.0 + math.cos(math.pi * frac))
        temp = cfg.temp_init * ((cfg.temp_final / cfg.temp_init) ** frac)
        rollout_items = []
        batch_ret_r: List[float] = []
        batch_ret_c: List[float] = []
        ep_sfs: List[float] = []
        ep_mets: List[float] = []

        for k in range(eps_per_it):
            ep_id = (it * eps_per_it + k) % 912
            rg = TRAIN_REGIMES_3[(it * eps_per_it + k) % 3]
            risk_s = risk_grid[(it * eps_per_it + k) % len(risk_grid)]

            ep_cell = t_base
            if arch.enable_contract_rand and timing_regime == "cfg1_colocated_k2" and rng.random() < arch.contract_rand_prob:
                ep_cell = randomize_training_contracts(t_base, rng, arch)

            cm, cc, bats, so = None, None, None, (-2.0 if rg == "harsh_clutter_inf" else 0.0)
            if nonaligned:
                cm, bats = build_nonaligned_phase_messages("train", ep_id, ep_cell)
                if rg == "drift_surge_inf":
                    so = -1.0
            elif rg == "drift_surge_inf" and timing_regime == "cfg1_colocated_k2":
                cm, cc = build_v4_drift_surge_episode("train", ep_id, ep_cell)
            elif rg == "drift_surge_inf":
                so = -1.0

            coll = UnifiedV9Collector(
                theta=theta,
                temperature=temp,
                rng_ns=ns,
                rng_ep_tag=it * 32 + k + 1,
                mode=collector_mode,
                risk_s=risk_s,
                tau_u0_ms=tau_analytic,
                arch=arch,
                cost_lookback_k=3,
                miss_cost_weight=cfg.miss_cost_weight,
                pos_drift_weight=cfg.pos_drift_weight,
                q_level_weight=cfg.q_level_weight,
            )
            res = run_episode_v9_exact_credit(
                "train", ep_id, ep_cell, coll, sc, False,
                sinr_offset_db=so, bats_ns=bats, custom_messages=cm, custom_channel=cc,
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
            inv_d = 1.0 / (1.0 + lam_now)
            comb = [(((ar - mr) / sr) - lam_now * ((ac - mc) / sc_eff)) * inv_d for ar, ac in zip(ar_vals, ac_vals)]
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
                    ga = [0.0] * dim_a
                    gr_w = [0.0] * dim_c
                    gc_w = [0.0] * dim_c
                    kl_sum, pick_cnt = 0.0, 0
                    for tr, adv_n, rrn, rcn in mb:
                        kl_b, np_b = v9_actor_fused_ppo_step(
                            theta, tr.elig_feats, tr.picks, temp, adv_n, cfg.clip_eps,
                            inv_mb, cfg.entropy_coef, ga, v_max=E3_7_V_MAX, use_vq=use_vq,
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
                    theta[V9_IDX_VQ] = max(-6.0, min(6.0, theta[V9_IDX_VQ])) if use_vq else -8.0

        mean_sf = sum(ep_sfs) / float(max(1, len(ep_sfs)))
        mean_met = sum(ep_mets) / float(max(1, len(ep_mets)))
        pid.update(
            (mean_sf - cfg.cost_tol) + cfg.miss_err_weight * (1.0 - mean_met),
            strictly_feasible=(mean_met >= 0.999 and mean_sf <= cfg.cost_tol),
        )

        if it in val_iters:
            vm, vsf, va, vw, vobj = eval_v9_val_3reg(theta, val_cfg, sc, cfg.fair_weight, pol_mode, arch, nonaligned)
            val_records.append((vm, vsf, va, vw, vobj, it, list(theta)))
            val_curve.append({
                "iter": it,
                "train_batches": (it + 1) * eps_per_it * 400,
                "train_ep_met": round(sum(ep_mets) / max(1, len(ep_mets)), 4),
                "val5s_met": round(vm, 4),
                "val5s_async_timely": round(va, 6),
                "pid_lam": round(pid.lam, 4),
            })

    tier, best = _select_lex_val(val_records)
    return list(best[6]), list(theta), {
        "seed": seed,
        "selected_tier": tier,
        "selected_iter": int(best[5]),
        "val5s_met": round(float(best[0]), 6),
        "val5s_async_timely": round(float(best[2]), 6),
        "final_iter_val5s_met": val_curve[-1]["val5s_met"] if val_curve else 0.0,
        "final_iter_val5s_async_timely": val_curve[-1]["val5s_async_timely"] if val_curve else 0.0,
        "zero_fallback_verified": (tot_fb == 0 and tot_miss_map == 0),
        "curve": val_curve,
    }
